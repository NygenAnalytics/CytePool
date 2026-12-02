"""Tests for leave_one_out_check and LeaveOneOutCheck.

Each run is checked against dose_response and points_of_departure called in the test
on a design that the test builds without the sample, with the arguments of the
original analysis spelled out, under each kind of analysis: the gate's path under
constant and weighted variance, averaged curves with bootstrap bounds, a fold-change
gate, a one-sided gate, both rule sets and a batch. Reference values in
``tests/data/leave_one_out_check/limma.json`` come from R, written by
``validation/leave_one_out_check.py``: R reads the counts without each sample and runs
edgeR's filterByExpr, voom, lmFit on the dose groups and the F-test of the doses
against the vehicle, so that the genes each run's gate passes are R's. Other tests
check the summary, the printout and the reasons against values derived by hand, and
the rule sets' minimums against direct calls.
"""

import contextlib
import functools
import io
import json
import math
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import cytepool
from cytepool import (
    BenchmarkResponse,
    Cube,
    Design,
    DoseAxis,
    LeaveOneOutCheck,
    PointsOfDeparture,
    Table,
    dose_response,
    leave_one_out_check,
    points_of_departure,
    simulate_dose_series,
)
from cytepool._point_of_departure_runs import RunValues
from cytepool.leave_one_out_checks import _ends, _Run, _summary

DATA = Path(__file__).parent / "data" / "leave_one_out_check"
CHAPTER = Path(__file__).resolve().parents[1] / "docs/source/statistics/potency.md"
AXIS = DoseAxis("dose", unit="ug/kg", metric="administered")
BMR = BenchmarkResponse.sd(1.349)
RULES = [
    "ntp_2018",
    "etap_2024",
    "5th_percentile",
    "25th_gene",
    "first_mode",
    "lowest_consistent_response_dose",
]


# The series.


@functools.cache
def series(responsive: float = 0.8) -> tuple[Cube, Any]:
    """The vehicle and 3 doses x 3, one cell type of 150 genes at 1,000 cells per
    profile: 47 genes enter on the gate's path at 80% responsive, 26 at 60%."""
    return simulate_dose_series(
        [0.0, 0.1, 1.0, 10.0],
        replicates=3,
        cell_types=1,
        cells=1000.0,
        n_genes=150,
        responsive=responsive,
        rng=31,
    )


@functools.cache
def gene_sets(responsive: float = 0.8) -> dict[str, list[str]]:
    """40 sets of 20 genes drawn at random, and the responsive genes."""
    cube, truth = series(responsive)
    ids = cube.features["feature_id"].tolist()
    generator = np.random.default_rng(32)
    sets = {
        f"s{k}": [ids[i] for i in generator.choice(len(ids), 20, replace=False)]
        for k in range(40)
    }
    genes = truth.table("cell_type_1")
    sets["responsive"] = [
        gene
        for gene, shape in zip(genes["feature_id"], genes["shape"], strict=True)
        if shape != "flat"
    ]
    return sets


def analysed(
    samples: Table, formula: str, options: dict[str, Any], responsive: float = 0.8
) -> PointsOfDeparture:
    """The points of departure of the series' samples given, under the options."""
    cube, _ = series(responsive)
    result = dose_response(cube, Design(samples, formula), dose=AXIS, rng=1, **options)
    return points_of_departure(
        result, gene_sets=gene_sets(responsive), n_random_collections=0
    )


def without(samples: Table, sample: str) -> Table:
    """The sample table without one sample, as the test builds it."""
    ids = samples["sample_id"].tolist()
    return samples.take([i for i, s in enumerate(ids) if s != sample])


def run_value(summary: Table, row: int) -> float:
    """A rule's value as a check's runs give it: NaN without a value, and -inf for
    ETAP's no value of a set whose median BMD lies more than 3-fold below the lowest
    dose, the rows without a value that name a set."""
    if summary["status"][row] == "no value" and summary["gene_set"][row]:
        return -math.inf
    return float(summary["point_of_departure"][row])


def same(a: Any, b: Any) -> bool:
    """Two numbers equal, or both NaN."""
    a, b = float(a), float(b)
    return (math.isnan(a) and math.isnan(b)) or a == b


def assert_run_is(
    table: Table, row: int, again: Any, rules: list[str] | None = None
) -> None:
    """A run of the check against the analysis run in the test and its points of
    departure, under every rule with the gene sets or under the rules given: the
    genes the gate passes, the genes that entered, the doses of the curves, and each
    rule's value and reason for no value."""
    if rules is None:
        points = points_of_departure(
            again, gene_sets=gene_sets(), n_random_collections=0
        )
    else:
        points = points_of_departure(again, rules=rules, n_random_collections=0)
    found = points.summary.filter(points.summary["group_id"] == "cell_type_1")
    passing = np.count_nonzero(again.table("cell_type_1", "gate")["passes_gate"])
    assert table["n_genes_passing_gate"][row] == passing
    assert same(table["n_genes_entered"][row], found["n_genes_entered"][0])
    (entry,) = points.provenance["groups"]
    assert table["n_dose_groups"][row] == len(entry["doses"])
    assert same(table["lowest_dose"][row], found["lowest_dose"][0])
    assert same(table["top_dose"][row], found["top_dose"][0])
    columns = [c for c in table.columns if c.startswith("point_of_departure_")]
    assert columns == [f"point_of_departure_{r}" for r in found["rule"].tolist()]
    for i, rule in enumerate(found["rule"].tolist()):
        expected = run_value(found, i)
        assert same(table[f"point_of_departure_{rule}"][row], expected), rule
        assert table[f"reason_{rule}"][row] == found["reason"][i], rule


# Each run against the analysis without its sample.


def sexes(samples: Table) -> dict[str, list[str]]:
    return {"sex": ["f", "m", "f"] * (len(samples) // 3)}


def lanes(samples: Table) -> dict[str, list[str]]:
    return {"lane": ["a", "b", "c"] * (len(samples) // 3)}


CONFIGURATIONS: dict[str, tuple[str, Any, dict[str, Any]]] = {
    "constant": ("~ 1", None, {"models": "epa", "bmr": BMR}),
    "weighted, ~ sex": (
        "~ sex",
        sexes,
        {"models": "epa", "variance": "weighted", "bmr": BMR},
    ),
    "averaged": (
        "~ 1",
        None,
        {"models": "epa", "averaging": "akaike", "n_resamples": 20, "bmr": BMR},
    ),
    "fold change": (
        "~ 1",
        None,
        {"models": "epa", "bmr": BMR, "gate": {"fold_change": 1.5}},
    ),
    "williams, up": (
        "~ 1",
        None,
        {"models": "epa", "bmr": BMR, "tests": "williams", "direction": "up"},
    ),
    "etap_2024": ("~ 1", None, {"rules": "etap_2024"}),
    "ntp_2018": ("~ 1", None, {"rules": "ntp_2018"}),
    "batch": ("~ 1", lanes, {"models": "epa", "bmr": BMR, "batch": "lane"}),
}


def configured(name: str) -> tuple[Table, str, dict[str, Any]]:
    formula, columns, options = CONFIGURATIONS[name]
    cube, _ = series()
    samples = cube.samples
    if columns is not None:
        samples = samples.with_columns(columns(samples))
    return samples, formula, options


@pytest.mark.parametrize("name", list(CONFIGURATIONS))
def test_each_run_is_the_analysis_without_its_sample(name: str) -> None:
    # A vehicle sample, the first treated sample and the last, each against the
    # analysis that the test runs on the sample table without it, with the original
    # arguments spelled out: a run that dropped another row, or lost an option, the
    # seed or the batch, gives other genes or values.
    samples, formula, options = configured(name)
    points = analysed(samples, formula, options)
    left = ["d3_r3", "d0_r2", "d1_r1"]
    check = leave_one_out_check(points, samples=left)
    table = check.table("cell_type_1")
    assert table["sample_id"].tolist() == ["d0_r2", "d1_r1", "d3_r3"]
    assert table["dose"].tolist() == [0.0, 0.1, 10.0]
    cube, _ = series()
    values = 0
    for row, sample in enumerate(table["sample_id"].tolist()):
        again = dose_response(
            cube, Design(without(samples, sample), formula), dose=AXIS, rng=1, **options
        )
        assert_run_is(table, row, again)
        values += int(
            np.count_nonzero(
                np.isfinite([table[f"point_of_departure_{r}"][row] for r in RULES])
            )
        )
    # The runs read values, so that a wrong run would differ.
    assert values >= 3
    summary = check.summary
    assert summary["rule"].tolist() == RULES
    assert summary["n_runs"].tolist() == [3] * 6
    assert summary["checked"].all()


def test_every_run_is_the_analysis_without_its_sample() -> None:
    samples, formula, options = configured("constant")
    points = analysed(samples, formula, options)
    check = leave_one_out_check(points)
    table = check.table()
    # Every sample the cell type used, in the order of the cube's samples.
    assert table["sample_id"].tolist() == samples["sample_id"].tolist()
    cube, _ = series()
    for row, sample in enumerate(table["sample_id"].tolist()):
        again = dose_response(
            cube, Design(without(samples, sample), formula), dose=AXIS, rng=1, **options
        )
        assert_run_is(table, row, again)
    assert table["reason"].tolist() == [""] * len(table)
    entry = check.provenance["groups"][0]
    assert entry["samples"] == entry["left_out"] == table["sample_id"].tolist()


# Against R.


@functools.cache
def reference() -> dict[str, Any]:
    found: dict[str, Any] = json.loads((DATA / "limma.json").read_text())
    return found


def test_runs_match_limma_without_each_sample() -> None:
    # R reads the counts without each sample: filterByExpr, voom, lmFit on the dose
    # groups and the F-test of the doses against the vehicle, BH at 5%, so that a
    # filter or library sizes computed over every sample, or a wrong sample left
    # out, would pass other genes.
    case = reference()
    cube = Cube(
        {"counts": np.array(case["counts"], dtype=np.int64)},
        samples=case["samples"],
        groups={"group_id": case["groups"]},
        features={"feature_id": case["features"]},
        n_cells=np.array(case["n_cells"], dtype=np.int64),
    )
    design = Design(cube.samples, "~ 1")
    result = dose_response(
        cube,
        design,
        dose=AXIS,
        gate={"test": "dose_groups"},
        models="epa",
        bmr=BMR,
        rng=1,
    )
    points = points_of_departure(result, rules=RULES[2:], n_random_collections=0)
    check = leave_one_out_check(points)
    table = check.table("cell_type_1")
    runs = case["runs"]
    assert table["sample_id"].tolist() == [run["left_out"] for run in runs]
    assert table["n_genes_passing_gate"].tolist() == [
        float(sum(run["calls"])) for run in runs
    ]
    assert len(set(table["n_genes_passing_gate"].tolist())) > 1
    # One run's gate, called directly, against R's genes and p-values.
    run = runs[0]
    again = dose_response(
        cube,
        Design(without(cube.samples, run["left_out"]), "~ 1"),
        dose=AXIS,
        gate={"test": "dose_groups"},
        rng=1,
    )
    gate = again.table("cell_type_1", "gate")
    features = case["features"]
    assert gate["feature_id"].tolist() == [features[i - 1] for i in run["genes"]]
    p = np.asarray(gate["p_value"])
    theirs = np.asarray(run["p_values"], dtype=np.float64)
    assert np.max(np.abs(p - theirs) / theirs) < 1e-10
    assert_array_equal(gate["passes_gate"], np.asarray(run["calls"], dtype=bool))


# The summary.


def test_the_summary_by_hand() -> None:
    # Values set by hand: the share counts finite values over every run, the runs
    # without a value and not made included; the ends read every value that is not
    # NaN, ETAP's -inf included, and name every sample of a tie in the runs' order.
    samples = ["a", "b", "c", "d", "e", "f", "g", "h"]
    nan, inf = math.nan, math.inf
    found = _ends(np.array([0.5, nan, 0.2, -inf, 0.2, 0.9, 0.9, nan]), samples)
    assert found == {
        "share_of_runs_with_a_point_of_departure": 5 / 8,
        "lowest_point_of_departure": -inf,
        "samples_left_out_at_lowest": "d",
        "highest_point_of_departure": 0.9,
        "samples_left_out_at_highest": "f; g",
    }
    found = _ends(np.array([0.3, 0.2, 0.2]), samples[:3])
    assert found["lowest_point_of_departure"] == 0.2
    assert found["samples_left_out_at_lowest"] == "b; c"
    assert found["samples_left_out_at_highest"] == "a"
    assert _ends(np.array([nan, nan]), samples[:2]) == {
        "share_of_runs_with_a_point_of_departure": 0.0
    }
    found = _ends(np.array([-inf, nan]), samples[:2])
    assert found["share_of_runs_with_a_point_of_departure"] == 0.0
    assert found["lowest_point_of_departure"] == found["highest_point_of_departure"]
    assert found["samples_left_out_at_highest"] == "a"
    # The summary from a cell type's runs and another not checked: the analysis's
    # values, ETAP's case of no value as -inf, as the runs read it, and its doses.
    analyses = {
        "liver": RunValues(
            10.0,
            np.array([0.1, -inf]),
            ("within the doses", "no value"),
            lowest_dose=1.0,
            top_dose=10.0,
            n_dose_groups=4.0,
        ),
        "kidney": RunValues(nan, np.array([nan, nan]), ("not analysed",) * 2),
    }
    runs = Table(
        {
            "sample_id": ["x", "y", "z"],
            "point_of_departure_ntp_2018": np.array([0.2, 0.05, nan]),
            "point_of_departure_etap_2024": np.array([-inf, 0.3, -inf]),
        }
    )
    records = [
        {"group_id": "liver", "checked": True, "reason": ""},
        {"group_id": "kidney", "checked": False, "reason": "not analysed: refused"},
    ]
    table = _summary(("ntp_2018", "etap_2024"), analyses, records, {"liver": runs})
    assert table["n_runs"].tolist() == [3, 3, 0, 0]
    assert table["checked"].tolist() == [True, True, False, False]
    assert table["reason"].tolist() == ["", ""] + ["not analysed: refused"] * 2
    # The value checked, ETAP's case as NaN, as the points of departure give it, and
    # the analysis's doses.
    assert table["point_of_departure"].tolist()[0] == 0.1
    assert np.isnan(table["point_of_departure"][1:]).all()
    assert table["n_dose_groups"].tolist()[:2] == [4.0, 4.0]
    assert table["lowest_dose"].tolist()[:2] == [1.0, 1.0]
    assert table["top_dose"].tolist()[:2] == [10.0, 10.0]
    assert np.isnan(table["n_dose_groups"][2:]).all()
    assert table["share_of_runs_with_a_point_of_departure"].tolist()[:2] == [
        2 / 3,
        1 / 3,
    ]
    assert table["lowest_point_of_departure"].tolist()[:2] == [0.05, -inf]
    assert table["highest_point_of_departure"].tolist()[:2] == [0.2, 0.3]
    assert table["samples_left_out_at_lowest"].tolist() == ["y", "x; z", "", ""]
    assert table["samples_left_out_at_highest"].tolist() == ["x", "y", "", ""]
    for name in (
        "share_of_runs_with_a_point_of_departure",
        "lowest_point_of_departure",
        "highest_point_of_departure",
    ):
        assert np.isnan(table[name][2:]).all()


def test_a_run_s_reasons() -> None:
    # A run's reason is why no rule has a value: its rules read no genes, or no gene
    # entered them, which every rule then gives as its reason; otherwise each rule
    # gives its own, ETAP's case of -inf included, and none for a value.
    nan, inf = math.nan, math.inf
    none = "no gene entered: no gene passes the gate"
    run = _Run(
        "s1",
        0.0,
        0.0,
        RunValues(0.0, np.array([nan, nan]), ("no value",) * 2, (none, none)),
    )
    assert run.reason == none
    assert run.rule_reasons() == [none, none]
    refused = "the design has no sample of dose 0"
    run = _Run(
        "s1",
        0.0,
        nan,
        RunValues(nan, np.array([nan, nan]), ("not analysed",) * 2, (refused,) * 2),
    )
    assert run.reason == refused
    assert run.rule_reasons() == [refused, refused]
    below = "the lowest median BMD, 0.001, lies more than 3-fold below the lowest dose"
    run = _Run(
        "s1",
        1.0,
        40.0,
        RunValues(
            30.0,
            np.array([0.2, -inf, nan]),
            ("within the doses", "no value", "no value"),
            ("", below, "24 genes entered; the rule needs 25"),
        ),
    )
    assert run.reason == ""
    assert run.rule_reasons() == ["", below, "24 genes entered; the rule needs 25"]


# The rule sets' minimums and the doses a run keeps.


def etap_points(samples: Table, rng: Any = 1) -> PointsOfDeparture:
    cube, _ = series()
    result = dose_response(
        cube, Design(samples, "~ 1"), dose=AXIS, rules="etap_2024", rng=rng
    )
    return points_of_departure(result, gene_sets=gene_sets(), n_random_collections=0)


def test_a_vehicle_sample_left_out_under_etap() -> None:
    # ETAP does not model a cell type of fewer than 3 passing vehicle samples (US
    # EPA 2024), so each run without one of the 3 vehicle samples reads no genes,
    # with the reason of a direct call's rule-set status.
    cube, _ = series()
    points = etap_points(cube.samples)
    vehicle = ["d0_r1", "d0_r2", "d0_r3"]
    check = leave_one_out_check(points, samples=vehicle)
    table = check.table()
    direct = dose_response(
        cube,
        Design(without(cube.samples, "d0_r1"), "~ 1"),
        dose=AXIS,
        rules="etap_2024",
        rng=1,
    )
    status = str(direct.summary["rule_set_status"][0])
    assert status == "not modelled: 2 passing vehicle samples, ETAP needs 3"
    assert table["reason"].tolist() == [status] * 3
    assert np.isnan(table["n_genes_entered"]).all()
    for rule in RULES:
        assert np.isnan(table[f"point_of_departure_{rule}"]).all()
    # The gate runs beside the rule set.
    assert np.isfinite(table["n_genes_passing_gate"]).all()
    summary = check.summary
    assert summary["share_of_runs_with_a_point_of_departure"].tolist() == [0.0] * 6
    assert np.isnan(summary["lowest_point_of_departure"]).all()
    for rule in RULES:
        assert table[f"reason_{rule}"].tolist() == [status] * 3
    # The printout gives the reason once, on the cell type's line.
    text = " ".join(repr(check).split())
    assert text.count(status) == 1
    assert (
        f"cell_type_1: 3 runs; no value without d0_r1, d0_r2 or d0_r3 (vehicle): {status}"
        in text
    )


def test_the_runs_of_a_pair_are_one_analysis_under_etap() -> None:
    # With 0.1 ug/kg cut to a pair, ETAP leaves the dose out in the runs without
    # either sample, so both give the same values, with 1 ug/kg as their lowest dose,
    # and an end they give names both samples.
    cube, _ = series()
    samples = without(cube.samples, "d1_r3")
    points = etap_points(samples)
    check = leave_one_out_check(points, samples=["d1_r1", "d1_r2", "d2_r1"])
    table = check.table()
    assert table["lowest_dose"].tolist() == [1.0, 1.0, 0.1]
    # The vehicle and 3 doses, less 0.1 ug/kg in the runs of the pair.
    assert table["n_dose_groups"].tolist() == [3.0, 3.0, 4.0]
    assert check.summary["n_dose_groups"].tolist() == [4.0] * 6
    finite = 0
    for rule in RULES:
        values = np.asarray(table[f"point_of_departure_{rule}"])
        assert same(values[0], values[1]), rule
        finite += int(np.isfinite(values[0]))
    assert finite >= 3
    summary = check.summary
    ends = (
        summary["samples_left_out_at_lowest"].tolist()
        + summary["samples_left_out_at_highest"].tolist()
    )
    assert "d1_r1; d1_r2" in ends
    assert not any(end in ("d1_r1", "d1_r2") for end in ends)
    # The first run against ETAP's analysis without its sample.
    again = dose_response(
        cube,
        Design(without(samples, "d1_r1"), "~ 1"),
        dose=AXIS,
        rules="etap_2024",
        rng=1,
    )
    assert_run_is(table, 0, again)


def test_a_run_whose_curves_lack_a_middle_dose() -> None:
    # With 1 ug/kg cut to a pair, ETAP leaves that dose out in the runs without either
    # sample, and the curves' lowest and top dose stay those of the analysis: the
    # runs' dose groups show the dose they lack, and the printout names it.
    cube, _ = series()
    samples = without(cube.samples, "d2_r3")
    points = etap_points(samples)
    check = leave_one_out_check(points, samples=["d2_r1", "d2_r2"])
    table = check.table()
    assert table["n_dose_groups"].tolist() == [3.0, 3.0]
    assert table["lowest_dose"].tolist() == [0.1, 0.1]
    assert table["top_dose"].tolist() == [10.0, 10.0]
    summary = check.summary
    assert summary["n_dose_groups"].tolist() == [4.0] * 6
    assert summary["lowest_dose"].tolist() == [0.1] * 6
    assert summary["top_dose"].tolist() == [10.0] * 6
    # The curves of a direct call without d2_r1 lack 1 ug/kg.
    direct = dose_response(
        cube,
        Design(without(samples, "d2_r1"), "~ 1"),
        dose=AXIS,
        rules="etap_2024",
        rng=1,
    )
    assert np.asarray(direct.curve_fits("cell_type_1").doses).tolist() == [
        0.0,
        0.1,
        10.0,
    ]
    assert_run_is(table, 0, direct)
    text = " ".join(repr(check).split())
    assert "in 2 runs, without d2_r1 or d2_r2 at 1, whose curves lack 1" in text


def test_a_dose_of_one_sample_left_out() -> None:
    # Without a dose's only sample, a run whose remaining doses cannot hold a
    # recorded spline_df, or the gate's spline or MCP test, is not made: dose_response
    # refuses that design. The run counts, without a value, and says why.
    cube, _ = series()
    lone = cube.samples.take([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])  # 10 ug/kg: d3_r1 alone
    cases = [
        (
            {"spline_df": 2},
            "the analysis's spline_df of 2 needs 3 doses on the axis, "
            "and 2 remain without d3_r1",
        ),
        ({}, None),
    ]
    for options, reason in cases:
        result = dose_response(
            cube,
            Design(lone, "~ 1"),
            dose=AXIS,
            models="epa",
            bmr=BMR,
            rng=1,
            **options,
        )
        points = points_of_departure(result, rules=RULES[2:], n_random_collections=0)
        check = leave_one_out_check(points, samples=["d3_r1", "d0_r1"])
        table = check.table()
        if reason is None:
            # The default spline_df follows the doses, so the run is made.
            assert table["reason"].tolist() == ["", ""]
            again = dose_response(
                cube,
                Design(without(lone, "d3_r1"), "~ 1"),
                dose=AXIS,
                models="epa",
                bmr=BMR,
                rng=1,
            )
            assert_run_is(table, 1, again, RULES[2:])
            continue
        assert table["sample_id"].tolist() == ["d0_r1", "d3_r1"]
        assert table["reason"].tolist() == ["", reason]
        assert np.isnan(table["n_genes_passing_gate"][1])
        assert np.isnan(table["n_genes_entered"][1])
        assert np.isnan(table["n_dose_groups"][1])
        assert np.isnan(table["lowest_dose"][1]) and np.isnan(table["top_dose"][1])
        for rule in RULES[2:]:
            assert np.isnan(table[f"point_of_departure_{rule}"][1])
            assert table[f"reason_{rule}"][1] == reason
        assert check.summary["n_runs"].tolist() == [2] * 4
        with pytest.raises(ValueError, match="spline of 2 columns"):
            dose_response(
                cube,
                Design(without(lone, "d3_r1"), "~ 1"),
                dose=AXIS,
                models="epa",
                bmr=BMR,
                rng=1,
                **options,
            )
    # The gate's tests along the doses: the vehicle, 0.1 ug/kg and 10 ug/kg alone.
    two = cube.samples.take([0, 1, 2, 3, 4, 5, 9])
    for gate, reason, refusal in (
        (
            {"test": "spline"},
            "the gate's test 'spline' needs 2 doses on the axis, and 1 remains "
            "without d3_r1",
            "needs two doses on it",
        ),
        (
            {"test": "mcp"},
            "the gate's test 'mcp' needs 2 treated doses, and 1 remains without d3_r1",
            "compares candidate shapes along the treated doses",
        ),
    ):
        result = dose_response(
            cube, Design(two, "~ 1"), dose=AXIS, gate=gate, models="epa", bmr=BMR, rng=1
        )
        points = points_of_departure(result, rules=RULES[2:], n_random_collections=0)
        table = leave_one_out_check(points, samples="d3_r1").table()
        assert table["reason"].tolist() == [reason]
        with pytest.raises(ValueError, match=refusal):
            dose_response(
                cube,
                Design(without(two, "d3_r1"), "~ 1"),
                dose=AXIS,
                gate=gate,
                models="epa",
                bmr=BMR,
                rng=1,
            )


def test_a_run_that_aliases_a_dose_with_the_batch() -> None:
    # With 0.1 ug/kg's d1_r2 and d1_r3 alone on plate B, the run without d1_r1 leaves
    # that dose on plate B only, so the analysis is descriptive, as a direct call
    # says: the run reads no genes, with the reason, and is no error.
    cube, _ = series()
    plates = [
        "B" if s in ("d1_r2", "d1_r3") else "A" for s in cube.samples["sample_id"]
    ]
    samples = cube.samples.with_columns({"plate": plates})
    options = {"models": "epa", "bmr": BMR, "batch": "plate"}
    points = analysed(samples, "~ 1", options)
    assert points.summary["status"][0] != "not analysed"
    check = leave_one_out_check(points, samples=["d1_r1", "d2_r1"])
    table = check.table()
    direct = dose_response(
        cube, Design(without(samples, "d1_r1"), "~ 1"), dose=AXIS, rng=1, **options
    )
    assert direct.summary["status"][0] == "descriptive"
    reason = str(direct.summary["reason"][0])
    assert "plate" in reason
    assert table["reason"].tolist() == [reason, ""]
    assert np.isnan(table["n_genes_passing_gate"][0])
    for rule in RULES:
        assert np.isnan(table[f"point_of_departure_{rule}"][0])
        assert table[f"reason_{rule}"][0] == reason
    assert np.isfinite(table["point_of_departure_25th_gene"][1])


def test_runs_where_too_few_genes_enter() -> None:
    # 26 genes enter the analysis at 60% responsive; without some samples fewer than
    # 25 do, so the rules without gene sets lose their value there, with the rule's
    # reason, and the printout names those runs.
    cube, _ = series(0.6)
    points = analysed(cube.samples, "~ 1", {"models": "epa", "bmr": BMR}, 0.6)
    assert points.summary["n_genes_entered"][0] == 26
    check = leave_one_out_check(points)
    table = check.table()
    entered = np.asarray(table["n_genes_entered"])
    short = entered < 25
    assert short.any() and (~short).any()
    for rule in RULES[2:]:
        values = np.asarray(table[f"point_of_departure_{rule}"])
        assert np.isnan(values[short]).all() and np.isfinite(values[~short]).all()
    for row in np.flatnonzero(short).tolist():
        expected = f"{int(entered[row])} genes entered; the rule needs 25"
        for rule in RULES[2:]:
            assert table[f"reason_{rule}"][row] == expected
        assert table["reason"][row] == ""
    # The printout gives these reasons under each of the four rules, and none on the
    # cell type's line, since the runs keep the gene-set rules' values.
    text = " ".join(repr(check).split())
    assert f"cell_type_1: {len(table)} runs ntp_2018:" in text
    for n in set(entered[short].tolist()):
        assert text.count(f": {int(n)} genes entered; the rule needs 25") == 4
    for sample in np.asarray(table["sample_id"])[short].tolist():
        assert sample in text


def test_a_drawn_seed_is_every_run_s() -> None:
    # A result run with rng=None records the seed it drew for Williams'
    # permutations, and every run takes it.
    cube, _ = series()
    points = etap_points(cube.samples, rng=None)
    assert points.result is not None
    seed = points.result.settings["seed"]
    table = leave_one_out_check(points, samples="d2_r2").table()
    again = dose_response(
        cube,
        Design(without(cube.samples, "d2_r2"), "~ 1"),
        dose=AXIS,
        rules="etap_2024",
        rng=seed,
    )
    assert_run_is(table, 0, again)


def test_a_design_in_another_order_than_the_cube() -> None:
    # The design's rows in another order: the runs leave out the right row, in the
    # order of the cube's samples.
    samples, formula, options = configured("constant")
    order = np.random.default_rng(5).permutation(len(samples))
    shuffled = samples.take(order)
    assert shuffled["sample_id"].tolist() != samples["sample_id"].tolist()
    points = analysed(shuffled, formula, options)
    table = leave_one_out_check(points, samples=["d2_r3", "d0_r1"]).table()
    assert table["sample_id"].tolist() == ["d0_r1", "d2_r3"]
    # Each run's dose is its sample's: the simulator names d0 the vehicle and d2
    # the dose 1 ug/kg.
    assert table["dose"].tolist() == [0.0, 1.0]
    cube, _ = series()
    for row, sample in enumerate(table["sample_id"].tolist()):
        again = dose_response(
            cube,
            Design(without(shuffled, sample), formula),
            dose=AXIS,
            rng=1,
            **options,
        )
        assert_run_is(table, row, again)


def test_the_only_vehicle_sample_left_out() -> None:
    # With one vehicle sample, the run without it has no vehicle, which every dose
    # analysis compares the doses with, so dose_response does not analyse the cell
    # type: under each gate and under NTP's rule set the run reads no genes, with a
    # direct call's reason, and counts as a run without a value.
    cube, _ = series()
    ids = cube.samples["sample_id"].tolist()
    samples = cube.samples.take(
        [i for i, s in enumerate(ids) if s not in ("d0_r2", "d0_r3")]
    )
    for options in (
        {"models": "epa", "bmr": BMR},
        {"models": "epa", "bmr": BMR, "gate": {"test": "dose_groups"}},
        {"rules": "ntp_2018"},
    ):
        result = dose_response(
            cube, Design(samples, "~ 1"), dose=AXIS, rng=1, **options
        )
        points = points_of_departure(result, rules=RULES[2:], n_random_collections=0)
        check = leave_one_out_check(points, samples=["d0_r1", "d3_r1"])
        table = check.table()
        direct = dose_response(
            cube, Design(without(samples, "d0_r1"), "~ 1"), dose=AXIS, rng=1, **options
        )
        found = points_of_departure(direct, rules=RULES[2:], n_random_collections=0)
        assert found.summary["status"][0] == "not analysed"
        reason = str(found.summary["reason"][0])
        assert "no sample of dose 0" in reason
        assert table["reason"].tolist() == [reason, ""]
        assert np.isnan(table["n_genes_passing_gate"][0])
        assert np.isnan(table["n_genes_entered"][0])
        for rule in RULES[2:]:
            assert np.isnan(table[f"point_of_departure_{rule}"][0])
        assert check.summary["n_runs"].tolist() == [2] * 4


def test_runs_read_the_gene_sets_by_the_id_column_of_the_points() -> None:
    # Symbols that two features share, and sets of symbols: each run reads the genes
    # by the points' id column, as a direct call with it does, so that a run that
    # read feature ids would find other genes and fail the check of the run with
    # every sample.
    cube, _ = series()
    ids = cube.features["feature_id"].tolist()
    symbols = [f"G{i % 120}" for i in range(len(ids))]
    cube = cube.with_columns(features={"symbol": symbols})
    symbol_of = dict(zip(ids, symbols, strict=True))
    sets = {
        name: sorted({symbol_of[gene] for gene in genes})
        for name, genes in gene_sets().items()
    }
    options = {"models": "epa", "bmr": BMR}
    result = dose_response(
        cube, Design(cube.samples, "~ 1"), dose=AXIS, rng=1, **options
    )
    points = points_of_departure(
        result, gene_sets=sets, id_column="symbol", n_random_collections=0
    )
    table = leave_one_out_check(points, samples="d1_r1").table()
    again = dose_response(
        cube, Design(without(cube.samples, "d1_r1"), "~ 1"), dose=AXIS, rng=1, **options
    )
    found = points_of_departure(
        again, gene_sets=sets, id_column="symbol", n_random_collections=0
    ).summary
    assert table["n_genes_entered"][0] == found["n_genes_entered"][0]
    finite = 0
    for i, rule in enumerate(found["rule"].tolist()):
        assert same(table[f"point_of_departure_{rule}"][0], run_value(found, i)), rule
        finite += int(math.isfinite(run_value(found, i)))
    assert finite >= 3


def test_a_run_that_empties_a_level_of_the_design() -> None:
    # One female among males under "~ sex": the run without her keeps the design's
    # levels, as a design given them does.
    cube, _ = series()
    sex = ["m"] * len(cube.samples)
    sex[1] = "f"
    samples = cube.samples.with_columns({"sex": sex})
    options = {"models": "epa", "variance": "weighted", "bmr": BMR}
    points = analysed(samples, "~ sex", options)
    table = leave_one_out_check(points, samples="d0_r2").table()
    again = dose_response(
        cube,
        Design(without(samples, "d0_r2"), "~ sex", levels={"sex": ["f", "m"]}),
        dose=AXIS,
        rng=1,
        **options,
    )
    assert_run_is(table, 0, again)
    assert table["reason"][0] == ""


# The cell types and samples asked for.


@functools.cache
def three_cell_types() -> PointsOfDeparture:
    """The series in a cell type of 1,000 cells per profile, one of 30, which leaves
    3 samples out at 25 cells, and one of 2, which is refused."""
    cube, _ = simulate_dose_series(
        [0.0, 0.1, 1.0, 10.0],
        replicates=3,
        cell_types=["liver", "few", "none"],
        cells=[1000.0, 30.0, 2.0],
        n_genes=150,
        responsive=0.8,
        rng=31,
    )
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="epa",
        bmr=BMR,
        rng=1,
        min_cells=25,
    )
    return points_of_departure(result, rules=RULES[2:], n_random_collections=0)


def test_samples_and_groups() -> None:
    points = three_cell_types()
    # Samples named run alone, in the order of the cube's samples; one a cell type
    # did not use (d1_r1 in "few") is skipped there.
    check = leave_one_out_check(points, samples=["d1_r1", "d0_r3"])
    assert check.table("liver")["sample_id"].tolist() == ["d0_r3", "d1_r1"]
    assert check.table("few")["sample_id"].tolist() == ["d0_r3"]
    entries = {e["group_id"]: e for e in check.provenance["groups"]}
    assert (
        "d1_r1" not in entries["few"]["samples"] and len(entries["few"]["samples"]) == 9
    )
    # Not analysed: a row with the reason, without runs.
    summary = check.summary
    assert summary["group_id"].tolist() == ["liver"] * 4 + ["few"] * 4 + ["none"] * 4
    reason = str(points.summary["reason"][8])
    assert (
        summary["reason"].tolist()[8:]
        == [f"its points of departure were not analysed: {reason}"] * 4
    )
    assert summary["checked"].tolist() == [True] * 8 + [False] * 4
    with pytest.raises(KeyError, match="'none' was not checked: its points"):
        check.table("none")
    with pytest.raises(KeyError, match="no cell type 'kidney' was asked for"):
        check.table("kidney")
    with pytest.raises(ValueError, match="the check has 3 cell types"):
        check.table()
    # A cell type that uses none of the samples named is not checked.
    check = leave_one_out_check(points, groups=["few", "liver"], samples=["d3_r2"])
    assert check.summary["group_id"].tolist() == ["liver"] * 4 + ["few"] * 4
    assert check.summary["checked"].tolist() == [True] * 4 + [False] * 4
    assert check.summary["reason"][4].startswith(
        "the cell type uses none of the samples named; it uses d0_r1, d0_r2"
    )
    assert check.settings == {"groups": ["liver", "few"], "samples": ["d3_r2"]}
    # A named cell type that was not analysed gets a row, as permutation_check
    # gives one.
    check = leave_one_out_check(points, groups="none")
    assert check.summary["checked"].tolist() == [False] * 4
    # The cell types named are read as the analysis functions read them.
    for groups, error, message in (
        ("kidney", KeyError, "no group with id 'kidney'; groups are: liver, few"),
        (["liver", "livr"], KeyError, "no group with id 'livr'"),
        ([], ValueError, "groups is empty"),
        (["liver", "liver"], ValueError, "group 'liver' is listed more than once"),
        ([1], TypeError, r"groups must be group ids \(str\), got int 1"),
        (3, TypeError, "groups must be a group id or a list of group ids, got int"),
    ):
        with pytest.raises(error, match=message):
            leave_one_out_check(points, groups=groups)
    # A cell type of the cube that the analysis left out.
    result = points.result
    assert result is not None and result.cube is not None
    alone = dose_response(
        result.cube,
        Design(result.cube.samples, "~ 1"),
        dose=AXIS,
        groups=["liver"],
        models="epa",
        bmr=BMR,
        rng=1,
    )
    liver = points_of_departure(alone, rules=RULES[2:], n_random_collections=0)
    with pytest.raises(KeyError, match="no cell type 'few' in the points of departure"):
        leave_one_out_check(liver, groups="few")
    for samples, error, message in (
        ("d9_r1", KeyError, "no sample 'd9_r1' in the analysis's design"),
        ("d0_r9", KeyError, "did you mean 'd0_r3' or 'd0_r2' or 'd0_r1'"),
        ([], ValueError, "samples is empty"),
        (["d0_r1", "d0_r1"], ValueError, "samples names d0_r1 more than once"),
        ((None,), TypeError, "samples must name each as text, got NoneType"),
        (3, TypeError, "samples must be a sample id or a list of them, got int"),
    ):
        with pytest.raises(error, match=message):
            leave_one_out_check(points, samples=samples)
    masked = np.ma.masked_array(["liver"], mask=[False])
    with pytest.raises(TypeError, match="masked"):
        leave_one_out_check(points, groups=masked)


def test_runs_do_not_depend_on_other_cell_types() -> None:
    points = three_cell_types()
    both = leave_one_out_check(points, groups=["liver", "few"], samples="d2_r1")
    alone = leave_one_out_check(points, groups="few", samples="d2_r1")
    assert both.table("few").equals(alone.table("few"))
    rows = np.flatnonzero(both.summary["group_id"] == "few")
    assert both.summary.take(rows).equals(alone.summary)


# Refusals.


@pytest.mark.parametrize("change", ["values", "genes entered", "status"])
def test_stale_points_are_refused(change: str) -> None:
    # Points whose values, number of genes entered or statuses the series run again
    # with every sample does not give, each changed alone, are refused before any
    # run.
    samples, formula, options = configured("constant")
    points = analysed(samples, formula, options)
    summary = points.summary
    if change == "values":
        column = "point_of_departure"
        changed = np.asarray(summary[column]) * 1.01
    elif change == "genes entered":
        column = "n_genes_entered"
        changed = np.asarray(summary[column]) + 1.0
    else:
        column = "status"
        statuses = summary[column].tolist()
        statuses[statuses.index("within the doses")] = "below the lowest dose"
        changed = np.array(statuses, dtype=object)
    altered = PointsOfDeparture(
        summary.with_columns({column: changed}),
        {},
        points.provenance,
        result=points.result,
        gene_sets=points.gene_sets,
    )
    with pytest.raises(ValueError, match="run again with every sample does not give"):
        leave_one_out_check(altered, samples="d0_r1")


def test_points_of_a_gate_the_tables_do_not_hold_are_refused() -> None:
    # A record of a gate other than the one the tables hold: points read from the
    # tables, a run that follows the record passes more genes.
    samples, formula, options = configured("constant")
    points = analysed(samples, formula, options)
    result = points.result
    assert result is not None
    rebuild, args = result.__reduce__()
    provenance = dict(args[4])
    provenance["settings"] = provenance["settings"] | {
        "gate": provenance["settings"]["gate"] | {"fdr": 0.5}
    }
    recorded = rebuild(*args[:4], provenance, *args[5:])
    stale = points_of_departure(
        recorded, gene_sets=points.gene_sets, n_random_collections=0
    )
    assert stale.summary.equals(points.summary)
    with pytest.raises(ValueError, match="CytePool changed since the analysis"):
        leave_one_out_check(stale, samples="d0_r1")


def test_refusals() -> None:
    samples, formula, options = configured("constant")
    points = analysed(samples, formula, options)
    with pytest.raises(TypeError, match=r"pass points_of_departure\(result, ...\)"):
        leave_one_out_check(points.result)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a PointsOfDeparture, from"):
        leave_one_out_check(points.summary)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="keep no analysis to run again"):
        leave_one_out_check(PointsOfDeparture(points.summary, {}, points.provenance))
    assert points.result is not None
    top = points_of_departure(
        points.result,
        gene_sets=points.gene_sets,
        without_top_dose=True,
        n_random_collections=0,
    ).without_top_dose
    assert top is not None
    with pytest.raises(ValueError, match="they are the runs without the top dose"):
        leave_one_out_check(top)


# The object.


def test_the_check_reads_back(tmp_path: Path) -> None:
    samples, formula, options = configured("constant")
    points = analysed(samples, formula, options)
    check = leave_one_out_check(points, samples=["d0_r1", "d3_r2"])
    again = pickle.loads(pickle.dumps(check))
    assert again.summary.equals(check.summary)
    assert again.table().equals(check.table())
    assert again.provenance == check.provenance
    assert repr(again) == repr(check)
    with pytest.raises(AttributeError, match="immutable"):
        check.summary = check.summary  # type: ignore[misc]
    with pytest.raises(AttributeError, match="immutable"):
        del check._summary
    # The provenance is JSON, and a new dict each time.
    record = check.provenance
    path = tmp_path / "check.json"
    path.write_text(json.dumps(record, allow_nan=False))
    assert json.loads(path.read_text()) == record
    record["settings"]["samples"] = None
    assert check.settings == {"groups": None, "samples": ["d0_r1", "d3_r2"]}
    assert record["method"] == "leave_one_out_check"
    assert record["result"]["seed"] == 1
    assert record["result"]["gate"] == points.result.gate  # type: ignore[union-attr]
    assert record["points_of_departure"]["rules"] == RULES
    assert record["result"]["settings"]["dose"]["unit"] == "ug/kg"
    entry = record["groups"][0]
    assert entry["left_out"] == ["d0_r1", "d3_r2"]
    assert set(entry["run_time"]) == {"with_every_sample", "without_each_sample"}
    # The analysis's doses are in the summary: the vehicle and 3 doses.
    assert check.summary["n_dose_groups"].tolist() == [4.0] * 6
    assert check.summary["lowest_dose"].tolist() == [0.1] * 6
    assert check.summary["top_dose"].tolist() == [10.0] * 6
    for parts, error, message in (
        (({"group_id": []}, {}, {}), TypeError, "summary must be a Table"),
        ((check.summary, [], {}), TypeError, "tables must be a mapping"),
        ((check.summary, {1: check.table()}, {}), TypeError, "keyed by cell type"),
        ((check.summary, {"a": {}}, {}), TypeError, r"tables\['a'\] must be a Table"),
        ((check.summary, {}, []), TypeError, "provenance must be a mapping"),
        ((check.summary, {}, {"x": math.nan}), ValueError, "Out of range float"),
        ((check.summary, {}, {"x": np.zeros(2)}), TypeError, "not JSON serializable"),
    ):
        with pytest.raises(error, match=message):
            LeaveOneOutCheck(*parts)
    with pytest.raises(TypeError, match="group must be a cell type"):
        check.table(1)  # type: ignore[arg-type]


def runs_of(samples: list[str], doses: list[float], **columns: Any) -> Table:
    """A cell type's runs built by hand, with the columns the check gives; each
    rule's values and reasons as ``<rule>=(values, reasons)``."""
    n = len(samples)
    found: dict[str, Any] = {
        "sample_id": samples,
        "dose": doses,
        "n_genes_passing_gate": [40.0] * n,
        "n_genes_entered": columns.pop("n_genes_entered", [30.0] * n),
        "n_dose_groups": columns.pop("n_dose_groups", [5.0] * n),
        "lowest_dose": columns.pop("lowest_dose", [1.0] * n),
        "top_dose": [10.0] * n,
        "reason": columns.pop("reason", [""] * n),
    }
    for rule, (values, reasons) in columns.items():
        found[f"point_of_departure_{rule}"] = np.array(values, dtype=np.float64)
        found[f"reason_{rule}"] = reasons
    return Table(found)


def summary_of(group: str, rules: list[str], **columns: Any) -> Table:
    """A summary built by hand for a checked cell type."""
    n = len(rules)
    return Table(
        {
            "group_id": [group] * n,
            "rule": rules,
            "checked": [True] * n,
            "reason": [""] * n,
            "point_of_departure": columns["point_of_departure"],
            "n_dose_groups": [columns.get("n_dose_groups", 5.0)] * n,
            "lowest_dose": [columns.get("lowest_dose", 1.0)] * n,
            "top_dose": [10.0] * n,
            "n_runs": [columns["n_runs"]] * n,
            "share_of_runs_with_a_point_of_departure": columns["share"],
            "lowest_point_of_departure": columns["lowest"],
            "highest_point_of_departure": columns["highest"],
            "samples_left_out_at_lowest": columns["at_lowest"],
            "samples_left_out_at_highest": columns["at_highest"],
        }
    )


def provenance_of(rules: list[str], genes: str, unit: str) -> dict[str, Any]:
    return {
        "result": {"settings": {"dose": {"unit": unit}}},
        "points_of_departure": {"genes": genes, "rules": rules},
    }


def test_the_printout() -> None:
    # A check built by hand: values rounded to 3 significant digits, each end's
    # change in log10 units from the value checked, its samples and doses, ties as
    # "in k runs", NTP's limit as "<" with the run's own lowest dose, ETAP's case of
    # no value in words, the doses an end's curves lack, one end where the lowest is
    # the highest, the runs that lose every value once on the cell type's line, and
    # each rule's own losses by reason; a rule without a value in the analysis,
    # ETAP's case included, which the summary gives as NaN, lists no losses.
    nan, inf = math.nan, math.inf
    rules = ["ntp_2018", "etap_2024", "25th_gene", "first_mode"]
    vehicle = "not modelled: 2 vehicle samples"
    short = "{} genes entered; the rule needs 25"
    runs = runs_of(
        ["v1", "v2", "a1", "a2", "b1"],
        [0.0, 0.0, 0.1, 0.1, 1.0],
        n_genes_entered=[24.0, nan, 30.0, 23.0, 24.0],
        n_dose_groups=[4.0, 4.0, 3.0, 3.0, 3.0],
        lowest_dose=[0.1, 0.1, 1.0, 1.0, 0.1],
        reason=["", vehicle, "", "", ""],
        ntp_2018=([0.01, nan, 0.1, 0.1, 0.02], ["", vehicle, "", "", ""]),
        etap_2024=(
            [0.004, nan, -inf, -inf, 0.0081],
            ["", vehicle, "the lowest median BMD", "the lowest median BMD", ""],
        ),
        **{
            "25th_gene": (
                [nan, nan, 2.0, nan, nan],
                [short.format(24), vehicle, "", short.format(23), short.format(24)],
            )
        },
        first_mode=(
            [nan, nan, 0.25, nan, nan],
            [short.format(24), vehicle, "", short.format(23), short.format(24)],
        ),
    )
    liver = summary_of(
        "liver",
        rules,
        point_of_departure=[0.015, 0.005, nan, 0.3],
        n_dose_groups=4.0,
        lowest_dose=0.1,
        n_runs=5,
        share=[0.8, 0.4, 0.2, 0.2],
        lowest=[0.01, -inf, 2.0, 0.25],
        highest=[0.1, 0.0081, 2.0, 0.25],
        at_lowest=["v1", "a1; a2", "a1", "a1"],
        at_highest=["a1; a2", "b1", "a1", "a1"],
    )
    # A cell type not checked: its numbers NaN.
    kidney: dict[str, list[Any]] = {
        "group_id": ["kidney"] * 4,
        "rule": rules,
        "checked": [False] * 4,
        "reason": ["its points of departure were not analysed: refused"] * 4,
        "n_runs": [0] * 4,
        "samples_left_out_at_lowest": [""] * 4,
        "samples_left_out_at_highest": [""] * 4,
    }
    summary = Table(
        {
            name: liver[name].tolist() + kidney.get(name, [nan] * 4)
            for name in liver.columns
        }
    )
    check = LeaveOneOutCheck(
        summary, {"liver": runs}, provenance_of(rules, "accepted", "mg/kg")
    )
    expected = (
        "LeaveOneOutCheck of 2 cell types, 1 checked, doses in mg/kg; each run leaves "
        "out one sample; points of departure of genes accepted\n"
        f"  liver: 5 runs; no value without v2 (vehicle): {vehicle}\n"
        "    ntp_2018: 0.015; lowest < 0.01 (-0.18) without v1 (vehicle); highest < "
        "0.1 (+0.82) in 2 runs, without a1 or a2 at 0.1, whose curves lack 0.1; a "
        "value in 4 of 5 runs\n"
        "    etap_2024: 0.005; lowest no value, a set's median BMD more than 3-fold "
        "below the lowest dose, in 2 runs, without a1 or a2 at 0.1, whose curves lack "
        "0.1; "
        "highest 0.0081 (+0.21) without b1 at 1, whose curves lack 1; a value in 2 "
        "of 5 runs\n"
        "    25th_gene: no value; lowest and highest 2 without a1 at 0.1, whose curves "
        "lack 0.1; a value in 1 of 5 runs\n"
        "    first_mode: 0.3; lowest and highest 0.25 (-0.08) without a1 at 0.1, whose "
        "curves lack 0.1; a value in 1 of 5 runs; no value without v1 (vehicle) or "
        f"b1 at 1: {short.format(24)}; no value without a2 at 0.1: {short.format(23)}\n"
        "  kidney: not checked: its points of departure were not analysed: refused"
    )
    assert " ".join(repr(check).split()) == " ".join(expected.split())
    assert all(len(line) <= 80 for line in repr(check).splitlines())
    # Tied runs of other doses name each sample with its dose, 5 tied runs too, and
    # more than 5 the first 5 and how many more; a change that rounds to zero prints
    # without a sign of its own.
    samples = [f"s{i}" for i in range(1, 11)]
    doses = [0.0, 0.0, 1.0] + [3.0] * 7
    rules = ["25th_gene", "first_mode", "lowest_consistent_response_dose"]
    runs = runs_of(
        samples,
        doses,
        **{
            "25th_gene": ([0.4] * 3 + [0.6] * 7, [""] * 10),
            "first_mode": ([0.4] * 5 + [0.6] * 5, [""] * 10),
            "lowest_consistent_response_dose": ([0.4996] * 10, [""] * 10),
        },
    )
    summary = summary_of(
        "liver",
        rules,
        point_of_departure=[0.5, 0.5, 0.5],
        n_runs=10,
        share=[1.0, 1.0, 1.0],
        lowest=[0.4, 0.4, 0.4996],
        highest=[0.6, 0.6, 0.4996],
        at_lowest=["s1; s2; s3", "; ".join(samples[:5]), "; ".join(samples)],
        at_highest=["; ".join(samples[3:]), "; ".join(samples[5:]), "; ".join(samples)],
    )
    check = LeaveOneOutCheck(
        summary, {"liver": runs}, provenance_of(rules, "x", "ug/kg")
    )
    expected = (
        "LeaveOneOutCheck of 1 cell type, 1 checked, doses in ug/kg; each run leaves "
        "out one sample; points of departure of genes x\n"
        "  liver: 10 runs\n"
        "    25th_gene: 0.5; lowest 0.4 (-0.10) in 3 runs, without s1 (vehicle), s2 "
        "(vehicle) or s3 at 1; highest 0.6 (+0.08) in 7 runs, without s4, s5, s6, "
        "s7, s8 or 2 more; a value in 10 of 10 runs\n"
        "    first_mode: 0.5; lowest 0.4 (-0.10) in 5 runs, without s1 (vehicle), s2 "
        "(vehicle), s3 at 1, s4 at 3 or s5 at 3; highest 0.6 (+0.08) in 5 runs, "
        "without s6, s7, s8, s9 or s10 at 3; a value in 10 of 10 runs\n"
        "    lowest_consistent_response_dose: 0.5; lowest and highest 0.5 (+0.00) in "
        "10 runs, without s1, s2, s3, s4, s5 or 5 more; a value in 10 of 10 runs"
    )
    assert " ".join(repr(check).split()) == " ".join(expected.split())


# The chapter's example.


def chapter_section(label: str) -> str:
    return CHAPTER.read_text().split(f"({label})=")[1].split("\n(")[0]


def code_blocks(section: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", section, re.S)


def test_the_chapter_s_example_runs() -> None:
    """The chapter's check on the ETAP run of its rule sets' example: what it
    prints, and the numbers its text reads from the check."""
    series_code = code_blocks(CHAPTER.read_text())[0]
    namespace: dict[str, Any] = {"cp": cytepool}
    exec(series_code[: series_code.index("bmr = [")], namespace)  # noqa: S102
    exec(code_blocks(chapter_section("rule-sets"))[0], namespace)  # noqa: S102
    exec(code_blocks(chapter_section("gene-set-benchmark-doses"))[0], namespace)  # noqa: S102
    exec(
        code_blocks(chapter_section("points-of-departure"))[0].replace(
            "print(pods)\n", ""
        ),
        namespace,
    )  # noqa: S102
    section = chapter_section("leave-one-out-check")
    (block,) = code_blocks(section)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(block, namespace)  # noqa: S102
    check = namespace["check"]
    assert output.getvalue() == repr(check) + "\n"
    assert "```text\n" + repr(check) + "\n```" in section
    # The numbers the prose reads.
    prose = " ".join(section.split())
    summary, table = check.summary, check.table("hepatocyte")
    vehicle = np.asarray(table["dose"]) == 0.0
    assert (
        table["reason"][vehicle].tolist()
        == ["not modelled: 2 passing vehicle samples, ETAP needs 3"] * 3
    )

    def end(rule: str, which: str) -> tuple[float, str]:
        row = int(np.flatnonzero(summary["rule"] == rule)[0])
        change = math.log10(
            summary[f"{which}_point_of_departure"][row]
            / summary["point_of_departure"][row]
        )
        return change, str(summary[f"samples_left_out_at_{which}"][row])

    moved = max(
        abs(end(rule, which)[0])
        for rule in ("5th_percentile", "ntp_2018")
        for which in ("lowest", "highest")
    )
    etap, etap_sample = end("etap_2024", "highest")
    mode, mode_sample = end("first_mode", "lowest")
    consistent, consistent_sample = end("lowest_consistent_response_dose", "lowest")
    assert abs(end("etap_2024", "lowest")[0]) < etap
    assert (
        f"the 5th percentile and NTP's rule moved by at most {moved:.2f} log10 units "
        f"and ETAP's rule by up to {etap:.2f}, without {etap_sample}, one of the three "
        "animals at the lowest dose; the first mode fell by "
        f"{-mode:.2f} log10 units without {mode_sample} and the lowest consistent "
        f"response dose by {-consistent:.2f} without {consistent_sample}"
    ) in prose
    assert table["dose"][table["sample_id"].tolist().index(etap_sample)] == 0.01
    assert f"the {len(table) + 1} runs here took about" in prose
