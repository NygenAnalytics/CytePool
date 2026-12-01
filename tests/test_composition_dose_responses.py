"""Tests for composition and cell recovery along dose, and the flags of gene benchmark
doses where a cell type is lost.

Reference values in ``tests/data/composition_dose_response/`` come from
``validation/composition_dose_response.py``: ``speckle.json`` holds the cell numbers of
simulated dose series and speckle 1.6.0's ``getTransformedProps(transform = "logit")``
of them; ``limma.json`` holds limma 3.62.1's tests of speckle's values in log2 units, or
of R's own log2 cells recovered per cell loaded, which R computed with its own knots and
spline columns. Other tests check values by hand, numpy's least squares and means,
``propeller``'s own fit (an invariant of the routing, since both share the logit),
invariants of the inputs' order and scale, the flags' rule on results whose BMDLs are
set, and the refusals.
"""

import dataclasses
import functools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from cytepool import (
    BenchmarkResponse,
    Cube,
    Design,
    DoseAxis,
    DoseResponseResult,
    Table,
    cell_loss_flags,
    composition_dose_response,
    dose_response,
    gsva,
    permutation_check,
    points_of_departure,
    propeller,
    simulate_dose_series,
    write_dose_response_records,
)
from cytepool.composition_dose_responses import _cell_type_values
from cytepool.stats.potency import benchmark_doses

DATA = Path(__file__).parent / "data" / "composition_dose_response"
AXIS = DoseAxis("dose", unit="ug/kg", metric="administered")
TESTS = ("spline", "nonlinearity", "linear_trend", "dose_groups")
FALL = BenchmarkResponse.absolute(math.log2(1.25))  # a 20% fall or a 25% rise
LADDER = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]


@functools.cache
def reference(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((DATA / name).read_text())
    return found


def numbers(value: Any) -> np.ndarray:
    """R's numbers as float64, with its NA, NaN and Inf, which it writes as text."""

    def floats(item: Any) -> Any:
        if isinstance(item, list):
            return [floats(x) for x in item]
        if item is None or item in ("NA", "NaN"):
            return math.nan
        if isinstance(item, str):
            return float(item.replace("Inf", "inf"))
        return item

    return np.array(floats(value), dtype=np.float64)


def assert_scaled(ours: Any, theirs: Any, tolerance: float = 1e-10) -> None:
    """Differences over max(|reference|, 1), with NaN where the reference has it."""
    a, b = np.asarray(ours, dtype=float), np.asarray(theirs, dtype=float)
    assert a.shape == b.shape
    assert_array_equal(np.isnan(a), np.isnan(b))
    keep = ~np.isnan(b)
    same = a[keep] == b[keep]  # infinities alike
    with np.errstate(invalid="ignore"):
        difference = np.where(same, 0.0, np.abs(a[keep] - b[keep]))
    assert np.all(difference <= tolerance * np.maximum(np.abs(b[keep]), 1.0))


def assert_p_values(ours: Any, theirs: Any, tolerance: float = 1e-10) -> None:
    """p-values within tolerance relative to p max(1, |log p|)."""
    a, b = np.asarray(ours, dtype=float), np.asarray(theirs, dtype=float)
    assert a.shape == b.shape
    assert_array_equal(np.isnan(a), np.isnan(b))
    keep = ~np.isnan(b)
    a, b = a[keep], b[keep]
    scale = np.maximum(b, 1e-300) * np.maximum(
        1.0, np.abs(np.log(np.maximum(b, 1e-300)))
    )
    assert np.all(np.abs(a - b) <= tolerance * scale)


def cells_cube(n_cells: Any, sample_ids: list[str], cell_types: list[str]) -> Cube:
    """A cube of cell numbers only, samples x cell types."""
    cells = np.asarray(n_cells, dtype=np.int64)
    return Cube(
        {"counts": np.zeros((cells.shape[1], cells.shape[0], 0), dtype=np.uint32)},
        samples={"sample_id": np.array(sample_ids, dtype=object)},
        groups={"group_id": np.array(cell_types, dtype=object)},
        features={"feature_id": np.array([], dtype=object)},
        n_cells=cells,
    )


def case(name: str) -> tuple[Cube, Design, DoseAxis, str | None]:
    """A fixture's series: its cube, design, axis and column of cells loaded."""
    found = reference("speckle.json")["inputs"][name]
    samples = found["samples"]
    cube = cells_cube(found["n_cells"], samples["sample_id"], found["cell_types"])
    columns: dict[str, Any] = {
        "sample_id": np.array(samples["sample_id"], dtype=object),
        "dose": np.array(samples["dose"], dtype=float),
    }
    if "sex" in samples:
        columns["sex"] = np.array(samples["sex"], dtype=object)
    loaded = None
    if found["loaded"] is not None:
        columns["cells_loaded"] = np.array(found["loaded"], dtype=float)
        loaded = "cells_loaded"
    axis = (
        DoseAxis(
            "dose", unit="ug/kg", metric="administered", vehicle="on_axis", offset=0.03
        )
        if found["on_axis"]
        else AXIS
    )
    return cube, Design(columns, found["formula"]), axis, loaded


def run(name: str, **options: Any) -> DoseResponseResult:
    cube, design, axis, loaded = case(name)
    return composition_dose_response(
        cube,
        design,
        dose=axis,
        cells_loaded=loaded,
        tests=TESTS,
        spline_df=2,
        **options,
    )


# Values.


@pytest.mark.parametrize("name", ["ladder", "sparse", "many"])
def test_composition_values_are_speckles_logit_in_log2_units(name: str) -> None:
    cube, design, _, _ = case(name)
    found = _cell_type_values(cube, design, None)
    theirs = numbers(reference("speckle.json")["values"][name]) / math.log(2.0)
    kept = [cube.groups["group_id"].tolist().index(c) for c in found.ids.tolist()]
    # A cell type without cells is left out, as speckle never sees it; a sample without
    # cells has no values in either.
    assert_array_equal(
        np.isnan(theirs).all(axis=0), [i not in kept for i in range(theirs.shape[1])]
    )
    assert_scaled(found.values, theirs[:, kept])


def test_composition_and_recovery_values_by_hand() -> None:
    cube = cells_cube([[6, 3, 1], [0, 4, 4]], ["A", "B"], ["x", "y", "z"])
    design = Design(
        {"sample_id": ["A", "B"], "dose": [0.0, 1.0], "L": [1000.0, 50.0]}, "~ 1"
    )
    # Sample A: 10 cells of 3 cell types; x's other cells are 4, plus (3 - 1) / 2.
    composition = _cell_type_values(cube, design, None).values
    assert_allclose(
        composition[0], np.log2([6.5 / 5.0, 3.5 / 8.0, 1.5 / 10.0]), rtol=1e-15
    )
    assert_allclose(
        composition[1], np.log2([0.5 / 9.0, 4.5 / 5.0, 4.5 / 5.0]), rtol=1e-15
    )
    recovery = _cell_type_values(cube, design, "L").values
    assert_allclose(recovery[0], np.log2([6.5, 3.5, 1.5]) - np.log2(1000.0), rtol=1e-15)
    assert_allclose(recovery[1], np.log2([0.5, 4.5, 4.5]) - np.log2(50.0), rtol=1e-15)


# Tests against limma.


def assert_matches_limma(
    result: DoseResponseResult, name: str, tolerance: float
) -> None:
    theirs = reference("limma.json")["jobs"][name]
    entry = result.provenance["groups"][0]
    assert entry["fit"]["samples"] == list(theirs["samples"])
    assert entry["doses"] == np.atleast_1d(numbers(theirs["doses"])).tolist()
    assert entry["samples"] == np.atleast_1d(numbers(theirs["n"])).tolist()
    assert (
        float(result.summary["df_residual"][0])
        == np.atleast_1d(numbers(theirs["df_residual"]))[0]
    )
    assert_scaled(
        result.summary["df_prior"][0],
        np.median(np.atleast_1d(numbers(theirs["df_prior"]))),
        tolerance,
    )
    for test in TESTS:
        values = theirs["tests"][test]
        table = result.table(name=test)
        if test == "linear_trend":
            for column, key in (
                ("estimate", "estimate"),
                ("standard_error", "se"),
                ("average", "average"),
                ("t", "t"),
                ("log_odds", "B"),
            ):
                assert_scaled(table[column], numbers(values[key]), tolerance)
        else:
            assert_scaled(table["f_statistic"], numbers(values["F"]), tolerance)
            assert entry["f_test_df1"][test] == int(values["df1"])
            assert_scaled(
                table["df"],
                np.full(len(table), numbers(values["df2"]).ravel()[0]),
                tolerance,
            )
        assert_p_values(table["p_value"], numbers(values["p"]), tolerance)
        assert_p_values(table["adjusted_p_value"], numbers(values["adj"]), tolerance)
    each = result.table(name="each_dose")
    k = len(entry["doses"]) - 1
    for column, key in (("estimate", "estimate"), ("standard_error", "se"), ("t", "t")):
        mine = np.asarray(each[column], dtype=float).reshape(k, -1).T
        assert_scaled(mine, np.atleast_2d(numbers(theirs["each_dose"][key])), tolerance)
    mine = np.asarray(each["p_value"], dtype=float).reshape(k, -1).T
    assert_p_values(mine, np.atleast_2d(numbers(theirs["each_dose"]["p"])), tolerance)


@pytest.mark.parametrize(
    ("name", "tolerance"),
    [
        ("ladder", 1e-10),
        ("sex", 1e-10),
        ("on_axis", 1e-10),
        ("sparse", 1e-10),
        # Robust moderation of 12 cell types, whose prior limma solves to a tolerance.
        ("many", 1e-6),
    ],
)
def test_tests_match_limma_on_speckles_values(name: str, tolerance: float) -> None:
    assert_matches_limma(run(name), name, tolerance)


def test_recovery_matches_limma() -> None:
    result = run("recovery")
    assert result.groups == ("recovery",)
    assert result.provenance["scores"]["settings"]["cells_loaded"] == "cells_loaded"
    assert_matches_limma(result, "recovery", 1e-10)


def test_the_moderation_is_propellers_by_default() -> None:
    # robust as propeller and eBayes(robust = TRUE), without trend. Among 12 cell types,
    # one hypervariable, the robust prior keeps the others' prior df high, where the
    # ordinary prior lets the hypervariable one lower them: its p-values miss limma's.
    result = run("many")
    assert result.provenance["analysis_settings"] == {"trend": False, "robust": True}
    ordinary = run("many", robust=False)
    theirs = numbers(reference("limma.json")["jobs"]["many"]["tests"]["spline"]["p"])
    mine = np.asarray(ordinary.table(name="spline")["p_value"], dtype=float)
    assert np.max(np.abs(mine - theirs) / theirs) > 0.1
    assert float(ordinary.summary["df_prior"][0]) < 0.5 * float(
        result.summary["df_prior"][0]
    )


def test_each_dose_and_dose_groups_route_as_propeller_tests_them() -> None:
    # An invariant of the routing, not an independent reference: propeller's fit of the
    # same logit, with each dose against the vehicle as contrasts and the F-test of the
    # dose groups, gives the same t, F and p-values, as these do not depend on the base
    # of the logarithm.
    cube, design, _, _ = case("ladder")
    result = composition_dose_response(cube, design, dose=AXIS)
    labels = np.array(
        [f"d{LADDER.index(d)}" for d in design.samples["dose"]], dtype=object
    )
    groups = Design(
        {"sample_id": design.samples["sample_id"], "dose_group": labels},
        "~ 0 + dose_group",
    )
    contrasts = {f"d{k}": f"dose_groupd{k} - dose_groupd0" for k in range(1, 6)}
    theirs = propeller(cube, groups, contrasts=contrasts, f_tests="dose_group")
    each = result.table(name="each_dose")
    for k in range(1, 6):
        mine = each.filter(each["dose"] == LADDER[k])
        table = theirs.table(f"d{k}")
        assert_allclose(mine["t"], table["t"], rtol=1e-12)
        assert_allclose(mine["p_value"], table["p_value"], rtol=1e-12)
    found = theirs.table("dose_group")
    assert_allclose(
        result.table(name="dose_groups")["f_statistic"],
        found["f_statistic"],
        rtol=1e-12,
    )
    assert_allclose(
        result.table(name="dose_groups")["p_value"], found["p_value"], rtol=1e-12
    )


# Recovery and the cells loaded.


def recovery_case(scale: float = 1.0, loaded: Any = None) -> tuple[Cube, Design]:
    cube, design, _, _ = case("recovery")
    columns = design.samples.to_dict()
    columns["cells_loaded"] = (
        np.asarray(columns["cells_loaded"], dtype=float) * scale
        if loaded is None
        else loaded
    )
    return cube, Design(columns, "~ 1")


def test_the_cells_loaded_move_only_the_level() -> None:
    options = {"cells_loaded": "cells_loaded", "models": "epa", "bmr": FALL}
    cube, design = recovery_case()
    one = composition_dose_response(cube, design, dose=AXIS, **options)
    cube, tripled = recovery_case(3.0)
    three = composition_dose_response(cube, tripled, dose=AXIS, **options)
    for name in (*TESTS, "each_dose"):
        a, b = one.table(name=name), three.table(name=name)
        for column in a.columns:
            if column == "average":
                assert_allclose(
                    b[column], np.asarray(a[column]) - math.log2(3.0), rtol=1e-12
                )
            elif a[column].dtype.kind == "f":
                assert_allclose(b[column], a[column], rtol=1e-9, atol=1e-12)
    means = one.curve_fits().means
    assert_allclose(three.curve_fits().means, means - math.log2(3.0), rtol=1e-12)
    a, b = one.table(name="benchmark_doses"), three.table(name="benchmark_doses")
    assert_allclose(b["bmd"], a["bmd"], rtol=1e-6)


def test_equal_loading_gives_differences_of_mean_log2_cells() -> None:
    cube, design = recovery_case(loaded=np.full(18, 5000.0))
    result = composition_dose_response(
        cube, design, dose=AXIS, cells_loaded="cells_loaded"
    )
    cells = np.asarray(cube.n_cells, dtype=float)
    doses = np.asarray(design.samples["dose"], dtype=float)
    each = result.table(name="each_dose")
    for d in LADDER[1:]:
        expected = np.log2(cells[doses == d] + 0.5).mean(axis=0) - np.log2(
            cells[doses == 0.0] + 0.5
        ).mean(axis=0)
        assert_allclose(
            each.filter(each["dose"] == d)["estimate"], expected, rtol=1e-12
        )


def test_samples_without_cells() -> None:
    cube, design, _, _ = case("sparse")
    empty = int(np.flatnonzero(np.asarray(cube.n_cells).sum(axis=1) == 0)[0])
    sample = design.samples["sample_id"][empty]
    composition = composition_dose_response(cube, design, dose=AXIS)
    row = composition.design_report.samples.filter(sample_id=sample)
    assert not row["used"][0] and row["reason"][0] == "no cells in any cell type"
    assert composition.provenance["scores"]["left_out"] == {
        "absent": "no cells in the samples used"
    }
    assert "absent" not in composition.table(name="spline")["cell_type"].tolist()
    # Recovery keeps the sample: a complete loss is data, at log2(1/2 / L).
    columns = design.samples.to_dict() | {"loaded": np.full(18, 100.0)}
    loaded = Design(columns, "~ 1")
    recovery = composition_dose_response(cube, loaded, dose=AXIS, cells_loaded="loaded")
    assert recovery.design_report.samples.filter(sample_id=sample)["used"][0]
    values = _cell_type_values(cube, loaded, "loaded")
    assert_allclose(
        values.values[empty], np.full(4, math.log2(0.5 / 100.0)), rtol=1e-15
    )
    assert recovery.provenance["scores"]["left_out"] == {
        "absent": "no cells in any sample"
    }


def test_more_cells_recovered_than_loaded_are_kept() -> None:
    # Cells that divide during the assay can outnumber those loaded: recovery above 1
    # is data, as below.
    cube, design = recovery_case(loaded=np.full(18, 100.0))
    values = _cell_type_values(cube, design, "cells_loaded").values
    cells = np.asarray(cube.n_cells, dtype=float)
    assert_allclose(values, np.log2((cells + 0.5) / 100.0), rtol=1e-15)
    assert (values > 0.0).mean() > 0.9
    result = composition_dose_response(
        cube, design, dose=AXIS, cells_loaded="cells_loaded"
    )
    assert result.summary["tested"][0]


def test_how_many_cell_types() -> None:
    cube = cells_cube([[5], [7], [9], [4]], ["a", "b", "c", "d"], ["only"])
    design = Design(
        {
            "sample_id": ["a", "b", "c", "d"],
            "dose": [0.0, 0.0, 1.0, 1.0],
            "L": [9.0] * 4,
        },
        "~ 1",
    )
    with pytest.raises(ValueError, match="1 cell type of the data has cells"):
        composition_dose_response(cube, design, dose=AXIS)
    found = composition_dose_response(cube, design, dose=AXIS, cells_loaded="L")
    assert found.table(name="dose_groups")["cell_type"].tolist() == ["only"]
    # Two cell types are not moderated: an ordinary t-test of each dose's mean.
    cells = np.array([[50, 9], [40, 11], [20, 12], [25, 10]])
    two = cells_cube(cells, ["a", "b", "c", "d"], ["p", "q"])
    result = composition_dose_response(two, design, dose=AXIS)
    assert float(result.summary["df_prior"][0]) == 0.0
    values = np.log2((cells[:, 0] + 0.5) / (cells[:, 1] + 0.5))
    difference = values[2:].mean() - values[:2].mean()
    pooled = (values[:2].var(ddof=1) + values[2:].var(ddof=1)) / 2.0
    t = difference / math.sqrt(pooled * (1 / 2 + 1 / 2))
    assert_allclose(result.table(name="each_dose")["t"][0], t, rtol=1e-12)


def test_a_cell_type_that_does_not_vary_is_not_tested() -> None:
    # Identical counts and loading in every sample: residuals of rounding alone, so the
    # cell type is fitted as missing and does not pull the prior of the others, which
    # get the tests they get without it (both runs hold three cell types or more, which
    # limma moderates).
    cube, design = recovery_case(loaded=np.full(18, 5000.0))
    ids = cube.samples["sample_id"].tolist()
    names = cube.groups["group_id"].tolist()
    cells = np.asarray(cube.n_cells)
    flat = cells_cube(np.column_stack([cells, np.full(18, 300)]), ids, [*names, "flat"])
    result = composition_dose_response(
        flat, design, dose=AXIS, cells_loaded="cells_loaded"
    )
    record = result.provenance["groups"][0]["fit"]
    assert list(record["scores_not_tested"]) == ["flat"]
    spline = result.table(name="spline")
    assert np.isnan(spline["p_value"][3])
    without = composition_dose_response(
        cube, design, dose=AXIS, cells_loaded="cells_loaded"
    )
    assert_allclose(
        spline["p_value"][:3], without.table(name="spline")["p_value"], rtol=1e-12
    )
    assert result.summary["n_features_tested"][0] == 4


# Curves and benchmark doses.


@functools.cache
def ladder_bmds() -> DoseResponseResult:
    cube, design, _, _ = case("ladder")
    return composition_dose_response(cube, design, dose=AXIS, models="epa", bmr=FALL)


def test_bmd_of_a_straight_line() -> None:
    result = ladder_bmds()
    cube, design, _, _ = case("ladder")
    cells = np.asarray(cube.n_cells, dtype=float)
    doses = np.asarray(design.samples["dose"], dtype=float)
    # The values by hand, and the straight line by numpy's least squares.
    n = cells.sum(axis=1, keepdims=True)
    values = np.log2((cells + 0.5) / (n - cells + 0.5 * (cells.shape[1] - 1)))
    linear = benchmark_doses(result.curve_fits(), FALL, model="linear", bounds=False)
    for g in range(cells.shape[1]):
        slope = np.polyfit(doses, values[:, g], 1)[0]
        expected = math.log2(1.25) / abs(slope)
        found = float(linear.bmd[0, g])
        if expected <= 50.0 * max(doses):
            assert_allclose(found, expected, rtol=1e-9)


def test_exponential_models_need_values_above_0() -> None:
    curves = ladder_bmds().table(name="curves")
    reasons = dict(
        zip(
            zip(curves["cell_type"].tolist(), curves["model"].tolist(), strict=True),
            curves["not_fitted_reason"].tolist(),
            strict=True,
        )
    )
    # The major cell type holds more cells than the others together: a ratio above 1.
    assert reasons[("major", "exponential_3")] == ""
    assert reasons[("falling", "exponential_3")].startswith(
        "a dose-group mean is at or below 0"
    )
    assert reasons[("falling", "hill")] == ""


def test_a_design_of_other_terms_fits_weighted_curves() -> None:
    cube, design, _, _ = case("sex")
    with pytest.raises(ValueError, match="refits each cell type's values against dose"):
        composition_dose_response(cube, design, dose=AXIS, models="epa", bmr=FALL)
    result = composition_dose_response(
        cube, design, dose=AXIS, models="epa", variance="weighted", bmr=FALL
    )
    assert result.curve_fits().variance == "weighted"
    assert np.isfinite(result.table(name="benchmark_doses")["bmd"]).any()


def test_threads_do_not_change_the_benchmark_doses() -> None:
    cube, design, _, _ = case("ladder")
    tables = [
        composition_dose_response(
            cube, design, dose=AXIS, models="epa", bmr=FALL, n_threads=threads
        ).table(name="benchmark_doses")
        for threads in (1, 4)
    ]
    for column in tables[0].columns:
        assert_array_equal(tables[0][column], tables[1][column])


# The data and their order.


def test_order_and_a_table_give_the_same_rows() -> None:
    cube, design, _, _ = case("ladder")
    result = composition_dose_response(cube, design, dose=AXIS)
    cells = np.asarray(cube.n_cells)
    samples = np.random.default_rng(1).permutation(cells.shape[0])
    types = [4, 0, 5, 2, 1, 3]
    names = cube.groups["group_id"].tolist()
    ids = cube.samples["sample_id"].tolist()
    shuffled = cells_cube(
        cells[np.ix_(samples, types)],
        [ids[i] for i in samples],
        [names[i] for i in types],
    )
    table = {"sample_id": np.array(ids, dtype=object)} | {
        name: cells[:, g] for g, name in enumerate(names)
    }
    expected = result.table(name="spline")
    for data in (shuffled, Table(table)):
        found = composition_dose_response(data, design, dose=AXIS).table(name="spline")
        order = [
            found["cell_type"].tolist().index(c) for c in expected["cell_type"].tolist()
        ]
        for column in ("f_statistic", "p_value", "adjusted_p_value"):
            assert_allclose(
                np.asarray(found[column])[order], expected[column], rtol=1e-12
            )
    assert Table(table)["sample_id"].tolist() == ids


def test_the_cell_types_held_change_every_other_value() -> None:
    cube, design, _, _ = case("ladder")
    every = _cell_type_values(cube, design, None)
    some = _cell_type_values(
        cube.select(groups=["major", "falling", "rising"]), design, None
    )
    assert some.ids.tolist() == ["major", "falling", "rising"]
    assert some.record["names"] == ["major", "falling", "rising"]
    assert not np.allclose(some.values, every.values[:, :3])


# The result.


def test_the_result_names_cell_types_and_records_the_values() -> None:
    result = run("ladder")
    table = result.table(name="spline")
    assert table.columns[0] == "cell_type"
    assert "adjusted_p_value_across_groups" not in table.columns
    assert (
        "adjusted_p_value_across_groups"
        not in result.table(name="linear_trend").columns
    )
    record = result.provenance
    assert record["scores"] == {
        "type": "composition",
        "method": "composition_dose_response",
        "settings": {"offset": 0.5, "cells_loaded": None, "input": "cube"},
        "names": ["major", "falling", "rising", "steady", "minor", "rare"],
        "left_out": {},
    }
    assert record["cube"]["fingerprint"] == case("ladder")[0].fingerprint()
    assert record["gate_adjustment"] == "Benjamini-Hochberg over the cell types"
    text = repr(result)
    assert "the composition of cell types" in text
    assert "Benjamini-Hochberg over the cell types" in text
    assert "6 cell types" in text
    with pytest.raises(
        ValueError, match="this result tests the composition of cell types"
    ):
        result.fit()
    curve = result.curve(genes="falling")
    assert curve.columns[:3] == ("cell_type", "dose", "estimate")


def test_scores_keep_their_record_and_columns() -> None:
    cube, _ = simulate_dose_series(
        LADDER, replicates=3, cell_types=1, cells=200.0, n_genes=200, rng=4
    )
    sets = {"first": cube.features["feature_id"][:30].tolist()}
    scores = gsva(cube, sets)
    result = dose_response(scores, Design(cube.samples, "~ 1"), dose=AXIS)
    assert set(result.provenance["scores"]) == {"type", "method", "settings", "names"}
    assert result.provenance["cube"] == scores.provenance["cube"]
    assert "adjusted_p_value_across_groups" in result.table(name="spline").columns
    assert (
        result.provenance["gate_adjustment"]
        == "Benjamini-Hochberg within each cell type"
    )


def test_the_figure_draws_cell_types() -> None:
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from cytepool.plotting import plot_dose_response

    ax = plot_dose_response(
        run("ladder"), genes=["falling", "rising"], ax=Figure().add_subplot()
    )
    assert ax.get_ylabel() == "Change in log2 ratio to the other cells"
    assert len([line for line in ax.get_lines() if line.get_gid() == "curve"]) == 2
    ax = plot_dose_response(run("recovery"), genes="lost", ax=Figure().add_subplot())
    assert ax.get_ylabel() == "Change in log2 cells recovered per cell loaded"


def test_later_steps_refuse_the_composition(tmp_path: Path) -> None:
    result = ladder_bmds()
    with pytest.raises(
        ValueError, match="or the composition of cell types, which it does not keep"
    ):
        permutation_check(result)
    with pytest.raises(
        ValueError, match="or the composition of cell types, whose curves"
    ):
        points_of_departure(result)
    for call in (
        lambda: result.record(),
        lambda: result.methods_text(),
        lambda: write_dose_response_records(result, tmp_path / "records"),
    ):
        with pytest.raises(
            ValueError, match="this result tests the composition of cell"
        ):
            call()


# Refusals.


def test_refusals() -> None:
    cube, design, _, _ = case("ladder")
    columns = design.samples.to_dict()
    n = len(columns["sample_id"])

    def with_loaded(values: Any) -> Design:
        return Design(columns | {"L": values}, "~ 1")

    for values, error, message in (
        (np.array(["many"] * n, dtype=object), TypeError, "must hold numbers of cells"),
        (np.ones(n, dtype=bool), TypeError, "must hold numbers of cells"),
        (np.r_[np.nan, np.ones(n - 1)], ValueError, "is nan for sample 'd0_r1'"),
        (np.r_[np.ones(n - 1), np.inf], ValueError, "finite and above 0"),
        (np.r_[0.0, np.ones(n - 1)], ValueError, "is 0 for sample"),
        (np.r_[-5.0, np.ones(n - 1)], ValueError, "is -5 for sample"),
    ):
        with pytest.raises(error, match=message):
            composition_dose_response(
                cube, with_loaded(values), dose=AXIS, cells_loaded="L"
            )
    with pytest.raises(
        ValueError, match="cells_loaded names 'loaded', which is not a column"
    ):
        composition_dose_response(cube, design, dose=AXIS, cells_loaded="loaded")
    with pytest.raises(TypeError, match="cells_loaded must name a column"):
        composition_dose_response(cube, design, dose=AXIS, cells_loaded=5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cells_loaded is a numpy masked array"):
        composition_dose_response(
            cube, design, dose=AXIS, cells_loaded=np.ma.array([1])
        )  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="robust must be True or False"):
        composition_dose_response(cube, design, dose=AXIS, robust=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="trend must be True or False"):
        composition_dose_response(cube, design, dose=AXIS, trend=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="design must be a Design"):
        composition_dose_response(cube, columns, dose=AXIS)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="random effect"):
        composition_dose_response(
            cube,
            Design(columns | {"donor": ["a", "b"] * 9}, "~ 1", random="(1 | donor)"),
            dose=AXIS,
        )
    with pytest.raises(ValueError, match="are not samples of the cube: 'extra'"):
        extra = {k: list(v) + [v[0]] for k, v in columns.items()}
        extra["sample_id"][-1] = "extra"
        composition_dose_response(cube, Design(extra, "~ 1"), dose=AXIS)
    bulk = Cube(
        {"counts": np.zeros((1, n, 2), dtype=np.uint32)},
        samples={"sample_id": columns["sample_id"]},
        groups={"group_id": ["bulk"]},
        features={"feature_id": ["g1", "g2"]},
    )
    with pytest.raises(ValueError, match="records no cell numbers"):
        composition_dose_response(bulk, design, dose=AXIS)
    with pytest.raises(TypeError, match="data must be a Cube with cell numbers"):
        composition_dose_response(np.ones((n, 2)), design, dose=AXIS)
    with pytest.raises(ValueError, match="runs TREAT on the fit of a cube's cell type"):
        composition_dose_response(cube, design, dose=AXIS, gate={"fold_change": 1.25})
    with pytest.raises(TypeError, match="unexpected keyword argument 'groups'"):
        composition_dose_response(cube, design, dose=AXIS, groups=["major"])  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        (
            {"B": [0.5, 1.5, 2.5]},
            TypeError,
            r"data\['B'\] must hold whole numbers .* dtype float64",
        ),
        (
            {"sample_id": ["a", "", "c"]},
            ValueError,
            "data has an empty sample id in position 1",
        ),
        (
            {"sample_id": [1, 2, 3]},
            TypeError,
            "the sample ids of data, in its column 'sample_id', must be text",
        ),
        ({"B": [2**53, 1, 1]}, ValueError, "a sample has 2\\*\\*53 cells or more"),
        ({"B": [-1, 1, 1]}, ValueError, "has -1 cells for sample 'a'"),
    ],
)
def test_cell_numbers_are_read_as_propeller_reads_them(
    change: dict[str, Any], error: type, message: str
) -> None:
    table = {"sample_id": ["a", "b", "c"], "B": [5, 3, 9], "T": [4, 6, 2]} | change
    design = Design({"sample_id": ["a", "b", "c"], "dose": [0.0, 1.0, 1.0]}, "~ 1")
    with pytest.raises(error, match=message):
        composition_dose_response(table, design, dose=AXIS)


def test_a_data_frame_of_cell_numbers() -> None:
    pandas = pytest.importorskip("pandas")
    ids = ["a", "b", "c", "d"]
    design = Design({"sample_id": ids, "dose": [0.0, 0.0, 1.0, 1.0]}, "~ 1")
    columns = {"B": [5, 3, 9, 7], "T": [4, 6, 2, 3]}
    expected = composition_dose_response(
        {"sample_id": ids, **columns}, design, dose=AXIS
    )
    # Python integers in an object column, as pandas holds a column it cannot type.
    frame = pandas.DataFrame(
        {"B": pandas.Series(columns["B"], dtype=object, index=ids), "T": columns["T"]},
        index=pandas.Index(ids),
    )
    found = composition_dose_response(frame, design, dose=AXIS)
    assert_array_equal(
        found.table(name="dose_groups")["p_value"],
        expected.table(name="dose_groups")["p_value"],
    )
    frame["B"] = pandas.Series([5, None, 9, 7], dtype=object, index=frame.index)
    with pytest.raises(TypeError, match="holds a missing or non-integer value"):
        composition_dose_response(frame, design, dose=AXIS)
    with pytest.raises(ValueError, match="has no group columns"):
        composition_dose_response(
            pandas.DataFrame(index=pandas.Index(ids)), design, dose=AXIS
        )


def test_recovery_needs_a_cell() -> None:
    cube = cells_cube([[0, 0], [0, 0], [0, 0]], ["a", "b", "c"], ["x", "y"])
    design = Design(
        {"sample_id": ["a", "b", "c"], "dose": [0.0, 1.0, 1.0], "L": [9.0] * 3}, "~ 1"
    )
    with pytest.raises(ValueError, match="no cell type of the data has cells"):
        composition_dose_response(cube, design, dose=AXIS, cells_loaded="L")
    with pytest.raises(ValueError, match="0 cell types of the data have cells"):
        composition_dose_response(cube, design, dose=AXIS)


# The flags of gene benchmark doses where a cell type is lost.


@functools.cache
def flag_series() -> tuple[DoseResponseResult, DoseResponseResult, Cube]:
    """A series whose first cell type is lost from 1 ug/kg, its composition with BMDs
    of a 20% fall, and the BMDs of its genes."""
    cube, _ = simulate_dose_series(
        LADDER,
        replicates=3,
        cell_types=["lost", "steady", "other"],
        cells=300.0,
        n_genes=80,
        responsive=0.4,
        composition={"lost": [1.0, 1.0, 1.0, 0.5, 0.3, 0.2]},
        rng=20261290,
    )
    design = Design(cube.samples, "~ 1")
    composition = composition_dose_response(
        cube, design, dose=AXIS, models="epa", bmr=FALL
    )
    genes = dose_response(
        cube,
        design,
        dose=AXIS,
        models="epa",
        bmr=BenchmarkResponse.absolute(math.log2(1.5)),
        groups=["lost", "steady"],
    )
    return composition, genes, cube


def with_bmdl(
    result: DoseResponseResult, cell_type: str, bmdl: float, direction: str = "down"
) -> DoseResponseResult:
    """The composition with one cell type's BMDL, at every BMR, set to ``bmdl``."""
    rebuild, args = result.__reduce__()
    found = dict(args[6])
    (group,) = found
    doses = found[group]
    row = list(doses.feature_ids).index(cell_type)
    bmdl_values = np.array(doses.bmdl, copy=True)
    bmdl_values[:, row] = bmdl
    directions = np.array(doses.direction, copy=True)
    directions[:, row] = direction
    found[group] = dataclasses.replace(doses, bmdl=bmdl_values, direction=directions)
    return rebuild(*args[:6], found, *args[7:])


def test_flags_read_the_bmdl_of_a_fall() -> None:
    composition, genes, _ = flag_series()
    flags = cell_loss_flags(genes, "lost", composition=composition)
    rows = composition.table(name="benchmark_doses")
    row = rows.filter((rows["cell_type"] == "lost") & (rows["bmr"] == FALL.label))
    assert row["direction"][0] == "down"
    assert_array_equal(flags["loss_bmdl"], np.full(len(flags), row["bmdl"][0]))
    assert flags.columns == (
        *genes.table("lost", "benchmark_doses").columns,
        "loss_bmdl",
        "in_loss_range",
    )
    # A gene BMD equal to the BMDL lies in the loss range, one just below it does not.
    bmd = np.asarray(flags["bmd"], dtype=float)
    g = int(np.flatnonzero(np.isfinite(bmd))[0])
    at = cell_loss_flags(
        genes, "lost", composition=with_bmdl(composition, "lost", bmd[g])
    )
    assert at["in_loss_range"][g]
    above = with_bmdl(composition, "lost", float(np.nextafter(bmd[g], np.inf)))
    assert not cell_loss_flags(genes, "lost", composition=above)["in_loss_range"][g]
    # Genes without a BMD are never in the range.
    assert not np.asarray(flags["in_loss_range"])[~np.isfinite(bmd)].any()


def test_no_loss_range_where_a_cell_type_rises_or_is_not_reached() -> None:
    composition, genes, _ = flag_series()
    rows = composition.table(name="benchmark_doses")
    steady = rows.filter((rows["cell_type"] == "steady") & (rows["bmr"] == FALL.label))
    assert steady["direction"][0] == "up"
    flags = cell_loss_flags(genes, "steady", composition=composition)
    assert np.isnan(flags["loss_bmdl"]).all() and not flags["in_loss_range"].any()
    rising = with_bmdl(composition, "lost", 0.01, direction="up")
    assert not cell_loss_flags(genes, "lost", composition=rising)["in_loss_range"].any()
    unbounded = with_bmdl(composition, "lost", math.nan)
    found = cell_loss_flags(genes, "lost", composition=unbounded)
    assert np.isnan(found["loss_bmdl"]).all() and not found["in_loss_range"].any()


def test_a_bmdl_of_0_flags_every_bmd() -> None:
    composition, genes, _ = flag_series()
    flags = cell_loss_flags(
        genes, "lost", composition=with_bmdl(composition, "lost", 0.0)
    )
    bmd = np.asarray(flags["bmd"], dtype=float)
    assert_array_equal(flags["in_loss_range"], np.isfinite(bmd))


def test_flags_read_the_bmr_given_not_the_1_sd_comparison() -> None:
    composition, genes, cube = flag_series()
    rows = composition.table(name="benchmark_doses")
    lost = rows.filter(rows["cell_type"] == "lost")
    assert lost["bmr"].tolist() == [FALL.label, "1 SD"]
    assert lost["bmdl"][0] != lost["bmdl"][1]
    flags = cell_loss_flags(genes, "lost", composition=composition)
    assert flags["loss_bmdl"][0] == lost["bmdl"][0]
    two = composition_dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="epa",
        bmr=[FALL, BenchmarkResponse.absolute(1.0)],
    )
    with pytest.raises(
        ValueError, match="benchmark doses at 2 BMRs, 'change of 0.321928'"
    ):
        cell_loss_flags(genes, "lost", composition=two)


def test_flag_refusals() -> None:
    composition, genes, cube = flag_series()
    design = Design(cube.samples, "~ 1")
    with pytest.raises(TypeError, match="composition must be a DoseResponseResult"):
        cell_loss_flags(genes, "lost", composition=genes.table("lost", "gate"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="result must be a DoseResponseResult"):
        cell_loss_flags(None, "lost", composition=composition)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="result tests the composition of cell types"):
        cell_loss_flags(composition, "lost", composition=composition)
    with pytest.raises(ValueError, match="composition must be a result of composition"):
        cell_loss_flags(genes, "lost", composition=genes)
    plain = composition_dose_response(cube, design, dose=AXIS, models="epa")
    with pytest.raises(ValueError, match="composition has no benchmark doses"):
        cell_loss_flags(genes, "lost", composition=plain)
    for axis, part in (
        (DoseAxis("dose", unit="mg/kg", metric="administered"), "unit"),
        (DoseAxis("dose", unit="ug/kg", metric="internal"), "metric"),
    ):
        other = composition_dose_response(
            cube, design, dose=axis, models="epa", bmr=FALL
        )
        with pytest.raises(ValueError, match=f"the dose axes differ in {part}"):
            cell_loss_flags(genes, "lost", composition=other)
    single = cube.select(samples=[f"d{k}_r1" for k in range(6)])
    descriptive = composition_dose_response(
        single, Design(single.samples, "~ 1"), dose=AXIS, models="epa", bmr=FALL
    )
    with pytest.raises(ValueError, match="have no bounds"):
        cell_loss_flags(genes, "lost", composition=descriptive)
    doubled = dict(cube.samples.to_dict())
    doubled["dose"] = np.asarray(doubled["dose"], dtype=float) * 2.0
    moved = composition_dose_response(
        cube, Design(doubled, "~ 1"), dose=AXIS, models="epa", bmr=FALL
    )
    with pytest.raises(
        ValueError, match="has dose 0.1 in result and 0.2 in composition"
    ):
        cell_loss_flags(genes, "lost", composition=moved)
    fewer = cube.select(samples=cube.samples["sample_id"][1:].tolist())
    part = composition_dose_response(
        fewer, Design(fewer.samples, "~ 1"), dose=AXIS, models="epa", bmr=FALL
    )
    with pytest.raises(
        ValueError, match="sample 'd0_r1' of 'lost' in result is not a sample"
    ):
        cell_loss_flags(genes, "lost", composition=part)
    with pytest.raises(KeyError, match="no cell type 'gone' was checked"):
        cell_loss_flags(genes, "gone", composition=composition)
    with pytest.raises(ValueError, match="name one with group"):
        cell_loss_flags(genes, composition=composition)
    some = composition_dose_response(
        cube.select(groups=["steady", "other"]),
        design,
        dose=AXIS,
        models="epa",
        bmr=FALL,
    )
    with pytest.raises(
        KeyError, match="'lost' is not among the cell types of composition"
    ):
        cell_loss_flags(genes, "lost", composition=some)
