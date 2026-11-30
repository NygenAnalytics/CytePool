"""The release grid of validation/dose_response_calibration.py: its design cells, the
series each cell simulates, and the decision rules that read a default against the
bounds the validation plan sets.

The script itself runs on Modal against its references; these tests check the parts
that decide a default, against values derived by hand, so that a wrong bound or a
miscounted gene cannot change a default unnoticed: the decision rule and the rows that
apply it, one value per dataset in each of their inputs, the genes the coverage rule
admits, the run of each design and the options that choose them.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from cytepool import BenchmarkResponse, Cube

ROOT = Path(__file__).resolve().parents[1]


def _load() -> ModuleType:
    """The validation script as a module, without running it."""
    path = ROOT / "validation" / "dose_response_calibration.py"
    spec = importlib.util.spec_from_file_location("dose_response_calibration", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


calibration = _load()
# The release grid's design cells by (groups, replicates, cells, donors, depleted).
FULL = {
    (cell.groups, cell.replicates, cell.cells, cell.donors, cell.depleted): cell
    for cell in calibration.grid(full=True)
}
DESIGN = "K = 9, 3 replicates"


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A design cell of the release grid at 4 dose groups x 3, its series of 200 genes,
    one power dataset, and bootstrap bounds of 2 genes per cell type from 5
    resamples, so that its rows run in seconds."""
    monkeypatch.setattr(calibration, "GENES", 200)
    monkeypatch.setattr(calibration, "POWER_DATASETS", 1)
    monkeypatch.setattr(calibration, "FULL_BOOTSTRAP_GENES", 2)
    monkeypatch.setattr(calibration, "AVERAGING_RESAMPLES", 5)
    monkeypatch.setattr(calibration, "CHECK_RUNS", 3)
    return FULL[4, 3, 100.0, False, False]


def test_the_grid_of_each_run_crosses_its_factors_once() -> None:
    core = calibration.grid()
    full = calibration.grid(full=True)

    assert [(cell.groups, cell.replicates) for cell in core] == [
        (4, 2),
        (4, 3),
        (9, 2),
        (9, 3),
    ]
    assert [cell.number for cell in core] == [0, 1, 2, 3]
    assert all(cell.cells == 100.0 for cell in core)
    assert not any(cell.donors or cell.depleted for cell in core)
    # 4 dose ladders x 3 replicate counts x 3 cell counts x 2 structures x 2
    # compositions, numbered from 100 so that no seed meets the core grid's.
    assert len(full) == 144
    assert [cell.number for cell in full] == list(range(100, 244))
    assert sorted({(cell.groups, cell.replicates) for cell in full}) == [
        (k, n) for k in (3, 4, 6, 9) for n in (2, 3, 4)
    ]
    designs = calibration.designs(full)
    assert len(designs) == 12
    assert all(len(cells) == 12 for cells in designs.values())
    assert sorted({cell.cells for cell in full}) == [30.0, 100.0, 500.0]
    assert sum(cell.donors for cell in full) == 72
    assert sum(cell.depleted for cell in full) == 72
    assert full[0].label.endswith("30 cells, one animal per profile (design cell 100)")
    assert full[-1].design == "K = 9, 4 replicates"


def test_the_dose_ladders_change_only_the_groups_below_nine() -> None:
    # One top dose of 10 ug/kg for K = 3, 4 and 6, so that the number of groups is the
    # only factor that changes; K = 9 keeps the core grid's half-log ladder to 30.
    assert calibration.DOSES[3] == [0.0, 0.1, 10.0]
    assert calibration.DOSES[4] == [0.0, 0.1, 1.0, 10.0]
    assert calibration.DOSES[6] == [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]
    assert calibration.DOSES[9][-1] == 30.0
    for groups, doses in calibration.DOSES.items():
        assert len(doses) == groups
        assert doses[0] == 0.0
        assert list(doses) == sorted(doses)


def test_a_design_cell_simulates_the_series_its_factors_name() -> None:
    plain = FULL[6, 3, 500.0, False, False]
    donors = FULL[6, 3, 500.0, True, False]
    depleted = FULL[6, 3, 500.0, False, True]

    cube, _ = calibration.series(plain, calibration.NULL, 0)
    assert len(cube.samples) == 6 * 3
    assert sorted(set(cube.samples["dose"].tolist())) == calibration.DOSES[6]
    # Each profile is one animal, so the donors are as many as the samples.
    assert len(set(cube.samples["donor"].tolist())) == 18
    assert plain.formula == "~ 1"

    with_donors, _ = calibration.series(donors, calibration.NULL, 0)
    assert len(set(with_donors.samples["donor"].tolist())) == 3
    assert donors.formula == "~ donor"

    halved, _ = calibration.series(depleted, calibration.NULL, 0)
    top = np.asarray(halved.samples["dose"]) == 10.0
    first, second = (np.asarray(halved.n_cells)[:, k] for k in (0, 1))
    # The first cell type keeps about half as many cells at the top dose as the
    # second, which the composition leaves alone; everywhere else they agree.
    assert 0.3 < first[top].sum() / second[top].sum() < 0.7
    assert 0.8 < first[~top].sum() / second[~top].sum() < 1.25

    sparse, _ = calibration.series(FULL[6, 3, 30.0, False, False], calibration.NULL, 0)
    assert 8 < float(np.median(np.asarray(sparse.n_cells))) < 60
    assert float(np.median(np.asarray(cube.n_cells))) > 200


def test_the_decision_rule_is_the_one_sided_t_bound_of_the_dataset_means() -> None:
    values = [0.02, 0.04, 0.06, 0.08, 0.10]
    # Mean 0.06, SD 0.0316228 (4 degrees of freedom), standard error 0.01414214, and
    # t(0.95, 4) = 2.131847: the bound lies 0.0301493 from the mean.
    text, rule, outcome = calibration.decision(values, 0.06, "at most")
    assert rule == "at most 0.06"
    assert outcome == "not met"
    assert "0.0600 (SE between datasets 0.0141, 5 datasets)" in text
    assert text.endswith("one-sided 95% bound 0.0901")

    text, rule, outcome = calibration.decision(values, 0.0298, "at least")
    assert rule == "at least 0.03"
    assert outcome == "met"
    assert text.endswith("one-sided 95% bound 0.0299")
    assert calibration.decision(values, 0.0299, "at least")[2] == "not met"
    # A rate whose datasets agree needs no room: the bound is the mean itself.
    assert calibration.decision([0.05] * 5, 0.05, "at most")[2] == "met"


@pytest.mark.parametrize(
    ("values", "fact"),
    [
        ([], "got 0 values, 0 of them not finite"),
        ([0.05], "got 1 values, 0 of them not finite"),
        ([0.05, float("nan"), 0.04], "got 3 values, 1 of them not finite"),
    ],
)
def test_a_decision_needs_two_finite_values_per_dataset(
    values: list[float], fact: str
) -> None:
    # One dataset has no standard error between datasets, and a NaN would make the
    # bound NaN and the outcome "not met" without saying why.
    with pytest.raises(ValueError, match=fact):
        calibration.decision(values, 0.06, "at most")


def test_a_cell_type_without_tests_counts_in_neither_share() -> None:
    nan = float("nan")
    calls = np.array([[1.0, 0.0], [0.0, 0.0], [nan, 1.0], [nan, nan]])

    assert calibration.dataset_shares(calls).tolist() == [0.5, 0.0, 1.0]
    share, between, text = calibration.share_text(calls)
    assert share == pytest.approx(2 / 5)
    assert "5 cell types" in text
    assert (
        "3 of 8 cell types, in which the gate's test did not run, are left out" in text
    )
    # The standard error between datasets reads the three datasets with a tested cell
    # type: the shares 0.5, 0 and 1 have SD 0.5 and so a standard error of 0.2887.
    assert between == pytest.approx(0.5 / np.sqrt(3), rel=1e-6)
    with pytest.raises(ValueError, match="ran in no cell type of any dataset"):
        calibration.share_text(np.full((3, 2), nan))


def test_the_coverage_counts_the_genes_the_rule_admits() -> None:
    nan = float("nan")
    cell = calibration.DesignCell(100, 9, 3, 100.0, donors=False, depleted=False)
    record = {
        "true": np.array([1.0, 1.0, 1.0, 1.0]),
        "bmd": np.array([0.5, 2.0, nan, 0.5]),
        "bmdl": np.array([0.4, 1.5, 0.1, 2.0]),
        "gated": np.array([True, True, True, False]),
        "bootstrapped": np.array([True, True, False, True]),
        "average_bmd": np.array([0.5, nan, 0.5, 0.5]),
        "average_bmdl": np.array([0.4, 0.4, 0.4, 0.4]),
    }
    found = calibration.Decisions()

    calibration.add_coverage(found, cell, "constant variance", [record])
    calibration.add_coverage(
        found, cell, "averaged curves", [record], "average_", resampled=True
    )

    # Of the four genes the rule admits, the first holds the truth (BMDL 0.4 below the
    # true 1.0), the second does not (1.5 above it), the third has no benchmark dose,
    # which covers nothing, and the fourth's BMDL lies above the truth: 1 of 4, or 1
    # of the 3 with a benchmark dose, or 1 of the 3 that pass the gate.
    assert found.coverage["constant variance", False] == [(1, 4, 1, 3, 1, 3)]
    # The averaged row reads the three genes the bootstrap resampled, whose averaged
    # BMDL of 0.4 holds the truth wherever an averaged BMD was found: 2 of 3, or 2 of
    # the 2 with one, and 1 of the 2 of them that pass the gate.
    averaged = found.coverage["averaged curves", False]
    assert averaged == [(2, 3, 2, 2, 1, 2)]
    assert calibration.count_shares(averaged, 0) == [2 / 3]
    assert calibration.count_shares(averaged, 2) == [1.0]


def _row(rows: list[tuple[str, ...]], *words: str) -> tuple[str, ...]:
    found = [row for row in rows if all(word in row[0] for word in words)]
    assert len(found) == 1, words
    return found[0]


def test_the_decision_rows_read_each_rule_on_its_own_side() -> None:
    found = calibration.Decisions()
    # Null shares of mean 0.06 and bound 0.0901, as in the rule's test above: not met.
    found.null["spline"] = [0.02, 0.04, 0.06, 0.08, 0.10]
    found.fdp["spline"] = [0.05] * 5  # no spread: the bound is 0.05, met
    # Per dataset (covered, admitted, covered with a BMD, with a BMD, covered gated,
    # gated). Over every admitted gene the shares are 0.90, 0.95 and 1.00: mean 0.95,
    # SD 0.05, SE 0.0288675 and t(0.95, 2) = 2.919986, so a lower bound of 0.8657, not
    # met; over the genes with a BMD every share is 1, which would read met.
    found.coverage["constant variance", False] = [
        (9, 10, 9, 9, 9, 9),
        (19, 20, 19, 19, 19, 19),
        (10, 10, 10, 10, 10, 10),
    ]
    # Shares of 0.98, 0.99 and 1.00: mean 0.99, SE 0.0057735, lower bound 0.9731, met.
    found.coverage["weighted variance", False] = [
        (98, 100, 98, 98, 98, 98),
        (99, 100, 99, 99, 99, 99),
        (100, 100, 100, 100, 100, 100),
    ]
    found.coverage["weighted variance", True] = [(1, 10, 1, 1, 1, 1)] * 3

    rows = calibration.decision_rows(DESIGN, found)

    assert len(rows) == 5
    null = _row(rows, "under the null", "the default gate, the spline")
    assert null[0].startswith(DESIGN + ", every cell count, structure and composition")
    assert null[3:] == ("at most 0.06", "not met")
    assert null[2].endswith("one-sided 95% bound 0.0901")
    fdp = _row(rows, "false discovery proportion", "the default gate, the spline")
    assert fdp[3:] == ("at most 0.06", "met")
    constant = _row(rows, "constant variance, one animal per profile")
    assert constant[2].startswith("0.9500 (SE between datasets 0.0289, 3 datasets)")
    assert "one-sided 95% bound 0.8657" in constant[2]
    assert "among the genes with a benchmark dose 1.0000" in constant[2]
    assert constant[3:] == ("at least 0.93", "not met")
    weighted = _row(rows, "weighted variance, one animal per profile")
    assert weighted[3:] == ("at least 0.93", "met")
    assert "one-sided 95% bound 0.9731" in weighted[2]
    # The cells of donors stand beside the decision as information.
    donors = _row(rows, "weighted variance, donors crossed with dose")
    assert donors[3:] == ("n/a", "info")


def test_the_null_rows_give_each_decision_one_share_per_dataset(small: Any) -> None:
    found = calibration.Decisions()

    rows = calibration.null_rows(small, 3, 1, found)

    # One share of the dataset's 2 cell types per dataset, not one per cell type, and
    # the one-sided default gate on every one of the first 200 datasets.
    for gate in ("spline", "williams_up", "dose_groups", "fold_change"):
        assert len(found.null[gate]) == 3, gate
        assert set(found.null[gate]) <= {0.0, 0.5, 1.0}
    one_sided = _row(rows, "the one-sided default gate")
    assert ", 3 datasets: cell types with a gene passing" in one_sided[0]
    # Away from the full run's decision rows, each design cell keeps its own outcome.
    gate = _row(rows, "the default gate, the spline test,", "under the null")
    assert gate[3].startswith("at most ")


def test_the_grid_above_leaves_out_the_one_sided_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Its Williams-type test costs about a millisecond per gene, and the grid above
    # measures it with the multiple contrast tests instead.
    monkeypatch.setattr(calibration, "GENES", 200)

    rows = calibration.null_rows(calibration.grid()[1], 2, 0)

    assert not [row for row in rows if "one-sided" in row[0]]
    assert _row(rows, "the default gate, the spline test,", "under the null")


def test_the_false_discovery_decision_reads_one_value_per_dataset(
    small: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(calibration, "POWER_DATASETS", 2)
    found = calibration.Decisions()

    calibration.power_rows(small, found)

    for gate in ("spline", "dose_groups"):
        values = found.fdp[gate]
        assert len(values) == 2 and all(0.0 <= v <= 1.0 for v in values)


DESCRIPTIVE = calibration.DesignCell(200, 4, 2, 100.0)


def _with_a_descriptive_cell_type() -> tuple[Cube, Any]:
    """A null series of 4 dose groups x 2 whose second cell type keeps one profile of
    10 nuclei or more per dose, so that it supports description only."""
    original = calibration.GENES
    calibration.GENES = 200
    try:
        cube, truth = calibration.series(DESCRIPTIVE, calibration.NULL, 0)
    finally:
        calibration.GENES = original
    n_cells = np.asarray(cube.n_cells).copy()
    n_cells[1::2, 1] = 3
    fewer = Cube(
        {name: np.asarray(cube.layer(name)) for name in cube.layer_names},
        samples=cube.samples,
        groups=cube.groups,
        features=cube.features,
        n_cells=n_cells,
    )
    return fewer, truth


def test_a_cell_type_that_supports_only_description_makes_no_call() -> None:
    result = calibration.analyse(_with_a_descriptive_cell_type()[0])

    assert calibration.tested_groups(result) == ["cell_type_1"]
    for gate in ("spline", "dose_groups"):
        assert calibration.gate_calls(result, "cell_type_1", gate) in (0.0, 1.0)
        # Counted as no call, it would pull the null shares down.
        assert np.isnan(calibration.gate_calls(result, "cell_type_2", gate))


def test_a_cell_type_without_the_dose_group_test_is_left_out_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    series = _with_a_descriptive_cell_type()
    monkeypatch.setattr(calibration, "series", lambda cell, kind, dataset: series)
    found = calibration.Decisions()

    calibration.null_rows(DESCRIPTIVE, 2, 0, found)

    # The dose-group gate's share of each dataset is its tested cell type's call; the
    # other cell type does not drop the dataset.
    for gate in ("spline", "dose_groups"):
        assert len(found.null[gate]) == 2
        assert set(found.null[gate]) <= {0.0, 1.0}


def test_the_dose_group_gate_has_no_row_at_three_dose_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With the vehicle and 2 doses the spline test asks the dose groups' question and
    # runs in its place, so the gate of the dose groups is the default gate there; a
    # cell type that keeps 2 dose groups runs the dose-group test, and its call would
    # otherwise stand as the design's dose-group gate.
    monkeypatch.setattr(calibration, "GENES", 200)
    found = calibration.Decisions()

    rows = calibration.null_rows(FULL[3, 2, 30.0, False, True], 2, 0, found)

    assert "dose_groups" not in found.null
    assert not [row for row in rows if "the dose-group gate" in row[0]]
    assert found.null["spline"]


def test_the_fold_change_gate_and_the_vehicle_only_design_print_their_rows(
    small: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(calibration, "VEHICLE_ONLY_REPLICATES", 2)

    gate = calibration.gate_power_rows(small)
    vehicle_only = calibration.vehicle_only_rows(2, 30.0, 1)

    # The gate's power by maximal change, its false discovery proportion and the
    # permutation check, all information.
    assert [row[3:] for row in gate] == [("n/a", "info")] * 3
    assert "the 1.5-fold gate, power at 5% FDR by maximal change" in gate[0][0]
    assert "log2: " in gate[0][2]
    assert "permutation_check of the default gate" in gate[2][0]
    # The vehicle-only design of Lee et al. (2024), at the cells per profile given.
    assert [row[3:] for row in vehicle_only] == [("n/a", "info")] * 2
    assert "30 cells per profile" in vehicle_only[0][0]
    assert (
        f"seed [{calibration.SEED}, {calibration.VEHICLE_ONLY}, 1, dataset]"
        == (vehicle_only[0][1])
    )
    assert "cell types)" in vehicle_only[0][2]


def test_the_bootstrap_coverage_reads_only_the_genes_resampled(small: Any) -> None:
    found = calibration.Decisions()

    calibration.shape_rows(small, found)

    every = found.coverage["constant variance", False]
    for kind in (
        "averaged curves, bootstrap bounds",
        "the best model chosen again in each resample",
    ):
        # 2 genes resampled in each of the 2 cell types, of more genes admitted.
        assert [c[1] for c in found.coverage[kind, False]] == [4]
    assert every[0][1] > 4


@pytest.mark.parametrize(
    ("groups", "shapes"),
    [
        # A model of p parameters needs K - p of at least 1: with 3 dose groups the
        # line and the 2-parameter exponential, which hold only lines; with 4 no Hill
        # curve; with 9 every shape of the "epa" set.
        (3, {"linear"}),
        (4, {"exponential", "linear", "power"}),
        (9, {"hill", "exponential", "linear", "power"}),
    ],
)
def test_the_coverage_admits_only_shapes_a_fitted_model_contains(
    monkeypatch: pytest.MonkeyPatch, groups: int, shapes: set[str]
) -> None:
    monkeypatch.setattr(calibration, "GENES", 200)
    cell = FULL[groups, 3, 100.0, False, False]
    cube, truth = calibration.series(cell, calibration.POWER, 0)
    result = calibration.analyse(
        cube,
        models="epa",
        variance="weighted",
        bmr=BenchmarkResponse.absolute(calibration.POTENCY_CHANGE),
    )
    potency = calibration.Potency(cell.number, cell.cells)
    expected = 0
    for group in result.groups:
        potency.add("weighted", 0, result, group, truth)
        doses = result.curve_fits(group).doses
        fitted = set(result.table(group, "curves")["feature_id"].tolist())
        table = truth.table(group)
        for gene, shape, bmd in zip(
            table["feature_id"].tolist(),
            table["shape"].tolist(),
            np.asarray(table["bmd_fold_change"], dtype=float).tolist(),
            strict=True,
        ):
            expected += (
                gene in fitted and shape in shapes and doses[1] <= bmd <= doses[-1]
            )

    assert potency.records["weighted"][0]["true"].size == expected > 0


def test_the_designs_option_names_the_designs_of_the_release_grid() -> None:
    chosen = calibration.chosen_designs("9x3,4x2")

    assert sorted({cell.design for cell in chosen}) == [
        "K = 4, 2 replicates",
        "K = 9, 3 replicates",
    ]
    assert len(chosen) == 24
    assert len(calibration.chosen_designs(None)) == 144
    with pytest.raises(ValueError, match="got '9x5', '2x2'"):
        calibration.chosen_designs("9x3,9x5,2x2")


def test_the_curve_runs_fit_what_each_design_cell_supports() -> None:
    cells = {
        (cell.groups, cell.donors): cell
        for cell in calibration.grid(full=True)
        if cell.cells == 100.0 and not cell.depleted and cell.replicates == 3
    }

    # Constant variance refits each gene against dose alone, so it has no design with
    # donor terms; the ll4 and dromics sets need more than 4 dose groups.
    assert calibration.curve_runs(cells[9, False]) == (
        ("epa", "constant"),
        ("epa", "weighted"),
        ("epa", "moderated"),
        ("ll4", "weighted"),
        ("dromics", "weighted"),
    )
    assert calibration.curve_runs(cells[9, True]) == (
        ("epa", "weighted"),
        ("epa", "moderated"),
        ("ll4", "weighted"),
        ("dromics", "weighted"),
    )
    assert calibration.curve_runs(cells[4, False]) == (
        ("epa", "constant"),
        ("epa", "weighted"),
        ("epa", "moderated"),
    )
    # From 6 dose groups the ll4 and dromics forms have a spare group.
    assert calibration.curve_runs(cells[6, False])[-2:] == (
        ("ll4", "weighted"),
        ("dromics", "weighted"),
    )
    assert calibration.curve_runs(cells[3, True]) == (
        ("epa", "weighted"),
        ("epa", "moderated"),
    )
    # The grid above fits every set and mode, including the ll4 curves under constant
    # variance that its EC50 rows read.
    assert calibration.curve_runs(calibration.grid()[0]) == calibration.CURVE_RUNS


def test_the_release_grid_reads_each_design_after_its_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int | str]] = []

    def recorded(name: str, outcome: str = "FAIL") -> Any:
        def run(cell: Any, *arguments: Any) -> list[tuple[str, ...]]:
            calls.append((name, cell.number))
            return [(f"{name} {cell.number}", "seed", "value", "at most 0", outcome)]

        return run

    for name in ("null_rows", "power_rows", "gate_power_rows", "shape_rows"):
        monkeypatch.setattr(calibration, name, recorded(name))

    def decided(design: str, found: Any) -> list[tuple[str, ...]]:
        calls.append(("decision_rows", design))
        return [(design, "seed", "value", "at most 0.06", "met")]

    def vehicle_only(datasets: int, cells: float, number: int) -> list[tuple[str, ...]]:
        calls.append(("vehicle_only_rows", number))
        return [(f"vehicle only {number}", "seed", "value", "n/a", "info")]

    monkeypatch.setattr(calibration, "decision_rows", decided)
    monkeypatch.setattr(calibration, "vehicle_only_rows", vehicle_only)

    rows = calibration.full_rows(calibration.chosen_designs("9x4,3x2"), 5, 1)

    first = [
        cell.number
        for cell in calibration.designs(calibration.grid(True))["K = 3, 2 replicates"]
    ]
    expected: list[tuple[str, int | str]] = []
    for number in first:
        expected += [(name, number) for name in ("null_rows", "power_rows")]
        expected += [(name, number) for name in ("gate_power_rows", "shape_rows")]
    expected += [("decision_rows", "K = 3, 2 replicates")]
    # The vehicle-only design runs once, with the first design of the grid.
    expected += [("vehicle_only_rows", 1), ("vehicle_only_rows", 2)]
    last = range(first[0] + 132, first[0] + 144)
    for number in last:
        expected += [(name, number) for name in ("null_rows", "power_rows")]
        expected += [(name, number) for name in ("gate_power_rows", "shape_rows")]
    expected += [("decision_rows", "K = 9, 4 replicates")]
    assert calls == expected
    # A design cell's rows are information whatever they found; the decision rows
    # keep their outcomes.
    outcomes = {row[0]: row[3:] for row in rows}
    assert outcomes["null_rows 100"] == ("n/a", "info")
    assert outcomes["K = 9, 4 replicates"] == ("at most 0.06", "met")
    assert len(rows) == 2 * (12 * 4 + 1) + 2


def test_the_script_takes_the_dataset_counts_of_each_grid(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    taken: dict[str, tuple[Any, ...]] = {}

    def full(chosen: list[Any], null: int, checked: int) -> list[tuple[str, ...]]:
        taken["full"] = (len(chosen), null, checked)
        return [("a check", "seed", "value", "at most 0.06", "met")]

    def core(*counts: int) -> list[tuple[str, ...]]:
        taken["core"] = counts
        return [("a check", "seed", "value", "at most 0.07", "FAIL")]

    monkeypatch.setattr(calibration, "full_rows", full)
    monkeypatch.setattr(calibration, "core_rows", core)
    monkeypatch.setattr(sys, "argv", ["dose_response_calibration.py", "--full"])
    assert calibration.main() == 0
    assert taken["full"] == (144, 417, 20)
    assert capsys.readouterr().out.endswith("1 checks, 0 failed\n")

    monkeypatch.setattr(sys, "argv", ["dose_response_calibration.py"])
    assert calibration.main() == 1
    assert taken["core"] == (1000, 200, 100, 200)

    for arguments in (
        ["--designs", "9x3"],
        ["--full", "--designs", "9x5"],
        ["--null-datasets", "5", "--check-datasets", "5"],
    ):
        monkeypatch.setattr(sys, "argv", ["dose_response_calibration.py", *arguments])
        with pytest.raises(SystemExit):
            calibration.main()


def test_the_grid_above_runs_what_every_statistical_change_adds_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int]] = []

    def recorded(name: str) -> Any:
        def run(*arguments: Any) -> list[tuple[str, ...]]:
            number = (
                arguments[0].number
                if arguments and hasattr(arguments[0], "number")
                else -1
            )
            calls.append((name, number))
            return [(name, "seed", "value", "n/a", "info")]

        return run

    per_cell = (
        "null_rows",
        "power_rows",
        "gate_power_rows",
        "contrast_null_rows",
        "contrast_power_rows",
    )
    after = ("vehicle_only_rows", "band_rows", "line_rows", "named_model_rows")
    for name in (
        *per_cell,
        "shape_rows",
        "target_dose_rows",
        *after,
        "ec50_curve_rows",
    ):
        monkeypatch.setattr(calibration, name, recorded(name))

    rows = calibration.core_rows(10, 2, 3, 4)

    expected = []
    for cell in calibration.grid():
        expected += [(name, cell.number) for name in per_cell]
        # The curves run on the half-log ladder of 9 dose groups.
        if cell.groups == 9:
            expected += [("shape_rows", cell.number), ("target_dose_rows", cell.number)]
    expected += [(name, -1) for name in (*after, "ec50_curve_rows")]
    assert calls == expected
    assert len(rows) == len(expected)
