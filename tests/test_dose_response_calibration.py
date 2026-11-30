"""The release grid of validation/dose_response_calibration.py: its design cells, the
series each cell simulates, and the decision rules that read a default against the
bounds the validation plan sets.

The script itself runs on Modal against its references; these tests check the parts
that decide a default, against values derived by hand, so that a wrong bound or a
miscounted gene cannot change a default unnoticed.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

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
    cells = {cell.number: cell for cell in calibration.grid(full=True)}
    plain = next(
        c
        for c in cells.values()
        if (c.groups, c.replicates, c.cells, c.donors, c.depleted)
        == (6, 3, 500.0, False, False)
    )
    donors = next(
        c
        for c in cells.values()
        if (c.groups, c.replicates, c.cells, c.donors, c.depleted)
        == (6, 3, 500.0, True, False)
    )
    depleted = next(
        c
        for c in cells.values()
        if (c.groups, c.replicates, c.cells, c.donors, c.depleted)
        == (6, 3, 500.0, False, True)
    )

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

    small = next(
        c
        for c in cells.values()
        if (c.groups, c.replicates, c.cells, c.donors, c.depleted)
        == (6, 3, 30.0, False, False)
    )
    sparse, _ = calibration.series(small, calibration.NULL, 0)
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


def test_a_cell_type_without_tests_counts_in_neither_share() -> None:
    nan = float("nan")
    calls = np.array([[1.0, 0.0], [0.0, 0.0], [nan, 1.0], [nan, nan]])

    assert calibration.dataset_shares(calls).tolist() == [0.5, 0.0, 1.0]
    share, between, text = calibration.share_text(calls)
    assert share == pytest.approx(2 / 5)
    assert "5 cell types" in text
    assert "3 of 8 cell types support only description and are left out" in text
    # The standard error between datasets reads the three datasets with a tested cell
    # type: the shares 0.5, 0 and 1 have SD 0.5 and so a standard error of 0.2887.
    assert between == pytest.approx(0.5 / np.sqrt(3), rel=1e-6)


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

    calibration.add_coverage(found, cell, "constant variance", [record], "")
    calibration.add_coverage(found, cell, "averaged curves", [record], "average_")

    # Of the four genes the rule admits, the first holds the truth (BMDL 0.4 below the
    # true 1.0), the second does not (1.5 above it), the third has no benchmark dose,
    # which covers nothing, and the fourth's BMDL lies above the truth: 1 of 4, or 1
    # of the 3 with a benchmark dose, or 1 of the 3 that pass the gate.
    assert found.coverage[
        ("K = 9, 3 replicates", "constant variance, one animal per profile")
    ] == [(1, 4, 1, 3, 1, 3)]
    # The averaged row reads the three genes the bootstrap resampled, whose averaged
    # BMDL of 0.4 holds the truth wherever an averaged BMD was found: 2 of 3, or 2 of
    # the 2 with one, and 1 of the 2 of them that pass the gate.
    averaged = found.coverage[
        ("K = 9, 3 replicates", "averaged curves, one animal per profile")
    ]
    assert averaged == [(2, 3, 2, 2, 1, 2)]
    assert found.shares(averaged, 0) == [2 / 3]
    assert found.shares(averaged, 2) == [1.0]


def test_the_designs_option_names_the_designs_of_the_release_grid() -> None:
    parser = calibration.argparse.ArgumentParser()
    chosen = calibration.chosen_designs("9x3,4x2", parser)

    assert sorted({cell.design for cell in chosen}) == [
        "K = 4, 2 replicates",
        "K = 9, 3 replicates",
    ]
    assert len(chosen) == 24
    assert len(calibration.chosen_designs(None, parser)) == 144
    with pytest.raises(SystemExit):
        calibration.chosen_designs("9x5", parser)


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
    # The grid above fits every set and mode, including the ll4 curves under constant
    # variance that its EC50 rows read.
    assert calibration.curve_runs(calibration.grid()[0]) == calibration.CURVE_RUNS
