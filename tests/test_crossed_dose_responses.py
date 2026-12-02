"""Tests for dose series crossed with another factor (``by``) and the recipe for
allele copies.

Reference values in ``tests/data/crossed_dose_response/`` come from limma 3.62.1,
edgeR 4.4.0, Hmisc 5.3-1 and variancePartition 1.36.2 in R, written by
``validation/crossed_dose_response.py``: R keeps each cell type's samples itself,
builds the model of the series and their cells, places the knots with its own rule and
fits each series' spline through its dose groups' means with its own ``ns()`` and
Hmisc columns, so that it shares nothing with CytePool but the counts and the
settings. Its anchors restate none of the contrasts: limma's fit of ``~ series *
factor(dose)``, R's ``lm`` of one series' samples alone, and for allele copies
limma's fit of ``~ factor(copies)`` and ``lm``'s slope on the copies. Other tests
check invariants that a wrong contrast breaks (series that share their means, copied
or relabelled series, shuffled rows), the check's statuses on hand-built designs, and
the refusals.
"""

import functools
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cytepool import (
    Cube,
    Design,
    DoseAxis,
    check_dose_design,
    compare_potency,
    dose_response,
    dream_voom,
    limma_trend,
    limma_voom,
    permutation_check,
    points_of_departure,
    simulate_dose_series,
    write_dose_response_records,
)
from cytepool._dose_series import series_labels
from cytepool.stats.multiple_testing import adjust_p_values
from cytepool.table import Table

DATA = Path(__file__).parent / "data" / "crossed_dose_response"
AXIS = DoseAxis("dose", unit="ug/kg", metric="administered")
COPIES = DoseAxis(
    "copies", unit="copy", metric="copies", scale="linear", vehicle="on_axis"
)
TESTS = ("spline", "nonlinearity", "linear_trend", "average_change", "dose_groups")
EXACT, CLOSE, DREAM_DF = 1e-10, 1e-6, 1e-5


def scaled(ours: Any, reference: Any) -> float:
    """The largest difference over max(|reference|, 1), as the validation scales it."""
    a, b = np.asarray(ours, dtype=float), np.asarray(reference, dtype=float)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    present = ~np.isnan(b)
    return float(np.max(np.abs(a - b)[present] / np.maximum(np.abs(b[present]), 1.0)))


def p_scaled(ours: Any, reference: Any) -> float:
    """The largest difference of p-values over p max(1, |log p|)."""
    a, b = np.asarray(ours, dtype=float), np.asarray(reference, dtype=float)
    assert a.shape == b.shape
    scale = np.maximum(b, 1e-300) * np.maximum(
        1.0, np.abs(np.log(np.maximum(b, 1e-300)))
    )
    return float(np.max(np.abs(a - b) / scale))


# The fixtures and the runs that R checked.


@functools.cache
def fixture(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((DATA / f"{name}.json").read_text())
    return found


def fixture_design(name: str) -> tuple[Cube, Design]:
    """The cube and design of a fixture's series, as the validation ran them."""
    found = fixture(name)
    case = found["case"]
    groups = list(case["cell_types"])
    counts = np.stack(
        [np.array(case["cell_types"][g]["counts"], dtype=np.int64).T for g in groups]
    )
    n_cells = np.array(
        [case["cell_types"][g]["n_cells"] for g in groups], dtype=np.int64
    ).T
    cube = Cube(
        {"counts": counts},
        samples=found["design"]["samples"],
        groups={"group_id": groups},
        features={"feature_id": found["features"]},
        n_cells=n_cells,
    )
    random = found["design"]["random"] or None
    return cube, Design(cube.samples, "~ 1", random=random)


@functools.cache
def fixture_result(name: str, analysis: str) -> Any:
    cube, design = fixture_design(name)
    if name == "copies":
        return dose_response(
            cube,
            design,
            dose=COPIES,
            spline_df=2,
            analysis=limma_voom if analysis == "voom" else limma_trend,
        )
    run, options = {
        "voom": (limma_voom, {}),
        "trend": (limma_trend, {}),
        "dream": (dream_voom, {"span": 0.5}),
    }[analysis]
    return dose_response(
        cube,
        design,
        dose=AXIS,
        by=fixture(name)["by"],
        tests=list(TESTS),
        spline_df=2,
        analysis=run,
        **options,
    )


def check_test(table: Table, theirs: dict[str, Any]) -> None:
    """A test's statistic, df, p-values and, for a t-test, its estimate, at the
    exact tier."""
    if "F" in theirs:
        assert scaled(table["f_statistic"], theirs["F"]) <= EXACT
        assert scaled(table["df"], theirs["df2"]) <= EXACT
    else:
        assert scaled(table["log2_fold_change"], theirs["logFC"]) <= EXACT
        assert scaled(table["t"], theirs["t"]) <= EXACT
    assert p_scaled(table["p_value"], theirs["p"]) <= EXACT
    assert p_scaled(table["adjusted_p_value"], theirs["adj"]) <= EXACT


@pytest.mark.parametrize("analysis", ["voom", "trend"])
def test_each_series_matches_limma(analysis: str) -> None:
    # Two genotypes, in a cell type of every sample and one that leaves out samples of
    # WT at 30 ug/kg and of KO at 1 ug/kg: each series' tests, doses and gate.
    result = fixture_result("crossed", analysis)
    theirs = fixture("crossed")["reference"][analysis]
    assert list(dict.fromkeys(result.summary["series"].tolist())) == theirs["levels"]
    for ct, found in theirs["cell_types"].items():
        for label, expected in found["series"].items():
            entry = next(
                e
                for e in result.provenance["groups"]
                if e["group_id"] == ct and e["series"] == label
            )
            assert entry["doses"] == expected["compared"]
            assert entry["samples"] == [float(n) for n in expected["n"]]
            for test in TESTS:
                check_test(
                    result.table(ct, test, series=label), expected["tests"][test]
                )
            each = result.table(ct, "each_dose", series=label)
            k = len(entry["doses"]) - 1
            genes = len(expected["each_dose"]["logFC"])
            for column, key in (("log2_fold_change", "logFC"), ("t", "t")):
                ours = np.asarray(each[column]).reshape(k, -1).T[:genes]
                assert scaled(ours, expected["each_dose"][key]) <= EXACT
            for column, key in (("p_value", "p"), ("adjusted_p_value", "adj")):
                ours = np.asarray(each[column]).reshape(k, -1).T[:genes]
                assert p_scaled(ours, expected["each_dose"][key]) <= EXACT
            gate = result.table(ct, "gate", series=label)
            spline_adjusted = np.asarray(expected["tests"]["spline"]["adj"])
            assert np.array_equal(gate["passes_gate"], spline_adjusted <= 0.05)


@pytest.mark.parametrize("analysis", ["voom", "trend"])
def test_the_series_differences_match_limma(analysis: str) -> None:
    result = fixture_result("crossed", analysis)
    theirs = fixture("crossed")["reference"][analysis]
    for ct, found in theirs["cell_types"].items():
        for name, expected in found["interactions"].items():
            check_test(result.table(ct, name), expected)
        # The anchor: limma's own fit of ~ series * factor(dose), voom run again.
        table = result.table(ct, "dose_groups_interaction")
        assert scaled(table["f_statistic"], found["anchor"]["F"]) <= EXACT
        assert p_scaled(table["p_value"], found["anchor"]["p"]) <= EXACT


@pytest.mark.parametrize("analysis", ["voom", "trend"])
def test_adjustments_across_cell_types_and_series(analysis: str) -> None:
    # Benjamini-Hochberg of R's p-values over every cell type and series of a test,
    # and over the cell types of a test of the series' differences.
    result = fixture_result("crossed", analysis)
    theirs = fixture("crossed")["reference"][analysis]["cell_types"]
    for test in TESTS:
        stacked = np.concatenate(
            [
                np.asarray(found["series"][label]["tests"][test]["p"])
                for found in theirs.values()
                for label in found["series"]
            ]
        )
        ours = np.concatenate(
            [
                np.asarray(
                    result.table(ct, test, series=label)[
                        "adjusted_p_value_across_groups"
                    ]
                )
                for ct, found in theirs.items()
                for label in found["series"]
            ]
        )
        assert p_scaled(ours, adjust_p_values(stacked, "bh")) <= EXACT
        name = test + "_interaction"
        stacked = np.concatenate(
            [np.asarray(found["interactions"][name]["p"]) for found in theirs.values()]
        )
        ours = np.concatenate(
            [
                np.asarray(result.table(ct, name)["adjusted_p_value_across_groups"])
                for ct in theirs
            ]
        )
        assert p_scaled(ours, adjust_p_values(stacked, "bh")) <= EXACT


@pytest.mark.parametrize("analysis", ["voom", "trend"])
def test_each_series_curve_matches_r(analysis: str) -> None:
    # Under voom against the exact formula from lm.wfit; under limma-trend against
    # topTable(confint = TRUE) and against lm of the series' samples alone.
    result = fixture_result("crossed", analysis)
    theirs = fixture("crossed")["reference"][analysis]["cell_types"]
    for ct, found in theirs.items():
        for label, expected in found["series"].items():
            at = np.asarray(expected["curve"]["at"], dtype=float)
            genes = len(expected["curve"]["estimate"])
            curve = result.curve(ct, at=at, series=label)

            def by_gene(column: str, curve: Table = curve) -> np.ndarray:
                return np.asarray(curve[column]).reshape(-1, at.size)[:genes]

            assert (
                scaled(by_gene("log2_fold_change"), expected["curve"]["estimate"])
                <= EXACT
            )
            assert scaled(by_gene("ci_lower"), expected["curve"]["lower"]) <= EXACT
            assert scaled(by_gene("ci_upper"), expected["curve"]["upper"]) <= EXACT
            if analysis == "trend":
                assert (
                    scaled(by_gene("log2_fold_change"), expected["lm_curve"]) <= EXACT
                )


def test_the_check_matches_r() -> None:
    result = fixture_result("crossed", "voom")
    report = result.design_report
    for ct, found in fixture("crossed")["reference"]["voom"]["cell_types"].items():
        doses = report.doses.filter(report.doses["group_id"] == ct)
        treated = np.asarray(doses["dose"]) > 0
        assert np.asarray(doses["estimable"])[treated].tolist() == [
            cell["estimable"] for cell in found["cells"]
        ]
        rows = report.summary.filter(report.summary["group_id"] == ct)
        assert set(rows["df_residual"].tolist()) == {float(found["df_residual"])}


def test_series_under_dream_match_variancepartition() -> None:
    # Six donors at both days: each series' tests and their differences.
    result = fixture_result("crossed_animals", "dream")
    theirs = fixture("crossed_animals")["reference"]["cell_types"]
    for ct, found in theirs.items():
        tables = [
            (result.table(ct, test, series=label), expected[test])
            for label, expected in found["series"].items()
            for test in TESTS
        ] + [
            (result.table(ct, name), found["interactions"][name])
            for name in found["interactions"]
        ]
        for table, expected in tables:
            if "F" in expected:
                # dream reads the p-value of every gene's F-test of several contrasts
                # on the first gene's df (Validation, "Deliberate differences"),
                # where CytePool gives each gene its own: F and df1 are compared.
                assert scaled(table["f_statistic"], expected["F"]) <= CLOSE
                continue
            if "f_statistic" in table:
                # An F-test of one contrast: the square of topTable's t.
                t = np.asarray(expected["t"], dtype=float)
                assert scaled(table["f_statistic"], t**2) <= CLOSE
            else:
                assert scaled(table["log2_fold_change"], expected["logFC"]) <= CLOSE
                assert scaled(table["t"], expected["t"]) <= CLOSE
            assert scaled(table["df"], expected["df"]) <= DREAM_DF
            assert p_scaled(table["p_value"], expected["p"]) <= DREAM_DF
        df1 = {
            (label, test): expected["df1"]
            for label, found_s in found["series"].items()
            for test, expected in found_s.items()
            if "F" in expected
        } | {
            (None, name): expected["df1"]
            for name, expected in found["interactions"].items()
            if "F" in expected
        }
        assert df1
        for (label, test), expected in df1.items():
            entry = next(
                e
                for e in (
                    result.provenance["groups"]
                    if label is not None
                    else result.provenance["interactions"]
                )
                if e["group_id"] == ct and e.get("series") == label
            )
            assert entry["f_test_df1"][test] == expected


@pytest.mark.parametrize("analysis", ["voom", "trend"])
def test_allele_copies_recipe_matches_limma(analysis: str) -> None:
    # 0, 1 and 2 copies on a linear axis with the vehicle on it and a spline of 2
    # columns: the spline is the genotypic test, the non-linearity the dominance test
    # and the linear trend the per-copy slope.
    result = fixture_result("copies", analysis)
    found = fixture("copies")["reference"][analysis]["cell_types"]["microglia"]
    # dose_groups asks the spline's question through 3 levels, so it does not run.
    assert result.tests == ("spline", "nonlinearity", "linear_trend", "dose_groups")
    for test in ("spline", "nonlinearity", "linear_trend"):
        check_test(
            result.table("microglia", test), found["series"]["all"]["tests"][test]
        )
    spline = result.table("microglia", "spline")["f_statistic"]
    assert scaled(spline, found["copies"]["genotypic"]) <= EXACT
    dominance = result.table("microglia", "nonlinearity")["f_statistic"]
    assert scaled(dominance, found["copies"]["dominance"]) <= EXACT
    if analysis == "trend":
        slope = result.table("microglia", "linear_trend")["log2_fold_change"]
        assert scaled(slope, found["slope_lm"]) <= EXACT
    entry = result.provenance["groups"][0]
    assert entry["tests_not_run"] == {
        "dose_groups": "it tests the same hypothesis as spline in this cell type, "
        "which runs in its place"
    }
    text = " ".join(repr(result).split())
    assert "linear_trend slopes per copy" in text
    assert "copy (copies) on a linear axis" in text


def test_per_copy_slope_by_hand() -> None:
    # Noise-free means on 0, 1 and 2 copies: the per-copy slope is the line through
    # them, weighted by their samples, and the dominance deviation is what the line
    # misses at 1 copy.
    from cytepool.dose_responses import _spline_weights

    samples = {"copies": [0.0] * 3 + [1.0] * 2 + [2.0] * 4}
    line = COPIES.spline_basis(samples, df=1)
    doses, n = np.array([0.0, 1.0, 2.0]), np.array([3.0, 2.0, 4.0])
    weights = _spline_weights(COPIES, line, doses, n)
    assert weights is not None
    for means, slope in (([5.0, 6.0, 7.0], 1.0), ([5.0, 7.0, 9.0], 2.0)):
        theta = np.array(means[1:]) - means[0]
        assert weights[-1, 1:] @ theta == pytest.approx(slope, abs=1e-12)
    # Means 5, 7, 7: the weighted least-squares slope by hand.
    x, y = doses, np.array([5.0, 7.0, 7.0])
    mean_x, mean_y = np.average(x, weights=n), np.average(y, weights=n)
    by_hand = np.sum(n * (x - mean_x) * (y - mean_y)) / np.sum(n * (x - mean_x) ** 2)
    assert weights[-1, 1:] @ (y[1:] - y[0]) == pytest.approx(by_hand, abs=1e-12)


# Series built from simulated ones: invariants a wrong contrast breaks.


def stacked(parts: list[tuple[Cube, list[int], str]], by: str = "series") -> Cube:
    """Samples of simulated series stacked into one cube: from each cube, its samples
    at the positions given, labelled with the series."""
    first = parts[0][0]
    samples: dict[str, list[Any]] = {"sample_id": [], "dose": [], by: []}
    counts, cells = [], []
    for cube, rows, label in parts:
        samples["sample_id"] += [f"{label}_{i}" for i in range(len(rows))]
        samples["dose"] += np.asarray(cube.samples["dose"])[rows].tolist()
        samples[by] += [label] * len(rows)
        counts.append(np.asarray(cube.layer("counts"))[:, rows])
        cells.append(cube.n_cells[rows])
    return Cube(
        {"counts": np.concatenate(counts, axis=1)},
        samples=samples,
        groups={"group_id": first.groups["group_id"].tolist()},
        features={"feature_id": first.features["feature_id"].tolist()},
        n_cells=np.concatenate(cells, axis=0),
    )


@functools.cache
def simulated(seed: int, replicates: int = 3) -> Cube:
    cube, _ = simulate_dose_series(
        [0.0, 0.1, 1.0, 10.0, 30.0],
        replicates=replicates,
        cell_types=1,
        cells=100.0,
        n_genes=80,
        rng=seed,
    )
    return cube


def run(
    cube: Cube, analysis: Any = limma_trend, design: Any = None, **options: Any
) -> Any:
    options = {"by": "series", "tests": list(TESTS), "spline_df": 2} | options
    design = Design(cube.samples, "~ 1") if design is None else design
    return dose_response(cube, design, dose=AXIS, analysis=analysis, **options)


@pytest.mark.parametrize("analysis", [limma_trend, limma_voom])
def test_series_of_the_same_means_with_unequal_replicates_differ_by_nothing(
    analysis: Any,
) -> None:
    # Series b holds every sample of series a twice at the vehicle and 0.1 ug/kg and
    # once at the other doses: each dose group has the same mean, and voom the same
    # weights, in both series, but not the same replicates. The tests of the series'
    # differences weigh both series' doses alike, so their estimates are 0 to rounding,
    # where weights of each series' own replicates would see the spline's lack of fit.
    cube = simulated(11)
    doses = np.asarray(cube.samples["dose"])
    twice = [i for i in range(len(doses)) for _ in range(2 if doses[i] <= 0.1 else 1)]
    result = run(
        stacked([(cube, list(range(len(doses))), "a"), (cube, twice, "b")]), analysis
    )
    assert result.design_report.summary["n_samples_used"].tolist() == [15, 21]
    for name in (
        "spline_interaction",
        "nonlinearity_interaction",
        "dose_groups_interaction",
    ):
        assert np.max(np.asarray(result.table(None, name)["f_statistic"])) < 1e-18
    for name in ("linear_trend_interaction", "average_change_interaction"):
        assert np.max(np.abs(result.table(None, name)["log2_fold_change"])) < 1e-12
    # Each series' own spline weighs its own replicates: the two series' spline
    # F-tests differ, though their dose groups' means are the same.
    first = np.asarray(result.table(None, "spline", series="a")["f_statistic"])
    second = np.asarray(result.table(None, "spline", series="b")["f_statistic"])
    assert np.max(np.abs(first - second)) > 0.1


def test_a_copied_series_has_the_same_tables_and_no_difference() -> None:
    cube = simulated(12)
    rows = list(range(len(cube.samples)))
    result = run(
        stacked([(cube, rows, "a"), (cube, rows, "b")]),
        gate={"fold_change": 1.2},
        tests=[*TESTS, "dunnett"],
        rng=3,
    )
    for name in (*TESTS, "each_dose", "gate"):
        a = result.table(None, name, series="a")
        b = result.table(None, name, series="b")
        for column in a.columns:
            if a[column].dtype.kind == "f":
                np.testing.assert_allclose(a[column], b[column], rtol=1e-10, atol=1e-12)
            else:
                assert a[column].tolist() == b[column].tolist()
    np.testing.assert_array_equal(
        result.lowest_effective_doses(series="a")["lowest_effective_dose"],
        result.lowest_effective_doses(series="b")["lowest_effective_dose"],
    )
    for name in ("spline_interaction", "dose_groups_interaction"):
        table = result.table(None, name)
        assert np.max(np.asarray(table["f_statistic"])) < 1e-18
        np.testing.assert_allclose(table["p_value"], 1.0)
    # Dunnett's test draws a stream of its own in each series: the same draws would
    # give the same Monte Carlo errors to rounding.
    a = result.table(None, "dunnett", series="a")["p_value_error"]
    b = result.table(None, "dunnett", series="b")["p_value_error"]
    assert not np.allclose(a, b, rtol=1e-6)


def test_three_series_are_each_compared_with_the_first() -> None:
    # Series c holds the samples of series a, and every series 3 replicates at each
    # dose, so that each series' weights are those of the pooled samples: each
    # series' difference from the first is the difference of their own contrasts, and
    # c's is 0.
    a, b = simulated(13), simulated(14)
    rows = list(range(15))
    three = run(stacked([(a, rows, "a"), (b, rows, "b"), (a, rows, "c")]))
    moderated = three.fit(None).moderated.fit
    names = list(moderated.coefficient_names)
    estimate = np.asarray(moderated.coefficients)

    def column(name: str) -> np.ndarray:
        return estimate[:, names.index(name)]

    for row, own in (
        ("linear_trend", "linear_trend_series_{}"),
        ("spline_dose_s1", "spline_dose_s1_series_{}"),
        ("dose_10", "dose_10_series_{}"),
    ):
        assert np.max(np.abs(column(f"{row} (c - a)"))) < 1e-12
        np.testing.assert_allclose(
            column(f"{row} (b - a)"),
            column(own.format("b")) - column(own.format("a")),
            rtol=1e-9,
            atol=1e-12,
        )
    # Of three series, the one-contrast tests' differences are F-tests of 2 df.
    record = three.provenance["interactions"][0]
    assert record["f_test_df1"]["linear_trend_interaction"] == 2
    assert record["f_test_df1"]["spline_interaction"] == 6
    assert "f_statistic" in three.table(None, "linear_trend_interaction")


def test_relabelled_series_swap_their_tables() -> None:
    cube = stacked(
        [(simulated(13), list(range(15)), "a"), (simulated(14), list(range(15)), "b")]
    )
    result = run(cube)
    swapped = cube.samples.with_columns(
        {"series": ["b" if s == "a" else "a" for s in cube.samples["series"].tolist()]}
    )
    other = dose_response(
        cube,
        Design(swapped, "~ 1"),
        dose=AXIS,
        by="series",
        tests=list(TESTS),
        spline_df=2,
        analysis=limma_trend,
    )
    for test in TESTS:
        np.testing.assert_allclose(
            result.table(None, test, series="a")["p_value"],
            other.table(None, test, series="b")["p_value"],
            rtol=1e-10,
        )
    for name in ("spline_interaction", "dose_groups_interaction"):
        np.testing.assert_allclose(
            result.table(None, name)["f_statistic"],
            other.table(None, name)["f_statistic"],
            rtol=1e-9,
        )
    # Of two series, the second minus the first.
    np.testing.assert_allclose(
        result.table(None, "linear_trend_interaction")["t"],
        -np.asarray(other.table(None, "linear_trend_interaction")["t"]),
        rtol=1e-9,
    )


def test_shuffled_rows_give_the_same_tables() -> None:
    # The series are ordered by value, never by the rows of the sample table.
    cube = stacked(
        [(simulated(13), list(range(15)), "b"), (simulated(14), list(range(15)), "a")]
    )
    result = run(cube)
    order = np.random.default_rng(5).permutation(len(cube.samples))
    shuffled = Design(cube.samples.take(order), "~ 1")
    other = dose_response(
        cube,
        shuffled,
        dose=AXIS,
        by="series",
        tests=list(TESTS),
        spline_df=2,
        analysis=limma_trend,
    )
    assert list(dict.fromkeys(other.summary["series"].tolist())) == ["a", "b"]
    for key, table in result.tables.items():
        for column in table.columns:
            if table[column].dtype.kind == "f":
                np.testing.assert_allclose(
                    other.tables[key][column], table[column], rtol=1e-10
                )


def reference_level(samples: dict[str, Any], column: str, **options: Any) -> str:
    """The level of a factor that Design codes with no column, its reference, from
    the columns of a design that uses the factor; Design writes flags TRUE and
    FALSE."""
    columns = Design(samples, f"~ {column}", **options).columns
    flags = isinstance(samples[column][0], bool)
    levels = {"TRUE", "FALSE"} if flags else set(samples[column])
    (reference,) = [level for level in levels if f"{column}{level}" not in columns]
    return reference


def test_series_are_ordered_as_a_design_orders_a_factor() -> None:
    cube = simulated(15, replicates=4)
    days = [10, 9] * (len(cube.samples) // 2)
    samples = cube.samples.with_columns({"day": days})
    result = dose_response(
        cube, Design(samples, "~ 1"), dose=AXIS, by="day", analysis=limma_trend
    )
    # Numbers ascending, not as text: 9 before 10.
    assert result.summary["series"].tolist() == ["9", "10"]
    np.testing.assert_array_equal(
        result.table(None, "spline", series=9)["p_value"],
        result.table(None, "spline", series="9")["p_value"],
    )
    # Text and flags: the first series is the level Design codes with no column.
    ids = [f"s{i}" for i in range(4)]
    for column, values, options in (
        ("text", ["b", "a", "B", "a"], {}),
        ("text", ["WT", "KO", "WT", "KO"], {}),
        ("text", ["WT", "KO", "WT", "KO"], {"levels": {"text": ["WT", "KO"]}}),
        ("flag", [True, False, True, False], {}),
        ("flag", [True, False, True, False], {"levels": {"flag": [True, False]}}),
    ):
        samples_of = {"sample_id": ids, column: values}
        _, order = series_labels(Design(samples_of, "~ 1", **options), column)
        first = reference_level(samples_of, column, **options)
        assert order[0] == {"TRUE": "True", "FALSE": "False"}.get(first, first)
    _, order = series_labels(Design({"x": [2.5, 1.0, 2.5]}, "~ 1"), "x")
    assert order == ("1", "2.5")
    # Levels the design was given order the series, those without samples left out.
    _, order = series_labels(
        Design(
            {"g": ["KO", "WT", "het"]}, "~ 1", levels={"g": ["WT", "none", "het", "KO"]}
        ),
        "g",
    )
    assert order == ("WT", "het", "KO")
    with pytest.raises(ValueError, match="not among its levels"):
        series_labels(Design({"g": ["KO", "WT"]}, "~ 1", levels={"g": ["WT"]}), "g")
    with pytest.raises(ValueError, match="it is a numeric column"):
        series_labels(Design({"x": [1.0, 2.0]}, "~ 1", levels={"x": ["2", "1"]}), "x")


def test_a_categorical_by_column_keeps_its_categories_order() -> None:
    pd = pytest.importorskip("pandas")
    cube = stacked(
        [(simulated(13), list(range(15)), "WT"), (simulated(14), list(range(15)), "KO")]
    )
    frame = pd.DataFrame(
        {
            "sample_id": cube.samples["sample_id"].tolist(),
            "dose": cube.samples["dose"].tolist(),
            "series": pd.Categorical(
                cube.samples["series"].tolist(), categories=["WT", "KO"]
            ),
        }
    )
    assert Design(frame, "~ series").columns == ("(Intercept)", "seriesKO")
    result = run(cube, design=Design(frame, "~ 1"))
    assert list(dict.fromkeys(result.summary["series"].tolist())) == ["WT", "KO"]
    # The same series given levels in a Design of text: the same tables.
    other = run(
        cube, design=Design(cube.samples, "~ 1", levels={"series": ["WT", "KO"]})
    )
    np.testing.assert_allclose(
        result.table(None, "linear_trend_interaction")["t"],
        other.table(None, "linear_trend_interaction")["t"],
        rtol=1e-12,
    )
    # Sorted text puts KO first: the difference changes sign.
    plain = run(cube)
    assert list(dict.fromkeys(plain.summary["series"].tolist())) == ["KO", "WT"]
    np.testing.assert_allclose(
        result.table(None, "linear_trend_interaction")["log2_fold_change"],
        -np.asarray(plain.table(None, "linear_trend_interaction")["log2_fold_change"]),
        rtol=1e-9,
        atol=1e-12,
    )
    text = " ".join(repr(result).split())
    assert "interactions with series WT: calls at 5% FDR" in text


def test_labels_with_spaces_and_colons_name_columns_and_contrasts() -> None:
    cube = stacked(
        [
            (simulated(13), list(range(15)), "W T"),
            (simulated(14), list(range(15)), "K:O"),
        ]
    )
    result = run(cube, analysis=limma_voom)
    assert set(result.summary["series"].tolist()) == {"W T", "K:O"}
    names = result.fit(None).moderated.fit.coefficient_names
    assert "dose_0.1_series_W T" in names and "linear_trend_series_K:O" in names
    assert "linear_trend (W T - K:O)" not in names  # one contrast: the test's own name
    assert "linear_trend_interaction" in names
    curve = result.curve(None, ["gene_01"], series="K:O")
    assert len(curve) == 100


# The check of series crossed with dose.


def bulk(samples: dict[str, Any], cells: Any = None, genes: int = 30) -> Cube:
    rng = np.random.default_rng(7)
    n = len(samples["sample_id"])
    return Cube(
        {"counts": rng.poisson(50.0, (1, n, genes))},
        samples=samples,
        groups={"group_id": ["liver"]},
        features={"feature_id": [f"g{i}" for i in range(genes)]},
        n_cells=None if cells is None else np.asarray(cells).reshape(n, 1),
    )


def series_samples(series: dict[str, list[float]]) -> dict[str, Any]:
    samples: dict[str, list[Any]] = {"sample_id": [], "dose": [], "series": []}
    for label, doses in series.items():
        for i, dose in enumerate(doses):
            samples["sample_id"].append(f"{label}{i}")
            samples["dose"].append(dose)
            samples["series"].append(label)
    return samples


def test_the_check_gives_each_series_its_status() -> None:
    samples = series_samples(
        {
            "a": [0, 0, 1, 1, 10, 10],
            "b": [0, 1, 10],  # one sample per dose
            "c": [1, 1, 10, 10],  # no vehicle
        }
    )
    report = check_dose_design(
        bulk(samples), Design(samples, "~ 1"), dose=AXIS, by="series"
    )
    assert report.summary["series"].tolist() == ["a", "b", "c"]
    assert report.status(series="a") == "inferential"
    assert report.status(series="b") == "descriptive"
    assert report.status(series="c") == "refused"
    assert "no dose has a replicate" in report.summary["reason"][1]
    assert "no sample of dose 0" in report.summary["reason"][2]
    # The cells of each series are its own doses; the joint model's df, repeated.
    assert report.doses["series"].tolist() == ["a"] * 3 + ["b"] * 3 + ["c"] * 2
    assert len(set(report.summary["df_residual"].tolist())) == 1
    assert report.samples.columns[:3] == ("group_id", "sample_id", "series")
    text = " ".join(repr(report).split())
    assert "3 series of series (a, b and c)" in text
    assert "liver, series b: descriptive" in text
    assert report.settings["by"] == "series"


def test_an_animal_in_two_series_replicates_its_doses_jointly() -> None:
    # Each animal gives one sample per series, at one dose: alone, a series holds one
    # sample per animal, and the animal's random intercept is estimated from its two
    # series together.
    samples = {
        "sample_id": [f"s{i}" for i in range(16)],
        "dose": [0.0, 0.0, 1.0, 1.0, 10.0, 10.0, 30.0, 30.0] * 2,
        "series": ["day 1"] * 8 + ["day 2"] * 8,
        "animal": [f"m{i}" for i in range(8)] * 2,
    }
    design = Design(samples, "~ 1", random="(1 | animal)")
    report = check_dose_design(bulk(samples), design, dose=AXIS, by="series")
    assert report.summary["status"].tolist() == ["inferential", "inferential"]
    # The same series, each alone, cannot estimate the animal beside its doses.
    first = {key: values[:8] for key, values in samples.items()}
    alone = check_dose_design(
        bulk(first), Design(first, "~ 1", random="(1 | animal)"), dose=AXIS
    )
    assert alone.status() == "refused"


def with_cells(cube: Cube, cells: np.ndarray) -> Cube:
    """The cube with other cells per profile."""
    return Cube(
        {"counts": np.asarray(cube.layer("counts"))},
        samples=cube.samples,
        groups={"group_id": cube.groups["group_id"].tolist()},
        features={"feature_id": cube.features["feature_id"].tolist()},
        n_cells=cells,
    )


def test_series_comparing_different_doses_are_not_compared() -> None:
    cube = simulated(16)
    rows = list(range(15))
    other = stacked([(cube, rows, "a"), (cube, rows, "b")])
    # Series b loses its samples at 30 ug/kg.
    lost = np.asarray(other.n_cells).copy()
    lost[27:30] = 2
    result = run(with_cells(other, lost))
    record = result.provenance["interactions"][0]
    assert record["tests"] == {}
    reason = record["tests_not_run"]["spline_interaction"]
    assert "a, 0, 0.1, 1, 10 and 30 ug/kg; b, 0, 0.1, 1 and 10 ug/kg" in reason
    with pytest.raises(KeyError, match="compare different doses"):
        result.table(None, "spline_interaction")
    text = " ".join(repr(result).split())
    assert "interactions with series a: not run: the series compare different" in text


def test_a_series_not_tested_in_one_cell_type_runs_no_comparison() -> None:
    cube, _ = simulate_dose_series(
        [0.0, 0.1, 1.0, 10.0],
        replicates=3,
        cell_types=2,
        cells=100.0,
        n_genes=60,
        rng=17,
    )
    rows = list(range(12))
    both = stacked([(cube, rows, "a"), (cube, rows, "b")])
    cells = np.asarray(both.n_cells).copy()
    cells[12:15, 1] = 1  # series b loses its vehicle in the second cell type
    result = run(with_cells(both, cells))
    statuses = result.summary["status"].tolist()
    assert statuses == ["inferential", "inferential", "inferential", "refused"]
    first, second = result.provenance["interactions"]
    assert first["tests"] and not second["tests"]
    assert (
        "the series 'b' is not tested" in second["tests_not_run"]["spline_interaction"]
    )
    with pytest.raises(KeyError, match="series 'b' of 'cell_type_2' was not tested"):
        result.table("cell_type_2", "spline", series="b")
    # The fit of the second cell type holds series a.
    assert (
        "dose_0.1_series_a" in result.fit("cell_type_2").moderated.fit.coefficient_names
    )


def test_a_descriptive_series_runs_no_comparison() -> None:
    cube = simulated(18)
    rows = list(range(15))
    single = [0, 3, 6, 9, 12]  # one sample per dose
    result = run(stacked([(cube, rows, "a"), (cube, single, "b")]))
    assert result.summary["status"].tolist() == ["inferential", "descriptive"]
    (record,) = result.provenance["interactions"]
    assert not record["tests"]
    assert "not tested" in record["tests_not_run"]["dose_groups_interaction"]
    assert result.summary["tested"].tolist() == [True, False]


def test_a_cell_type_without_a_tested_series_has_no_fit() -> None:
    samples = series_samples({"a": [0, 1, 10], "b": [0, 1, 10]})
    result = dose_response(
        bulk(samples), Design(samples, "~ 1"), dose=AXIS, by="series"
    )
    assert result.summary["status"].tolist() == ["descriptive", "descriptive"]
    with pytest.raises(KeyError, match="was not tested in any series"):
        result.fit("liver")
    assert "interactions with series a: not run" in " ".join(repr(result).split())


# Refusals.


def test_by_is_refused_where_it_cannot_work() -> None:
    samples = series_samples({"a": [0, 0, 1, 1], "b": [0, 0, 1, 1]})
    cube, design = bulk(samples), Design(samples, "~ 1")

    def check(error: type[Exception], message: str, **arguments: Any) -> None:
        options = {"by": "series"} | arguments
        with pytest.raises(error, match=re.escape(message)):
            check_dose_design(cube, options.pop("design", design), dose=AXIS, **options)

    check(TypeError, "by must name a column of the design's samples (str)", by=3)
    check(ValueError, "by names 'missing', which is not a column", by="missing")
    check(ValueError, "by names the dose column, 'dose'", by="dose")
    check(ValueError, "rules lists ETAP's design minimums", rules="etap_2024")
    check(
        ValueError,
        "the design uses 'series', the column of the series",
        design=Design(samples, "~ series"),
    )
    check(
        ValueError,
        "the design uses 'series', the column of the series",
        design=Design(samples, "~ 1", random="(1 | series)"),
    )
    one = dict(samples) | {"one": ["x"] * 8}
    check(ValueError, "holds one series, 'x'", by="one", design=Design(one, "~ 1"))
    dates = np.array(["2026-01-01", "2026-02-01"] * 4, dtype="datetime64[D]")
    dated = dict(samples) | {"dated": dates}
    check(
        TypeError,
        "must hold numbers, True and False, or text",
        by="dated",
        design=Design(dated, "~ 1"),
    )
    alike = dict(samples) | {"alike": [1.0, 1.0 + 1e-14] * 4}
    check(
        ValueError,
        "several values written '1'",
        by="alike",
        design=Design(alike, "~ 1"),
    )
    quoted = dict(samples) | {"quoted": ["a`b", "c"] * 4}
    check(ValueError, "holds no backtick", by="quoted", design=Design(quoted, "~ 1"))
    missing = dict(samples) | {"gap": ["a", None] * 4}
    check(
        ValueError, "is missing for sample(s)", by="gap", design=Design(missing, "~ 1")
    )
    infinite = dict(samples) | {"inf": [1.0, np.inf] * 4}
    check(
        ValueError, "holds an infinite value", by="inf", design=Design(infinite, "~ 1")
    )


def test_a_run_with_by_refuses_what_reads_one_series() -> None:
    samples = series_samples({"a": [0, 0, 1, 1], "b": [0, 0, 1, 1]})
    cube, design = bulk(samples), Design(samples, "~ 1")
    with pytest.raises(
        ValueError,
        match=re.escape("with by, dose_response does not take models, bmr and rules"),
    ):
        dose_response(
            cube,
            design,
            dose=AXIS,
            by="series",
            models="epa",
            bmr=[],
            rules="ntp_2018",
        )
    with pytest.raises(TypeError, match=r"by must name a column .*\(str\), got int"):
        dose_response(cube, design, dose=AXIS, by=3)
    with pytest.raises(ValueError, match="does not take variance") as refused:
        dose_response(cube, design, dose=AXIS, by="series", variance="weighted")
    # The message lists what a run with by takes, and the route to one series;
    # defaults given again are taken.
    message = str(refused.value)
    assert "takes tests, direction, spline_df, candidates, gate, analysis" in message
    assert "min_cells, min_counts and rng and the analysis's options" in message
    assert "Design(samples.filter(samples['series'] == series), '~ 1')" in message
    found = dose_response(
        cube, design, dose=AXIS, by="series", variance="constant", models=None
    )
    assert found.settings["by"] == "series"


def test_series_is_asked_for_with_by_and_refused_without() -> None:
    result = run(
        stacked(
            [
                (simulated(13), list(range(15)), "a"),
                (simulated(14), list(range(15)), "b"),
            ]
        )
    )
    with pytest.raises(
        ValueError, match="name the series with series=, one of 'a' and 'b'"
    ):
        result.table(None, "spline")
    with pytest.raises(KeyError, match="no series 'c' of 'series'"):
        result.table(None, "spline", series="c")
    with pytest.raises(TypeError, match="series must name a series"):
        result.table(None, "spline", series=["a"])
    with pytest.raises(ValueError, match="takes no series"):
        result.table(None, "spline_interaction", series="a")
    with pytest.raises(ValueError, match="name the series with series="):
        result.design_report.status()
    plain = dose_response(
        simulated(13), Design(simulated(13).samples, "~ 1"), dose=AXIS
    )
    for call in (
        lambda: plain.table(None, "spline", series="a"),
        lambda: plain.curve(None, ["gene_01"], series="a"),
        lambda: plain.lowest_effective_doses(series="a"),
        lambda: plain.design_report.status(series="a"),
    ):
        with pytest.raises(ValueError, match="ran without; leave series out"):
            call()


@functools.cache
def crossed_result() -> Any:
    return run(
        stacked(
            [
                (simulated(13), list(range(15)), "a"),
                (simulated(14), list(range(15)), "b"),
            ]
        ),
        analysis=limma_voom,
    )


def test_steps_that_read_one_series_refuse_a_result_with_by(tmp_path: Path) -> None:
    # Each refusal names the step called, and what a run on one series gives.
    result = crossed_result()
    for name, call, instead in (
        (
            "permutation_check",
            lambda: permutation_check(result, n_permutations=2),
            "and check that result",
        ),
        (
            "compare_potency",
            lambda: compare_potency(
                result, ["cell_type_1", "cell_type_1"], genes="gene_01"
            ),
            "compares the EC50s of two cell types of one series",
        ),
        (
            "points_of_departure",
            lambda: points_of_departure(result),
            "read the points of departure of that result",
        ),
        ("record", lambda: result.record(), "for the records of that series"),
        ("methods_text", lambda: result.methods_text(), "for the records"),
        (
            "write_dose_response_records",
            lambda: write_dose_response_records(result, tmp_path / "records"),
            "for the records",
        ),
    ):
        with pytest.raises(ValueError) as refused:
            call()
        message = str(refused.value)
        assert message.startswith(f"{name} reads the result of one dose series")
        assert instead in message
    with pytest.raises(KeyError, match="no curves were fitted"):
        result.curve_fits()


def test_a_result_with_by_keys_every_table_by_its_series() -> None:
    result = crossed_result()
    assert {len(key) for key in result.tables} == {3}
    assert ("cell_type_1", "spline_interaction", None) in result.tables
    assert ("cell_type_1", "gate", "b") in result.tables
    assert result.summary.columns[:3] == ("group_id", "series", "status")
    assert result.groups == ("cell_type_1",)
    assert result.settings["by"] == "series"
    text = " ".join(repr(result).split())
    assert "2 series of series, a and b" in text
    assert "cell_type_1, series a: 5 dose groups" in text
    assert (
        "cell_type_1, interactions with series a: calls at 5% FDR: spline_interaction"
        in text
    )
    with pytest.raises(TypeError, match="every table of a result with by"):
        type(result)(
            result.summary,
            {
                **result.tables,
                ("cell_type_1", "spline"): result.table(None, "spline", "a"),
            },
            {},
            result.design_report,
            result.provenance,
        )


def test_a_result_of_one_series_keeps_its_shape() -> None:
    result = dose_response(
        simulated(13), Design(simulated(13).samples, "~ 1"), dose=AXIS
    )
    assert result.settings["by"] is None
    assert {len(key) for key in result.tables} == {2}
    assert "interactions" not in result.provenance
    assert all("series" not in entry for entry in result.provenance["groups"])
    assert "series" not in result.summary.columns


def test_the_figure_draws_a_series_and_names_it() -> None:
    pytest.importorskip("matplotlib")
    from cytepool.plotting import plot_dose_response

    result = crossed_result()
    ax = plot_dose_response(result, genes=["gene_01"], series="a")
    ax = plot_dose_response(result, genes=["gene_01"], series="b", ax=ax)
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == ["gene_01, series a", "gene_01, series b"]
    # The second series takes the next hue, in its curve, band, points and entry.
    curves = [line.get_color() for line in ax.get_lines() if line.get_gid() == "curve"]
    bands = [
        tuple(item.get_facecolor()[0][:3])
        for item in ax.collections
        if item.get_gid() == "band"
    ]
    entries = [handle.get_color() for handle in ax.get_legend().legend_handles]
    assert len(set(curves)) == 2 and len(set(bands)) == 2
    assert entries == curves
    with pytest.raises(ValueError, match="name the series with series="):
        plot_dose_response(result, genes=["gene_01"])
    genes = result.table(None, "spline", series="a")["feature_id"].tolist()
    ax = plot_dose_response(result, genes=genes[:5], series="a")
    with pytest.raises(ValueError, match="already has 5 curves in its legend"):
        plot_dose_response(result, genes=genes[:4], series="b", ax=ax)


def test_one_sided_tests_stay_two_sided_between_series() -> None:
    cube = stacked(
        [(simulated(13), list(range(15)), "a"), (simulated(14), list(range(15)), "b")]
    )
    both = run(cube, tests=["linear_trend"])
    up = run(
        cube, tests=["linear_trend"], direction="up", gate={"test": "dunnett"}, rng=1
    )
    for label in ("a", "b"):
        t = np.asarray(both.table(None, "linear_trend", series=label)["t"])
        p = np.asarray(both.table(None, "linear_trend", series=label)["p_value"])
        one = np.asarray(up.table(None, "linear_trend", series=label)["p_value"])
        np.testing.assert_allclose(one, np.where(t >= 0, p / 2, 1 - p / 2), rtol=1e-12)
    np.testing.assert_allclose(
        up.table(None, "linear_trend_interaction")["p_value"],
        both.table(None, "linear_trend_interaction")["p_value"],
        rtol=1e-12,
    )


def test_a_fit_that_stops_leaves_every_series_untested() -> None:
    # Every gene filtered out: the cell type's one fit stops, and each series and
    # their comparison carry the analysis's reason.
    cube = stacked(
        [(simulated(13), list(range(15)), "a"), (simulated(14), list(range(15)), "b")]
    )
    result = run(cube, expression_filter={"min_count": 1e9, "min_total_count": 1e12})
    assert result.summary["tested"].tolist() == [False, False]
    assert result.summary["status"].tolist() == ["inferential", "inferential"]
    assert "no feature passed the expression filter" in result.summary["reason"][0]
    (record,) = result.provenance["interactions"]
    assert not record["tests"]
    assert set(record["tests_not_run"]) == {test + "_interaction" for test in TESTS}
    assert "no feature passed" in record["tests_not_run"]["spline_interaction"]
    assert result.tables == {}
    with pytest.raises(KeyError, match="was not tested in any series"):
        result.fit()


# The chapter's examples.

CHAPTER = (
    Path(__file__).resolve().parents[1] / "docs/source/statistics/dose_response.md"
)


def chapter_example(label: str) -> tuple[str, dict[str, Any]]:
    """A section of the chapter, and the namespace its one example leaves."""
    import cytepool

    section = CHAPTER.read_text().split(f"({label})=")[1].split("\n(")[0]
    (block,) = re.findall(r"```python\n(.*?)```", section, re.S)
    namespace: dict[str, Any] = {"cp": cytepool}
    exec(block.replace("print(result)\n", ""), namespace)  # noqa: S102
    return section, namespace


def test_the_chapter_example_of_series_runs() -> None:
    section, namespace = chapter_example("dose-crossed-factors")
    result = namespace["result"]
    assert repr(result) in section
    later, differences = namespace["later"], namespace["differences"]
    assert int(np.count_nonzero(later["adjusted_p_value"] <= 0.05)) == 55
    assert int(np.count_nonzero(differences["adjusted_p_value"] <= 0.05)) == 0
    assert "Each day passes about 50 genes" in section


def test_the_chapter_example_of_allele_copies_runs() -> None:
    section, namespace = chapter_example("dose-allele-copies")
    result = namespace["result"]
    assert repr(result) in section
    assert len(namespace["per_copy"]) == 507
    assert result.dose.metric == "copies"


def test_tests_a_series_does_not_run_say_why() -> None:
    # Series b keeps the vehicle and two doses in this cell type: its spline of 2
    # columns cannot be estimated there, so neither its spline nor its gate runs, and
    # the series compare different doses.
    cube = simulated(19)
    rows = list(range(15))
    both = stacked([(cube, rows, "a"), (cube, rows, "b")])
    cells = np.asarray(both.n_cells).copy()
    cells[[24, 25, 26, 27, 28, 29]] = 2  # b's samples at 10 and 30 ug/kg
    result = run(with_cells(both, cells))
    with pytest.raises(
        KeyError, match="'spline' was not run in 'cell_type_1', series 'b'"
    ):
        result.table(None, "spline", series="b")
    with pytest.raises(
        KeyError, match="the gate was not run in 'cell_type_1', series 'b'"
    ):
        result.table(None, "gate", series="b")
    with pytest.raises(KeyError, match="the gate was not run"):
        result.lowest_effective_doses(series="b")
    assert result.table(None, "gate", series="a")["passes_gate"].any()
    # A curve of a named model takes the series too, and there are none here.
    with pytest.raises(KeyError, match="no series 'c'"):
        result.curve(None, ["gene_01"], model="hill", series="c")
    with pytest.raises(KeyError, match="no curves were fitted"):
        result.curve(None, ["gene_01"], model="hill", series="a")


def test_a_test_whose_question_another_asks_is_compared_by_that_one() -> None:
    # Two treated doses: the spline of one column asks the dose groups' question, so
    # dose_groups runs in neither series, nor in their comparison.
    cube, _ = simulate_dose_series(
        [0.0, 1.0, 10.0], replicates=3, cell_types=1, cells=100.0, n_genes=60, rng=20
    )
    rows = list(range(9))
    result = run(
        stacked([(cube, rows, "a"), (cube, rows, "b")]),
        tests=None,
        spline_df=None,
    )
    record = result.provenance["interactions"][0]
    assert set(record["tests"]) == {"spline_interaction", "linear_trend_interaction"}
    assert (
        "same hypothesis as spline"
        in record["tests_not_run"]["dose_groups_interaction"]
    )
    text = " ".join(repr(result).split())
    assert "not run: dose_groups_interaction" in text
    with pytest.raises(KeyError, match="'dose_groups_interaction' was not run"):
        result.table(None, "dose_groups_interaction")


def test_a_run_with_by_refuses_scores() -> None:
    from types import MappingProxyType

    from cytepool import GeneSets, PathwayScores

    doses = np.repeat([0.0, 1.0, 10.0], 4)
    ids = [f"s{i}" for i in range(doses.size)]
    series = ["a", "b"] * (doses.size // 2)
    scores = PathwayScores(
        np.random.default_rng(3).normal(size=(doses.size, 2)),
        Table({"profile_id": ids, "sample_id": ids, "dose": doses, "series": series}),
        GeneSets({name: [f"{name}_g{i}" for i in range(10)] for name in ("x", "y")}),
        "gsva",
        MappingProxyType({}),
    )
    design = Design({"sample_id": ids, "dose": doses, "series": series}, "~ 1")
    with pytest.raises(ValueError, match="dose_response does not take scores"):
        dose_response(scores, design, dose=AXIS, by="series")


# Each series' own tables, on two series of different data, where reading another
# series' indicators or tables gives other numbers.


@functools.cache
def two_series(**options: Any) -> Any:
    return run(
        stacked(
            [
                (simulated(13), list(range(15)), "a"),
                (simulated(14), list(range(15)), "b"),
            ]
        ),
        **options,
    )


def test_each_series_dunnett_reads_its_own_doses() -> None:
    # Dunnett's t of each gene is the moderated t, in the same series, of the dose
    # its contrast names, whatever the Monte Carlo draws of its p-value.
    result = two_series(tests=("spline", "dunnett"), rng=3)
    for label in ("a", "b"):
        dunnett = result.table(None, "dunnett", series=label)
        each = result.table(None, "each_dose", series=label)
        t_of = {
            (gene, dose): t
            for gene, dose, t in zip(
                each["feature_id"].tolist(),
                each["dose"].tolist(),
                each["t"].tolist(),
                strict=True,
            )
        }
        expected = [
            t_of[(gene, float(contrast.split(" - ")[0]))]
            for gene, contrast in zip(
                dunnett["feature_id"].tolist(),
                dunnett["contrast"].tolist(),
                strict=True,
            )
        ]
        np.testing.assert_allclose(dunnett["t"], expected, rtol=1e-12, atol=1e-12)
    a = np.asarray(result.table(None, "dunnett", series="a")["t"])
    b = np.asarray(result.table(None, "dunnett", series="b")["t"])
    assert np.max(np.abs(a - b)) > 1.0


def test_each_series_lowest_effective_doses_read_its_own_tables() -> None:
    from cytepool.stats.multiple_contrasts import stage_wise_adjusted_p_values

    result = two_series()
    found = {}
    for label in ("a", "b"):
        gate = result.table(None, "gate", series=label)
        each = result.table(None, "each_dose", series=label)
        doses = np.unique(np.asarray(each["dose"]))
        per_dose = np.asarray(each["p_value"]).reshape(doses.size, -1).T
        adjusted = stage_wise_adjusted_p_values(
            np.asarray(gate["p_value"]), per_dose, alpha=0.05, method="holm"
        )
        called = adjusted <= 0.05
        expected = np.where(
            called.any(axis=1), doses[np.argmax(called, axis=1)], np.nan
        )
        found[label] = np.asarray(
            result.lowest_effective_doses(series=label)["lowest_effective_dose"]
        )
        np.testing.assert_array_equal(found[label], expected)
    assert not np.array_equal(found["a"], found["b"], equal_nan=True)


def test_each_series_records_its_f_tests_numerator_df() -> None:
    result = two_series()
    for entry in result.provenance["groups"]:
        assert entry["f_test_df1"] == {
            "spline": 3,
            "nonlinearity": 1,
            "linear_trend": 1,
            "average_change": 1,
            "dose_groups": 4,
        }
    (record,) = result.provenance["interactions"]
    assert record["f_test_df1"] == {
        "spline_interaction": 3,
        "nonlinearity_interaction": 1,
        "linear_trend_interaction": 1,
        "average_change_interaction": 1,
        "dose_groups_interaction": 4,
    }


def test_a_run_with_by_takes_a_batch() -> None:
    cube = stacked(
        [(simulated(13), list(range(15)), "a"), (simulated(14), list(range(15)), "b")]
    )
    samples = cube.samples.with_columns({"batch": ["p", "q", "r"] * 10})
    result = run(cube, design=Design(samples, "~ 1"), batch="batch")
    assert result.settings["batch"] == "batch"
    assert result.summary["status"].tolist() == ["inferential", "inferential"]


def test_series_comparing_as_many_but_other_doses_are_not_compared() -> None:
    # Each series compares the vehicle and three doses, but a lacks 30 ug/kg and b
    # lacks 10 ug/kg: the same count, other doses.
    cube = stacked(
        [(simulated(16), list(range(15)), "a"), (simulated(21), list(range(15)), "b")]
    )
    cells = np.asarray(cube.n_cells).copy()
    cells[12:15] = 2  # a's samples at 30 ug/kg
    cells[24:27] = 2  # b's samples at 10 ug/kg
    result = run(with_cells(cube, cells))
    (record,) = result.provenance["interactions"]
    assert record["tests"] == {}
    reason = record["tests_not_run"]["spline_interaction"]
    assert "a, 0, 0.1, 1 and 10 ug/kg; b, 0, 0.1, 1 and 30 ug/kg" in reason
    assert "leave the doses that a series lacks out of the design's samples" in reason


def test_allele_copies_crossed_with_a_background_compare_the_dominance() -> None:
    # 0, 1 and 2 copies x 4 in two backgrounds, on the copies' linear axis with the
    # vehicle on it: the interaction of the dominance test is one column of the
    # spline, the column after the first, where the vehicle is on the axis.
    def copies_of(seed: int) -> Cube:
        cube, _ = simulate_dose_series(
            [0.0, 1.0, 2.0],
            replicates=4,
            cell_types=1,
            cells=100.0,
            n_genes=80,
            rng=seed,
        )
        return cube

    cube = stacked(
        [
            (copies_of(30), list(range(12)), "B6"),
            (copies_of(31), list(range(12)), "DBA"),
        ]
    )
    samples = cube.samples.with_columns({"copies": cube.samples["dose"]})
    result = dose_response(
        cube,
        Design(samples, "~ 1"),
        dose=COPIES,
        by="series",
        tests=["spline", "nonlinearity", "linear_trend"],
        spline_df=2,
        analysis=limma_trend,
    )
    (record,) = result.provenance["interactions"]
    assert record["f_test_df1"] == {
        "spline_interaction": 2,
        "nonlinearity_interaction": 1,
        "linear_trend_interaction": 1,
    }
    # Equal replicates: each difference is the difference of the two series' own
    # coefficients.
    moderated = result.fit(None).moderated.fit
    names = list(moderated.coefficient_names)
    beta = np.asarray(moderated.coefficients)
    for row, own in (
        ("spline_copies_s2 (DBA - B6)", "spline_copies_s2_series_{}"),
        ("linear_trend_interaction", "linear_trend_series_{}"),
    ):
        np.testing.assert_allclose(
            beta[:, names.index(row)],
            beta[:, names.index(own.format("DBA"))]
            - beta[:, names.index(own.format("B6"))],
            rtol=1e-9,
            atol=1e-12,
        )


def test_two_drugs_at_doses_of_their_own_fit_the_spline_each_can() -> None:
    # Drug A at 0, 1 and 10 and drug B at 0, 3 and 30 ug/kg: four doses on the axis
    # over both drugs, two in each. The default spline follows the drug with the
    # fewest, one column, which each drug fits as it does alone.
    def drug(doses: list[float], seed: int) -> Cube:
        cube, _ = simulate_dose_series(
            doses, replicates=3, cell_types=1, cells=100.0, n_genes=200, rng=seed
        )
        return cube

    a, b = drug([0.0, 1.0, 10.0], 301), drug([0.0, 3.0, 30.0], 302)
    both = stacked([(a, list(range(9)), "A"), (b, list(range(9)), "B")])
    result = dose_response(
        both, Design(both.samples, "~ 1"), dose=AXIS, by="series", analysis=limma_trend
    )
    # The spline test's numerator df: the treated column and the spline's one column,
    # as each drug alone has them.
    for label, part in (("A", a), ("B", b)):
        entry = next(e for e in result.provenance["groups"] if e["series"] == label)
        assert "spline" in entry["tests"] and entry["f_test_df1"]["spline"] == 2
        alone = dose_response(
            part, Design(part.samples, "~ 1"), dose=AXIS, analysis=limma_trend
        )
        assert alone.provenance["groups"][0]["f_test_df1"]["spline"] == 2
        assert result.table(None, "gate", series=label)["passes_gate"].any()


def test_a_by_column_named_after_a_summary_column_stays_apart() -> None:
    # The series sit in the column series, so a by column named after a column of
    # the summary, such as tested, keeps both.
    cube = stacked(
        [(simulated(13), list(range(15)), "a"), (simulated(14), list(range(15)), "b")]
    )
    samples = cube.samples.with_columns({"tested": cube.samples["series"]})
    result = run(cube, design=Design(samples, "~ 1"), by="tested")
    assert result.summary["series"].tolist() == ["a", "b"]
    assert result.summary["tested"].tolist() == [True, True]
    assert len(result.table(None, "spline", series="a")) > 0
    assert "2 series of tested, a and b" in " ".join(repr(result).split())


# The check's rules of each series, with two series.


def layout(series: dict[str, list[tuple[float, str]]]) -> dict[str, list[Any]]:
    """Samples of each series as (dose, batch) pairs."""
    samples: dict[str, list[Any]] = {
        "sample_id": [],
        "dose": [],
        "series": [],
        "batch": [],
    }
    for label, rows in series.items():
        for i, (dose, batch) in enumerate(rows):
            samples["sample_id"].append(f"{label}{i}")
            samples["dose"].append(float(dose))
            samples["series"].append(label)
            samples["batch"].append(batch)
    return samples


def test_a_batch_confounded_in_one_series_leaves_the_other_inferential() -> None:
    # A fixed batch: b's top dose sits in a batch of its own; a is balanced.
    samples = layout(
        {
            "a": [(0, "p"), (0, "q"), (1, "p"), (1, "q"), (10, "p"), (10, "q")],
            "b": [(0, "p"), (0, "q"), (1, "p"), (1, "q"), (10, "z"), (10, "z")],
        }
    )
    report = check_dose_design(
        bulk(samples), Design(samples, "~ 1"), dose=AXIS, by="series", batch="batch"
    )
    assert report.summary["status"].tolist() == ["inferential", "descriptive"]
    assert "the difference of 10 ug/kg from the vehicle" in report.summary["reason"][1]
    assert report.doses["confounded_with_batch"].tolist() == [False] * 5 + [True]


def test_a_random_batch_intercept_needs_each_series_own_vehicle_to_span_batches() -> (
    None
):
    # a's vehicle spans two batches, b's one; b's top dose spans two batches of its
    # own.
    samples = layout(
        {
            "a": [(0, "p"), (0, "p"), (0, "q"), (0, "q")]
            + [(1, "p"), (1, "q")] * 2
            + [(10, "p"), (10, "q")] * 2,
            "b": [(0, "p")] * 4
            + [(1, "p")] * 4
            + [(10, "r"), (10, "r"), (10, "s"), (10, "s")],
        }
    )
    design = Design(samples, "~ 1", random="(1 | batch)")
    report = check_dose_design(
        bulk(samples), design, dose=AXIS, by="series", batch="batch"
    )
    assert report.summary["status"].tolist() == ["inferential", "descriptive"]


def test_a_series_aliased_with_a_design_term_names_its_own_relations() -> None:
    samples = layout(
        {
            s: [(0, "p"), (0, "p"), (1, "p"), (1, "p"), (10, "p"), (10, "p")]
            for s in "ab"
        }
    )
    samples["cov"] = [
        1.0 if s == "b" and d > 0 else 0.0
        for s, d in zip(samples["series"], samples["dose"], strict=True)
    ]
    report = check_dose_design(
        bulk(samples), Design(samples, "~ cov"), dose=AXIS, by="series"
    )
    assert report.summary["status"].tolist() == ["inferential", "refused"]
    assert (
        "dose 10 ug/kg, series b = cov - dose 1 ug/kg, series b"
        in report.summary["reason"][1]
    )


def test_the_summary_counts_each_series_own_dose_groups() -> None:
    samples = layout(
        {
            "a": [(0, "p"), (0, "p"), (1, "p"), (1, "p"), (10, "p"), (10, "p")],
            "b": [(d, "p") for d in (0, 0, 1, 1, 10, 10, 30, 30)],
        }
    )
    report = check_dose_design(
        bulk(samples), Design(samples, "~ 1"), dose=AXIS, by="series"
    )
    assert report.summary["n_dose_groups"].tolist() == [3, 4]
    assert report.summary["n_dose_groups_estimable"].tolist() == [2, 3]
    assert report.summary["n_samples_used"].tolist() == [6, 8]
    assert "3 doses from 0 to 30 ug/kg" not in repr(report)
    assert "4 doses from 0 to 30 ug/kg, 2 series of series" in " ".join(
        repr(report).split()
    )


def test_a_series_without_its_own_vehicle_or_doses_is_refused_as_such() -> None:
    samples = series_samples({"a": [0, 0, 1, 1], "b": [1, 1, 10, 10], "c": [0, 0, 0]})
    report = check_dose_design(
        bulk(samples), Design(samples, "~ 1"), dose=AXIS, by="series"
    )
    assert report.summary["status"].tolist() == ["inferential", "refused", "refused"]
    reasons = report.summary["reason"].tolist()
    assert reasons[1].startswith(
        "series b of series has no sample of dose 0, a vehicle of its own"
    )
    assert reasons[2] == "series c of series has no treated sample, only the vehicle"


# Reading a result with by: names, series and the steps that read one series.


def test_table_names_are_checked_before_the_series() -> None:
    result = two_series(tests=("spline", "linear_trend"))
    with pytest.raises(
        KeyError, match=r"no table 'spline_interactions'.*did you mean 'spline_inter"
    ):
        result.table(None, "spline_interactions")
    for name in ("average_change_interaction", "williams_interaction"):
        with pytest.raises(KeyError, match=f"no table '{name}'; the tables are"):
            result.table(None, name)
    plain = dose_response(
        simulated(13), Design(simulated(13).samples, "~ 1"), dose=AXIS
    )
    with pytest.raises(KeyError, match="no table 'spline_interaction'"):
        plain.table(None, "spline_interaction")


def test_curves_of_a_run_with_by_point_to_one_series() -> None:
    result = crossed_result()
    for call in (
        lambda: result.curve_fits(),
        lambda: result.ec50s(),
        lambda: result.curve(None, ["gene_01"], model="hill", series="a"),
        lambda: result.target_doses(change=1.0),
    ):
        with pytest.raises(KeyError, match="a run with by='series' fits none; run"):
            call()
    with pytest.raises(KeyError, match="a run with by='series' computes none"):
        result.benchmark_doses()
