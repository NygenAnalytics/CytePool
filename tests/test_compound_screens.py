"""Tests for compound screens: dose_response with ``by`` and ``shared_vehicle``, the
design check of series that share one vehicle, and compound_summary.

Independent references: limma's tests on the dense design and DoseFinding's MCP
step, saved by ``validation/compound_screens.py`` in ``tests/data/compound_screens``;
``limma_voom`` on the dense model of the dose groups with the same contrasts, whose
per-gene fit the swept fit replaces; ``dose_response`` on one compound's samples and
the vehicle's, the path of one series; the rule of R's ``qr()`` with each indicator
placed last; and values by hand.
"""

import functools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cytepool import (
    Cube,
    Design,
    DoseAxis,
    check_dose_design,
    dose_response,
    from_bulk,
    limma_trend,
    limma_voom,
    permutation_check,
    points_of_departure,
    read_cube,
    write_cube,
)
from cytepool._doses import dose_group_column
from cytepool._linear_algebra import column_space
from cytepool.design.formula import quote_name
from cytepool.dose_designs import _outside_span
from cytepool.dose_responses import DoseResponseResult, _dose_group_model
from cytepool.table import Table

DATA = Path(__file__).parent / "data" / "compound_screens"
AXIS = DoseAxis("dose", unit="uM", metric="nominal")
DOSES = (0.01, 0.1, 1.0, 10.0)
EXACT = 1e-10
F_TESTS = ("spline", "nonlinearity", "dose_groups")


def wells_of(
    rng: np.random.Generator, plates: int, compounds: list[str]
) -> list[tuple[str, float, int]]:
    """Two vehicle wells per plate; each compound's dose in a rep1 well on the first
    half of the plates and a rep2 well on the second, as sci-Plex lays them out."""
    wells = [("vehicle", 0.0, p) for p in range(plates) for _ in range(2)]
    half = plates // 2
    for name in compounds:
        first, second = rng.integers(0, half, 2), half + rng.integers(0, half, 2)
        for k, dose in enumerate(DOSES):
            wells.append((name, dose, int(first[k // 2])))
            wells.append((name, dose, int(second[(k + 1) % 2])))
    return wells


def screen_cube(
    seed: int = 7,
    plates: int = 6,
    compounds: list[str] | None = None,
    genes: int = 150,
    responders: tuple[int, ...] = (0, 1),
    wells: list[tuple[str, float, int]] | None = None,
    few_cells: tuple[int, ...] = (),
) -> Cube:
    """A screen of one line: negative binomial counts around gene means, plate effects
    of SD 0.2 log2, Hill-like rises in 25 genes of the responding compounds, and
    wells of ``few_cells`` that min_cells drops."""
    rng = np.random.default_rng(seed)
    names = compounds or [f"C{c}" for c in range(5)]
    layout = wells or wells_of(rng, plates, names)
    n = len(layout)
    base = np.exp(rng.normal(3.0, 1.2, size=genes))
    n_plates = max(w[2] for w in layout) + 1
    plate_effect = rng.normal(0.0, 0.2, size=(n_plates, genes))
    log2_change = plate_effect[[w[2] for w in layout]]
    for c in responders:
        rows = np.array([w[0] == names[c] for w in layout])
        dose = np.array([w[1] for w in layout])[rows]
        log2_change[np.ix_(rows, np.arange(25))] += (
            2.0 * dose[:, None] / (dose[:, None] + 0.3)
        )
    mu = base[None, :] * np.exp2(log2_change) * rng.uniform(0.7, 1.4, size=(n, 1))
    counts = rng.negative_binomial(20, 20 / (20 + mu)).astype(np.int64)
    cells = rng.integers(40, 160, size=(n, 1))
    cells[list(few_cells), 0] = 3
    return Cube(
        {"counts": counts[None]},
        samples={
            "sample_id": [f"w{i:03d}" for i in range(n)],
            "compound": [w[0] for w in layout],
            "dose": np.array([w[1] for w in layout]),
            "plate": [f"P{w[2]:02d}" for w in layout],
        },
        groups={"group_id": ["A549"]},
        features={"feature_id": [f"g{j:03d}" for j in range(genes)]},
        n_cells=cells,
    )


def run(cube: Cube, formula: str = "~ plate", **options: Any) -> DoseResponseResult:
    return dose_response(
        cube,
        Design(cube.samples, formula),
        dose=AXIS,
        by="compound",
        shared_vehicle="vehicle",
        **options,
    )


@functools.cache
def small() -> tuple[Cube, DoseResponseResult]:
    cube = screen_cube()
    return cube, run(cube, tests=[*F_TESTS, "linear_trend", "average_change"], rng=3)


def entry_of(result: DoseResponseResult, group: str, series: str) -> dict[str, Any]:
    return next(
        e
        for e in result.provenance["groups"]
        if e["group_id"] == group and e["series"] == series
    )


def dense_reference(
    result: DoseResponseResult,
    cube: Cube,
    compounds: list[str],
    analysis: Any = limma_voom,
    **options: Any,
) -> Any:
    """limma_voom (or limma_trend) on the dense model of every compound's dose
    groups, with the named compounds' contrasts as the screen records them."""
    design = result.design
    assert design is not None
    model = _dose_group_model(
        design,
        AXIS,
        np.unique(result.design_report.doses["dose"]),
        "compound",
        "vehicle",
    )
    columns = list(model.columns)
    contrasts, f_tests = {}, {}
    for compound in compounds:
        entry = entry_of(result, "A549", compound)
        suffix = f"_compound_{compound}"
        indicators = [
            quote_name(dose_group_column("dose", dose) + suffix)
            for dose in entry["doses"][1:]
        ]
        for name, weights in entry["contrasts"].items():
            vector = np.zeros(len(columns))
            vector[[columns.index(i) for i in indicators]] = weights
            contrasts[name] = vector
        f_tests |= {
            test + suffix: members
            for test, members in entry["tests"].items()
            if test in F_TESTS
        }
    return analysis(
        cube, model, contrasts=contrasts, f_tests=f_tests, min_cells=10, **options
    )


def relative(ours: Any, reference: Any) -> float:
    a = np.asarray(ours, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    # Equal values, infinite degrees of freedom among them, differ by nothing.
    keep = ~np.isnan(b) & (a != b)
    if not keep.any():
        return 0.0
    return float(np.max(np.abs(a[keep] - b[keep]) / np.maximum(1.0, np.abs(b[keep]))))


def p_relative(ours: Any, reference: Any) -> float:
    """The largest difference of p-values relative to p x max(1, |log p|), so that
    p-values far below 1e-10 are compared too."""
    a = np.asarray(ours, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    keep = ~np.isnan(b) & (a != b)
    if not keep.any():
        return 0.0
    a, b = a[keep], b[keep]
    scale = np.where(
        b > 0, b * np.maximum(1.0, np.abs(np.log(np.maximum(b, 1e-300)))), 1.0
    )
    return float(np.max(np.abs(a - b) / scale))


def assert_tables_match(
    result: DoseResponseResult, reference: Any, compounds: list[str]
) -> None:
    """Each compound's tests and doses equal the dense fit's tables."""
    for compound in compounds:
        suffix = f"_compound_{compound}"
        entry = entry_of(result, "A549", compound)
        for test in entry["tests"]:
            ours = result.table("A549", test, series=compound)
            theirs = reference.table("A549", test + suffix)
            columns = (
                ("f_statistic", "df", "p_value", "adjusted_p_value")
                if test in F_TESTS
                else ("log2_fold_change", "standard_error", "t", "p_value", "log_odds")
            )
            for column in columns:
                assert relative(ours[column], theirs[column]) < EXACT, (
                    compound,
                    test,
                    column,
                )
        each = result.table("A549", "each_dose", series=compound)
        for k, dose in enumerate(entry["doses"][1:]):
            name = quote_name(dose_group_column("dose", dose) + suffix)
            theirs = reference.table("A549", name.strip("`"))
            rows = np.asarray(each["dose"]) == dose
            for column in ("log2_fold_change", "t", "p_value", "adjusted_p_value"):
                assert relative(np.asarray(each[column])[rows], theirs[column]) < EXACT


# Against R: the fixtures of validation/compound_screens.py.

TESTS = ("spline", "nonlinearity", "linear_trend", "average_change", "dose_groups")
ONE_CONTRAST = ("linear_trend", "average_change")


@functools.cache
def fixture() -> dict[str, Any]:
    reference: dict[str, Any] = json.loads((DATA / "r_screen.json").read_text())
    return reference


def fixture_cube(name: str) -> Cube:
    with np.load(DATA / f"{name}_inputs.npz") as arrays:
        groups = arrays["groups"].tolist()
        counts = np.stack([arrays[f"counts_{g}"] for g in range(len(groups))])
        return Cube(
            {"counts": counts.astype(np.int64)},
            samples={
                "sample_id": arrays["sample_id"].tolist(),
                "compound": arrays["compound"].tolist(),
                "dose": arrays["dose"],
                "plate": arrays["plate"].tolist(),
            },
            groups={"group_id": groups},
            features={"feature_id": arrays["features"].tolist()},
            n_cells=arrays["n_cells"].astype(np.int64),
        )


@functools.cache
def fixture_screen(route: str, name: str = "screen") -> DoseResponseResult:
    """The screen as the validation script runs it."""
    return run(
        fixture_cube(name),
        tests=[*TESTS, "mcp"] if route == "voom" else list(TESTS),
        analysis=limma_voom if route == "voom" else limma_trend,
        spline_df=2,
        min_cells=10,
        rng=20262201,
    )


def first_genes(table: Table, n: int) -> Table:
    return table.take(np.arange(n))


@pytest.mark.parametrize("route", ["voom", "trend"])
def test_screen_matches_limma_on_the_dense_design(route: str) -> None:
    # R fits the dense design: limma-voom's exact standard errors and F-statistics
    # from each gene's lm.wfit, or limma-trend's contrasts.fit and classifyTestsF.
    reference = fixture()[route]
    result = fixture_screen(route)
    genes = [f"g{g - 1:03d}" for g in reference["genes"]]
    n = len(genes)
    for compound, entry in reference["compounds"].items():
        compared = [float(d) for d in entry["compared"]]
        assert entry_of(result, "A", compound)["doses"] == compared
        for test, values in entry["tests"].items():
            table = first_genes(result.table("A", test, series=compound), n)
            assert table["feature_id"].tolist() == genes
            if test in ONE_CONTRAST:
                assert relative(table["log2_fold_change"], values["logFC"]) < EXACT
                assert relative(table["t"], values["t"]) < EXACT
            else:
                assert relative(table["f_statistic"], values["F"]) < EXACT
                assert relative(table["df"], values["df2"]) < EXACT
            assert p_relative(table["p_value"], values["p"]) < EXACT
            assert p_relative(table["adjusted_p_value"], values["adj"]) < EXACT
        each = result.table("A", "each_dose", series=compound)
        k = len(compared) - 1
        for column, key in (
            ("log2_fold_change", "logFC"),
            ("t", "t"),
            ("p_value", "p"),
            ("adjusted_p_value", "adj"),
        ):
            ours = np.asarray(each[column]).reshape(k, -1).T[:n]
            compare = p_relative if column.endswith("p_value") else relative
            assert (
                compare(ours, np.asarray(entry["each_dose"][key]).reshape(n, k)) < EXACT
            )
        # The screen's gate, each dose beyond 1.5-fold by limma's treat.
        gate = first_genes(result.table("A", "gate", series=compound), n)
        assert p_relative(gate["p_value"], entry["gate"]["p"]) < EXACT
        assert gate["passes_gate"].tolist() == entry["gate"]["calls"]
    # Every compound's p-value of two genes, and the active calls across the line's.
    summary = result.compound_summary().filter(group_id="A")
    two = reference["conjunction"]
    found = dict(
        zip(summary["series"].tolist(), summary["p_value"].tolist(), strict=True)
    )
    assert p_relative([found[c] for c in two], list(two.values())) < EXACT
    active = reference["active"]
    adjusted = dict(
        zip(
            summary["series"].tolist(),
            summary["adjusted_p_value"].tolist(),
            strict=True,
        )
    )
    assert (
        p_relative([adjusted[c] for c in active["compounds"]], active["adjusted"])
        < EXACT
    )
    calls = dict(
        zip(summary["series"].tolist(), summary["active"].tolist(), strict=True)
    )
    assert [calls[c] for c in active["compounds"]] == [
        p <= 0.05 for p in active["adjusted"]
    ]


@pytest.mark.parametrize("name", ["screen", "single_wells"])
def test_the_check_with_a_shared_vehicle_matches_r(name: str) -> None:
    # R keeps the wells of 10 cells or more and some counts, and reads each dose
    # group's estimability with limma's nonEstimable, the indicator placed last.
    reference = fixture()["check"][name]
    cube = fixture_cube(name)
    report = check_dose_design(
        cube,
        Design(cube.samples, "~ plate"),
        dose=AXIS,
        by="compound",
        shared_vehicle="vehicle",
        min_cells=10,
    )
    for line, entry in reference.items():
        rows = report.samples.filter(group_id=line)
        used = rows["sample_id"][np.asarray(rows["used"], dtype=bool)].tolist()
        assert sorted(used) == sorted(entry["samples"])
        doses = report.doses.filter(group_id=line)
        ours = {
            (c, float(d)): bool(e)
            for c, d, n, e in zip(
                doses["series"].tolist(),
                doses["dose"].tolist(),
                doses["n_samples_used"].tolist(),
                doses["estimable"].tolist(),
                strict=True,
            )
            if d > 0 and n > 0
        }
        theirs = {
            (c["compound"], float(c["dose"])): c["estimable"] for c in entry["cells"]
        }
        assert ours == theirs
        summary = report.summary.filter(group_id=line)
        assert float(summary["df_residual"][0]) == entry["df_residual"]
        statuses = dict(
            zip(summary["series"].tolist(), summary["status"].tolist(), strict=True)
        )
        assert statuses == entry["status"]
    if name == "single_wells":
        assert list(reference["T"]["status"].values()).count("descriptive") == 2


def test_screen_mcp_matches_dosefinding() -> None:
    # DoseFinding's optContr(w = n) for the compound's doses and wells, the shared
    # vehicle's included, and glht's t of each contrast on R's dense fit.
    reference = fixture()["mcp"]
    result = fixture_screen("voom")
    compound = reference["compound"]
    record = entry_of(result, "A", compound)["contrast_tests"]["mcp"]
    weights = record["contrasts"]
    ours = np.column_stack([weights[name] for name in weights])
    assert relative(ours, reference["contrasts"]) < EXACT
    table = result.table("A", "mcp", series=compound)
    t = np.asarray(reference["t"])
    n = t.shape[0]
    names = list(weights)
    # Each gene's contrast is R's of the largest |t|, and its t is R's there.
    largest = np.argmax(np.abs(t), axis=1)
    assert [names.index(c) for c in table["contrast"].tolist()[:n]] == largest.tolist()
    assert relative(table["t"][:n], t[np.arange(n), largest]) < EXACT
    # The p-values lie within glht's at the integer df around the gene's own; glht
    # computes one minus a probability, so that a p-value below 1e-14 reads as 0.
    for g, (p, error) in enumerate(reference["bracket"]):
        tolerance = 1e-14 + 4.0 * (max(error) + float(table["p_value_error"][g]))
        assert min(p) - tolerance <= table["p_value"][g] <= max(p) + tolerance


# The fit of a screen against the dense fit.


def test_few_compounds_match_limma_voom_with_their_contrasts() -> None:
    cube, result = small()
    compounds = [f"C{c}" for c in range(5)]
    assert_tables_match(result, dense_reference(result, cube, compounds), compounds)


def test_a_screen_by_limma_trend_matches_limma_trend_on_the_dense_design() -> None:
    cube = screen_cube(seed=11)
    result = run(cube, analysis=limma_trend, tests=[*F_TESTS, "linear_trend"])
    compounds = [f"C{c}" for c in range(5)]
    reference = dense_reference(result, cube, compounds, limma_trend)
    assert_tables_match(result, reference, compounds)


@pytest.mark.parametrize("analysis", [limma_voom, limma_trend], ids=["voom", "trend"])
@pytest.mark.parametrize(
    "option", [{"robust": True}, {"prior_weights": "n_cells"}], ids=["robust", "prior"]
)
def test_screen_options_match_the_dense_fit(
    analysis: Any, option: dict[str, Any]
) -> None:
    # robust moderation and prior weights reach the swept fit and the moderation as
    # they reach limma's dense fit.
    cube = screen_cube()
    result = run(
        cube, analysis=analysis, tests=[*F_TESTS, "linear_trend"], rng=3, **option
    )
    compounds = [f"C{c}" for c in range(5)]
    reference = dense_reference(result, cube, compounds, analysis, **option)
    assert_tables_match(result, reference, compounds)


def test_single_well_dose_groups_match_the_dense_fit() -> None:
    # Tahoe's layout: each dose of a compound in one well on a plate of its own, the
    # top dose in two, so that most dose groups are single wells.
    rng = np.random.default_rng(3)
    names = [f"T{c}" for c in range(6)]
    wells = [("vehicle", 0.0, p) for p in range(8) for _ in range(2)]
    for name in names:
        start = int(rng.integers(0, 4))
        wells += [(name, dose, start + k) for k, dose in enumerate(DOSES)]
        wells.append((name, DOSES[-1], (start + 5) % 8))
    cube = screen_cube(wells=wells, compounds=names, responders=(0, 2))
    result = run(cube, tests=[*F_TESTS, "linear_trend"], rng=3)
    assert result.summary["tested"].all()
    assert_tables_match(result, dense_reference(result, cube, names), names)


def test_one_compound_screen_is_one_series() -> None:
    # A screen of one compound is dose_response on its samples and the vehicle's,
    # whose path fits the dense model gene by gene.
    cube = screen_cube(compounds=["solo"], responders=(0,))
    screen = run(cube, gate={"test": "spline"}, rng=1)
    alone = dose_response(cube, Design(cube.samples, "~ plate"), dose=AXIS, rng=1)
    for test in (*alone.tests, "each_dose", "gate"):
        ours = screen.table("A549", test, series="solo")
        theirs = alone.table("A549", test)
        for column in theirs.columns:
            if column == "feature_id":
                assert ours[column].tolist() == theirs[column].tolist()
            elif column in ours:
                assert relative(ours[column], theirs[column]) < EXACT, (test, column)
    assert screen.summary["df_residual"][0] == alone.summary["df_residual"][0]
    lowest = screen.lowest_effective_doses("A549", "solo")
    expected = alone.lowest_effective_doses("A549")
    assert (
        relative(lowest["lowest_effective_dose"], expected["lowest_effective_dose"])
        == 0
    )


def test_one_compound_screen_reads_fold_changes_and_curves_as_one_series() -> None:
    cube = screen_cube(compounds=["solo"], responders=(0,), seed=12)
    gate = {"fold_change": 1.5}
    screen = run(cube, gate=gate, rng=1)
    alone = dose_response(
        cube, Design(cube.samples, "~ plate"), dose=AXIS, gate=gate, rng=1
    )
    assert (
        relative(
            screen.table("A549", "gate", series="solo")["p_value"],
            alone.table("A549", "gate")["p_value"],
        )
        < EXACT
    )
    # Each dose's TREAT p-values come from the series' fit computed again.
    ours = screen.lowest_effective_doses("A549", "solo")
    theirs = alone.lowest_effective_doses("A549")
    for column in ("lowest_effective_dose", "stage_wise_adjusted_p_value"):
        assert relative(ours[column], theirs[column]) < EXACT
    genes = ["g000", "g001", "g120"]
    curve = screen.curve("A549", genes, series="solo")
    expected = alone.curve("A549", genes)
    for column in ("log2_fold_change", "standard_error", "ci_lower", "ci_upper"):
        assert relative(curve[column], expected[column]) < EXACT


def test_a_later_compound_refitted_under_the_gate_matches_dense_treat() -> None:
    # C1 responds and is not the first series: its lowest effective doses come from
    # the cell type's fit computed again, kept from C0's, against TREAT on the dense
    # fit at the screen's default 1.5-fold gate.
    from cytepool.stats.empirical_bayes import treat
    from cytepool.stats.multiple_contrasts import stage_wise_adjusted_p_values

    cube, result = small()
    compounds = [f"C{c}" for c in range(5)]
    fit = dense_reference(result, cube, compounds).fit("A549").moderated.fit
    result.lowest_effective_doses("A549", "C0")
    entry = entry_of(result, "A549", "C1")
    doses = np.array(entry["doses"][1:])
    names = [
        quote_name(dose_group_column("dose", d) + "_compound_C1").strip("`")
        for d in doses
    ]
    columns = [list(fit.coefficient_names).index(n) for n in names]
    per_dose = np.asarray(treat(fit, fc=1.5).p_value)[:, columns]
    gate = np.asarray(result.table("A549", "gate", series="C1")["p_value"])
    assert relative(gate, np.minimum(1.0, doses.size * per_dose.min(axis=1))) < EXACT
    called = stage_wise_adjusted_p_values(gate, per_dose, alpha=0.05) <= 0.05
    expected = np.where(called.any(axis=1), doses[np.argmax(called, axis=1)], np.nan)
    assert np.isfinite(expected).sum() > 0
    found = result.lowest_effective_doses("A549", "C1")["lowest_effective_dose"]
    assert np.array_equal(np.asarray(found), expected, equal_nan=True)


def test_compounds_are_independent_of_row_order_and_names() -> None:
    cube, result = small()
    order = np.random.default_rng(4).permutation(len(cube.samples))
    renamed = {f"C{c}": f"drug {chr(65 + c)} (batch:{c})" for c in range(5)}
    samples = cube.samples.take(order)
    samples = samples.with_columns(
        {"compound": [renamed.get(c, c) for c in samples["compound"].tolist()]}
    )
    shuffled = Cube(
        {"counts": np.asarray(cube.layer("counts", 0))[order][None]},
        samples=samples,
        groups={"group_id": ["A549"]},
        features=cube.features,
        n_cells=np.asarray(cube.n_cells)[order],
    )
    other = run(shuffled, tests=[*F_TESTS, "linear_trend", "average_change"], rng=3)
    for old, new in renamed.items():
        for test in ("spline", "linear_trend", "each_dose", "gate"):
            ours = other.table("A549", test, series=new)
            theirs = result.table("A549", test, series=old)
            column = "p_value"
            assert relative(ours[column], theirs[column]) < EXACT
    summary = other.compound_summary()
    assert sorted(summary["series"].tolist()) == sorted(renamed.values())


def test_a_screen_does_not_depend_on_threads() -> None:
    cube = screen_cube(seed=21)
    one = run(cube, n_threads=1, tests=["spline", "mcp"], rng=2)
    many = run(cube, n_threads=4, tests=["spline", "mcp"], rng=2)
    for key, table in one.tables.items():
        other = many.tables[key]
        for column in table.columns:
            if table[column].dtype.kind == "f":
                assert np.array_equal(table[column], other[column], equal_nan=True), key


# The check.


def placed_last_rule(x: np.ndarray, base: int) -> np.ndarray:
    """R's qr() rule with each indicator placed last: whether its column lies
    outside the span of every other column."""
    found = []
    for k in range(base, x.shape[1]):
        order = [j for j in range(x.shape[1]) if j != k] + [k]
        found.append(x.shape[1] - 1 not in column_space(x[:, order]).aliased)
    return np.array(found)


def random_screen(
    rng: np.random.Generator, adversarial: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    plates, compounds = 8, 10
    # The vehicle is a cell of its own, after the treated ones.
    plate, cell = [], []
    for p in range(plates):
        plate += [p, p]
        cell += [4 * compounds, 4 * compounds]
    for c in range(compounds):
        a, b = rng.integers(0, 4, 2), 4 + rng.integers(0, 4, 2)
        for d in range(4):
            plate += [int(a[d // 2]), int(b[(d + 1) % 2])]
            cell += [4 * c + d] * 2
    plate_of, cells = np.array(plate), np.array(cell)
    keep = rng.random(cells.size) > 0.15
    if adversarial:
        # Plate p loses its vehicle wells and every dose group with a well on it
        # loses its wells elsewhere: the plate and those groups are confounded.
        p = int(rng.integers(0, plates))
        keep &= ~((plate_of == p) & (cells == 4 * compounds))
        on_p = np.unique(cells[(plate_of == p) & (cells < 4 * compounds)])
        keep &= ~(np.isin(cells, on_p) & (plate_of != p))
    plate_of, cells = plate_of[keep], cells[keep]
    used = np.unique(plate_of)
    base = np.column_stack(
        [np.ones(plate_of.size)] + [(plate_of == p).astype(float) for p in used[1:]]
    )
    treated = np.unique(cells[cells < 4 * compounds])
    return base, cells, treated


@pytest.mark.parametrize("adversarial", [False, True])
def test_the_swept_estimability_rule_is_the_rule_of_the_column_placed_last(
    adversarial: bool,
) -> None:
    rng = np.random.default_rng(31 + adversarial)
    not_estimable = 0
    for _ in range(12):
        base, cells, treated = random_screen(rng, adversarial)
        indicators = (cells[:, None] == treated).astype(float)
        x = np.column_stack([base, indicators])
        expected = placed_last_rule(x, base.shape[1])
        assert np.array_equal(_outside_span(base, cells, treated), expected)
        not_estimable += int((~expected).sum())
    assert (not_estimable > 0) == adversarial


def test_the_check_shares_the_vehicle_among_compounds() -> None:
    cube, result = small()
    report = result.design_report
    assert report.settings["shared_vehicle"] == "vehicle"
    assert "vehicle" not in report.summary["series"].tolist()
    doses = report.doses.filter(series="C2")
    # The shared vehicle's 12 wells start every series' doses.
    assert doses["dose"].tolist() == [0.0, *DOSES]
    assert doses["n_samples_used"].tolist() == [12, 2, 2, 2, 2]
    # Wells 52 minus the intercept, 5 plate columns and 20 dose groups.
    assert report.summary["df_residual"][0] == 52 - 1 - 5 - 20
    assert report.summary["n_samples_used"].tolist() == [20] * 5
    samples = report.samples
    assert (
        samples["series"][np.asarray(samples["dose"]) == 0.0].tolist()
        == ["vehicle"] * 12
    )
    assert "\n  A549: 5 series, 5 inferential; 26 residual df" in repr(report)


def test_a_compound_of_single_wells_is_descriptive_and_named_in_the_printout() -> None:
    rng = np.random.default_rng(5)
    layout = wells_of(rng, 6, ["C0", "C1"])
    layout += [("singles", dose, k) for k, dose in enumerate(DOSES)]
    cube = screen_cube(wells=layout, compounds=["C0", "C1", "singles"], responders=())
    report = check_dose_design(
        cube,
        Design(cube.samples, "~ plate"),
        dose=AXIS,
        by="compound",
        shared_vehicle="vehicle",
    )
    assert report.status("A549", "singles") == "descriptive"
    assert report.status("A549", "C1") == "inferential"
    text = repr(report)
    assert "A549: 3 series, 2 inferential and 1 descriptive" in text
    assert "\n    descriptive: singles (no treated dose group" in text


def test_a_killed_top_dose_leaves_the_compound_three_doses() -> None:
    cube = screen_cube(seed=9)
    rows = [
        i
        for i, (c, d) in enumerate(
            zip(
                cube.samples["compound"].tolist(),
                cube.samples["dose"].tolist(),
                strict=True,
            )
        )
        if c == "C3" and d == 10.0
    ]
    dropped = screen_cube(seed=9, few_cells=tuple(rows))
    result = run(dropped, tests=[*F_TESTS, "linear_trend"])
    entry = entry_of(result, "A549", "C3")
    assert entry["doses"] == [0.0, 0.01, 0.1, 1.0]
    # C3's spline of 2 columns runs on its three doses.
    assert ("A549", "nonlinearity", "C3") in result.tables
    compounds = ["C0", "C1", "C2", "C4"]
    assert_tables_match(
        result, dense_reference(result, dropped, compounds + ["C3"]), compounds + ["C3"]
    )


def test_a_compound_tested_at_fewer_doses_does_not_set_every_spline() -> None:
    # "short" is tested at three doses: the spline of every compound follows the four
    # doses most compounds have, and short's spline of 2 columns runs on its three.
    rng = np.random.default_rng(41)
    layout = wells_of(rng, 6, ["C0", "C1", "C2", "short"])
    layout = [w for w in layout if not (w[0] == "short" and w[1] == 10.0)]
    cube = screen_cube(
        wells=layout, compounds=["C0", "C1", "C2", "short"], responders=(0,)
    )
    result = run(cube, rng=1)
    assert result.spline_basis is not None and result.spline_basis.df == 2
    assert entry_of(result, "A549", "short")["doses"] == [0.0, 0.01, 0.1, 1.0]
    assert ("A549", "nonlinearity", "short") in result.tables
    assert entry_of(result, "A549", "C0")["f_test_df1"]["spline"] == 3


def test_a_tie_of_dose_counts_sets_the_spline_by_the_fewer() -> None:
    # Two compounds at four doses and two at three: the smaller of the tie, three
    # doses, gives the default spline one column.
    rng = np.random.default_rng(41)
    layout = wells_of(rng, 6, ["C0", "C1", "s2", "s3"])
    layout = [w for w in layout if not (w[0] in ("s2", "s3") and w[1] == 10.0)]
    cube = screen_cube(wells=layout, compounds=["C0", "C1", "s2", "s3"], responders=())
    result = run(cube, rng=1)
    assert result.spline_basis is not None and result.spline_basis.df == 1


def test_a_batch_with_a_shared_vehicle_reads_each_compound_with_the_vehicle() -> None:
    # Plate P05 holds only the wells of "lonely": with batch="plate", its doses span
    # one batch that the vehicle does not, so it is descriptive with the reason, and
    # each dose group's confounding follows R's rule with the plates as columns.
    rng = np.random.default_rng(17)
    layout = [w for w in wells_of(rng, 6, ["C0", "C1", "C2"]) if w[2] != 5]
    layout += [("lonely", dose, 5) for dose in DOSES for _ in range(2)]
    cube = screen_cube(
        wells=layout, compounds=["C0", "C1", "C2", "lonely"], responders=(0,)
    )
    report = check_dose_design(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        by="compound",
        shared_vehicle="vehicle",
        batch="plate",
    )
    statuses = dict(
        zip(
            report.summary["series"].tolist(),
            report.summary["status"].tolist(),
            strict=True,
        )
    )
    assert statuses == {
        "C0": "inferential",
        "C1": "inferential",
        "C2": "inferential",
        "lonely": "descriptive",
    }
    reason = report.summary.filter(series="lonely")["reason"][0]
    assert "is also a difference between values of plate" in reason
    plates = np.array(cube.samples["plate"].tolist())
    compound = np.array(cube.samples["compound"].tolist())
    dose = np.asarray(cube.samples["dose"])
    cells = sorted({(c, d) for c, d in zip(compound, dose, strict=True) if d > 0})
    indicators = np.array(
        [
            [float((c, d) == cell) for cell in cells]
            for c, d in zip(compound, dose, strict=True)
        ]
    )
    levels = sorted(set(plates))
    base = np.column_stack(
        [np.ones(len(plates))] + [(plates == p).astype(float) for p in levels[1:]]
    )
    estimable = placed_last_rule(
        np.column_stack([np.ones((len(plates), 1)), indicators]), 1
    )
    outside = placed_last_rule(np.column_stack([base, indicators]), base.shape[1])
    expected = {
        cell: (bool(e), bool(e and not o))
        for cell, e, o in zip(cells, estimable, outside, strict=True)
    }
    found = {
        (s, d): (bool(e), bool(c))
        for s, d, e, c in zip(
            report.doses["series"].tolist(),
            report.doses["dose"].tolist(),
            report.doses["estimable"].tolist(),
            report.doses["confounded_with_batch"].tolist(),
            strict=True,
        )
        if d > 0
    }
    assert found == expected
    assert sum(c for _, c in expected.values()) == 4  # lonely's four doses


def test_the_swept_rule_keeps_the_tolerance_of_r_for_nearly_aliased_columns() -> None:
    # A covariate that departs from a dose group's indicator by delta times a noise
    # vector: R's rule calls the group aliased when its column's part outside the
    # others is at most 1e-7 of its norm, and the swept rule must cross that line
    # where R's does, with each group's samples weighed in.
    rng = np.random.default_rng(43)
    cells = np.array([3, 3, 3, 0, 0, 1, 1, 2, 2, 2])
    treated = np.array([0, 1, 2])
    noise = rng.normal(size=cells.size)
    decisions = set()
    for delta in np.geomspace(1e-9, 1e-5, 41):
        covariate = (cells == 0) + delta * noise
        base = np.column_stack([np.ones(cells.size), covariate])
        indicators = (cells[:, None] == treated).astype(float)
        expected = placed_last_rule(np.column_stack([base, indicators]), 2)
        assert np.array_equal(_outside_span(base, cells, treated), expected), delta
        decisions.add(bool(expected[0]))
    assert decisions == {True, False}  # the grid crosses the tolerance


def test_a_plate_without_vehicle_wells_reads_its_effect_from_treated_wells() -> None:
    cube = screen_cube(seed=13)
    plate = cube.samples["plate"].tolist()
    compound = cube.samples["compound"].tolist()
    lost = tuple(
        i
        for i, (p, c) in enumerate(zip(plate, compound, strict=True))
        if p == "P04" and c == "vehicle"
    )
    dropped = screen_cube(seed=13, few_cells=lost)
    result = run(dropped, tests=[*F_TESTS, "linear_trend"])
    assert result.summary["tested"].all()
    compounds = [f"C{c}" for c in range(5)]
    assert_tables_match(result, dense_reference(result, dropped, compounds), compounds)


def test_a_compound_alone_on_a_plate_without_vehicle_wells_is_refused_and_the_others_tested() -> (
    None
):
    # Plate P05 holds only the wells of "lonely", whose every dose sits there: its
    # doses and the plate cannot be told apart, so it is refused with the reason,
    # and the other compounds' tables are the dense fit's.
    rng = np.random.default_rng(17)
    layout = [w for w in wells_of(rng, 6, ["C0", "C1", "C2"]) if w[2] != 5]
    layout += [("lonely", dose, 5) for dose in DOSES for _ in range(2)]
    cube = screen_cube(
        wells=layout, compounds=["C0", "C1", "C2", "lonely"], responders=(0,)
    )
    result = run(cube, tests=[*F_TESTS, "linear_trend"])
    summary = result.summary.filter(series="lonely")
    assert summary["status"][0] == "refused"
    assert summary["reason"][0].startswith(
        "no treated dose group can be compared with the vehicle apart from the "
        "design's other terms: dose 10 uM, compound lonely = plateP05 - "
    )
    compounds = ["C0", "C1", "C2"]
    assert_tables_match(result, dense_reference(result, cube, compounds), compounds)


def test_every_vehicle_well_dropped_refuses_every_compound_with_one_reason() -> None:
    cube = screen_cube(seed=19)
    vehicle = tuple(
        i for i, c in enumerate(cube.samples["compound"].tolist()) if c == "vehicle"
    )
    result = run(screen_cube(seed=19, few_cells=vehicle))
    assert not result.summary["tested"].any()
    assert set(result.summary["reason"].tolist()) == {
        "no vehicle sample is left (12 vehicle samples left out); compare the doses "
        "with each other with limma_voom"
    }
    text = repr(result)
    assert "no series tested" in text and text.count("no vehicle sample is left") == 1
    summary = result.compound_summary()
    assert np.isnan(summary["p_value"]).all() and not summary["active"].any()


def test_a_compound_that_loses_every_dose_is_refused() -> None:
    cube = screen_cube(seed=23)
    gone = tuple(
        i for i, c in enumerate(cube.samples["compound"].tolist()) if c == "C4"
    )
    result = run(screen_cube(seed=23, few_cells=gone))
    row = result.summary.filter(series="C4")
    assert row["status"][0] == "refused" and not row["tested"][0]
    assert result.summary.filter(series="C0")["tested"][0]


def test_a_compound_refused_in_one_line_is_tested_in_another() -> None:
    # Two lines of the same wells: C4's wells keep 3 cells in the second, so it is
    # refused there, with its reason, and tested in the first.
    cube = screen_cube(seed=29)
    counts = np.asarray(cube.layer("counts", 0))
    cells = np.repeat(np.asarray(cube.n_cells), 2, axis=1)
    c4 = np.array([c == "C4" for c in cube.samples["compound"].tolist()])
    cells[c4, 1] = 3
    lines = Cube(
        {"counts": np.stack([counts, counts])},
        samples=cube.samples,
        groups={"group_id": ["A549", "MCF7"]},
        features=cube.features,
        n_cells=cells,
    )
    result = run(lines)
    summary = result.summary
    refused = summary.filter(
        (summary["group_id"] == "MCF7") & (summary["series"] == "C4")
    )
    assert refused["status"][0] == "refused" and not refused["tested"][0]
    assert (
        refused["reason"][0] == "no treated sample is left (8 treated samples left out)"
    )
    tested = summary.filter(
        (summary["group_id"] == "A549") & (summary["series"] == "C4")
    )
    assert tested["tested"][0]
    # The second line's fit leaves C4's wells out, and tests the other compounds.
    others = summary.filter(
        (summary["group_id"] == "MCF7") & (summary["series"] != "C4")
    )
    assert others["tested"].all()
    assert int(others["n_samples_used"][0]) == int(tested["n_samples_used"][0])
    compounds = result.compound_summary().filter(group_id="MCF7")
    assert np.isnan(compounds["p_value"][compounds["series"] == "C4"]).all()


def test_numbers_name_the_shared_vehicle_by_label_or_value() -> None:
    rng = np.random.default_rng(29)
    layout = wells_of(rng, 4, ["7", "8"])
    cube = screen_cube(wells=layout, compounds=["7", "8"], responders=())
    codes = np.array([0 if w[0] == "vehicle" else int(w[0]) for w in layout])
    numbered = Cube(
        {"counts": np.asarray(cube.layer("counts", 0))[None]},
        samples=cube.samples.with_columns({"compound": codes}),
        groups={"group_id": ["A549"]},
        features=cube.features,
        n_cells=np.asarray(cube.n_cells),
    )
    design = Design(numbered.samples, "~ plate")
    by_value = dose_response(
        numbered, design, dose=AXIS, by="compound", shared_vehicle=0
    )
    by_label = dose_response(
        numbered, design, dose=AXIS, by="compound", shared_vehicle="0"
    )
    assert by_value.summary["series"].tolist() == ["7", "8"]
    # A float names the vehicle 0 of an integer column as 0 does.
    report = check_dose_design(
        numbered, design, dose=AXIS, by="compound", shared_vehicle=0.0
    )
    assert report.settings["shared_vehicle"] == "0"
    assert report.summary["series"].tolist() == ["7", "8"]
    assert (
        relative(
            by_value.table("A549", "spline", series=7)["p_value"],
            by_label.table("A549", "spline", series="7")["p_value"],
        )
        == 0
    )


def test_shared_vehicle_with_a_direction_runs_one_sided_tests() -> None:
    cube, result = small()
    up = run(cube, tests=["linear_trend", "williams"], direction="up", rng=3)
    two_sided = result.table("A549", "linear_trend", series="C0")
    one_sided = up.table("A549", "linear_trend", series="C0")
    t = np.asarray(two_sided["t"])
    expected = np.where(t >= 0, two_sided["p_value"] / 2, 1 - two_sided["p_value"] / 2)
    assert relative(one_sided["p_value"], expected) < EXACT
    assert ("A549", "williams", "C1") in up.tables


# Refusals.


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"by": None}, ValueError, "shared_vehicle names the value of by"),
        (
            {"shared_vehicle": "DMSO"},
            ValueError,
            "no sample has that value of 'compound'",
        ),
        (
            {"shared_vehicle": ["vehicle"]},
            TypeError,
            "shared_vehicle must be the value",
        ),
        ({"analysis": "dream"}, ValueError, "does not take dream_voom"),
        ({"quality_weights": True}, ValueError, "does not take quality_weights"),
        (
            {"contrast_standard_errors": "limma"},
            ValueError,
            "contrast_standard_errors='limma'",
        ),
        ({"models": "ll4"}, ValueError, "with by, dose_response does not take models"),
        ({"rules": "ntp_2018"}, ValueError, "does not take rules"),
    ],
)
def test_shared_vehicle_refusals(
    change: dict[str, Any], error: type[Exception], message: str
) -> None:
    cube = screen_cube(seed=1, genes=60)
    design = Design(cube.samples, "~ plate")
    arguments: dict[str, Any] = {
        "dose": AXIS,
        "by": "compound",
        "shared_vehicle": "vehicle",
    }
    if change.get("analysis") == "dream":
        design = Design(cube.samples, "~ 1", random="(1 | plate)")
        change = {"analysis": __import__("cytepool").dream_voom}
    arguments |= change
    with pytest.raises(error, match=message):
        dose_response(cube, design, **arguments)


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        ("vehicle_dose", "of compound 'vehicle', the shared vehicle, have a dose"),
        ("treated_zero", "of dose 0 are not of compound 'vehicle'"),
    ],
)
def test_the_check_refuses_doses_that_contradict_the_shared_vehicle(
    wrong: str, message: str
) -> None:
    cube = screen_cube(seed=1, genes=60)
    doses = np.asarray(cube.samples["dose"]).copy()
    compounds = cube.samples["compound"].tolist()
    target = "vehicle" if wrong == "vehicle_dose" else "C1"
    first = compounds.index(target)
    doses[first] = 1.0 if wrong == "vehicle_dose" else 0.0
    samples = cube.samples.with_columns({"dose": doses})
    with pytest.raises(ValueError, match=message):
        check_dose_design(
            cube,
            Design(samples, "~ plate"),
            dose=AXIS,
            by="compound",
            shared_vehicle="vehicle",
        )


def test_steps_that_read_one_series_refuse_a_screen() -> None:
    cube, result = small()
    # Each refusal says how one compound runs on its own: its wells and the shared
    # vehicle's, with the plates and weighted variance for curves.
    alone = (
        "a compound of a screen runs on its samples and the shared vehicle's, such as "
        "Design(samples.filter((samples['compound'] == series) | (samples['compound'] "
        "== 'vehicle')), '~ plate'), with variance='weighted' for curves"
    )
    with pytest.raises(ValueError, match="fit\\(\\) computes a cell type's fit again"):
        result.fit("A549")
    for step in (
        lambda: result.curve_fits("A549"),
        lambda: result.benchmark_doses("A549"),
        lambda: permutation_check(result, n_permutations=2, rng=1),
        lambda: points_of_departure(result),
    ):
        with pytest.raises((KeyError, ValueError)) as caught:
            step()
        assert alone in str(caught.value)
    with pytest.raises(ValueError) as caught:
        run(cube, models="ll4")
    message = str(caught.value)
    assert alone in message and "interaction tests" not in message
    with pytest.raises(KeyError, match="the series share one vehicle"):
        result.table("A549", "spline_interaction")
    # The tables a screen lists hold no interaction tests.
    with pytest.raises(KeyError) as caught:
        result.table("A549", "spline_tests", series="C0")
    assert "interaction" not in str(caught.value)


def test_a_value_of_only_dose_0_samples_is_offered_as_the_shared_vehicle() -> None:
    cube = screen_cube(seed=1, genes=60)
    design = Design(cube.samples, "~ plate")
    report = check_dose_design(cube, design, dose=AXIS, by="compound")
    reason = report.summary.filter(series="C0")["reason"][0]
    assert reason.endswith(
        "; if the samples of compound 'vehicle' are the vehicle of every series, "
        "pass shared_vehicle='vehicle'"
    )
    with pytest.raises(ValueError) as caught:
        check_dose_design(cube, design, dose=AXIS, by="compound", shared_vehicle=True)
    assert str(caught.value) == (
        "shared_vehicle is 'True', and no sample has that value of 'compound'; "
        "shared_vehicle takes the value of 'compound' that marks the vehicle "
        "samples, one of 'C0', 'C1', 'C2', 'C3', 'C4' and 'vehicle'; the samples of "
        "compound 'vehicle' all have dose 0, so shared_vehicle='vehicle' may be meant"
    )


def test_a_screen_keeps_the_cell_type_it_fitted_again_last() -> None:
    # Two lines of different counts: a series' curve in one, then in the other,
    # equals the curve of a result that fitted only the second, so the fit kept
    # from the first line serves no other.
    cube = screen_cube(seed=29)
    counts = np.asarray(cube.layer("counts", 0))
    other = screen_cube(seed=30)
    lines = Cube(
        {"counts": np.stack([counts, np.asarray(other.layer("counts", 0))])},
        samples=cube.samples,
        groups={"group_id": ["A549", "MCF7"]},
        features=cube.features,
        n_cells=np.repeat(np.asarray(cube.n_cells), 2, axis=1),
    )
    result = run(lines, rng=3)
    genes = ["g000", "g001"]
    first = result.curve("A549", genes, series="C1")
    second = result.curve("MCF7", genes, series="C1")
    again = run(lines, rng=3).curve("MCF7", genes, series="C1")
    assert relative(second["log2_fold_change"], again["log2_fold_change"]) == 0
    assert relative(first["log2_fold_change"], second["log2_fold_change"]) > 0.01
    # The second series of a line reads the kept fit, as a fresh result fits it.
    third = result.curve("MCF7", genes, series="C2")
    fresh = run(lines, rng=3).curve("MCF7", genes, series="C2")
    assert relative(third["standard_error"], fresh["standard_error"]) == 0


def test_a_line_whose_genes_fail_the_filter_is_not_fitted() -> None:
    cube = screen_cube(seed=2, genes=60)
    result = run(cube, expression_filter={"min_count": 1e9})
    assert not result.summary["tested"].any()
    assert set(result.summary["reason"].tolist()) == {
        "no feature passed the expression filter"
    }
    summary = result.compound_summary()
    assert np.isnan(summary["p_value"]).all() and not summary["active"].any()


def test_voom_with_one_gene_of_counts_stops_the_line() -> None:
    cube = screen_cube(seed=2, genes=2, responders=())
    counts = np.asarray(cube.layer("counts", 0)).copy()
    counts[:, 1] = 0
    one = Cube(
        {"counts": counts[None]},
        samples=cube.samples,
        groups={"group_id": ["A549"]},
        features=cube.features,
        n_cells=np.asarray(cube.n_cells),
    )
    result = run(one, expression_filter=False)
    assert result.summary["reason"][0].startswith(
        "voom fits its mean-variance trend to at least two features with counts"
    )


def test_voom_whose_trend_gives_no_weights_stops_the_line() -> None:
    # The five genes of limma_voom's test whose voom trend, with the span of 1 that
    # voom takes for so few genes, falls to -1.04 where weights are read from it: a
    # screen of one compound on the same two groups of two wells fits the same model,
    # and stops with voom's reason.
    trend = [
        [36, 130, 103, 652, 25],
        [15, 121, 161, 669, 43],
        [14, 134, 106, 680, 8],
        [49, 107, 123, 462, 39],
    ]
    samples = {
        "sample_id": [f"S{i}" for i in range(4)],
        "compound": ["vehicle", "vehicle", "A", "A"],
        "dose": [0.0, 0.0, 1.0, 1.0],
    }
    cube = from_bulk(np.array(trend), samples=samples)
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        by="compound",
        shared_vehicle="vehicle",
        expression_filter=False,
        normalization=None,
    )
    assert result.summary["reason"][0].startswith(
        "voom: the mean-variance trend falls to -1.04"
    )
    assert "plate" not in result.summary["reason"][0]
    # Under the design's filter, the default, the reason names the filter within
    # plates; under a filter of named groups it does not.
    design = Design(cube.samples, "~ 1")
    arguments: dict[str, Any] = {
        "dose": AXIS,
        "by": "compound",
        "shared_vehicle": "vehicle",
        "normalization": None,
    }
    default = dose_response(cube, design, **arguments)
    assert default.summary["reason"][0].startswith(
        "voom: the mean-variance trend falls to -1.04"
    )
    assert default.summary["reason"][0].endswith(
        "; in a screen, the design's filter takes its smallest group from a dose "
        "group of a few wells and keeps genes seen in that many: filter the genes "
        "within groups of wells that hold every dose, such as the plates, "
        "expression_filter={'sample_groups': 'plate'}"
    )
    grouped = dose_response(
        cube, design, expression_filter={"sample_groups": "compound"}, **arguments
    )
    assert "plate" not in grouped.summary["reason"][0]


def test_a_series_is_fitted_again_only_from_the_cube_it_was_run_on() -> None:
    cube, result = small()
    parts = (result.summary, result.tables, {}, result.design_report, result.provenance)
    alone = DoseResponseResult(*parts)
    with pytest.raises(ValueError, match="this result was built without them"):
        alone.curve("A549", ["g000"], series="C0")
    # A cube whose counts changed since the run tests other genes.
    counts = np.asarray(cube.layer("counts", 0)).copy()
    counts[:, : counts.shape[1] // 2] = 0
    changed = Cube(
        {"counts": counts[None]},
        samples=cube.samples,
        groups={"group_id": ["A549"]},
        features=cube.features,
        n_cells=np.asarray(cube.n_cells),
    )
    moved = DoseResponseResult(*parts, cube=changed, design=result.design)
    with pytest.raises(ValueError, match="no longer gives what the result records"):
        moved.curve("A549", ["g100"], series="C0")


def test_compound_summary_refuses_a_run_without_a_shared_vehicle() -> None:
    cube = screen_cube(seed=1, genes=60)
    alone = dose_response(
        cube, Design(cube.samples, "~ plate"), dose=AXIS, groups="A549"
    )
    with pytest.raises(ValueError, match="compound_summary\\(\\) reads a screen"):
        alone.compound_summary()


# Active compounds.


def two_genes(p: np.ndarray) -> float:
    """The p-value that at least two genes pass, by hand: Simes's combination of all
    but the smallest p-value, min over j >= 2 of (m - 1) p_(j) / (j - 1)."""
    found = np.sort(p[~np.isnan(p)])
    if found.size < 2:
        return float("nan")
    return float(np.min((found.size - 1) * found[1:] / np.arange(1, found.size)))


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    ranked = p[order] * p.size / np.arange(1, p.size + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    found = np.empty_like(p)
    found[order] = np.minimum(adjusted, 1.0)
    return found


def test_active_compounds_by_hand() -> None:
    cube, result = small()
    summary = result.compound_summary()
    gates = [
        np.asarray(result.table("A549", "gate", series=s)["p_value"])
        for s in summary["series"].tolist()
    ]
    p = np.array([two_genes(gate) for gate in gates])
    assert relative(summary["p_value"], p) < EXACT
    assert relative(summary["adjusted_p_value"], benjamini_hochberg(p)) < EXACT
    assert summary["active"].tolist() == (benjamini_hochberg(p) <= 0.05).tolist()
    # Two genes ask more than one: the p-value is at least the compound's Simes
    # p-value, its smallest Benjamini-Hochberg adjusted gate p-value.
    smallest = [
        float(np.min(result.table("A549", "gate", series=s)["adjusted_p_value"]))
        for s in summary["series"].tolist()
    ]
    assert np.all(np.asarray(summary["p_value"]) >= np.array(smallest))
    assert summary["active"].tolist() == [True, True, False, False, False]


def test_a_screen_gates_each_dose_beyond_a_fold_change_by_default() -> None:
    cube, result = small()
    assert result.gate == {"test": "each_dose", "fdr": 0.05, "fold_change": 1.5}
    words = " ".join(repr(result).split())
    assert "gate: TREAT beyond 1.5-fold at each dose" in words
    # A gate given is kept, and a direction keeps the one-sided default.
    assert run(cube, gate={"test": "spline"}, rng=3).gate["test"] == "spline"
    assert run(cube, direction="up", tests=["linear_trend"], rng=3).gate["test"] == (
        "williams"
    )


def test_active_calls_read_the_gate_fdr_at_most_it() -> None:
    # Every compound's two gate p-values at 0.25: its p-value of two genes and its
    # Benjamini-Hochberg adjusted p-value are 0.25 exactly, at the gate's FDR.
    compounds = [f"C{c}" for c in range(5)]
    result = run(screen_cube(), tests=["spline"], gate={"fdr": 0.25}, rng=3)
    tied = with_gate_p_values(result, dict.fromkeys(compounds, [0.25, 0.25]))
    summary = tied.compound_summary()
    assert summary["adjusted_p_value"].tolist() == [0.25] * 5
    assert summary["active"].tolist() == [True] * 5
    real = result.compound_summary()
    adjusted = np.asarray(real["adjusted_p_value"])
    assert real["active"].tolist() == (adjusted <= 0.25).tolist()


def with_gate_p_values(
    result: DoseResponseResult, values: dict[str, list[float]]
) -> DoseResponseResult:
    """The result with each named compound's gate p-values replaced."""
    tables = dict(result.tables)
    for series, p in values.items():
        gate = tables[("A549", "gate", series)]
        tables[("A549", "gate", series)] = gate.take(np.arange(len(p))).with_columns(
            {"p_value": np.array(p, dtype=np.float64)}
        )
    return DoseResponseResult(
        result.summary,
        tables,
        {},
        result.design_report,
        result.provenance,
        cube=result.cube,
        design=result.design,
    )


def test_two_genes_with_ties_zeros_ones_and_missing_genes() -> None:
    _, result = small()
    found = with_gate_p_values(
        result,
        {
            "C0": [0.01, 0.01, 0.01, 0.9],  # ties: min(3 x 0.01 / 2, ...) = 0.015
            "C1": [0.0, 0.0, 0.5],  # two p-values of 0 give 0
            "C2": [0.0, 1.0, 1.0],  # one p-value of 0 alone gives 1
            "C3": [np.nan, 0.02, np.nan, 0.5],  # missing genes leave the count
            "C4": [0.001],  # one gene tested has none
        },
    ).compound_summary()
    p = found["p_value"]
    assert p[0] == pytest.approx(3 * 0.01 / 2, rel=1e-15)
    assert p[1] == 0.0 and p[2] == 1.0
    assert p[3] == pytest.approx(0.5, rel=1e-15)
    assert np.isnan(p[4])
    # Benjamini-Hochberg over the four compounds with a p-value.
    expected = benjamini_hochberg(np.array([3 * 0.01 / 2, 0.0, 1.0, 0.5]))
    assert relative(found["adjusted_p_value"][:4], expected) < EXACT
    assert np.isnan(found["adjusted_p_value"][4]) and not found["active"][4]


def test_the_compound_summary_keeps_the_summary_columns() -> None:
    _, result = small()
    summary = result.compound_summary()
    assert summary.columns == (
        "group_id",
        "series",
        "status",
        "tested",
        "reason",
        "n_genes_passing_gate",
        "p_value",
        "adjusted_p_value",
        "active",
    )
    for column in summary.columns[:6]:
        assert summary[column].tolist() == result.summary[column].tolist()


# Data, curves and printouts.


def test_a_lazy_cube_gives_the_same_screen(tmp_path: Path) -> None:
    cube, result = small()
    write_cube(cube, tmp_path / "screen.cube.zarr")
    lazy = read_cube(tmp_path / "screen.cube.zarr")
    again = run(lazy, tests=[*F_TESTS, "linear_trend", "average_change"], rng=3)
    for key, table in result.tables.items():
        assert relative(again.tables[key]["p_value"], table["p_value"]) == 0
    # The series' fit computed again reads the file.
    curve = again.curve("A549", ["g000"], series="C1", at=[0.01, 1.0])
    assert (
        relative(
            curve["log2_fold_change"],
            result.curve("A549", ["g000"], series="C1", at=[0.01, 1.0])[
                "log2_fold_change"
            ],
        )
        == 0
    )


def test_the_chapter_example_of_screens_runs() -> None:
    # The example of "Compound screens with a shared vehicle" prints the text the
    # chapter shows: compounds A to D active and inert not.
    import contextlib
    import io
    import re

    import cytepool

    chapter = Path(__file__).parents[1] / "docs/source/statistics/dose_response.md"
    section = chapter.read_text().split("(dose-compound-screens)=")[1].split("\n(")[0]
    (block,) = re.findall(r"```python\n(.*?)```", section, re.S)
    (shown,) = re.findall(r"```text\n(.*?)```", section, re.S)
    namespace: dict[str, Any] = {"cp": cytepool}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(block, namespace)  # noqa: S102
    assert printed.getvalue() == shown
    summary = namespace["summary"]
    assert summary["series"].tolist() == ["A", "B", "C", "D", "inert"]
    assert summary["active"].tolist() == [True, True, True, True, False]


def test_the_screen_printout_is_compact() -> None:
    rng = np.random.default_rng(37)
    names = [f"cmpd{c:02d}" for c in range(40)]
    cube = screen_cube(
        wells=wells_of(rng, 8, names), compounds=names, responders=(0, 1, 2), genes=80
    )
    result = run(cube)
    lines = repr(result).splitlines()
    # The header, the axis, the gate and one line of the cell type, never a line per
    # compound.
    assert len(lines) <= 10
    words = " ".join(repr(result).split())
    assert "40 series of compound against the shared vehicle 'vehicle'" in words
    assert any(
        line.strip().startswith("A549: 40 of 40 series tested") for line in lines
    )


def test_the_printout_lists_the_compounds_with_most_genes_first() -> None:
    import re

    _, result = small()
    words = " ".join(repr(result).split())
    listed = re.findall(r"(C\d) ([\d,]+)", words.split("most: ")[1])
    counts = [int(count.replace(",", "")) for _, count in listed]
    passing = np.nan_to_num(np.asarray(result.summary["n_genes_passing_gate"]))
    assert len(counts) >= 2
    assert counts == sorted((int(v) for v in passing if v > 0), reverse=True)[:5]


def test_the_check_printout_names_five_compounds_of_a_status_and_counts_the_rest() -> (
    None
):
    # Seven compounds of single wells are descriptive: five are named, two counted.
    rng = np.random.default_rng(5)
    singles = [f"s{k}" for k in range(7)]
    layout = wells_of(rng, 6, ["C0"])
    layout += [(s, dose, k % 6) for s in singles for k, dose in enumerate(DOSES)]
    cube = screen_cube(wells=layout, compounds=["C0", *singles], responders=())
    report = check_dose_design(
        cube,
        Design(cube.samples, "~ plate"),
        dose=AXIS,
        by="compound",
        shared_vehicle="vehicle",
    )
    text = " ".join(repr(report).split())
    assert "8 series, 1 inferential and 7 descriptive" in text
    named = text.split("descriptive: ")[1]
    assert named.count("(no treated dose group") == 5
    assert named.endswith("; and 2 more")


def test_plot_dose_response_draws_a_screen_series() -> None:
    pytest.importorskip("matplotlib")
    from cytepool.plotting import plot_dose_response

    _, result = small()
    axes = plot_dose_response(result, "A549", genes=["g000", "g001"], series="C1")
    assert {line.get_gid() for line in axes.get_lines()} >= {"curve"}
