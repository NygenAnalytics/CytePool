"""dose_response with averaged curves and DoseResponseResult.target_doses.

The stats functions they call, benchmark_doses and target_doses, are checked against
MuMIn, R and DoseFinding in test_model_averaging.py and test_target_doses.py. These
tests pin what dose_response adds: bounds for the genes that pass the gate, each cell
type's seed of the bootstrap and its record, the averaged curve, the refusals, and
that the stats functions given the recorded seed draw the same resamples.
"""

import math
import pickle
from functools import cache

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from cytepool import BenchmarkResponse, Cube, Design, DoseAxis, dose_response
from cytepool.dose_responses import DoseResponseResult, _cell_type_seed
from cytepool.plotting import plot_dose_response
from cytepool.simulated_dose_series import simulate_dose_series
from cytepool.stats.potency import _target_doses, benchmark_doses, target_doses
from cytepool.table import Table

AXIS = DoseAxis("dose", unit="ug/kg", metric="administered")
HALF_LOG = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
BMR = BenchmarkResponse.absolute(math.log2(1.5))


@cache
def series() -> tuple:
    return simulate_dose_series(
        HALF_LOG,
        rng=20261263,
        replicates=3,
        cell_types=["many", "few"],
        cells=[400.0, 40.0],
        n_genes=60,
        responsive=0.5,
    )


@cache
def averaged() -> DoseResponseResult:
    cube, _ = series()
    return dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="dosefinding",
        bmr=BMR,
        averaging="akaike",
        n_resamples=30,
        rng=5,
    )


def gate_calls(result: DoseResponseResult, group: str) -> np.ndarray:
    """Each curve gene's call by the gate, matched by id: a feature, or for scores a
    gene set."""
    curves = result.table(group, "curves")
    column = curves.columns[0]
    genes = curves[column].tolist()[:: len(result.curve_fits(group).models)]
    gate = result.table(group, "gate")
    calls = dict(zip(gate[column].tolist(), gate["passes_gate"].tolist(), strict=True))
    return np.array([calls[g] for g in genes], dtype=bool)


def test_averaged_bmds_are_bounded_for_the_genes_that_pass_the_gate() -> None:
    result = averaged()
    for group in result.groups:
        found = result.benchmark_doses(group)
        calls = gate_calls(result, group)
        assert 0 < calls.sum() < calls.size
        assert_array_equal(found.bounded, calls)
        assert found.model == "average" and found.n_resamples == 30
        assert found.seed == _cell_type_seed(5, group)
        assert np.all(np.isnan(found.bmdl[:, ~calls]))
        assert np.isfinite(found.bmdl[:, calls]).any()
        # The stats function given the cell type's seed draws the same resamples.
        again = benchmark_doses(
            result.curve_fits(group),
            BMR,
            model="average",
            n_resamples=30,
            rng=found.seed,
        )
        assert_array_equal(again.bmdl[:, calls], found.bmdl[:, calls])
        assert_array_equal(again.bmdu[:, calls], found.bmdu[:, calls])
        assert_array_equal(again.bmd, found.bmd)
    seeds = {result.benchmark_doses(g).seed for g in result.groups}
    assert len(seeds) == 2


def test_the_settings_record_and_printout_of_averaging() -> None:
    result = averaged()
    settings = result.settings
    assert settings["averaging"] == "akaike" and settings["n_resamples"] == 30
    assert settings["seed"] == 5
    entry = result.provenance["groups"][0]["benchmark_doses"]
    found = result.benchmark_doses(result.groups[0])
    assert entry["model"] == "average" and entry["n_resamples"] == 30
    assert entry["seed"] == found.seed
    assert entry["n_genes_bounded"] == int(found.bounded.sum())
    assert (
        entry["thresholds"]["1 SD"] == "5th and 95th percentiles of the resamples' BMDs"
    )
    text = " ".join(repr(result).split())
    assert "curves: dosefinding, constant variance; averaged by Akaike weights" in text
    assert (
        f"bootstrap bounds for {int(found.bounded.sum())} genes that pass the gate"
        in text
    )
    table = result.table(result.groups[0], "benchmark_doses")
    assert set(table["model"].tolist()) <= {"average", ""}
    back = pickle.loads(pickle.dumps(result))
    assert_array_equal(
        back.benchmark_doses("many").bmdl, result.benchmark_doses("many").bmdl
    )


def test_the_seed_is_recorded_with_curves() -> None:
    cube, _ = series()
    design = Design(cube.samples, "~ 1")
    given = dose_response(cube, design, dose=AXIS, models="dosefinding", rng=11)
    assert given.settings["seed"] == 11 and given.settings["averaging"] is None
    assert given.settings["n_resamples"] == 1000
    drawn = dose_response(cube, design, dose=AXIS, models="dosefinding")
    assert isinstance(drawn.settings["seed"], int)
    plain = dose_response(cube, design, dose=AXIS)
    assert plain.settings["seed"] is None and plain.settings["n_resamples"] is None


def test_averaging_is_refused_where_one_model_is_chosen() -> None:
    cube, _ = series()
    design = Design(cube.samples, "~ 1")
    with pytest.raises(ValueError, match="models is None"):
        dose_response(cube, design, dose=AXIS, averaging="akaike")
    with pytest.raises(ValueError, match="holds one"):
        dose_response(cube, design, dose=AXIS, models="ll4", averaging="akaike")
    with pytest.raises(ValueError, match="give one or the other"):
        dose_response(
            cube,
            design,
            dose=AXIS,
            models="epa",
            bmr=BMR,
            selection="bmds_2026",
            averaging="akaike",
        )
    with pytest.raises(ValueError, match="'averaging'"):
        dose_response(cube, design, dose=AXIS, rules="ntp_2018", averaging="akaike")
    with pytest.raises(
        ValueError,
        match=r"averaging must be None or 'akaike' \(curves averaged by their Akaike "
        r"weights\), got 'bayes'$",
    ):
        dose_response(cube, design, dose=AXIS, models="epa", averaging="bayes")
    with pytest.raises(ValueError, match="got 'Akaike' \\(did you mean 'akaike'\\?\\)"):
        dose_response(cube, design, dose=AXIS, models="epa", averaging="Akaike")
    with pytest.raises(TypeError, match="averaging must be None or 'akaike'.*got bool"):
        dose_response(cube, design, dose=AXIS, models="epa", averaging=True)
    with pytest.raises(ValueError, match="n_resamples sets the resamples"):
        dose_response(cube, design, dose=AXIS, n_resamples=100)
    with pytest.raises(ValueError, match="n_resamples"):
        dose_response(cube, design, dose=AXIS, models="epa", n_resamples=0)


def test_descriptive_cell_types_get_averaged_bmds_without_bounds() -> None:
    cube, _ = simulate_dose_series(
        [0.0, 0.1, 0.3, 1.0, 3.0, 10.0],
        replicates=[3, 1, 1, 1, 1, 1],
        cell_types=1,
        n_genes=40,
        rng=34,
    )
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="dosefinding",
        bmr=BMR,
        averaging="akaike",
        n_resamples=20,
    )
    group = result.groups[0]
    found = result.benchmark_doses(group)
    assert not found.bounds and not found.bounded.any() and found.n_resamples == 0
    assert np.isfinite(found.bmd).any() and np.isnan(found.bmdl).all()
    doses = result.target_doses(group, change=0.5)
    assert not doses.intervals and doses.target_dose.shape[1] == len(
        result.table(group, "curves")
    ) // len(result.curve_fits(group).models)


def test_target_doses_of_a_result() -> None:
    result = averaged()
    group = "many"
    fits = result.curve_fits(group)
    calls = gate_calls(result, group)
    found = result.target_doses(group, change=[0.5, -0.5])
    rows = np.flatnonzero(calls)
    ids = result.table(group, "curves")["feature_id"].tolist()[:: len(fits.models)]
    assert found.feature_ids.tolist() == [ids[r] for r in rows]
    assert found.model == "average" and found.n_resamples == 30
    seed = _cell_type_seed(5, group)
    assert found.seed == seed
    expected = _target_doses(fits, [0.5, -0.5], "average", True, 30, seed, rows, None)
    assert_array_equal(found.target_dose_lower, expected.target_dose_lower)
    # The stats function given the seed reads the same intervals at those rows.
    full = target_doses(fits, 0.5, model="average", n_resamples=30, rng=seed)
    assert_array_equal(found.target_dose_upper[0], full.target_dose_upper[0, rows])
    # A gene named has the interval it has among the gated genes.
    named = result.target_doses(group, change=[0.5, -0.5], genes=ids[rows[1]])
    assert_array_equal(named.target_dose_lower[:, 0], found.target_dose_lower[:, 1])
    assert named.table()["feature_id"].tolist() == [ids[rows[1]]] * 2


def test_target_doses_without_intervals() -> None:
    """intervals=False reads the target doses alone, the same doses the run's
    intervals come with."""
    result = averaged()
    with_intervals = result.target_doses("many", change=0.5)
    alone = result.target_doses("many", change=0.5, intervals=False)
    assert not alone.intervals and alone.n_resamples == 0 and alone.seed is None
    assert_array_equal(alone.target_dose, with_intervals.target_dose)
    assert np.isnan(alone.target_dose_lower).all()
    assert alone.feature_ids.tolist() == with_intervals.feature_ids.tolist()
    with pytest.raises(TypeError, match="intervals"):
        result.target_doses("many", change=0.5, intervals="no")


def test_target_doses_without_averaging_read_the_best_curves() -> None:
    cube, _ = series()
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="dosefinding",
        n_resamples=20,
        rng=2,
    )
    found = result.target_doses("many", change=0.5)
    assert found.model == "best"
    fits = result.curve_fits("many")
    assert set(found.gene_models) <= set(fits.models)


def test_target_doses_are_refused_without_their_inputs() -> None:
    result = averaged()
    with pytest.raises(ValueError, match="finite and not 0"):
        result.target_doses("many", change=0.0)
    with pytest.raises(KeyError, match="no curves"):
        dose_response(
            series()[0], Design(series()[0].samples, "~ 1"), dose=AXIS
        ).target_doses("many", change=0.5)
    with pytest.raises(KeyError, match="gene_9999"):
        result.target_doses("many", change=0.5, genes="gene_9999")
    cube = series()[0]
    ruled = dose_response(
        cube, Design(cube.samples, "~ 1"), dose=AXIS, rules="ntp_2018"
    )
    with pytest.raises(ValueError, match="rules='ntp_2018' chooses each gene's model"):
        ruled.target_doses("many", change=0.5)


@cache
def low_keeps_three_dose_groups() -> Cube:
    """A series whose cell type "low" keeps the vehicle and the two lowest doses, too
    few dose groups for the spline the design asks for, so its gate does not run."""
    cube, _ = simulate_dose_series(
        [0.0, 0.1, 0.3, 1.0, 3.0, 10.0],
        replicates=3,
        cell_types=["all", "low"],
        cells=300.0,
        n_genes=40,
        responsive=0.5,
        rng=11,
    )
    n_cells = np.array(cube.n_cells, copy=True)
    n_cells[:, 1] = [300] * 9 + [5] * 9
    return Cube(
        {"counts": np.stack([cube.layer("counts", g) for g in range(cube.n_groups)])},
        samples=cube.samples,
        groups=cube.groups,
        features=cube.features,
        n_cells=n_cells,
    )


def test_averaged_bmds_have_no_bounds_where_the_gate_did_not_run() -> None:
    """No gene passes a gate that did not run: that cell type's averaged BMDs come
    without bounds, its resamples and seed recorded, while the other cell type bounds
    the genes that pass its gate."""
    cube = low_keeps_three_dose_groups()
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="epa",
        bmr=BMR,
        averaging="akaike",
        n_resamples=20,
        rng=2,
    )
    assert ("low", "gate") not in result.tables
    low = result.benchmark_doses("low")
    assert low.n_resamples == 20
    assert low.seed == _cell_type_seed(result.settings["seed"], "low")
    assert not low.bounded.any() and np.isfinite(low.bmd).any()
    assert np.isnan(low.bmdl).all() and np.isnan(low.bmdu).all()
    full = result.benchmark_doses("all")
    assert_array_equal(full.bounded, gate_calls(result, "all"))
    assert full.bounded.any()
    assert np.isfinite(full.bmdl[:, full.bounded]).any()
    printout = " ".join(str(result).split())
    assert "bootstrap bounds for 0 genes that pass the gate" in printout


def test_target_doses_name_genes_where_the_gate_did_not_run() -> None:
    """A cell type of the vehicle and the two lowest doses cannot estimate the spline
    the design asks for, so its gate does not run: its curves' target doses need the
    genes named, and then come with intervals."""
    cube = low_keeps_three_dose_groups()
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="epa",
        averaging="akaike",
        n_resamples=20,
        rng=2,
    )
    assert ("low", "gate") not in result.tables
    with pytest.raises(KeyError, match="the gate was not run in 'low': its test"):
        result.target_doses("low", change=0.5)
    n_models = len(result.curve_fits("low").models)
    genes = result.table("low", "curves")["feature_id"].tolist()[::n_models][:2]
    named = result.target_doses("low", change=[0.5, -0.5], genes=genes)
    assert named.feature_ids.tolist() == genes and named.n_resamples == 20


def test_the_averaged_curve_is_the_weighted_sum_of_the_models_curves() -> None:
    result = averaged()
    group = "many"
    fits = result.curve_fits(group)
    ids = result.table(group, "curves")["feature_id"].tolist()[:: len(fits.models)]
    genes = ids[:3]
    curve = result.curve(group, genes, model="average")
    assert set(curve["model"].tolist()) == {"average"}
    expected = np.zeros(len(curve))
    for m, name in enumerate(fits.models):
        weights = np.repeat(np.nan_to_num(fits.akaike_weight[:3, m]), len(curve) // 3)
        expected += weights * np.asarray(
            result.curve(group, genes, model=name)["log2_fold_change"], dtype=float
        )
    assert_allclose(
        np.asarray(curve["log2_fold_change"], dtype=float),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )
    with pytest.raises(
        ValueError, match="'averages' is not one of the curves of 'many', .*'average'"
    ):
        result.curve(group, genes, model="averages")
    cube, _ = series()
    one_model = dose_response(
        cube, Design(cube.samples, "~ 1"), dose=AXIS, models="ll4", groups="many"
    )
    with pytest.raises(ValueError, match="'ll4' holds one; pass model='best'"):
        one_model.curve("many", genes[0], model="average")


def test_the_figure_draws_the_averaged_curve() -> None:
    """The averaged curve, dashed, beside the best model's drawn into the same Axes:
    the legend keeps the first figure's entry and adds the second's."""
    import matplotlib

    matplotlib.use("Agg")
    result = averaged()
    group = "many"
    fits = result.curve_fits(group)
    gene = result.table(group, "curves")["feature_id"].tolist()[0]
    ax = plot_dose_response(result, group, genes=gene, model="best")
    plot_dose_response(result, group, genes=gene, model="average", ax=ax)
    best, average = (item for item in ax.get_lines() if item.get_gid() == "model_curve")
    curve = result.curve(group, gene, model="average")
    assert_allclose(
        average.get_ydata(), np.asarray(curve["log2_fold_change"], dtype=float)
    )
    assert best.get_linestyle() == "-" and average.get_linestyle() == "--"
    legend = ax.get_legend()
    labels = [text.get_text() for text in legend.get_texts()]
    chosen = fits.models[fits.best[0]]
    assert labels == [f"{gene} ({chosen})", f"{gene} (average)"]
    assert [h.get_linestyle() for h in legend.legend_handles] == ["-", "--"]
    assert len(fits.models) == 4


def test_points_of_departure_read_averaged_benchmark_doses() -> None:
    """The genes that pass the gate enter with their averaged BMDs and bootstrap
    bounds, and a run without the top dose averages again with the same settings."""
    from cytepool import points_of_departure
    from cytepool._reruns import dose_response_arguments

    result = averaged()
    arguments = dose_response_arguments(result, potency=True)
    assert arguments["averaging"] == "akaike" and arguments["n_resamples"] == 30
    assert "averaging" not in dose_response_arguments(result, potency=False)
    found = points_of_departure(result, rules="25th_gene", n_random_collections=0)
    entered = found.table("many", "genes")
    doses = result.benchmark_doses("many")
    ids = list(doses.feature_ids)
    for gene, bmdl in zip(
        entered["feature_id"].tolist(), entered["bmdl"].tolist(), strict=True
    ):
        g = ids.index(gene)
        assert doses.bounded[g] and bmdl == doses.bmdl[0, g]
    again = points_of_departure(result, rules="25th_gene", without_top_dose=True)
    assert again.summary["group_id"].tolist()


def test_bounds_that_miss_the_bmd_are_reported_as_they_are() -> None:
    """Percentile bounds need not hold the BMD: a BMDL above it keeps its value, the
    flags read the ratio below 1 as no failure, and the points of departure of a table
    refuse it with the reason."""
    import dataclasses

    from cytepool import gene_set_benchmark_doses

    result = averaged()
    doses = result.benchmark_doses("many")
    g = int(np.flatnonzero(doses.bounded & np.isfinite(doses.bmd[0]))[0])
    bmdl = np.array(doses.bmdl)
    bmdl[0, g] = 1.5 * doses.bmd[0, g]
    moved = dataclasses.replace(doses, bmdl=bmdl)
    table = moved.table(flags="efsa_2022")
    assert "BMD / BMDL > 20" not in table["flags_efsa_2022"][g]
    assert moved.bmdl[0, g] > moved.bmd[0, g]
    gene = str(doses.feature_ids[g])
    genes = Table(
        {
            "feature_id": [gene],
            "bmd": [float(moved.bmd[0, g])],
            "bmdl": [float(moved.bmdl[0, g])],
            "bmdu": [float(moved.bmdu[0, g])],
        }
    )
    with pytest.raises(ValueError, match="at most the BMD"):
        gene_set_benchmark_doses(genes, {"a": [gene]}, measured_genes=[gene])


def test_the_chapter_s_examples_of_averaged_curves_and_target_doses() -> None:
    """The potency chapter's examples of averaged curves and target doses, on the
    series of its first example, and the numbers its text states."""
    import re
    from pathlib import Path

    chapter = (
        Path(__file__).parents[1] / "docs" / "source" / "statistics" / "potency.md"
    )
    text = chapter.read_text()
    words = " ".join(text.split())
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    namespace: dict = {}
    exec(blocks[0], namespace)  # noqa: S102
    exec(next(b for b in blocks if 'averaging="akaike"' in b and "bmr" in b), namespace)  # noqa: S102
    averaged = namespace["averaged"]
    printed = " ".join(repr(averaged).split())
    line = (
        "BMDs at a change of 0.584963: 127 within the doses, 1 below the lowest dose, "
        "689 not reached"
    )
    assert line in printed and f"`{line}`" in words
    assert "bootstrap bounds for 88 genes that pass the gate" in printed
    doses = namespace["doses"]
    best = namespace["result"].benchmark_doses("hepatocyte")
    row = [b.label for b in best.benchmark_responses].index("change of 0.584963")
    gated = doses.bounded
    found = gated & np.isfinite(doses.bmd[0]) & np.isfinite(doses.bmdl[0])
    assert (
        f"Of the {int(gated.sum())} genes that pass the gate, {int(found.sum())} have "
        "an averaged BMD with both bounds" in words
    )
    ratio = f"{np.median(doses.bmd[0][found] / best.bmd[row][found]):.2f}"
    assert f"a median of {ratio} times their best models' BMDs" in words
    infinite = [
        int(np.isinf(doses.bmdu[0][found]).sum()),
        int(np.isinf(best.bmdu[row][found]).sum()),
    ]
    assert (
        f"{infinite[0]} of their BMDUs are infinite, against {infinite[1]} of the "
        "best models'" in words
    )
    # The widths where both methods' bounds are closed.
    with np.errstate(divide="ignore", invalid="ignore"):
        widths = [
            np.log10(doses.bmdu[0] / doses.bmdl[0]),
            np.log10(best.bmdu[row] / best.bmdl[row]),
        ]
    closed = gated & np.isfinite(widths[0]) & np.isfinite(widths[1])
    medians = [f"{np.median(w[closed]):.2f}" for w in widths]
    assert (
        f"for {int(closed.sum())} genes, the bootstrap bounds span a median of "
        f"{medians[0]} log10 units, against {medians[1]}" in words
    )
    # Coverage over the gated genes whose true BMD lies within the doses, a gene
    # without an averaged BMD counting as missing it.
    truth = namespace["truth"]
    true = truth.benchmark_doses(
        "hepatocyte", list(doses.feature_ids), log2_change=np.log2(1.5)
    )
    inside = gated & np.isfinite(true) & (true >= 0.01) & (true <= 30)
    with np.errstate(invalid="ignore"):
        held = [
            int(np.sum(((lower <= true) & (true <= upper))[inside]))
            for lower, upper in (
                (doses.bmdl[0], doses.bmdu[0]),
                (best.bmdl[row], best.bmdu[row]),
            )
        ]
    missing = int(np.sum(inside & ~np.isfinite(doses.bmd[0])))
    assert (
        f"Of the {int(inside.sum())} genes that pass the gate and whose true BMD lies "
        f"within the doses, BMDL to BMDU holds it for {held[0]}, the {missing} without "
        "an averaged BMD counting as missing it, and the best models' profile bounds "
        f"for {held[1]}" in words
    )
    exec(next(b for b in blocks if "target_doses" in b), namespace)  # noqa: S102
    clinical, targets = namespace["clinical"], namespace["targets"]
    gated = int(np.count_nonzero(clinical.table("hepatocyte", "gate")["passes_gate"]))
    assert f"The MCP step passes {gated} of the hepatocytes' genes" in words
    printed = repr(targets)
    for i in range(2):
        line = printed.splitlines()[1 + i].strip()
        assert f"`{line}`" in words
    within = targets.status[0] == "within the doses"
    closed = (
        within
        & np.isfinite(targets.target_dose_upper[0])
        & (targets.target_dose_lower[0] > 0)
    )
    assert (
        f"Of the {int(within.sum())} rises within the doses, {int(closed.sum())} have an interval closed at both ends"
        in words
    )
    falls = targets.status[1] == "within the doses"
    assert set(targets.status[0][falls]) == {"not reached"}
    assert (
        f"none of the {int(falls.sum())} genes whose fall of 1 lies within the doses "
        "reaches a rise there" in words
    )


def test_averaging_and_target_doses_on_scores() -> None:
    """Scores of gene sets along dose, as signatures give them: the target doses'
    rows are the sets that pass the gate, named by set, with the intervals that the
    stats function gives at those rows from the cell type's seed, and the averaged
    BMDs are bounded for the sets the gate calls."""
    from types import MappingProxyType

    from cytepool import GeneSets, PathwayScores

    rng = np.random.default_rng(20261267)
    x = np.repeat(np.array(HALF_LOG), 3)
    ids = [f"s{i}" for i in range(x.size)]
    names = ["falls", "falls_late", "rises", "flat_1", "flat_2", "flat_3", "flat_4"]
    curves = [-0.6 * x / (0.3 + x), -0.5 * x / (3.0 + x), 0.4 * x / (1.0 + x)]
    curves += [np.zeros(x.size)] * 4
    scores = PathwayScores(
        np.column_stack([c + rng.normal(0.0, 0.08, x.size) for c in curves]),
        Table({"profile_id": ids, "sample_id": ids, "dose": x.tolist()}),
        GeneSets({name: [f"{name}_{i}" for i in range(20)] for name in names}),
        "gsva",
        MappingProxyType({"group": "hep"}),
    )
    design = Design(scores.profiles.select(["sample_id", "dose"]), "~ 1")
    result = dose_response(
        scores,
        design,
        dose=AXIS,
        models="dosefinding",
        bmr=BMR,
        averaging="akaike",
        n_resamples=20,
        rng=3,
    )
    group = result.groups[0]
    fits = result.curve_fits(group)
    calls = gate_calls(result, group)
    assert 0 < calls.sum() < calls.size
    rows = np.flatnonzero(calls)
    sets = result.table(group, "curves")["gene_set"].tolist()[:: len(fits.models)]
    found = result.target_doses(group, change=-0.2)
    assert found.feature_ids.tolist() == [sets[r] for r in rows]
    assert found.seed == _cell_type_seed(3, group)
    full = target_doses(fits, -0.2, model="average", n_resamples=20, rng=found.seed)
    assert_array_equal(found.target_dose_lower[0], full.target_dose_lower[0, rows])
    assert_array_equal(found.target_dose_upper[0], full.target_dose_upper[0, rows])
    assert np.isfinite(found.target_dose[0]).any()
    doses = result.benchmark_doses(group)
    assert_array_equal(doses.bounded, calls)
    assert doses.feature_ids.tolist() == sets


def test_the_record_describes_averaging() -> None:
    """OECD's items of the BMD's estimation, model averaging, its interval and model
    selection, and the methods paragraph, under averaging='akaike'."""
    result = averaged()
    doses = result.benchmark_doses("many")
    items = result.record("many")["oecd_2023"]["items"]
    averaged_by = "averaged over the set's models by their Akaike weights, from AICc"
    assert items["4.3.5.1"]["report"].startswith(
        "parametric: DoseFinding's Emax, sigmoid Emax, exponential and quadratic "
        "models, the set 'dosefinding',"
    )
    assert items["4.3.5.2"]["report"] == f"each gene's curve {averaged_by}"
    assert items["4.3.5.4"]["report"].startswith(
        "the curves of the set's models fitted to each gene, weighted by their Akaike "
        "weights from AICc and summed into one curve"
    )
    assert items["4.3.5.8"]["report"] == (
        "one-sided 95% bootstrap bounds, BMDL and BMDU, together a 90% interval: the "
        "5th and 95th percentiles of the BMDs of 30 resamples of each gene's "
        "dose-group means, each refitted with every model and averaged again, for the "
        f"{int(doses.bounded.sum())} genes that pass the gate, drawn from the cell "
        f"type's seed {doses.seed}"
    )
    assert items["4.3.5.11"] == {
        "item": "Model Selection",
        "report": "NA",
        "reason": f"each gene's curve is {averaged_by}, so none is chosen",
    }
    text = " ".join(result.methods_text().split())
    assert f"each gene's curve was {averaged_by} (Burnham and Anderson 2002;" in text
    assert (
        "were read on the averaged curves within the doses and came with one-sided "
        "95% bootstrap bounds, BMDL and BMDU, from 30 resamples of the dose-group "
        "means, each refitted with every model and averaged again (Bornkamp et al. "
        "2026)" in text
    )
    assert "profile-likelihood" not in text and "kept the model of lowest" not in text
