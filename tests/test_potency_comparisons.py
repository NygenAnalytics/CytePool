"""compare_potency: EC50 ratios of genes between two cell types that share samples.

References independent of the code under test: curves and covariances written here;
R 4.4.3's multivariate linear model and the covariance formula coded in R
(``tests/data/potency_comparison/mlm.json``, ``covariance.json``); scipy's fits,
profiles and tests from the documented model, in a process that never imports
CytePool (``profiles.json``, ``tcdd.json``); drc 4.0-0 (``drc.json``); CytePool's own
linear model fitted to unit vectors; simulation; and invariants.
``validation/potency_comparison.py`` writes the fixtures.
"""

import json
import math
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cytepool import (
    BenchmarkResponse,
    Cube,
    Design,
    DoseAxis,
    PotencyComparison,
    compare_potency,
    composition_dose_response,
    dose_response,
    limma_trend,
    simulate_dose_series,
)
from cytepool._masked_arrays import read_only
from cytepool.potency_comparisons import (
    FITS,
    _CellType,
    _cell_types,
    _compare_curves,
    _compare_values,
    _constant_pair,
    _correlation_df,
    _Covariance,
    _deviances_at,
    _cross_block,
    _equivalence_root,
    _fit_data,
    _gene_ratios,
    _grid_value,
    _group_design,
    _hill_curves,
    _level_projection,
    _mean_operators,
    _psi_bounds,
    _ratio_profile,
    _refine,
    _refine_starts,
    _residual_correlation,
    _search_inputs,
    _separate_starts,
    _shared_covariance,
    _shared_positions,
)
from cytepool.stats._dose_curve_search import whiten
from cytepool.stats.distributions import f_ppf
from cytepool.stats.dose_curves import fit_dose_curves
from cytepool.stats.linear_models import contrasts_fit, fit_linear_model
from cytepool.stats.multiple_testing import adjust_p_values

DATA = Path(__file__).parent / "data" / "potency_comparison"
TCDD = Path(__file__).parent / "data" / "tcdd_liver_dose_response"
AXIS = DoseAxis("dose", unit="ug/kg", metric="administered")
HALF_LOG = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
EXACT, CLOSE = 1e-10, 1e-6


def hill(x: np.ndarray, slope: float, ec50: float) -> np.ndarray:
    """The Hill fraction of change, 1 / (1 + (e / x)^s), 0 at dose 0."""
    positive = np.where(x > 0, x, 1.0)
    return np.where(x > 0, 1.0 / (1.0 + (ec50 / positive) ** slope), 0.0)


def draw(
    rng: np.random.Generator,
    n_genes: int,
    r: float,
    ratio: float = 1 / 3,
    doses: list[float] = HALF_LOG,
    replicates: int = 3,
    sd: tuple[float, float] = (0.25, 0.25),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Values of two cell types around Hill curves of one shape, each sample's two
    errors correlated r, the EC50 ratio given."""
    x = np.repeat(np.asarray(doses, float), replicates)
    y1 = np.empty((x.size, n_genes))
    y2 = np.empty((x.size, n_genes))
    for g in range(n_genes):
        slope = rng.uniform(1.0, 2.5)
        change = rng.uniform(1.5, 3.0) * rng.choice([-1.0, 1.0])
        e2 = math.exp(rng.uniform(math.log(0.1), math.log(1.0)))
        z1 = rng.standard_normal(x.size)
        z2 = r * z1 + math.sqrt(1 - r * r) * rng.standard_normal(x.size)
        y1[:, g] = 6.0 + change * hill(x, slope, ratio * e2) + sd[0] * z1
        y2[:, g] = 4.0 + change * hill(x, slope, e2) + sd[1] * z2
    return x, y1, y2


def reference(name: str) -> dict:
    return json.loads((DATA / name).read_text())


def p_scaled(ours: float, theirs: float) -> float:
    scale = max(theirs, 1e-300) * max(1.0, abs(math.log(max(theirs, 1e-300))))
    return abs(ours - theirs) / scale


# ---------------------------------------------------------------------------------------
# Curves written here
# ---------------------------------------------------------------------------------------


def test_a_shifted_curve_gives_its_ratio() -> None:
    x = np.repeat(np.asarray(HALF_LOG), 3)
    # Noise of mean 0 in every dose group: the means lie on the curves exactly.
    y1 = 6.0 + 2.0 * hill(x, 1.5, 0.1) + np.tile([-0.2, 0.0, 0.2], 9)
    y2 = 4.0 + 2.0 * hill(x, 1.5, 0.3) + np.tile([0.05, -0.15, 0.1], 9)
    found = _compare_values((x, x), (y1[:, None], y2[:, None]))
    assert np.all(found.weighted_sum_of_squares[0] < 1e-12)
    np.testing.assert_allclose(found.ec50_ratio[0], 1 / 3, rtol=1e-6)
    np.testing.assert_allclose(found.ec50[0, :, 0], 0.1, rtol=1e-6)
    np.testing.assert_allclose(found.ec50[0, :, 1], 0.3, rtol=1e-6)
    np.testing.assert_allclose(found.hill_slope[0], 1.5, rtol=1e-6)
    np.testing.assert_allclose(found.bottom_plateau[0, :, 0], 6.0, rtol=1e-8)
    np.testing.assert_allclose(found.bottom_plateau[0, :, 1], 4.0, rtol=1e-8)
    np.testing.assert_allclose(
        found.top_plateau[0] - found.bottom_plateau[0], 2.0, rtol=1e-6
    )
    # Nothing that the shared fits share differs from free shapes.
    np.testing.assert_allclose(found.shape_p_value[0, :2], 1.0, atol=1e-9)
    assert np.all(found.ec50_ratio_lower[0] < 1 / 3)
    assert np.all(1 / 3 < found.ec50_ratio_upper[0])
    assert np.all(found.p_value[0] < 1e-3)


def test_a_flat_gene_has_an_open_interval() -> None:
    x = np.repeat(np.asarray(HALF_LOG), 3)
    y1 = 6.0 + np.tile([-0.2, 0.0, 0.2], 9)
    y2 = 4.0 + np.tile([0.1, -0.2, 0.1], 9)
    found = _compare_values((x, x), (y1[:, None], y2[:, None]))
    # Every ratio fits flat means alike: the profile is flat at 0.
    np.testing.assert_array_equal(found.ec50_ratio_lower[0], 0.0)
    np.testing.assert_array_equal(found.ec50_ratio_upper[0], np.inf)
    np.testing.assert_allclose(found.p_value[0], 1.0, atol=1e-9)


def test_a_flat_gene_is_not_equivalent_at_any_fold() -> None:
    # The open interval [0, inf) holds every ratio, so no margin within the ratios the
    # EC50 bounds allow is passed, and a margin beyond them, where equivalence would
    # hold by construction, is refused. At these doses the bounds allow ratios up to
    # 150 / 0.0001 = 1.5e6.
    x = np.repeat(np.asarray(HALF_LOG), 3)
    y1 = 6.0 + np.tile([-0.2, 0.0, 0.2], 9)
    y2 = 4.0 + np.tile([0.1, -0.2, 0.1], 9)
    for fold in (3.0, 1e5, 1.4e6):
        found = _compare_values((x, x), (y1[:, None], y2[:, None]), fold=fold)
        assert np.all(found.ec50_ratio_upper[0] == np.inf)
        assert np.all(found.equivalence_p_value[0] >= 0.5 - 1e-9), fold
    with pytest.raises(ValueError, match="up to 1,500,000-fold either way"):
        _compare_values((x, x), (y1[:, None], y2[:, None]), fold=1.6e6)


def test_rising_and_falling_curves_do_not_share_a_shape() -> None:
    x = np.repeat(np.asarray(HALF_LOG), 3)
    y1 = 6.0 + 2.0 * hill(x, 1.5, 0.3) + np.tile([-0.1, 0.0, 0.1], 9)
    y2 = 6.0 - 2.0 * hill(x, 1.5, 0.3) + np.tile([0.1, -0.1, 0.0], 9)
    found = _compare_values((x, x), (y1[:, None], y2[:, None]))
    # One change for both cell types cannot rise in one and fall in the other; one
    # slope with a change each can.
    assert found.shape_p_value[0, 0] < 1e-10
    assert found.shape_p_value[0, 1] > 0.5
    np.testing.assert_allclose(found.ec50_ratio[0, 1:], 1.0, rtol=1e-6)
    assert found.hill_slope[0, 2, 0] > 0 > found.hill_slope[0, 2, 1]


def test_swapping_the_cell_types_inverts_the_ratio() -> None:
    rng = np.random.default_rng(1)
    x, y1, y2 = draw(rng, 3, 0.6, ratio=1 / 3)
    ahead = _compare_values((x, x), (y1, y2), fold=3.0)
    behind = _compare_values((x, x), (y2, y1), fold=3.0)
    np.testing.assert_allclose(behind.ec50_ratio, 1.0 / ahead.ec50_ratio, rtol=1e-7)
    np.testing.assert_allclose(
        behind.ec50_ratio_lower, 1.0 / ahead.ec50_ratio_upper, rtol=1e-7
    )
    np.testing.assert_allclose(
        behind.ec50_ratio_upper, 1.0 / ahead.ec50_ratio_lower, rtol=1e-7
    )
    for name in (
        "p_value",
        "shape_p_value",
        "lack_of_fit_p_value",
        "equivalence_p_value",
    ):
        np.testing.assert_allclose(
            getattr(behind, name), getattr(ahead, name), rtol=1e-6
        )
    np.testing.assert_allclose(behind.ec50[:, :, ::-1], ahead.ec50, rtol=1e-7)


def test_a_cell_type_without_a_dose_group_keeps_its_own_bounds() -> None:
    rng = np.random.default_rng(2)
    x, y1, y2 = draw(rng, 2, 0.5)
    kept = x != 3.0  # cell type 2 lost its 3 ug/kg group
    samples = [f"s{i}" for i in range(x.size)]
    ahead = _compare_values(
        (x, x[kept]),
        (y1, y2[kept]),
        ([*samples], [s for s, k in zip(samples, kept) if k]),
    )
    behind = _compare_values(
        (x[kept], x),
        (y2[kept], y1),
        ([s for s, k in zip(samples, kept) if k], [*samples]),
    )
    assert ahead.n_shared_samples == int(kept.sum())
    np.testing.assert_allclose(behind.ec50_ratio, 1.0 / ahead.ec50_ratio, rtol=1e-7)
    np.testing.assert_allclose(
        behind.ec50_ratio_upper, 1.0 / ahead.ec50_ratio_lower, rtol=1e-7
    )
    np.testing.assert_allclose(behind.p_value, ahead.p_value, rtol=1e-6)


def test_a_cell_type_without_its_top_dose_keeps_its_own_ec50_bounds() -> None:
    # The second cell type lost its top dose, 30 ug/kg: its EC50s are bounded by 5 x 10
    # = 50, not by the first cell type's 5 x 30. Its means rise as a power of dose,
    # which a Hill curve fits best with its EC50 at that bound.
    x = np.repeat(np.asarray(HALF_LOG), 3)
    kept = x != 30.0
    samples = [f"s{i}" for i in range(x.size)]
    second = [s for s, k in zip(samples, kept, strict=True) if k]
    y1 = 6.0 + 2.0 * hill(x, 1.5, 0.1) + np.tile([-0.05, 0.0, 0.05], 9)
    y2 = (4.0 + 0.02 * x**2 + np.tile([0.05, -0.15, 0.1], 9) / 3)[kept]
    found = _compare_values((x, x[kept]), (y1[:, None], y2[:, None]), (samples, second))
    free = FITS.index("free_shapes")
    assert found.ec50[0, free, 1] == pytest.approx(50.0, rel=1e-9)
    assert "ec50" in found.parameters_at_bounds[0, free, 1]
    # Both orientations: the same minima, and intervals inverted and swapped.
    swapped = _compare_values(
        (x[kept], x), (y2[:, None], y1[:, None]), (second, samples)
    )
    np.testing.assert_allclose(
        swapped.weighted_sum_of_squares, found.weighted_sum_of_squares, rtol=1e-10
    )
    np.testing.assert_allclose(
        swapped.ec50_ratio_lower, 1 / found.ec50_ratio_upper, rtol=1e-7
    )
    np.testing.assert_allclose(
        swapped.ec50_ratio_upper, 1 / found.ec50_ratio_lower, rtol=1e-7
    )


def test_doses_scaled_and_values_shifted() -> None:
    rng = np.random.default_rng(3)
    x, y1, y2 = draw(rng, 2, 0.6)
    base = _compare_values((x, x), (y1, y2), fold=3.0)
    scaled = _compare_values((1000.0 * x, 1000.0 * x), (y1, y2), fold=3.0)
    np.testing.assert_allclose(scaled.ec50, 1000.0 * base.ec50, rtol=1e-6)
    np.testing.assert_allclose(scaled.ec50_ratio, base.ec50_ratio, rtol=1e-6)
    np.testing.assert_allclose(scaled.p_value, base.p_value, rtol=1e-5)
    shifted = _compare_values((x, x), (y1 + 3.0, y2), fold=3.0)
    np.testing.assert_allclose(
        shifted.bottom_plateau[:, :, 0], base.bottom_plateau[:, :, 0] + 3.0, rtol=1e-8
    )
    np.testing.assert_allclose(shifted.ec50_ratio, base.ec50_ratio, rtol=1e-6)
    np.testing.assert_allclose(
        shifted.equivalence_p_value, base.equivalence_p_value, rtol=1e-5
    )


def test_the_correlation_moves_the_interval_its_way() -> None:
    # The same means of two cell types whose curves coincide along dose, under a cross
    # block of +0.8, 0 and -0.8: the two EC50s then read the same dose groups, so a
    # positive correlation narrows the ratio's interval, as it narrows a difference's,
    # and a negative one widens it.
    rng = np.random.default_rng(4)
    x, y1, y2 = draw(rng, 1, 0.0, ratio=1.0)
    sides, base = _constant_pair((x, x), (y1, y2))
    operators = []
    for y, side in zip((y1, y2), sides, strict=True):
        found, _, _ = _mean_operators(
            _group_design(x, np.asarray(side.fits.doses)), np.eye(9), None, y
        )
        operators.append(found)
    everyone = np.arange(x.size)
    widths = []
    for rho in (0.8, 0.0, -0.8):
        scale = [np.sqrt(np.asarray(side.fits.covariance_scale)) for side in sides]
        cross = _cross_block(
            operators[0],
            operators[1],
            everyone,
            everyone,
            np.array([rho]),
            scale[0],
            scale[1],
        )
        covariance = base.covariance.copy()
        covariance[0, :9, 9:] = cross[0]
        covariance[0, 9:, :9] = cross[0].T
        result = _compare_curves(
            sides,
            _Covariance(covariance, np.array([rho]), base.tau, 27),
            None,
            None,
            "ug/kg",
            "constant",
        )
        widths.append(
            math.log(result.ec50_ratio_upper[0, 0] / result.ec50_ratio_lower[0, 0])
        )
    assert widths[0] < widths[1] < widths[2]


def test_the_interval_and_the_test_of_equal_potency_agree() -> None:
    # 1 lies outside the 95% interval exactly when p < 0.05, where the profile rises
    # on each side of the estimate.
    rng = np.random.default_rng(5)
    x, y1, y2 = draw(rng, 12, 0.6, ratio=1.0, sd=(0.6, 0.6))
    found = _compare_values((x, x), (y1, y2))
    outside = (found.ec50_ratio_lower > 1.0) | (found.ec50_ratio_upper < 1.0)
    np.testing.assert_array_equal(outside, found.p_value < 0.05)
    assert outside.any() and not outside.all()


def test_equivalence_agrees_with_the_90_percent_interval(monkeypatch) -> None:
    # The two one-sided tests at 5% declare equivalence within 3-fold exactly when the
    # 90% interval lies within [1/3, 3], where the profile rises on each side.
    rng = np.random.default_rng(6)
    x, y1, y2 = draw(rng, 12, 0.6, ratio=2.0, sd=(0.5, 0.5))
    found = _compare_values((x, x), (y1, y2), fold=3.0)
    import cytepool.potency_comparisons as module

    monkeypatch.setattr(module, "LEVEL", 0.90)
    narrow = _compare_values((x, x), (y1, y2), fold=3.0)
    within = (narrow.ec50_ratio_lower >= 1 / 3) & (narrow.ec50_ratio_upper <= 3.0)
    np.testing.assert_array_equal(within, found.equivalence_p_value <= 0.05)
    assert within.any() and not within.all()


def test_equivalence_reads_the_smallest_deviance_of_the_null_region() -> None:
    scan = np.linspace(-6.0, 6.0, 49)
    margin = math.log(3.0)
    # A deviance with its minimum at the estimate, 0.2, a ridge at the margin, and a
    # second basin of deviance 1 at 4.5, beyond it.
    deviance = (scan - 0.2) ** 2 * 4.0
    deviance = np.minimum(deviance, 1.0 + (scan - 4.5) ** 2 * 4.0)
    at_edge = (margin - 0.2) ** 2 * 4.0
    high = _equivalence_root(1, 0.2, margin, at_edge, scan, deviance)
    assert high == pytest.approx(1.0)  # the basin's, not the margin's 3.24
    low = _equivalence_root(0, 0.2, margin, (-margin - 0.2) ** 2 * 4.0, scan, deviance)
    assert low == pytest.approx(math.sqrt((-margin - 0.2) ** 2 * 4.0))
    # An estimate inside the null region gives a negative root.
    assert _equivalence_root(1, 1.5, margin, 0.3, scan, deviance) == pytest.approx(
        -math.sqrt(0.3)
    )


def test_a_fit_short_of_its_maximum_gets_no_interval() -> None:
    rng = np.random.default_rng(7)
    x, y1, y2 = draw(rng, 1, 0.5)
    sides, covariance = _constant_pair((x, x), (y1, y2))
    found = _compare_curves(sides, covariance, None, None, "ug/kg", "constant")
    means = np.r_[sides[0].fits.means[0], sides[1].fits.means[0]]
    root = np.tril(np.linalg.inv(np.linalg.cholesky(covariance.covariance[0])))
    z = np.zeros(18)
    whiten(root, means.reshape((18, 1)), z.reshape((18, 1)))
    u, inverse = np.zeros((18, 2)), np.zeros((2, 2))
    rest, total = _level_projection(9, root, z, u, inverse)
    log_x, first, slopes, _, _, bounds, scan, n_logs, _ = _search_inputs(sides, None)
    phi = np.array(
        [
            abs(found.hill_slope[0, 0, 0]),
            abs(found.hill_slope[0, 0, 1]),
            math.log(found.ec50[0, 0, 0]),
            math.log(found.ec50[0, 0, 1]),
        ]
    )
    ends, equivalence = np.full(2, np.nan), np.full(2, np.nan)
    threshold = float(f_ppf(0.95, 1.0, float(found.df[0])))
    best = float(found.weighted_sum_of_squares[0, 0])
    gene = (log_x, first, root, z, rest, total, u, inverse, slopes, n_logs, bounds)
    arguments = (0, gene, scan, phi)
    # The fit's objective reported 1 above its minimum: profiles beat it.
    _, short = _ratio_profile(
        *arguments, best + 1.0, threshold, math.nan, ends, equivalence
    )
    assert short
    _, short = _ratio_profile(*arguments, best, threshold, math.nan, ends, equivalence)
    assert not short
    # A fit reported far above its minimum: the profile at a ratio of 1 and at the
    # margins beats it too.
    found_at = np.full(3, np.nan)
    m = scan.size
    optima, values = np.full((m, 2, 4), np.nan), np.full((m, 2), np.inf)
    beaten = _deviances_at(
        0,
        gene,
        scan,
        phi,
        best + 1e3,
        np.array([0.0, -math.log(3.0), math.log(3.0)]),
        optima,
        values,
        found_at,
    )
    # Against the true minimum, no profile lies below it.
    assert beaten and np.all(found_at + 1e3 >= -1e-6)
    # The whole profile then lies within the threshold: an open interval, and no
    # interval or test computed.
    open_ends, open_equivalence = np.full(2, np.nan), np.full(2, np.nan)
    _, short = _ratio_profile(
        *arguments, best + 1e3, threshold, math.log(3.0), open_ends, open_equivalence
    )
    assert short and open_ends.tolist() == [0.0, math.inf]
    np.testing.assert_allclose(
        ends, [found.ec50_ratio_lower[0, 0], found.ec50_ratio_upper[0, 0]], rtol=1e-9
    )
    missing = replace(
        found,
        interval_not_computed=read_only(np.array([[True, False, False]])),
        ec50_ratio_lower=read_only(
            np.where([[True, False, False]], np.nan, found.ec50_ratio_lower)
        ),
    )
    assert (
        "1 without an interval (a profile found a curve better than the fit)"
        in repr(missing)
    )
    assert "interval not computed" in repr(missing)


def test_a_profile_that_beats_the_fit_leaves_its_interval_and_test_out(
    monkeypatch,
) -> None:
    # From a grid of 2 slopes and 3 EC50s, some fits stop short of their minimum and
    # the profiles' denser grids find better curves: those rows keep their ratio and
    # give no interval, test of equal potency or equivalence test.
    import cytepool.stats._dose_curve_models as models

    monkeypatch.setitem(models.GRID_SIZES, "slopes", 2)
    monkeypatch.setitem(models.GRID_SIZES, "locations", 3)
    rng = np.random.default_rng(101)
    x, y1, y2 = draw(rng, 30, 0.5, ratio=1.0)
    y2 = y2 * rng.uniform(0.5, 1.5, size=y2.shape[1])
    found = _compare_values((x, x), (y1, y2), fold=3.0)
    short = found.interval_not_computed
    assert short.any()
    for name in (
        "ec50_ratio_lower",
        "ec50_ratio_upper",
        "p_value",
        "equivalence_p_value",
    ):
        assert np.all(np.isnan(getattr(found, name)[short])), name
        assert np.all(np.isfinite(getattr(found, name)[~short])), name
    assert np.all(np.isfinite(found.ec50_ratio[short]))


def test_grid_values_of_dependent_and_empty_columns() -> None:
    # Q at a grid point from the projected columns' dot products, by hand: free columns
    # w_1 and w_2 = 2 w_1 are dependent, so the better one alone fits, p_2^2 / g_2 = 4
    # against p_1^2 / g_1 = 1; columns that are 0 fit nothing; nor does the shared
    # shape's column w_1 + w_2 when it is 0.
    from cytepool.potency_comparisons import _SHARED_SHAPE, _SHARED_SLOPE

    assert _grid_value(_SHARED_SLOPE, 1.0, 4.0, 1.0, 4.0, 2.0, 10.0) == 6.0
    assert _grid_value(_SHARED_SLOPE, 1.0, 1.0, 0.0, 0.0, 0.0, 5.0) == 5.0
    assert _grid_value(_SHARED_SHAPE, 1.0, -1.0, 1.0, 1.0, -1.0, 5.0) == 5.0
    # Independent columns: the least-squares fit of both, y'P y with P their projector.
    assert _grid_value(_SHARED_SLOPE, 1.0, 2.0, 1.0, 1.0, 0.0, 10.0) == 5.0


def test_the_search_passes_over_values_that_are_not_finite() -> None:
    # Means that are not finite give no fit and no interval; a start that is not
    # finite is passed over.
    from cytepool.potency_comparisons import _SHARED_SLOPE

    rng = np.random.default_rng(17)
    x, y1, y2 = draw(rng, 1, 0.5)
    sides, covariance = _constant_pair((x, x), (y1, y2))
    root = np.tril(np.linalg.inv(np.linalg.cholesky(covariance.covariance[0])))
    pair = _search_inputs(sides, 3.0)
    separate = _separate_starts(sides)[0]
    means = np.r_[sides[0].fits.means[0], sides[1].fits.means[0]]
    broken = means.copy()
    broken[0] = np.nan
    phi, alpha = np.full((3, 4), np.nan), np.full((3, 4), np.nan)
    values, converged = np.full(3, np.nan), np.ones(3, dtype=bool)
    ends, zero = np.full((3, 2), np.nan), np.full(3, np.nan)
    equivalence, short = np.full((3, 2), np.nan), np.zeros(3, dtype=bool)
    outputs = (phi, alpha, values, converged, ends, zero, equivalence, short)
    _gene_ratios(pair, root, broken, separate, 4.4, *outputs)
    assert np.all(np.isinf(values)) and not converged.any()
    assert np.all(np.isnan(phi)) and np.all(np.isnan(ends)) and np.all(np.isnan(zero))
    # From a start that is not finite and the shared slope's own optimum, the
    # refinement keeps the optimum.
    found = _compare_values((x, x), (y1, y2))
    best = np.array(
        [
            abs(found.hill_slope[0, 1, 0]),
            abs(found.hill_slope[0, 1, 1]),
            math.log(found.ec50[0, 1, 0]),
            math.log(found.ec50[0, 1, 1]),
        ]
    )
    log_x, first, _, _, _, bounds, _, _, _ = pair
    z = root @ means
    optima, optimum_values = np.full((2, 4), np.nan), np.full(2, np.inf)
    value, _ = _refine_starts(
        _SHARED_SLOPE,
        False,
        0.0,
        np.array([np.full(4, np.nan), best]),
        2,
        log_x,
        first,
        root,
        z,
        bounds,
        optima,
        optimum_values,
        np.zeros(4),
    )
    assert value == pytest.approx(found.weighted_sum_of_squares[0, 1], rel=1e-9)
    assert np.isinf(optimum_values[1])


def test_an_ec50_beyond_its_bound_lands_on_it() -> None:
    # A slow rise whose true EC50, 1e-7, lies far below the lowest EC50 allowed, a
    # hundredth of the lowest dose: the shared slope's fit holds both EC50s exactly at
    # that bound, from a start just above it.
    from cytepool.potency_comparisons import _SHARED_SLOPE

    x = np.repeat(np.asarray(HALF_LOG), 3)
    y1 = 6.0 + 3.0 * hill(x, 0.5, 1e-7) + np.tile([-0.05, 0.0, 0.05], 9)
    y2 = 4.0 + 3.0 * hill(x, 0.5, 1e-7) + np.tile([0.05, -0.15, 0.1], 9) / 3
    sides, covariance = _constant_pair((x, x), (y1[:, None], y2[:, None]))
    root = np.tril(np.linalg.inv(np.linalg.cholesky(covariance.covariance[0])))
    z = root @ np.r_[sides[0].fits.means[0], sides[1].fits.means[0]]
    log_x, first, _, _, _, bounds, _, _, _ = _search_inputs(sides, None)
    lower, upper = np.zeros(3), np.zeros(3)
    _psi_bounds(_SHARED_SLOPE, False, 0.0, bounds, lower, upper)
    assert math.exp(lower[1]) == pytest.approx(0.01 / 100)
    psi = np.array([0.5, lower[1] + 1e-9, lower[2] + 1e-9])
    _, converged = _refine(
        _SHARED_SLOPE,
        False,
        0.0,
        psi,
        lower,
        upper,
        log_x,
        first,
        root,
        z,
        np.zeros(4),
        np.zeros(4),
    )
    assert converged
    assert psi[1] == lower[1] and psi[2] == lower[2]


def test_a_fit_starts_from_the_fits_it_nests() -> None:
    # From a grid of one point on a flat stretch, far beyond the doses, the shared
    # slope stays there; the shared shape's optimum, which it nests, starts it below
    # the shared shape, as nesting requires.
    from cytepool.potency_comparisons import _SHARED_SLOPE, _fit_pair

    rng = np.random.default_rng(13)
    x, y1, y2 = draw(rng, 1, 0.5)
    sides, covariance = _constant_pair((x, x), (y1, y2))
    found = _compare_curves(sides, covariance, None, None, "ug/kg", "constant")
    means = np.r_[sides[0].fits.means[0], sides[1].fits.means[0]]
    root = np.tril(np.linalg.inv(np.linalg.cholesky(covariance.covariance[0])))
    z = np.zeros(18)
    whiten(root, means.reshape((18, 1)), z.reshape((18, 1)))
    u, inverse = np.zeros((18, 2)), np.zeros((2, 2))
    rest, total = _level_projection(9, root, z, u, inverse)
    log_x, first, slopes, _, _, bounds, _, _, _ = _search_inputs(sides, None)
    far = np.array([bounds[3]])
    shape = np.array(
        [
            [
                abs(found.hill_slope[0, 0, 0]),
                abs(found.hill_slope[0, 0, 1]),
                math.log(found.ec50[0, 0, 0]),
                math.log(found.ec50[0, 0, 1]),
            ]
        ]
    )
    phi, alpha = np.zeros(4), np.zeros(4)
    arguments = (
        log_x,
        first,
        root,
        z,
        rest,
        total,
        u,
        inverse,
        np.array([18.0]),
        far,
        far,
        bounds,
    )
    nested, _ = _fit_pair(_SHARED_SLOPE, *arguments, shape, 1, phi, alpha)
    alone, _ = _fit_pair(_SHARED_SLOPE, *arguments, shape, 0, phi, alpha)
    assert nested <= found.weighted_sum_of_squares[0, 0] + 1e-9
    assert alone > found.weighted_sum_of_squares[0, 0] + 1.0
    # The order holds for the result's fits.
    assert (
        found.weighted_sum_of_squares[0, 0]
        >= found.weighted_sum_of_squares[0, 1]
        >= found.weighted_sum_of_squares[0, 2]
    )


def test_the_fits_nest_from_a_coarse_grid(monkeypatch) -> None:
    # From a grid of 2 slopes and 3 EC50s, the starts from the fits each fit nests
    # keep the order of their minima: one gene's free shapes reach below its shared
    # slope only from the shared fits' optima.
    import cytepool.stats._dose_curve_models as models

    monkeypatch.setitem(models.GRID_SIZES, "slopes", 2)
    monkeypatch.setitem(models.GRID_SIZES, "locations", 3)
    rng = np.random.default_rng(101)
    x, y1, y2 = draw(rng, 30, 0.5, ratio=1.0)
    y2 = y2 * rng.uniform(0.5, 1.5, size=y2.shape[1])
    found = _compare_values((x, x), (y1, y2))
    q = found.weighted_sum_of_squares
    assert np.all(q[:, 1] <= q[:, 0] * (1 + 1e-10))
    assert np.all(q[:, 2] <= q[:, 1] * (1 + 1e-10))
    assert np.all(np.isfinite(found.shape_p_value[:, :2]))


def test_parameters_at_bounds_and_ec50s_beyond_the_doses_are_flagged() -> None:
    x = np.repeat(np.asarray(HALF_LOG), 3)
    # Noise of mean 0 in every dose group, correlated 0.19 between the cell types.
    noise1 = np.tile([-0.05, 0.0, 0.05], 9)
    noise2 = np.tile([0.05, -0.15, 0.1], 9) / 3
    # Gene 0: a step between 0.3 and 1 ug/kg in the first cell type, and in the second
    # a rise that only starts at the top dose, its EC50 beyond it. Gene 1: steps in
    # both, between 0.1 and 0.3 and between 0.3 and 1 ug/kg.
    y1 = (
        np.column_stack([6.0 + 2.0 * (x >= 1.0), 6.0 + 2.0 * (x >= 0.3)])
        + noise1[:, None]
    )
    y2 = (
        np.column_stack([4.0 + 2.0 * hill(x, 2.0, 60.0), 4.0 + 2.0 * (x >= 1.0)])
        + noise2[:, None]
    )
    found = _compare_values((x, x), (y1, y2))
    assert found.not_compared_reason.tolist() == ["", ""]
    free = FITS.index("free_shapes")
    assert "hill_slope" in found.parameters_at_bounds[0, free, 0]
    assert found.ec50_status[0, free, 1] == "above the top dose"
    assert found.ec50[0, free, 1] == pytest.approx(60.0, rel=0.01)
    table = found.table()
    row = table.filter(np.asarray(table["fit"].tolist()) == "free_shapes")
    assert "hill_slope (cell_type_1)" in row["parameters_at_bounds"][0]
    assert not bool(row["ec50s_within_the_doses"][0])
    # One slope for both cell types, at its bound, is named once.
    assert table["parameters_at_bounds"][3] == "hill_slope (shared)"
    curves = found.table("curves")
    assert curves["fit"].tolist()[:6] == [f for f in FITS for _ in range(2)]
    assert curves["ec50_status"].tolist()[5] == "above the top dose"


def test_an_ec50_below_the_lowest_dose_is_reported_there() -> None:
    # The first cell type's change is complete by the lowest dose: its EC50 lies at a
    # thirtieth of it, below the lowest positive dose, not below the vehicle's 0.
    x = np.repeat(np.asarray(HALF_LOG), 3)
    y1 = 6.0 + 2.0 * hill(x, 1.5, 0.01 / 30) + np.tile([-0.05, 0.0, 0.05], 9)
    y2 = 4.0 + 2.0 * hill(x, 1.5, 0.3) + np.tile([0.05, -0.15, 0.1], 9) / 3
    found = _compare_values((x, x), (y1[:, None], y2[:, None]))
    free = FITS.index("free_shapes")
    assert found.ec50[0, free, 0] < 0.01
    assert found.ec50_status[0, free, 0] == "below the lowest dose"


def test_sebaughs_condition_counts_positive_doses_only() -> None:
    # Slope 1.5 puts the bends at EC50 / 4.6805^(1/1.5) and EC50 x 2.798. EC50 0.06:
    # the lower bend at 0.0214 has one positive dose below it, 0.01, so the condition
    # fails, which counting the vehicle's 0 would pass. EC50 0.3: 0.01, 0.03 and 0.1
    # below 0.107, and 1, 3, 10 and 30 above 0.839, so it holds.
    x = np.repeat(np.asarray(HALF_LOG), 3)
    y1 = 6.0 + 2.0 * hill(x, 1.5, 0.06) + np.tile([-0.05, 0.0, 0.05], 9)
    y2 = 4.0 + 2.0 * hill(x, 1.5, 0.3) + np.tile([0.05, -0.15, 0.1], 9) / 3
    found = _compare_values((x, x), (y1[:, None], y2[:, None]))
    free = FITS.index("free_shapes")
    np.testing.assert_allclose(found.ec50[0, free], [0.06, 0.3], rtol=1e-6)
    assert not found.two_doses_beyond_each_bend[0, free, 0]
    assert found.two_doses_beyond_each_bend[0, free, 1]


def test_a_gene_without_a_hill_curve_in_one_cell_type_gets_nan_rows() -> None:
    rng = np.random.default_rng(8)
    x, y1, y2 = draw(rng, 3, 0.5)
    y2[:, 1] = 5.0  # values that do not vary: no curve
    y1[:, 2] = 5.0  # and none in the first cell type, whose reason is kept
    found = _compare_values((x, x), (y1, y2))
    assert found.not_compared_reason[2].startswith(
        "its ll4 curve was not fitted in 'cell_type_1'"
    )
    assert found.ec50_status[2].tolist() == [["no curve", "not compared"]] * 3
    assert found.not_compared_reason[1].startswith(
        "its ll4 curve was not fitted in 'cell_type_2'"
    )
    assert np.all(np.isnan(found.ec50_ratio[1])) and np.all(np.isnan(found.p_value[1]))
    assert np.all(np.isfinite(found.ec50_ratio[0]))
    assert "not compared: 2 genes" in repr(found)
    # Only the cell type without a Hill curve has none; the other was not compared.
    assert found.ec50_status[1].tolist() == [["not compared", "no curve"]] * 3
    reason = found.not_compared_reason[1]
    assert found.table()["not_compared_reason"].tolist()[:6] == [""] * 3 + [reason] * 3
    assert found.table("curves")["not_compared_reason"].tolist()[6:12] == [reason] * 6


def test_degrees_of_freedom_read_tau_where_samples_are_shared() -> None:
    rng = np.random.default_rng(9)
    x, y1, y2 = draw(rng, 1, 0.5)
    samples = [f"s{i}" for i in range(x.size)]
    # Cell type 2 lacks one sample of each of the vehicle, 0.01 and 0.03 ug/kg.
    keep = np.ones(x.size, dtype=bool)
    keep[[0, 3, 6]] = False
    found = _compare_values(
        (x, x[keep]), (y1, y2[keep]), (samples, [s for s, k in zip(samples, keep) if k])
    )
    # By hand over dose groups: n_12 (1 - 1/n_1 - 1/n_2 + n_12 / (n_1 n_2)): 3 groups
    # of 2 shared samples (n_1 3, n_2 2) give 1 each, 6 groups of 3 give 2 each.
    assert found.correlation_df[0] == pytest.approx(15.0, rel=EXACT)
    # Rounded to 12 significant digits, the integer the design gives.
    assert found.df[0] == 15.0  # below cell type 1's 18
    assert "on 15 degrees of freedom" in repr(found)
    # One shared sample, alone in no group: tau = (1 - 1/3)(1 - 1/3) = 4/9.
    only = _compare_values(
        (x, x),
        (y1, y2),
        (samples, [s if i == 4 else f"other{i}" for i, s in enumerate(samples)]),
    )
    assert only.n_shared_samples == 1
    assert only.df[0] == pytest.approx(4 / 9, rel=EXACT)
    assert abs(only.residual_correlation[0]) == pytest.approx(1.0)
    # Disjoint samples: no correlation, the smaller of the two cell types' df.
    apart = _compare_values(
        (x, x), (y1, y2), (samples, [f"other{i}" for i in range(x.size)])
    )
    assert apart.n_shared_samples == 0 and np.isnan(apart.residual_correlation[0])
    assert apart.df[0] == 18.0
    # Disjoint samples, cell type 2 short of 3: the smaller of 18 and 15.
    fewer = _compare_values(
        (x, x[keep]),
        (y1, y2[keep]),
        (samples, [f"other{i}" for i in range(int(keep.sum()))]),
    )
    assert fewer.df[0] == 15.0


def test_a_shared_sample_alone_in_its_dose_group_leaves_no_correlation() -> None:
    rng = np.random.default_rng(14)
    x, y1, y2 = draw(rng, 2, 0.5)
    # One sample of the top dose in each cell type, the only one they share.
    keep = np.ones(x.size, dtype=bool)
    keep[np.flatnonzero(x == x.max())[1:]] = False
    x, y1, y2 = x[keep], y1[keep], y2[keep]
    top = int(np.flatnonzero(x == x.max())[0])
    first = [f"a{i}" for i in range(x.size)]
    second = [first[i] if i == top else f"b{i}" for i in range(x.size)]
    found = _compare_values((x, x), (y1, y2), (first, second))
    assert found.n_shared_samples == 1
    # By hand: n_12 (1 - 1/n_1 - 1/n_2 + n_12 / (n_1 n_2)) = 1 (1 - 1 - 1 + 1) = 0, and
    # the sample's residuals are 0 in both cell types.
    assert np.all(found.correlation_df == 0.0)
    assert np.all(np.isnan(found.residual_correlation))
    assert (
        found.not_compared_reason.tolist()
        == [
            "its residuals over the shared samples leave no degrees of freedom for the "
            "correlation between the cell types"
        ]
        * 2
    )
    assert np.all(np.isnan(found.ec50_ratio)) and np.all(np.isnan(found.p_value))
    assert "not compared: 2 genes" in repr(found)


def test_a_covariance_that_is_not_positive_definite_is_not_compared() -> None:
    rng = np.random.default_rng(15)
    x, y1, y2 = draw(rng, 2, 0.5)
    # The first gene's values the same in both cell types, and its cross block set to
    # its own covariance, a correlation of exactly 1: its stacked covariance is
    # singular, while the second gene's is not.
    y2[:, 0] = y1[:, 0]
    sides, covariance = _constant_pair((x, x), (y1, y2))
    k1 = sides[0].fits.doses.size
    blocks = covariance.covariance.copy()
    own = blocks[0, :k1, :k1].copy()
    blocks[0, :k1, k1:] = own
    blocks[0, k1:, :k1] = own
    blocks[0, k1:, k1:] = own
    singular = replace(covariance, covariance=blocks)
    found = _compare_curves(sides, singular, None, 1, "ug/kg", "constant")
    assert found.not_compared_reason.tolist() == [SINGULAR, ""]
    assert np.all(np.isnan(found.ec50_ratio[0])) and np.all(np.isnan(found.p_value[0]))
    assert np.all(np.isfinite(found.ec50_ratio[1]))


SINGULAR = (
    "the covariance of the two cell types' means is singular to rounding, as a "
    "correlation of 1 or -1 between their residuals makes it"
)


def test_proportional_residuals_are_not_compared() -> None:
    # The second cell type's values a multiple of the first's, every sample shared:
    # their residuals correlate 1, and the stacked covariance is singular in exact
    # arithmetic, which Cholesky's factor passes by rounding for some draws. The
    # negative multiple correlates -1. The third gene's residuals are independent.
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x, y1, y2 = draw(rng, 3, 0.5)
        y2[:, 0] = 1.0 + 1.7 * y1[:, 0]
        y2[:, 1] = 9.0 - 0.6 * y1[:, 1]
        found = _compare_values((x, x), (y1, y2))
        assert found.not_compared_reason.tolist() == [SINGULAR, SINGULAR, ""], seed
        assert np.all(np.isnan(found.ec50_ratio[:2]))
        assert np.all(np.isnan(found.residual_correlation[:2]))
        assert np.all(np.isfinite(found.ec50_ratio[2]))


def test_values_without_spread_in_a_cell_type_are_not_compared() -> None:
    # The second cell type's values lie on their dose-group means: the variance of its
    # means is 0 to rounding, with or without shared samples.
    x = np.repeat(np.asarray(HALF_LOG), 3)
    y1 = 6.0 + 2.0 * hill(x, 1.5, 0.1) + np.tile([-0.2, 0.0, 0.2], 9)
    y2 = 4.0 + 2.0 * hill(x, 1.5, 0.3)
    samples = [f"s{i}" for i in range(x.size)]
    for second in (samples, [f"t{i}" for i in range(x.size)]):
        found = _compare_values((x, x), (y1[:, None], y2[:, None]), (samples, second))
        assert found.not_compared_reason.tolist() == [
            "its values in 'cell_type_2' do not vary within dose groups, so the "
            "variance of its means there is 0 to rounding"
        ]
        assert np.all(np.isnan(found.ec50_ratio))


def test_benjamini_hochberg_within_each_fit() -> None:
    rng = np.random.default_rng(10)
    x, y1, y2 = draw(rng, 6, 0.5, ratio=1.0, sd=(0.6, 0.6))
    found = _compare_values((x, x), (y1, y2), fold=3.0)
    for fit in range(3):
        np.testing.assert_allclose(
            found.adjusted_p_value[:, fit],
            adjust_p_values(found.p_value[:, fit], "bh"),
            rtol=EXACT,
        )
        np.testing.assert_allclose(
            found.adjusted_equivalence_p_value[:, fit],
            adjust_p_values(found.equivalence_p_value[:, fit], "bh"),
            rtol=EXACT,
        )


def test_genes_order_and_threads_do_not_change_a_gene() -> None:
    rng = np.random.default_rng(11)
    x, y1, y2 = draw(rng, 5, 0.6)
    one = _compare_values((x, x), (y1, y2), fold=3.0, n_threads=1)
    four = _compare_values((x, x), (y1, y2), fold=3.0, n_threads=4)
    for name in (
        "weighted_sum_of_squares",
        "ec50_ratio",
        "ec50_ratio_lower",
        "ec50_ratio_upper",
        "p_value",
        "equivalence_p_value",
    ):
        np.testing.assert_array_equal(getattr(one, name), getattr(four, name))
    order = [4, 2, 0, 3, 1]
    reordered = _compare_values((x, x), (y1[:, order], y2[:, order]), fold=3.0)
    for name in (
        "weighted_sum_of_squares",
        "ec50_ratio",
        "ec50_ratio_lower",
        "p_value",
        "equivalence_p_value",
    ):
        np.testing.assert_array_equal(
            getattr(reordered, name), getattr(one, name)[order]
        )


def test_infinite_degrees_of_freedom_give_the_limit_of_large_ones() -> None:
    rng = np.random.default_rng(12)
    x, y1, y2 = draw(rng, 1, 0.0)
    samples = ([f"s{i}" for i in range(x.size)], [f"t{i}" for i in range(x.size)])
    sides, base = _constant_pair((x, x), (y1, y2), samples)
    results = []
    for df in (np.inf, 1e12):
        for side in sides:
            side.fits = replace(side.fits, df=read_only(np.array([df])))
        covariance = base
        results.append(
            _compare_curves(sides, covariance, 3.0, None, "ug/kg", "moderated")
        )
    assert np.isinf(results[0].df[0])
    for name in (
        "ec50_ratio_lower",
        "ec50_ratio_upper",
        "p_value",
        "equivalence_p_value",
    ):
        np.testing.assert_allclose(
            getattr(results[0], name), getattr(results[1], name), rtol=1e-6
        )


# ---------------------------------------------------------------------------------------
# The covariance from shared samples
# ---------------------------------------------------------------------------------------


def test_the_covariance_matches_rs_multivariate_linear_model() -> None:
    for case in reference("mlm.json")["cases"]:
        doses = np.array([float(d) for d in case["group"]])
        y1 = np.array(case["y1"])[:, None]
        y2 = np.array(case["y2"])[:, None]
        _, covariance = _constant_pair((doses, doses), (y1, y2))
        ours = covariance.covariance[0]
        theirs = np.array(case["covariance"])
        assert np.max(np.abs(ours - theirs)) <= EXACT * np.max(np.abs(theirs))


def formula_inputs(
    case: dict, j: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.array(case[f"X{j}"], dtype=float),
        np.array(case[f"E{j}"], dtype=float),
        np.array(case[f"w{j}"], dtype=float),
        np.array(case[f"y{j}"], dtype=float),
    )


def test_the_covariance_with_weights_matches_the_formula_in_r() -> None:
    cases = reference("covariance.json")["cases"]
    assert {case["key"].split("/")[0] for case in cases} == {"weighted", "moderated"}
    for case in cases:
        parts = []
        for j in (1, 2):
            X, E, w, y = formula_inputs(case, j)
            parts.append(_mean_operators(X, E, w[:, None], y[:, None]))
        (o1, p1, r1), (o2, p2, r2) = parts
        shared1, shared2 = np.array(case["shared1"]), np.array(case["shared2"])
        theirs = case["r"]
        rho = _residual_correlation(r1, r2, shared1, shared2)[0]
        assert rho == pytest.approx(theirs["rho"], abs=EXACT)
        tau = _correlation_df(p1, p2, shared1, shared2)[0]
        assert tau == pytest.approx(theirs["tau"], rel=EXACT)
        cross = _cross_block(
            o1,
            o2,
            shared1,
            shared2,
            np.array([rho]),
            np.sqrt([case["s1"]]),
            np.sqrt([case["s2"]]),
        )[0]
        expected = np.array(theirs["cross"])
        assert np.max(np.abs(cross - expected)) <= EXACT * np.max(np.abs(expected))
        for j, operators in ((1, o1), (2, o2)):
            own = operators[0] @ operators[0].T
            assert np.max(np.abs(own - np.array(theirs[f"C{j}"]))) <= EXACT * np.max(
                np.abs(own)
            )
            # L L' is the covariance the cell type's curves read.
            curve = np.array(case[f"C{j}_curve"])
            assert np.max(np.abs(own - curve)) <= 1e-9 * np.max(np.abs(curve))


def test_the_operators_are_the_linear_models_fits_of_unit_vectors() -> None:
    # Column i of L W^(1/2) is the dose-group means that CytePool's weighted linear
    # model and contrasts give sample i's unit vector.
    from cytepool.design import Contrasts

    for case in reference("covariance.json")["cases"][:2]:
        X, E, w, y = formula_inputs(case, 1)
        n = X.shape[0]
        operators, _, _ = _mean_operators(X, E, w[:, None], y[:, None])
        columns = tuple(f"x{k}" for k in range(X.shape[1]))
        fit = fit_linear_model(
            np.eye(n), X, weights=np.tile(w[:, None], (1, n)), coefficient_names=columns
        )
        names = tuple(f"m{k}" for k in range(E.shape[0]))
        means = contrasts_fit(fit, Contrasts(E.T, names, columns)).coefficients
        np.testing.assert_allclose(
            operators[0] * np.sqrt(w)[None, :], means.T, rtol=1e-9, atol=1e-12
        )


def test_the_cross_block_and_tau_hold_in_simulation() -> None:
    # The means of 4,000 draws through CytePool's linear model co-vary as the cross
    # block says, and the residuals' cross-product over the shared samples has the
    # mean tau rho s1 s2, in a weighted fit with a design term and 3 unshared samples.
    rng = np.random.default_rng(20261299)
    doses = np.repeat([0.0, 0.1, 1.0, 10.0], 3)
    n = doses.size
    batch = np.tile([0.0, 1.0, 0.0], 4)
    X = np.column_stack(
        [np.ones(n), *[(doses == d).astype(float) for d in (0.1, 1.0, 10.0)], batch]
    )
    E = np.zeros((4, 5))
    E[:, 0], E[:, 4] = 1.0, batch.mean()
    E[1, 1] = E[2, 2] = E[3, 3] = 1.0
    w1, w2 = rng.uniform(0.5, 2.0, n), rng.uniform(0.5, 2.0, n)
    keep = np.ones(n, dtype=bool)
    keep[[1, 4, 7]] = False
    rho, s1, s2, draws = 0.6, 0.3, 0.5, 4000
    z1 = rng.standard_normal((n, draws))
    z2 = rho * z1 + math.sqrt(1 - rho * rho) * rng.standard_normal((n, draws))
    y1 = s1 * z1 / np.sqrt(w1)[:, None]
    y2 = (s2 * z2 / np.sqrt(w2)[:, None])[keep]
    m1 = (
        fit_linear_model(y1, X, weights=np.tile(w1[:, None], (1, draws))).coefficients
        @ E.T
    )
    m2 = (
        fit_linear_model(
            y2, X[keep], weights=np.tile(w2[keep][:, None], (1, draws))
        ).coefficients
        @ E.T
    )
    empirical = (m1 - m1.mean(0)).T @ (m2 - m2.mean(0)) / (draws - 1)
    o1, p1, r1 = _mean_operators(X, E, w1, y1)
    o2, p2, r2 = _mean_operators(X[keep], E, w2[keep], y2)
    shared1, shared2 = _shared_positions(
        [f"s{i}" for i in range(n)], [f"s{i}" for i in np.flatnonzero(keep)]
    )
    formula = _cross_block(
        o1[:1],
        o2[:1],
        shared1,
        shared2,
        np.array([rho]),
        np.array([s1]),
        np.array([s2]),
    )[0]
    se = np.sqrt(
        (np.outer(m1.var(0, ddof=1), m2.var(0, ddof=1)) + empirical**2) / draws
    )
    assert np.max(np.abs(empirical - formula) / se) < 4.0
    products = np.einsum("gs,gs->g", r1[:, shared1], r2[:, shared2])
    tau = _correlation_df(p1[:1], p2[:1], shared1, shared2)[0]
    assert abs(products.mean() - tau * rho * s1 * s2) < 4.0 * products.std(
        ddof=1
    ) / math.sqrt(draws)
    # A wrong tau, n - K of a cell type, is off by more than the simulation's error.
    assert abs(products.mean() - (n - 5) * rho * s1 * s2) > 4.0 * products.std(
        ddof=1
    ) / math.sqrt(draws)


# ---------------------------------------------------------------------------------------
# Results of dose_response
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cube() -> Cube:
    found, _ = simulate_dose_series(
        HALF_LOG, replicates=3, cell_types=2, cells=300.0, n_genes=40, rng=20261251
    )
    return found


@pytest.fixture(scope="module")
def results(cube: Cube) -> dict:
    design = Design(cube.samples, "~ 1")
    out = {}
    for variance in ("constant", "weighted", "moderated"):
        out[variance] = dose_response(
            cube, design, dose=AXIS, models="ll4", variance=variance
        )
    return out


def all_genes(result, group: str) -> _CellType:
    """A cell type of a result with every gene of its curves compared, in order."""
    fits, curves, name = _hill_curves(result, group)
    return _CellType(group, fits, curves, name, np.arange(len(curves)))


def genes_in_both(result) -> list[str]:
    first = result.table("cell_type_1", "curves")["feature_id"].tolist()
    second = set(result.table("cell_type_2", "curves")["feature_id"].tolist())
    return [gene for gene in first if gene in second]


@pytest.mark.parametrize("variance", ["constant", "weighted", "moderated"])
def test_the_operators_give_each_cell_types_curve_data(results, variance) -> None:
    result = results[variance]
    side = all_genes(result, "cell_type_1")
    found = _fit_data(result, side)
    fit = result.fit("cell_type_1")
    weights = fit.weights
    values = np.asarray(fit.log2_cpm)
    root = (
        np.ones(values.shape)
        if variance == "constant" or weights is None
        else np.sqrt(weights)
    )
    means = np.einsum("gkn,ng->gk", found.operators, root * values)
    np.testing.assert_allclose(means, side.fits.means, rtol=1e-10, atol=1e-10)
    own = np.einsum("gkn,gln->gkl", found.operators, found.operators)
    np.testing.assert_allclose(own, side.fits.covariance, rtol=1e-9, atol=1e-12)


def test_the_operators_with_a_design_term_and_sample_weights(cube: Cube) -> None:
    samples = cube.samples.with_columns({"batch": np.array(["a", "b", "c"] * 9)})
    design = Design(samples, "~ batch")
    for options in (
        {"quality_weights": True},
        {"analysis": limma_trend, "prior_weights": "n_cells"},
        {"analysis": limma_trend},
    ):
        result = dose_response(
            cube,
            design,
            dose=AXIS,
            models="ll4",
            variance="weighted",
            groups=["cell_type_1"],
            **options,
        )
        side = all_genes(result, "cell_type_1")
        found = _fit_data(result, side)
        fit = result.fit("cell_type_1")
        # limma-trend without prior weights fits the values unweighted.
        assert (fit.weights is None) == (
            "prior_weights" not in options and "quality_weights" not in options
        )
        weights = np.asarray(1.0 if fit.weights is None else fit.weights)
        if weights.ndim < 2:
            weights = np.broadcast_to(
                weights.reshape((-1, 1)) if weights.ndim else weights,
                np.shape(fit.log2_cpm),
            )
        means = np.einsum(
            "gkn,ng->gk", found.operators, np.sqrt(weights) * np.asarray(fit.log2_cpm)
        )
        np.testing.assert_allclose(means, side.fits.means, rtol=1e-10, atol=1e-10)
        own = np.einsum("gkn,gln->gkl", found.operators, found.operators)
        np.testing.assert_allclose(own, side.fits.covariance, rtol=1e-9, atol=1e-12)


def test_the_moderated_cross_block_uses_the_moderated_variance(results) -> None:
    # The correlation that V implies between the two vehicle means is the residual
    # correlation times that of the operators, whatever the variances, when the
    # diagonal and cross blocks read the same ones.
    result = results["moderated"]
    genes = genes_in_both(result)[:6]
    sides = _cell_types(result, ("cell_type_1", "cell_type_2"), genes)
    found = [_fit_data(result, side) for side in sides]
    covariance = _shared_covariance(sides, found)
    shared1, shared2 = _shared_positions(found[0].samples, found[1].samples)
    k1 = sides[0].fits.doses.size
    for g in range(len(genes)):
        v = covariance.covariance[g]
        implied = v[0, k1] / math.sqrt(v[0, 0] * v[k1, k1])
        a = found[0].operators[g][:, shared1] @ found[1].operators[g][:, shared2].T
        c1 = found[0].operators[g] @ found[0].operators[g].T
        c2 = found[1].operators[g] @ found[1].operators[g].T
        expected = covariance.correlation[g] * a[0, 0] / math.sqrt(c1[0, 0] * c2[0, 0])
        assert implied == pytest.approx(expected, rel=1e-8)
    posterior = sides[0].fits.covariance_scale[sides[0].rows]
    residual = result.fit("cell_type_1").moderated.fit.sigma[sides[0].rows] ** 2
    assert not np.allclose(posterior, residual)


def test_compare_potency_runs_in_each_mode_with_shared_samples(results) -> None:
    # Genes asked for out of the fits' order keep their values, weights and curve
    # data together in each mode.
    pair = ["cell_type_1", "cell_type_2"]
    for variance, result in results.items():
        genes = genes_in_both(result)[:3]
        found = compare_potency(result, pair, genes=genes)
        assert found.variance == variance
        assert found.n_shared_samples == 27
        assert found.feature_ids.tolist() == genes
        assert np.all(np.isfinite(found.residual_correlation))
        assert np.all(found.df <= 18.0)
        backward = compare_potency(result, pair, genes=genes[::-1])
        for name in (
            "ec50_ratio",
            "ec50_ratio_lower",
            "ec50_ratio_upper",
            "p_value",
            "residual_correlation",
        ):
            np.testing.assert_array_equal(
                getattr(backward, name), getattr(found, name)[::-1], err_msg=variance
            )


def test_dosefindings_sigmoid_emax_curves_give_the_same_hill_fits() -> None:
    rng = np.random.default_rng(16)
    x, y1, y2 = draw(rng, 8, 0.5)
    # The sigmoid Emax model orders its parameters (EC50, slope), the log-logistic
    # curve (slope, ..., EC50): the search reads DoseFinding's bounds of the slope,
    # 0.5 to 10, and EC50s from a hundredth of the lowest dose to 5 times the top.
    ids = [f"gene_{g}" for g in range(y1.shape[1])]
    sides = [
        _CellType.of_fits(
            f"cell_type_{j + 1}", fit_dose_curves(x, y, models="dosefinding"), ids
        )
        for j, y in enumerate((y1, y2))
    ]
    _, _, slopes, logs1, logs2, bounds, _, _, _ = _search_inputs(sides, None)
    assert bounds[:2].tolist() == [0.5, 10.0]
    assert slopes.min() >= 0.5 and slopes.max() <= 10.0
    for logs in (logs1, logs2):
        assert math.exp(logs.min()) == pytest.approx(1e-4)
        assert math.exp(logs.max()) == pytest.approx(150.0)
    first = _compare_values((x, x), (y1, y2))
    second = _compare_values((x, x), (y1, y2), models="dosefinding")
    assert (second.model, second.model_set) == ("sigmoid_emax", "dosefinding")
    # Where no parameter reaches a bound of either set, both find the same Hill fits.
    checked = 0
    for g in range(len(ids)):
        for fit in range(len(FITS)):
            at_bounds = (first.parameters_at_bounds[g, fit] != "").any() or (
                second.parameters_at_bounds[g, fit] != ""
            ).any()
            if at_bounds or np.any(np.abs(first.hill_slope[g, fit]) > 9.0):
                continue
            assert second.weighted_sum_of_squares[g, fit] == pytest.approx(
                first.weighted_sum_of_squares[g, fit], rel=1e-8
            )
            assert second.ec50_ratio[g, fit] == pytest.approx(
                first.ec50_ratio[g, fit], rel=CLOSE
            )
            np.testing.assert_allclose(
                second.hill_slope[g, fit], first.hill_slope[g, fit], rtol=1e-5
            )
            checked += 1
    assert checked >= 18


def test_no_shared_samples_gives_each_cell_types_own_fit(cube: Cube) -> None:
    # The second cell type's samples renamed: the free fit decouples into each cell
    # type's own Hill fit.
    counts = np.asarray(cube.layer("counts"))
    n_cells = np.asarray(cube.n_cells)
    n = counts.shape[1]
    ids = cube.samples["sample_id"].tolist()
    doses = np.asarray(cube.samples["dose"], float)
    stacked = np.zeros((2, 2 * n, counts.shape[2]), dtype=counts.dtype)
    cells = np.zeros((2 * n, 2), dtype=n_cells.dtype)
    stacked[0, :n], stacked[1, n:] = counts[0], counts[1]
    cells[:n, 0], cells[n:, 1] = n_cells[:, 0], n_cells[:, 1]
    apart = Cube(
        {"counts": stacked},
        samples={
            "sample_id": [*ids, *[f"{s}_b" for s in ids]],
            "dose": np.r_[doses, doses],
        },
        groups=cube.groups,
        features=cube.features,
        n_cells=cells,
    )
    result = dose_response(apart, Design(apart.samples, "~ 1"), dose=AXIS, models="ll4")
    # Genes whose EC50 the doses determine in both cell types: two doses beyond each
    # bend, where a flat stretch of the objective cannot hold the EC50 apart.
    tables = [result.table(group, "ec50s") for group in ("cell_type_1", "cell_type_2")]
    determined = [
        set(
            np.asarray(t["feature_id"].tolist())[
                np.asarray(t["two_doses_beyond_each_bend"], bool)
            ].tolist()
        )
        for t in tables
    ]
    genes = [g for g in genes_in_both(result) if g in determined[0] & determined[1]][:3]
    assert genes
    found = compare_potency(result, ["cell_type_1", "cell_type_2"], genes=genes)
    assert found.n_shared_samples == 0
    assert np.all(np.isnan(found.residual_correlation))
    assert "0 shared samples" in repr(found)
    assert "residual correlation" not in repr(found)
    free = FITS.index("free_shapes")
    for j, table in enumerate(tables):
        rows = [table["feature_id"].tolist().index(g) for g in genes]
        np.testing.assert_allclose(
            found.ec50[:, free, j], np.asarray(table["ec50"])[rows], rtol=1e-5
        )
        np.testing.assert_allclose(
            found.hill_slope[:, free, j],
            np.asarray(table["hill_slope"])[rows],
            rtol=1e-5,
        )


def tcdd_cube() -> Cube:
    """The GSE184506 fixture of test_tcdd_liver_dose_response.py."""
    with np.load(TCDD / "profiles.npz") as data:
        arrays = {key: data[key] for key in data.files}
    tables = {
        part: {
            key.removeprefix(f"{part} "): values
            for key, values in arrays.items()
            if key.startswith(f"{part} ")
        }
        for part in ("sample", "group", "feature")
    }
    return Cube(
        {"counts": arrays["counts"], "detected": arrays["detected"]},
        samples=tables["sample"],
        groups=tables["group"],
        features=tables["feature"],
        n_cells=arrays["n_cells"],
    )


def test_compare_potency_on_the_tcdd_fixture() -> None:
    theirs = reference("tcdd.json")
    cube = tcdd_cube()
    groups = theirs["groups"]
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="ll4",
        groups=[*groups, "Macrophage"],
    )
    # Lama3's free shapes between central hepatocytes and macrophages: the profile
    # reaches the same interval in both orientations only from the macrophages'
    # curve a step at each of their doses, a basin narrower than any grid's step.
    pair = [groups[0], "Macrophage"]
    ahead = compare_potency(result, pair, genes="Lama3")
    behind = compare_potency(result, pair[::-1], genes="Lama3")
    np.testing.assert_allclose(
        behind.ec50_ratio_upper, 1.0 / ahead.ec50_ratio_lower, rtol=1e-7
    )
    np.testing.assert_allclose(
        behind.ec50_ratio_lower, 1.0 / ahead.ec50_ratio_upper, rtol=1e-7
    )
    np.testing.assert_allclose(behind.p_value, ahead.p_value, rtol=1e-6)
    symbols = [case["symbol"] for case in theirs["cases"]]
    found = compare_potency(result, groups, genes=symbols, equivalence_fold=3.0)
    # Genes named by symbol keep their symbols in both tables.
    assert found.table()["symbol"].tolist() == [s for s in symbols for _ in FITS]
    assert found.table("curves")["symbol"].tolist() == [
        s for s in symbols for _ in range(2 * len(FITS))
    ]
    for g, case in enumerate(theirs["cases"]):
        for fit, entry in enumerate(case["scipy"]["fits"]):
            assert found.weighted_sum_of_squares[g, fit] <= entry["objective"] * (
                1 + 1e-8
            )
            for side, end in enumerate(entry["ends"]):
                ours = (found.ec50_ratio_lower, found.ec50_ratio_upper)[side][g, fit]
                if end in (0.0, math.inf):
                    assert ours == end
                else:
                    assert ours == pytest.approx(end, rel=CLOSE)
            assert p_scaled(found.p_value[g, fit], entry["p_value"]) <= CLOSE
            assert (
                p_scaled(
                    found.equivalence_p_value[g, fit], entry["equivalence_p_value"]
                )
                <= CLOSE
            )
            assert (
                p_scaled(
                    found.lack_of_fit_p_value[g, fit], entry["lack_of_fit_p_value"]
                )
                <= CLOSE
            )
            if fit < 2:
                assert (
                    p_scaled(found.shape_p_value[g, fit], entry["shape_p_value"])
                    <= CLOSE
                )


def pair_of(case: dict) -> tuple:
    return (
        (np.array(case["sample_doses1"]), np.array(case["sample_doses2"])),
        (np.array(case["values1"])[:, None], np.array(case["values2"])[:, None]),
        (case["samples1"], case["samples2"]),
    )


def test_intervals_and_tests_match_scipy() -> None:
    cases = reference("profiles.json")["cases"]
    assert len(cases) >= 8
    for case in cases:
        doses, values, samples = pair_of(case)
        found = _compare_values(doses, values, samples, fold=3.0)
        theirs = case["scipy"]
        assert found.df[0] == pytest.approx(theirs["df"], rel=EXACT)
        for fit, entry in enumerate(theirs["fits"]):
            assert found.weighted_sum_of_squares[0, fit] <= entry["objective"] * (
                1 + 1e-8
            )
            assert found.weighted_sum_of_squares[0, fit] >= entry["objective"] * (
                1 - 1e-8
            )
            for side, end in enumerate(entry["ends"]):
                ours = (found.ec50_ratio_lower, found.ec50_ratio_upper)[side][0, fit]
                if end in (0.0, math.inf):
                    assert ours == end, (case["key"], fit, side)
                else:
                    assert ours == pytest.approx(end, rel=CLOSE), (
                        case["key"],
                        fit,
                        side,
                    )
            assert p_scaled(found.p_value[0, fit], entry["p_value"]) <= CLOSE
            assert (
                p_scaled(
                    found.lack_of_fit_p_value[0, fit], entry["lack_of_fit_p_value"]
                )
                <= CLOSE
            )
            assert (
                p_scaled(
                    found.equivalence_p_value[0, fit], entry["equivalence_p_value"]
                )
                <= CLOSE
            )
            if fit < 2:
                assert (
                    p_scaled(found.shape_p_value[0, fit], entry["shape_p_value"])
                    <= CLOSE
                )


def test_joint_fits_match_drc() -> None:
    values = {case["key"]: case for case in reference("profiles.json")["cases"]}
    agreed = 0
    for case in reference("drc.json")["cases"]:
        doses, ys, samples = pair_of(values[case["key"]])
        found = _compare_values(doses, ys, samples)
        threshold = float(f_ppf(0.95, 1.0, float(found.df[0])))
        for fit, name in enumerate(FITS):
            theirs = case["drc"].get(name, {})
            if "objective" not in theirs:
                continue
            ours = float(found.weighted_sum_of_squares[0, fit])
            gap = theirs["objective"] - ours
            # drc may stop above the minimum, never below it.
            assert gap >= -1e-8 * max(ours, 1.0)
            ratio = float(found.ec50_ratio[0, fit])
            low = float(found.ec50_ratio_lower[0, fit])
            high = float(found.ec50_ratio_upper[0, fit])
            if gap > 1e-6 * max(ours, 1.0) or "ratio" not in theirs:
                continue
            if not (low > 0.0 and math.isfinite(high)):
                continue
            # A fit within dQ of the minimum puts the log ratio within sqrt(dQ)
            # standard errors of the minimum's, the SE read from the profile interval.
            se = min(math.log(ratio / low), math.log(high / ratio)) / math.sqrt(
                threshold
            )
            difference = abs(math.log(ratio) - math.log(theirs["ratio"]))
            assert difference <= 10 * se * math.sqrt(max(gap, 1e-12)), (
                case["key"],
                name,
            )
            agreed += 1
    assert agreed >= 12


# ---------------------------------------------------------------------------------------
# The arguments and the result
# ---------------------------------------------------------------------------------------


def test_arguments_are_refused(results, cube: Cube) -> None:
    result = results["constant"]
    pair = ["cell_type_1", "cell_type_2"]
    gene = genes_in_both(result)[0]
    with pytest.raises(TypeError, match="result must be a DoseResponseResult"):
        compare_potency("result", pair, genes=gene)
    with pytest.raises(TypeError, match="groups must be a list of two cell types"):
        compare_potency(result, "cell_type_1", genes=gene)
    with pytest.raises(TypeError, match="groups must be a list of two cell types"):
        compare_potency(result, ["cell_type_1", 2], genes=gene)
    with pytest.raises(ValueError, match="groups names 1 cell type; compare_potency"):
        compare_potency(result, ["cell_type_1"], genes=gene)
    with pytest.raises(ValueError, match="groups names 3 cell types; compare_potency"):
        compare_potency(result, [*pair, "cell_type_1"], genes=gene)
    with pytest.raises(ValueError, match="names 'cell_type_1' twice"):
        compare_potency(result, ["cell_type_1", "cell_type_1"], genes=gene)
    with pytest.raises(KeyError, match="no cell type 'Kupffer' was checked"):
        compare_potency(result, ["cell_type_1", "Kupffer"], genes=gene)
    # Genes are named, never every gene of each cell type paired by position.
    for named in (None, 3, {gene}, {gene: 1}):
        with pytest.raises(TypeError, match="genes must be a feature id or symbol"):
            compare_potency(result, pair, genes=named)
    with pytest.raises(TypeError, match="genes must be feature ids or symbols"):
        compare_potency(result, pair, genes=[gene, 3])
    for empty in ([], np.array([], dtype=str)):
        with pytest.raises(ValueError, match="genes is empty"):
            compare_potency(result, pair, genes=empty)
    with pytest.raises(ValueError, match="more than once"):
        compare_potency(result, pair, genes=[gene, gene])
    # Every gene without curves, in each cell type, in one message.
    first = set(result.table("cell_type_1", "curves")["feature_id"].tolist())
    second = set(result.table("cell_type_2", "curves")["feature_id"].tolist())
    only_second = sorted(second - first)[:2]
    assert only_second
    with pytest.raises(KeyError) as refused:
        compare_potency(result, pair, genes=[gene, "no_such", *only_second])
    message = str(refused.value)
    assert "genes without curves in a cell type" in message
    assert all(name in message for name in ["no_such", *only_second])
    assert "in 'cell_type_2'" in message and "'no_such' in 'cell_type_2'" in message
    with pytest.raises(TypeError, match="equivalence_fold must be a real number"):
        compare_potency(result, pair, genes=gene, equivalence_fold="3")
    with pytest.raises(TypeError, match="equivalence_fold must be a real number"):
        compare_potency(result, pair, genes=gene, equivalence_fold=True)
    for fold in (1.0, 0.5, math.inf, math.nan):
        with pytest.raises(ValueError, match="finite and above 1"):
            compare_potency(result, pair, genes=gene, equivalence_fold=fold)
    with pytest.raises(ValueError, match="beyond the EC50 ratios"):
        compare_potency(result, pair, genes=gene, equivalence_fold=1e9)
    design = Design(cube.samples, "~ 1")
    plain = dose_response(cube, design, dose=AXIS, groups=pair)
    with pytest.raises(ValueError, match="without models"):
        compare_potency(plain, pair, genes=gene)
    epa = dose_response(cube, design, dose=AXIS, models="epa", groups=pair)
    with pytest.raises(ValueError, match="can put its EC50 at 0"):
        compare_potency(epa, pair, genes=gene)
    for variance in ("weighted", "moderated"):
        limma = dose_response(
            cube,
            design,
            dose=AXIS,
            models="ll4",
            variance=variance,
            groups=pair,
            contrast_standard_errors="limma",
        )
        with pytest.raises(ValueError, match="approximate standard errors"):
            compare_potency(limma, pair, genes=gene)
    rules = dose_response(cube, design, dose=AXIS, rules="ntp_2018", groups=pair)
    with pytest.raises(ValueError, match="ran rules='ntp_2018'"):
        compare_potency(rules, pair, genes=gene)
    composition = composition_dose_response(
        cube, design, dose=AXIS, models="ll4", bmr=BenchmarkResponse.absolute(0.5)
    )
    with pytest.raises(ValueError, match="compares the curves of a cube's genes"):
        compare_potency(composition, pair, genes=gene)


def test_a_symbol_of_different_genes_in_the_two_cell_types_is_refused(
    cube: Cube,
) -> None:
    # Two genes share a symbol, and each is filtered out of one cell type: the symbol
    # names a different gene in each, which must not be compared as one.
    counts = np.array(cube.layer("counts"))
    counts[1, :, 0] = 0  # gene 0 out of cell type 2
    counts[0, :, 1] = 0  # gene 1 out of cell type 1
    symbols = [f"sym{g}" for g in range(counts.shape[2])]
    symbols[0] = symbols[1] = "shared"
    features = {"feature_id": cube.features["feature_id"].tolist(), "symbol": symbols}
    renamed = Cube(
        {"counts": counts},
        samples=cube.samples,
        groups=cube.groups,
        features=features,
        n_cells=np.asarray(cube.n_cells),
    )
    result = dose_response(
        renamed, Design(renamed.samples, "~ 1"), dose=AXIS, models="ll4"
    )
    with pytest.raises(ValueError, match="genes name different features"):
        compare_potency(result, ["cell_type_1", "cell_type_2"], genes="shared")


def test_a_cell_type_without_replicates_or_a_hill_curve_is_refused() -> None:
    one, _ = simulate_dose_series(
        [0.0, 0.1, 1.0, 10.0],
        replicates=3,
        cell_types=2,
        cells=300.0,
        n_genes=30,
        rng=3,
    )
    result = dose_response(one, Design(one.samples, "~ 1"), dose=AXIS, models="dromics")
    with pytest.raises(
        ValueError, match="the ll4 curve was not fitted in 'cell_type_1'"
    ):
        compare_potency(result, ["cell_type_1", "cell_type_2"], genes="gene_01")
    single, _ = simulate_dose_series(
        HALF_LOG, replicates=1, cell_types=2, cells=300.0, n_genes=30, rng=3
    )
    result = dose_response(
        single, Design(single.samples, "~ 1"), dose=AXIS, models="ll4"
    )
    with pytest.raises(ValueError, match="was not tested with replicates"):
        compare_potency(result, ["cell_type_1", "cell_type_2"], genes="gene_01")


def test_the_tables_read_back(results) -> None:
    result = results["constant"]
    genes = genes_in_both(result)[:2]
    found = compare_potency(
        result, ["cell_type_1", "cell_type_2"], genes=genes, equivalence_fold=3.0
    )
    ratios = found.table()
    assert ratios.columns == (
        "feature_id",
        "fit",
        "ec50_ratio",
        "ec50_ratio_lower",
        "ec50_ratio_upper",
        "p_value",
        "adjusted_p_value",
        "shape_p_value",
        "lack_of_fit_p_value",
        "df",
        "residual_correlation",
        "passes_both_gates",
        "ec50s_within_the_doses",
        "parameters_at_bounds",
        "converged",
        "not_compared_reason",
        "equivalence_p_value",
        "adjusted_equivalence_p_value",
    )
    assert ratios["feature_id"].tolist() == [g for g in genes for _ in FITS]
    assert ratios["fit"].tolist() == list(FITS) * 2
    np.testing.assert_array_equal(
        np.asarray(ratios["ec50_ratio"]), found.ec50_ratio.ravel()
    )
    curves = found.table("curves")
    assert curves.columns == (
        "feature_id",
        "fit",
        "group_id",
        "ec50",
        "hill_slope",
        "bottom_plateau",
        "top_plateau",
        "ec50_status",
        "passes_gate",
        "two_doses_beyond_each_bend",
        "parameters_at_bounds",
        "not_compared_reason",
    )
    assert len(curves) == 2 * len(FITS) * 2
    assert curves["group_id"].tolist()[:2] == ["cell_type_1", "cell_type_2"]
    np.testing.assert_array_equal(np.asarray(curves["ec50"]), found.ec50.ravel())
    gate = [result.table(g, "gate") for g in ("cell_type_1", "cell_type_2")]
    expected = [
        all(
            bool(np.asarray(t["passes_gate"])[t["feature_id"].tolist().index(gene)])
            for t in gate
        )
        for gene in genes
    ]
    assert ratios["passes_both_gates"].tolist()[:: len(FITS)] == expected
    with pytest.raises(ValueError, match="the tables are 'ratios' and 'curves'"):
        found.table("ratio")
    with pytest.raises(TypeError, match="name must be"):
        found.table(1)
    text = repr(found)
    assert text.startswith(
        "PotencyComparison (ll4 curves of the 'll4' set, constant variance): EC50 of 'cell_type_1' over 'cell_type_2', 2 genes, 27 shared samples"
    )
    np.testing.assert_array_equal(
        np.asarray(ratios["converged"]), found.converged.ravel()
    )
    lines = text.splitlines()
    for line, name in zip(lines[2:5], FITS, strict=True):
        assert line.startswith(f"  {name}: ") and "above at 5% FDR" in line
        assert "within 3-fold at 5% FDR" in line
    assert lines[5].startswith("  reading order: ")
    assert "without a shape test" not in text
    # A shared fit reported below free shapes, which nest it, has no shape test.
    below = np.array([[True, False, False], [False, False, False]])
    nested = replace(
        found,
        shape_p_value=read_only(np.where(below, np.nan, found.shape_p_value)),
    )
    assert (
        "1 without a shape test (the fit lay below free shapes, which nest it)"
        in repr(nested).splitlines()[2]
    )
    stopped = replace(found, converged=read_only(np.zeros_like(found.converged)))
    assert "2 stopped at the iteration limit" in repr(stopped).splitlines()[4]
    single = compare_potency(result, ["cell_type_1", "cell_type_2"], genes=genes[0])
    assert "shared_shape ratio: " in repr(single)
    restored = pickle.loads(pickle.dumps(found))
    assert isinstance(restored, PotencyComparison)
    for name in (
        "ec50_ratio",
        "p_value",
        "ec50",
        "ec50_status",
        "parameters_at_bounds",
    ):
        np.testing.assert_array_equal(getattr(restored, name), getattr(found, name))
        assert not getattr(restored, name).flags.writeable
    assert restored.groups == found.groups and restored.equivalence_fold == 3.0
    plain = compare_potency(result, ["cell_type_1", "cell_type_2"], genes=genes)
    assert "equivalence_p_value" not in plain.table().columns
    assert plain.equivalence_p_value is None


def test_the_printout_counts_each_fit() -> None:
    # Two genes on shifted curves of one shape, their means on the curves: one ratio
    # of 1/3 and one of 3, every test of shape and fit far from rejecting, so that the
    # reading order reads both under the shared shape.
    x = np.repeat(np.asarray(HALF_LOG), 3)
    noise1 = np.tile([-0.05, 0.0, 0.05], 9)
    noise2 = np.tile([0.05, -0.15, 0.1], 9) / 3
    y1 = np.column_stack([hill(x, 1.5, 0.1), hill(x, 1.5, 0.9)]) * 2.0 + 6.0
    y2 = np.column_stack([hill(x, 1.5, 0.3), hill(x, 1.5, 0.3)]) * 2.0 + 4.0
    found = _compare_values(
        (x, x), (y1 + noise1[:, None], y2 + noise2[:, None]), fold=10.0
    )
    lines = repr(found).splitlines()
    tail = (
        "0 with lack of fit (p < 0.1); 0 with a parameter at a bound; 0 with an EC50 "
        "outside the doses; 2 within 10-fold at 5% FDR"
    )
    shape = "0 with a shape unlike free shapes (p < 0.1); "
    assert lines[2:6] == [
        f"  shared_shape: 1 below 1 and 1 above at 5% FDR; {shape}{tail}",
        f"  shared_slope: 1 below 1 and 1 above at 5% FDR; {shape}{tail}",
        f"  free_shapes: 1 below 1 and 1 above at 5% FDR; {tail}",
        "  reading order: 2 read under shared_shape, 0 under shared_slope and 0 under "
        "free_shapes; 2 of them with a ratio that differs from 1 at 5% FDR",
    ]
    # A third gene whose second cell type changes twice as much: one slope fits both,
    # one shape does not, so the reading order reads it under the shared slope.
    y1 = np.column_stack([y1, 6.0 + 2.0 * hill(x, 1.5, 0.1)])
    y2 = np.column_stack([y2, 4.0 + 4.0 * hill(x, 1.5, 0.3)])
    found = _compare_values((x, x), (y1 + noise1[:, None], y2 + noise2[:, None]))
    assert repr(found).splitlines()[5] == (
        "  reading order: 2 read under shared_shape, 1 under shared_slope and 0 under "
        "free_shapes; 3 of them with a ratio that differs from 1 at 5% FDR"
    )


def test_a_fit_stopped_at_its_iteration_limit_is_reported(monkeypatch) -> None:
    # The search's flag of a fit that stopped at its iteration limit reaches the
    # result, its table and its printout; as the search sets it, every fit of a
    # gene on exact curves converges.
    import cytepool.potency_comparisons as module

    x = np.repeat(np.asarray(HALF_LOG), 3)
    y1 = 6.0 + 2.0 * hill(x, 1.5, 0.1) + np.tile([-0.05, 0.0, 0.05], 9)
    y2 = 4.0 + 2.0 * hill(x, 1.5, 0.3) + np.tile([0.05, -0.15, 0.1], 9) / 3
    found = _compare_values((x, x), (y1[:, None], y2[:, None]))
    assert found.converged.all()
    real = module.by_chunks

    def free_shapes_stopped(parallel, serial, arguments, n):
        out = real(parallel, serial, arguments, n)
        arguments[9][:, 2] = False  # the converged flags, as the search writes them
        return out

    monkeypatch.setattr(module, "by_chunks", free_shapes_stopped)
    stopped = _compare_values((x, x), (y1[:, None], y2[:, None]))
    assert stopped.converged.tolist() == [[True, True, False]]
    assert stopped.table()["converged"].tolist() == [True, True, False]
    assert "1 stopped at the iteration limit" in repr(stopped).splitlines()[4]
