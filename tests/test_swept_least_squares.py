"""Tests for the weighted fit of a design of disjoint dose groups with the groups swept
out, against the dense per-gene fit of ``fit_linear_model``, which is checked against
limma's ``lmFit`` (``validation/linear_models.py``), and against R's ``lm.wfit`` in
``validation/compound_screens.py``."""

import numba
import numpy as np
import pytest

from cytepool.design.checks import _aliasing
from cytepool.stats._swept_least_squares import (
    group_covariance,
    group_sums,
    swept_fit,
)
from cytepool.stats.linear_models import fit_linear_model

EXACT = 1e-10


def screen(
    seed: int, plates: int = 8, compounds: int = 12, genes: int = 25
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A screen's dense design: an intercept and plates, then an indicator of each
    compound's dose; two vehicle wells per plate, each dose's two wells on a rep1 and
    a rep2 plate. Returns the plates' columns, each well's dose group (-1 for the
    vehicle), the values, voom-like weights and the dose groups' count."""
    rng = np.random.default_rng(seed)
    plate, group = [], []
    for p in range(plates):
        plate += [p, p]
        group += [-1, -1]
    half = plates // 2
    for c in range(compounds):
        first, second = rng.integers(0, half, 2), half + rng.integers(0, half, 2)
        for d in range(4):
            plate += [int(first[d // 2]), int(second[(d + 1) % 2])]
            group += [4 * c + d] * 2
    plate_of, groups = np.array(plate), np.array(group)
    others = np.zeros((plate_of.size, plates))
    others[:, 0] = 1.0
    for p in range(1, plates):
        others[plate_of == p, p] = 1.0
    values = rng.normal(size=(plate_of.size, genes)) + 0.3 * plate_of[:, None]
    weights = rng.uniform(0.1, 8.0, size=values.shape)
    return others, groups, values, weights, np.array(4 * compounds)


def dense(others: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    return np.hstack([others, (groups[:, None] == np.arange(n_groups)).astype(float)])


def relative(ours: np.ndarray, reference: np.ndarray) -> float:
    ours, reference = np.asarray(ours), np.asarray(reference)
    assert np.array_equal(np.isnan(ours), np.isnan(reference))
    keep = ~np.isnan(reference)
    return float(
        np.max(
            np.abs(ours[keep] - reference[keep])
            / np.maximum(1, np.abs(reference[keep]))
        )
    )


@pytest.mark.parametrize("weighting", ["observation", "sample", "none"])
def test_swept_fit_matches_the_dense_fit(weighting: str) -> None:
    others, groups, values, weights, n = screen(1)
    n_groups = int(n)
    w = {"observation": weights, "sample": weights[:, 0], "none": None}[weighting]
    fit = swept_fit(values, w, others, groups, n_groups)
    reference = fit_linear_model(values, dense(others, groups, n_groups), weights=w)
    q = others.shape[1]
    assert relative(fit.coefficients, reference.coefficients[:, :q]) < EXACT
    assert relative(fit.group_effects, reference.coefficients[:, q:]) < EXACT
    assert relative(fit.sigma, reference.sigma) < EXACT
    assert np.array_equal(fit.df_residual, reference.df_residual)
    covariance = (
        reference.cov_coefficients_per_feature
        if reference.cov_coefficients_per_feature is not None
        else np.broadcast_to(
            reference.cov_coefficients,
            (values.shape[1], *reference.cov_coefficients.shape),
        )
    )
    assert relative(fit.covariance, covariance[:, :q, :q]) < EXACT
    # Blocks within one compound and across two compounds that share no well.
    chosen = np.array([4, 5, 6, 7, 20, 21])
    found = group_covariance(fit, w, others, groups, chosen)
    assert relative(found, covariance[:, q + chosen][:, :, q + chosen]) < EXACT


def test_the_unit_weight_fit_gives_the_covariance_limma_reports() -> None:
    # limma reports (X'X)^-1 of the design without weights beside voom's fits.
    others, groups, values, weights, n = screen(2)
    unit = swept_fit(np.zeros((values.shape[0], 1)), None, others, groups, int(n))
    reference = fit_linear_model(values, dense(others, groups, int(n)), weights=weights)
    chosen = np.arange(8, 16)
    q = others.shape[1]
    found = group_covariance(unit, None, others, groups, chosen)[0]
    assert (
        relative(found, reference.cov_coefficients[np.ix_(q + chosen, q + chosen)])
        < EXACT
    )


def test_a_plate_whose_dose_groups_lie_on_it_alone_is_fitted_as_the_kept_columns() -> (
    None
):
    # Plate 5's vehicle wells are dropped and every dose group with a well there
    # loses its other well: the plate and those groups are confounded. The dense fit
    # keeps R's qr() pivot's columns, dropping the last indicator of the group; the
    # swept fit on the same kept columns gives every coefficient the dense fit gives,
    # the plate's included, so that averages over the plates stay estimable.
    others, groups, values, weights, n = screen(3)
    plate5 = others[:, 5] == 1.0
    on_five = np.unique(groups[plate5 & (groups >= 0)])
    keep = ~(plate5 & (groups < 0))
    keep &= ~(np.isin(groups, on_five) & ~plate5)
    x = dense(others, groups, int(n))[keep]
    aliasing = _aliasing(x)
    assert aliasing.aliased  # the confounding is real
    kept = list(aliasing.kept)
    x_kept = x[:, kept]
    q = others.shape[1]
    kept_others = [j for j in kept if j < q]
    kept_groups = [j - q for j in kept if j >= q]
    position = {g: i for i, g in enumerate(kept_groups)}
    rows = groups[keep]
    swept_groups = np.array([position.get(g, -1) for g in rows])
    fit = swept_fit(
        values[keep],
        weights[keep],
        others[keep][:, kept_others],
        swept_groups,
        len(kept_groups),
    )
    reference = fit_linear_model(values[keep], x_kept, weights=weights[keep])
    n_others = len(kept_others)
    assert relative(fit.coefficients, reference.coefficients[:, :n_others]) < EXACT
    assert relative(fit.group_effects, reference.coefficients[:, n_others:]) < EXACT
    assert relative(fit.sigma, reference.sigma) < EXACT
    assert np.array_equal(fit.df_residual, reference.df_residual)
    assert not np.isnan(fit.coefficients).any()


def test_sweeping_every_indicator_loses_the_confounded_plate() -> None:
    # The same confounded plate swept with all its dose groups: its column is zero
    # once centred, so its coefficient, and the effects of the groups on it, cannot
    # be estimated, while the other groups' effects agree with the dense fit's.
    others, groups, values, weights, n = screen(3)
    plate5 = others[:, 5] == 1.0
    on_five = np.unique(groups[plate5 & (groups >= 0)])
    keep = ~(plate5 & (groups < 0))
    keep &= ~(np.isin(groups, on_five) & ~plate5)
    fit = swept_fit(values[keep], weights[keep], others[keep], groups[keep], int(n))
    assert np.isnan(fit.coefficients[:, 5]).all()
    assert np.isnan(fit.group_effects[:, on_five]).all()
    other = np.setdiff1d(np.arange(int(n)), on_five)
    x = dense(others, groups, int(n))[keep]
    kept = list(_aliasing(x).kept)
    reference = fit_linear_model(values[keep], x[:, kept], weights=weights[keep])
    columns = [kept.index(others.shape[1] + g) for g in other]
    assert (
        relative(fit.group_effects[:, other], reference.coefficients[:, columns])
        < EXACT
    )


def test_a_column_that_others_make_up_leaves_their_coefficients_unestimated() -> None:
    # A copy of plate 2's column: the two cannot be told apart, so neither is
    # estimable, nor is the effect of a group with wells on plate 2; every other
    # group's effect, the intercept, plate 3 and sigma are those of the fit without
    # the copy.
    others, groups, values, weights, n = screen(8)
    doubled = np.column_stack([others, others[:, 2]])
    fit = swept_fit(values, weights, doubled, groups, int(n))
    reference = swept_fit(values, weights, others, groups, int(n))
    assert np.isnan(fit.coefficients[:, [2, others.shape[1]]]).all()
    assert (
        relative(fit.coefficients[:, [0, 3]], reference.coefficients[:, [0, 3]]) < EXACT
    )
    on_two = np.unique(groups[(others[:, 2] == 1.0) & (groups >= 0)])
    elsewhere = np.setdiff1d(np.arange(int(n)), on_two)
    assert np.isnan(fit.group_effects[:, on_two]).all()
    assert (
        relative(fit.group_effects[:, elsewhere], reference.group_effects[:, elsewhere])
        < EXACT
    )
    assert relative(fit.sigma, reference.sigma) < EXACT
    assert np.array_equal(fit.df_residual, reference.df_residual)
    # The covariance of a group on plate 2 is NaN in its row and column, and the
    # other groups' covariances are those of the fit without the copy.
    chosen = np.array([on_two[0], *elsewhere[:3]])
    found = group_covariance(fit, weights, doubled, groups, chosen)
    assert np.isnan(found[:, 0, :]).all() and np.isnan(found[:, :, 0]).all()
    expected = group_covariance(reference, weights, others, groups, chosen[1:])
    assert relative(found[:, 1:, 1:], expected) < EXACT


def test_a_group_without_samples_has_no_effect_and_no_df() -> None:
    others, groups, values, weights, n = screen(4)
    emptied = groups != 7
    fit = swept_fit(
        values[emptied], weights[emptied], others[emptied], groups[emptied], int(n)
    )
    assert np.isnan(fit.group_effects[:, 7]).all()
    full = swept_fit(values, weights, others, groups, int(n))
    # Two wells fewer and one dose group fewer: one residual df fewer.
    assert np.array_equal(fit.df_residual, full.df_residual - 1)


def test_swept_fit_does_not_depend_on_threads() -> None:
    others, groups, values, weights, n = screen(5, genes=64)
    found = [
        swept_fit(values, weights, others, groups, int(n), n_threads=threads)
        for threads in (1, min(8, numba.config.NUMBA_NUM_THREADS))
    ]
    for one, many in zip(found[0], found[1], strict=True):
        assert np.array_equal(one, many, equal_nan=True)


def test_group_sums_are_the_weights_and_weighted_mean_rows() -> None:
    others = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    groups = np.array([0, 0, 1, -1])
    weights = np.array([[1.0], [3.0], [2.0], [5.0]])
    sums, means = group_sums(weights, others, groups, np.array([0, 1]))
    assert sums.tolist() == [[4.0, 2.0]]
    # (1 x [1, 0] + 3 x [1, 1]) / 4 and [1, 1].
    assert means.tolist() == [[[1.0, 0.75], [1.0, 1.0]]]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"values": np.nan}, "values and others must be finite"),
        ({"weights": 0.0}, "weights must be positive and finite"),
        ({"weights": -1.0}, "weights must be positive and finite"),
        ({"groups": 99}, "groups must give each of the"),
        # The first code out of range, n_groups itself.
        ({"groups": "n_groups"}, "groups must give each of the"),
        ({"groups": -2}, "groups must give each of the"),
    ],
)
def test_swept_fit_refuses_what_it_cannot_fit(
    change: dict[str, float | str], message: str
) -> None:
    others, groups, values, weights, n = screen(6)
    values, weights, groups = values.copy(), weights.copy(), groups.copy()
    if "values" in change:
        values[0, 0] = change["values"]
    if "weights" in change:
        weights[3, 2] = change["weights"]
    if "groups" in change:
        code = change["groups"]
        groups[-1] = int(n) if code == "n_groups" else int(code)
    with pytest.raises(ValueError, match=message):
        swept_fit(values, weights, others, groups, int(n))


def test_swept_fit_refuses_shapes_that_disagree() -> None:
    others, groups, values, weights, n = screen(7)
    with pytest.raises(ValueError, match="one row per sample"):
        swept_fit(values, weights, others[:-1], groups, int(n))
    with pytest.raises(ValueError, match="weights must have the shape of values"):
        swept_fit(values, weights[:, :2], others, groups, int(n))
