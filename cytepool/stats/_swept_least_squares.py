"""Weighted least squares of a design whose treated samples fall in disjoint dose
groups, computed with each dose group's mean swept out first.

A compound screen fits, per gene, y_i = z_i' beta + theta_c(i) + e_i with
Var(e_i) = sigma^2 / w_i: z_i holds the design's other columns (an intercept and the
plates), c(i) is the dose group of a treated sample, and the vehicle's samples, and
those of no indicator, have no theta. Hundreds of dose groups make the dense fit cost
O(n p^2) per gene for p = q + C columns; sweeping the groups out first is an exact
rearrangement of it (Frisch and Waugh 1933; Lovell 1963) that costs O(n q^2).

For dose group c with weights w_i: m_c = sum w_i, zbar_c = sum w_i z_i / m_c and
ybar_c = sum w_i y_i / m_c. The rows sqrt(w_i)(z_i - zbar_c(i)) and
sqrt(w_i)(y_i - ybar_c(i)) of the treated samples, and sqrt(w_i) z_i and sqrt(w_i) y_i
of the others, give beta by a rank-revealing Householder QR, as the dense per-gene
fit computes it; theta_c = ybar_c - zbar_c' beta; the residual sum of squares is that
of the swept rows; and df = n - rank - C, for the C dose groups with weight. With
V = (Z~'Z~)^-1, the unscaled covariances are Cov(theta_c, theta_c') =
delta_cc' / m_c + zbar_c' V zbar_c' and Cov(beta, theta_c) = -V zbar_c, since the
weighted group means are uncorrelated with beta.

References:
    Frisch R, Waugh FV (1933). Partial time regressions as compared with individual
    trends. Econometrica 1, 387. doi:10.2307/1907330

    Lovell MC (1963). Seasonal adjustment of economic time series and multiple
    regression analysis. Journal of the American Statistical Association 58,
    993-1010. doi:10.1080/01621459.1963.10480682
"""

import math
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from numba import prange

from cytepool._jit import by_chunks, jit, thread_limit
from cytepool._linear_algebra import RANK_TOLERANCE, householder_qr

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class SweptFit(NamedTuple):
    """The weighted fits of many genes to one design of disjoint dose groups.

    Rows are genes. ``coefficients`` are beta, the coefficients of the design's
    other columns, ``(n_genes, q)``, and ``group_effects`` theta, each dose group's
    difference from what the other columns give, ``(n_genes, C)``; NaN marks what a
    gene's fit cannot estimate, and a group without weight. ``covariance`` is each
    gene's unscaled covariance of beta, V, ``(n_genes, q, q)``, NaN in the rows and
    columns of coefficients it cannot estimate. ``sigma`` and ``df_residual`` are
    those of the dense fit.
    """

    coefficients: FloatArray
    group_effects: FloatArray
    covariance: FloatArray
    sigma: FloatArray
    df_residual: FloatArray


def swept_fit(
    values: FloatArray,
    weights: FloatArray | None,
    others: FloatArray,
    groups: IntArray,
    n_groups: int,
    n_threads: int | None = None,
) -> SweptFit:
    """Fit every gene's values by weighted least squares on the design's other
    columns and an indicator of each dose group, with the groups swept out.

    Args:
        values: ``(n_samples, n_genes)`` finite values.
        weights: ``(n_samples, n_genes)`` positive precision weights,
            ``(n_samples,)`` sample weights shared by every gene, or None for unit
            weights.
        others: ``(n_samples, q)`` the design's columns other than the dose groups'
            indicators.
        groups: ``(n_samples,)`` each sample's dose group, from 0 to
            ``n_groups - 1``, or -1 for a sample of no indicator, such as the
            vehicle's.
        n_groups: The dose groups C.
        n_threads: The most threads; None keeps numba's setting. The result does
            not depend on it.

    Raises:
        ValueError: If the shapes disagree, a value is not finite, a weight is not
            positive and finite, or a group is out of range.
    """
    y = np.asarray(values, dtype=np.float64)
    z = np.asarray(others, dtype=np.float64)
    codes = np.asarray(groups, dtype=np.int64)
    n_samples = y.shape[0]
    if y.ndim != 2 or z.ndim != 2 or z.shape[0] != n_samples:
        raise ValueError(
            "values must be samples x genes and others samples x columns, with one "
            f"row per sample; got {y.shape} and {z.shape}"
        )
    if codes.shape != (n_samples,) or np.any(codes < -1) or np.any(codes >= n_groups):
        raise ValueError(
            f"groups must give each of the {n_samples} samples a dose group from 0 to "
            f"{n_groups - 1}, or -1 for none"
        )
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(z)):
        raise ValueError("values and others must be finite")
    if weights is None:
        w = np.ones((1, n_samples))
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape not in (y.shape, (n_samples,)):
            raise ValueError(
                f"weights must have the shape of values, {y.shape}, or one per sample, "
                f"got {w.shape}"
            )
        if not np.all(np.isfinite(w) & (w > 0.0)):
            raise ValueError("weights must be positive and finite")
        w = w[np.newaxis, :] if w.ndim == 1 else w.T
    arguments = (
        np.ascontiguousarray(y.T),
        np.ascontiguousarray(w),
        np.ascontiguousarray(z),
        np.ascontiguousarray(codes),
        int(n_groups),
        RANK_TOLERANCE,
    )
    with thread_limit(n_threads):
        found = by_chunks(_swept_in_parallel, _swept_in_order, arguments, y.shape[1])
    return SweptFit(*found)


def group_sums(
    weights: FloatArray | None,
    others: FloatArray,
    groups: IntArray,
    chosen: IntArray,
) -> tuple[FloatArray, FloatArray]:
    """The weight m_c and weighted mean design row zbar_c of some dose groups, gene
    by gene: ``(n_genes, k)`` and ``(n_genes, k, q)`` for the k groups ``chosen``, or
    one gene's worth for sample weights, ``(n_samples,)``, or unit weights, None."""
    z = np.asarray(others, dtype=np.float64)
    codes = np.asarray(groups, dtype=np.int64)
    w = np.ones(z.shape[0]) if weights is None else np.asarray(weights)
    if w.ndim == 1:
        w = w[:, np.newaxis]
    n_genes = w.shape[1]
    sums = np.zeros((n_genes, len(chosen)))
    means = np.zeros((n_genes, len(chosen), z.shape[1]))
    for position, group in enumerate(np.asarray(chosen, dtype=np.int64).tolist()):
        rows = np.flatnonzero(codes == group)
        mine = w[rows]  # samples x genes
        sums[:, position] = mine.sum(axis=0)
        means[:, position] = (mine.T @ z[rows]) / sums[:, position, None]
    return sums, means


def group_covariance(
    fit: SweptFit,
    weights: FloatArray | None,
    others: FloatArray,
    groups: IntArray,
    chosen: IntArray,
) -> FloatArray:
    """Each gene's unscaled covariance of the effects of some dose groups,
    ``(n_genes, k, k)``: delta_cc' / m_c + zbar_c' V zbar_c'."""
    sums, means = group_sums(weights, others, groups, chosen)
    v = np.where(np.isnan(fit.covariance), 0.0, fit.covariance)
    # Sample weights give every gene the same sums.
    n_genes = v.shape[0]
    sums = np.broadcast_to(sums, (n_genes, sums.shape[1]))
    means = np.broadcast_to(means, (n_genes, *means.shape[1:]))
    covariance = np.einsum("gaj,gjk,gbk->gab", means, v, means)
    k = sums.shape[1]
    covariance[:, np.arange(k), np.arange(k)] += 1.0 / sums
    rows, columns = np.nonzero(
        np.isnan(fit.group_effects[:, np.asarray(chosen, dtype=np.int64)])
    )
    covariance[rows, columns, :] = np.nan
    covariance[rows, :, columns] = np.nan
    result: FloatArray = (covariance + covariance.transpose(0, 2, 1)) / 2.0
    return result


@jit(parallel=True)
def _swept_in_parallel(
    responses: FloatArray,
    weight_rows: FloatArray,
    design: FloatArray,
    groups: IntArray,
    n_groups: int,
    tolerance: float,
    n_chunks: int,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """The swept fits of every gene, in ``n_chunks`` runs of consecutive genes on
    numba's threads; each gene is computed by :func:`_fit_genes` as in order."""
    n_genes = responses.shape[0]
    beta, theta, v, sigma, df = _empty_outputs(n_genes, design.shape[1], n_groups)
    for chunk in prange(n_chunks):
        _fit_genes(
            responses,
            weight_rows,
            design,
            groups,
            n_groups,
            tolerance,
            chunk * n_genes // n_chunks,
            (chunk + 1) * n_genes // n_chunks,
            beta,
            theta,
            v,
            sigma,
            df,
        )
    return beta, theta, v, sigma, df


@jit
def _swept_in_order(
    responses: FloatArray,
    weight_rows: FloatArray,
    design: FloatArray,
    groups: IntArray,
    n_groups: int,
    tolerance: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """The swept fits of every gene on the calling thread."""
    n_genes = responses.shape[0]
    beta, theta, v, sigma, df = _empty_outputs(n_genes, design.shape[1], n_groups)
    _fit_genes(
        responses,
        weight_rows,
        design,
        groups,
        n_groups,
        tolerance,
        0,
        n_genes,
        beta,
        theta,
        v,
        sigma,
        df,
    )
    return beta, theta, v, sigma, df


@jit
def _empty_outputs(
    n_genes: int, n_columns: int, n_groups: int
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """The outputs before any gene is fitted: NaN, and no residual df."""
    return (
        np.full((n_genes, n_columns), np.nan),
        np.full((n_genes, n_groups), np.nan),
        np.full((n_genes, n_columns, n_columns), np.nan),
        np.full(n_genes, np.nan),
        np.zeros(n_genes),
    )


@jit
def _fit_genes(
    responses: FloatArray,
    weight_rows: FloatArray,
    design: FloatArray,
    groups: IntArray,
    n_groups: int,
    tolerance: float,
    start: int,
    stop: int,
    coefficients: FloatArray,
    group_effects: FloatArray,
    covariances: FloatArray,
    sigma: FloatArray,
    df_residual: FloatArray,
) -> None:
    """Fit genes ``start:stop`` into the outputs, with work arrays of their own.

    Sums over samples run in increasing order, so that a gene's fit does not depend
    on the run it falls in.
    """
    n_samples = responses.shape[1]
    q = design.shape[1]
    work = np.empty((n_samples, q + 1))
    sums = np.empty(n_groups)
    centres = np.empty((n_groups, q + 1))
    norms = np.empty(q)
    products = np.empty(q + 1)
    aliased = np.empty(q, dtype=np.bool_)
    estimable = np.empty(q, dtype=np.bool_)
    kept = np.empty(q, dtype=np.int64)
    solution = np.empty(q)
    inverse = np.zeros((q, q))
    shared_weights = weight_rows.shape[0] == 1
    for g in range(start, stop):
        w = 0 if shared_weights else g
        # The weight of each dose group and its weighted means of the design's
        # columns and the response.
        sums[:] = 0.0
        centres[:, :] = 0.0
        for i in range(n_samples):
            c = groups[i]
            if c < 0:
                continue
            weight = weight_rows[w, i]
            sums[c] += weight
            for j in range(q):
                centres[c, j] += weight * design[i, j]
            centres[c, q] += weight * responses[g, i]
        n_present = 0
        for c in range(n_groups):
            if sums[c] > 0.0:
                n_present += 1
                for j in range(q + 1):
                    centres[c, j] /= sums[c]
        for i in range(n_samples):
            c = groups[i]
            scale = math.sqrt(weight_rows[w, i])
            for j in range(q):
                shift = centres[c, j] if c >= 0 else 0.0
                work[i, j] = scale * (design[i, j] - shift)
            shift = centres[c, q] if c >= 0 else 0.0
            work[i, q] = scale * (responses[g, i] - shift)
        rank = householder_qr(
            work, n_samples, q, tolerance, False, 0.0, norms, aliased, kept, products
        )
        df = n_samples - rank - n_present
        df_residual[g] = df
        if df > 0:
            total = 0.0
            for i in range(rank, n_samples):
                total += work[i, q] * work[i, q]
            sigma[g] = math.sqrt(total / df)
        # The triangular factor of the kept columns is R[s, t] = work[s, kept[t]].
        for t in range(rank - 1, -1, -1):
            total = work[t, q]
            for u in range(t + 1, rank):
                total -= work[t, kept[u]] * solution[u]
            solution[t] = total / work[t, kept[t]]
        for c in range(rank):
            inverse[c, c] = 1.0 / work[c, kept[c]]
            for t in range(c - 1, -1, -1):
                total = 0.0
                for u in range(t + 1, c + 1):
                    total += work[t, kept[u]] * inverse[u, c]
                inverse[t, c] = -total / work[t, kept[t]]
        # A kept column with a non-negligible share in an aliased one is not
        # estimable, as in the dense per-gene fit.
        for j in range(q):
            estimable[j] = not aliased[j]
        for j in range(q):
            if not aliased[j]:
                continue
            for t in range(rank):
                total = 0.0
                for u in range(t, rank):
                    total += inverse[t, u] * work[u, j]
                if abs(total) * norms[kept[t]] > tolerance * norms[j]:
                    estimable[kept[t]] = False
        for t in range(rank):
            jt = kept[t]
            if not estimable[jt]:
                continue
            coefficients[g, jt] = solution[t]
            for s in range(rank):
                js = kept[s]
                if not estimable[js]:
                    continue
                total = 0.0
                for u in range(max(s, t), rank):
                    total += inverse[s, u] * inverse[t, u]
                covariances[g, js, jt] = total
        # theta_c = ybar_c - zbar_c' beta, NaN where it weighs a coefficient the
        # gene cannot estimate.
        for c in range(n_groups):
            if sums[c] <= 0.0:
                continue
            total = centres[c, q]
            for j in range(q):
                if centres[c, j] == 0.0:
                    continue
                total -= centres[c, j] * coefficients[g, j]
            group_effects[g, c] = total
