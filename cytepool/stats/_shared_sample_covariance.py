"""The covariance between two cell types' dose-group means from the samples they share.

Cell types of a pseudobulk series come from the same samples, such as the same
animals, so one sample's profiles in two cell types co-vary, and so do the two cell
types' dose-group means. Each cell type's fit is a weighted linear model of its
values y_j on its design X_j with weights W_j, and its dose-group means are linear in
its values, m_j = E_j (X_j' W_j X_j)^-1 X_j' W_j y_j, E_j mapping the coefficients to
the means. With standardised errors W_j^(1/2) e_j of variance sigma_j^2, and a
correlation rho between a sample's standardised errors in the two cell types, the
means co-vary as Cov(m_1, m_2) = rho sigma_1 sigma_2 L_1 J L_2', with L_j = E_j (X_j'
W_j X_j)^-1 X_j' W_j^(1/2) and J the matrix with a 1 where a sample of cell type 1 is a
sample of cell type 2; L_j L_j' is each cell type's own unscaled covariance of its
means. This is the covariance of seemingly unrelated regressions (Zellner 1962): each
cell type keeps its own estimates, and the cross block is the only new part.

rho is estimated from the standardised residuals r_j = (I - H_j) W_j^(1/2) y_j, H_j
the weighted hat matrix, as their correlation over the shared samples,
sum r_1 r_2 / (sum r_1^2 sum r_2^2)^(1/2), which lies within [-1, 1]: it is the
residual correlation of a multivariate linear model when both cell types have every
sample and one design and weights, and lies nearer 0 than rho, by about tau / (tau_1
tau_2)^(1/2), when some samples are not shared. Its degrees of freedom are tau = tr((I -
H_1) J (I - H_2) J'), the expected cross-product of the residuals over rho sigma_1
sigma_2: for dose-group means, the sum over dose groups of n_12 (1 - 1/n_1 - 1/n_2 +
n_12 / (n_1 n_2)), n - K when every sample is shared.

References:
    Zellner A (1962). An efficient method of estimating seemingly unrelated
    regressions and tests for aggregation bias. Journal of the American Statistical
    Association 57, 348-368. doi:10.1080/01621459.1962.10480664
"""

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]


def mean_operators(
    design: FloatArray,
    to_means: FloatArray,
    weights: FloatArray | None,
    values: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Each gene's operator from its standardised values to its dose-group means, its
    projection on the residuals, and its standardised residuals.

    Args:
        design: ``(n_samples, p)`` the fit's design X.
        to_means: ``(K, p)`` E, the dose-group means of the coefficients.
        weights: ``(n_samples, n_genes)`` each gene's weights, ``(n_samples,)``
            weights shared by every gene, or None for none.
        values: ``(n_samples, n_genes)`` the values fitted.

    Returns:
        ``(n_genes, K, n_samples)`` L, the means as L W^(1/2) y;
        ``(n_genes, n_samples, n_samples)`` I - H, H the weighted hat matrix;
        ``(n_genes, n_samples)`` the standardised residuals (I - H) W^(1/2) y.
    """
    n_samples, n_genes = values.shape
    if weights is None:
        root = np.ones((n_samples, n_genes))
    elif weights.ndim == 1:
        root = np.broadcast_to(np.sqrt(weights)[:, None], (n_samples, n_genes))
    else:
        root = np.sqrt(weights)
    # X_w = W^(1/2) X per gene, (n_genes, n_samples, p).
    weighted = root.T[:, :, None] * design[None, :, :]
    inverse = np.linalg.inv(np.einsum("gnp,gnq->gpq", weighted, weighted))
    coefficients_of = np.einsum("gpq,gnq->gpn", inverse, weighted)
    operators = np.einsum("kp,gpn->gkn", to_means, coefficients_of)
    hat = np.einsum("gnp,gpm->gnm", weighted, coefficients_of)
    projection = np.eye(n_samples)[None] - hat
    standardised = (root * values).T
    residuals = np.einsum("gnm,gm->gn", projection, standardised)
    return operators, projection, residuals


def group_design(doses: FloatArray, levels: FloatArray) -> FloatArray:
    """The indicators of each sample's dose group, ``(n_samples, K)``: the design
    whose coefficients are the dose-group means, as curves under constant variance
    read them."""
    group = np.searchsorted(levels, doses)
    out = np.zeros((doses.size, levels.size))
    out[np.arange(doses.size), group] = 1.0
    return out


def shared_positions(
    samples1: list[str], samples2: list[str]
) -> tuple[IntArray, IntArray]:
    """The positions in each cell type's samples of the samples both have, in the
    order of the first cell type's."""
    where = {sample: position for position, sample in enumerate(samples2)}
    first = [p for p, sample in enumerate(samples1) if sample in where]
    second = [where[samples1[p]] for p in first]
    return np.array(first, dtype=np.intp), np.array(second, dtype=np.intp)


def residual_correlation(
    residuals1: FloatArray,
    residuals2: FloatArray,
    shared1: IntArray,
    shared2: IntArray,
) -> FloatArray:
    """Each gene's correlation of its two cell types' standardised residuals over the
    shared samples, sum r_1 r_2 / (sum r_1^2 sum r_2^2)^(1/2); NaN where either sum of
    squares is 0, as without shared samples."""
    a, b = residuals1[:, shared1], residuals2[:, shared2]
    cross = np.einsum("gs,gs->g", a, b)
    scale = np.sqrt(np.einsum("gs,gs->g", a, a) * np.einsum("gs,gs->g", b, b))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(scale > 0.0, cross / scale, np.nan)


def correlation_df(
    projection1: FloatArray,
    projection2: FloatArray,
    shared1: IntArray,
    shared2: IntArray,
) -> FloatArray:
    """tau = tr((I - H_1) J (I - H_2) J') of each gene: the sum over pairs of shared
    samples of the products of their entries of I - H_1 and I - H_2."""
    a = projection1[:, shared1][:, :, shared1]
    b = projection2[:, shared2][:, :, shared2]
    return np.asarray(np.einsum("gst,gst->g", a, b), dtype=np.float64)


def cross_block(
    operators1: FloatArray,
    operators2: FloatArray,
    shared1: IntArray,
    shared2: IntArray,
    correlation: FloatArray,
    sd1: FloatArray,
    sd2: FloatArray,
) -> FloatArray:
    """rho sigma_1 sigma_2 L_1 J L_2' of each gene, ``(n_genes, K_1, K_2)``; 0 where
    rho is NaN."""
    unit = np.einsum(
        "gks,gls->gkl", operators1[:, :, shared1], operators2[:, :, shared2]
    )
    scale = np.where(np.isfinite(correlation), correlation * sd1 * sd2, 0.0)
    return np.asarray(scale[:, None, None] * unit, dtype=np.float64)


def joint_covariance(
    covariance1: FloatArray,
    scale1: FloatArray,
    covariance2: FloatArray,
    scale2: FloatArray,
    cross: FloatArray,
) -> FloatArray:
    """The covariance of the stacked means (m_1, m_2) of each gene, ``(n_genes, K, K)``:
    each cell type's own s_j^2 C_j on the diagonal and the cross block off it."""
    n_genes, k1, _ = covariance1.shape
    k2 = covariance2.shape[1]
    out = np.zeros((n_genes, k1 + k2, k1 + k2))
    out[:, :k1, :k1] = scale1[:, None, None] * covariance1
    out[:, k1:, k1:] = scale2[:, None, None] * covariance2
    out[:, :k1, k1:] = cross
    out[:, k1:, :k1] = np.swapaxes(cross, 1, 2)
    return out
