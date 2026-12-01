"""The joint fits of one gene's Hill curves in two cell types, and the profile of their
EC50 ratio.

Cell type j has K_j dose-group means m_j at doses x_j, stacked as m = (m_1, m_2) of K
= K_1 + K_2 means with covariance V, whose factor R = L^-1 (V = L L') whitens them.
Its Hill curve is f_j(x) = d_j + v_j h(x; s_j, e_j), with h = 1 / (1 + exp(-s (ln x -
ln e))) above dose 0 and h(0) = 0: the log-logistic curve of ``"ll4"`` (b = s, d the
level at dose 0, c = d + v) and DoseFinding's sigmoid Emax model (e0 = d, emax = v,
ed50 = e, h = s). Three fits share parameters: the shared shape, one slope and one
change for both cell types (s_1 = s_2, v_1 = v_2), so that one curve is the other
shifted along log dose; the shared slope (s_1 = s_2); and free shapes. Each minimises
Q = ||R (m - f)||^2 by variable projection (Golub and Pereyra 1973): at a point of the
nonlinear parameters, the slopes and log EC50s phi = (s_1, s_2, ln e_1, ln e_2), the
levels and changes are the least-squares solution on the whitened columns, and the
nonlinear parameters are refined within their bounds by a projected quasi-Newton
(BFGS) method with the exact gradient (the envelope theorem), from the Gauss-Newton
matrix of variable projection in Kaufman's form (Kaufman 1975), as the profiles of
benchmark doses are refined. Gauss-Newton steps crawl here: a steep curve's objective
falls along a curved, nearly flat valley towards the slope's bound.

The starts of a fit are the lowest local minima of a grid of both cell types' log
EC50s, each point at its best slopes from the set's grid (one slope for the shared
fits, a pair for free shapes), with the levels projected out so that a point costs a
dot product, and the fits it nests: each cell type's own Hill fit, the shared shape's
optimum for the shared slope, both for free shapes, so that Q_shared_shape >=
Q_shared_slope >= Q_free.

The profile of the log ratio r = ln e_1 - ln e_2 at a fixed r is the fit's minimum
with ln e_2 = ln e_1 - r, ln e_1 within both cell types' bounds. Its starts are the
lowest local minima of a grid of ln e_1 over its feasible range, four times as dense
as the fit's, by the slopes (every other slope for free shapes), local along every
axis, so that a slope's basin at an EC50 where another slope fits better stays one;
each cell type's own fit moved to r by either log EC50; each cell type's curve a step
at each of its doses, its slope at the bound, whose basin is narrower than any grid
step; and the optima found at the neighbouring point of the scan, at most
``MAX_CARRIED``. The deviance is D(r) = Q_p(r) - Q_fit. The scan runs outward from
the estimate over the ratios the EC50 bounds allow, at 8 points per decade, then back
inward from each end, each point refined from its outer neighbour's optima, keeping
the lower profile. The interval's ends are the lowest and highest ratios of the region
D <= threshold, each found by Brent's method between the region's extreme and the scan
point beyond it, open (0 or infinity) where the region reaches the scan's first or
last point. A deviance below -``ABOVE_FIT`` anywhere means the fit was not the
minimum: its interval and tests are then not computed. The equivalence statistics at
a margin m read, for each one-sided null hypothesis (r >= ln m, r <= -ln m), the
smallest deviance over the null region, the margin itself and every scan point beyond
it, as the likelihood-ratio test of a composite null hypothesis does, signed by the
side of the estimate.

Every gene's search is the same sequence of operations whatever the threads, so
results do not depend on them.

References:
    Golub GH, Pereyra V (1973). The differentiation of pseudo-inverses and nonlinear
    least squares problems whose variables separate. SIAM Journal on Numerical
    Analysis 10, 413-432. doi:10.1137/0710036

    Kaufman L (1975). A variable projection method for solving separable nonlinear
    least squares problems. BIT 15, 49-57. doi:10.1007/BF01932995

    Brent RP (1973). Algorithms for Minimization without Derivatives. Prentice-Hall,
    Englewood Cliffs.
"""

import math

import numpy as np
import numpy.typing as npt
from numba import prange

from cytepool._jit import jit, jit_numpy_errors
from cytepool.stats._benchmark_dose_search import (
    ABOVE_FIT,
    HELD,
    MAX_CARRIED,
    MAX_ITERATIONS,
    ROOT_TOLERANCE,
    STOP,
    root_point,
    root_start,
    root_update,
)
from cytepool.stats._dose_curve_models import FREE, logistic
from cytepool.stats._dose_curve_search import (
    STARTS,
    grid_minima,
    point_fit,
    projected_columns,
    whiten,
)

FloatArray = npt.NDArray[np.float64]

# The fits, in the order of the outputs.
SHARED_SHAPE, SHARED_SLOPE, FREE_SHAPES = 0, 1, 2
N_FITS = 3
# Where the pair's bounds sit in ``bounds``: the slopes', then each cell type's log
# EC50s.
SLOPE_LOW, SLOPE_HIGH, LOG_EC50_LOW_1, LOG_EC50_HIGH_1 = 0, 1, 2, 3
LOG_EC50_LOW_2, LOG_EC50_HIGH_2 = 4, 5
# The equivalence statistics of a fit: the signed roots of the deviance over the null
# regions r <= -ln m and r >= ln m.
EQUIVALENCE_LOW, EQUIVALENCE_HIGH = 0, 1
_DEPENDENT = 1e-12  # a column within this of the span of the other is dropped
ARMIJO = 1e-4


@jit_numpy_errors
def hill_terms(log_x: float, slope: float, log_ec50: float) -> tuple[float, float]:
    """h = 1 / (1 + exp(-s (ln x - ln e))) and h (1 - h), its derivative in s (ln x
    - ln e); both 0 at dose 0, whose ln x is minus infinity."""
    if log_x == -math.inf:
        return 0.0, 0.0
    t = slope * (log_x - log_ec50)
    h = logistic(t)
    return h, h * logistic(-t)


@jit_numpy_errors
def n_linear(fit: int) -> int:
    """The levels and changes of a fit: d_1, d_2 and v, or d_1, d_2, v_1 and v_2."""
    return 3 if fit == SHARED_SHAPE else 4


@jit_numpy_errors
def mean_columns(
    fit: int, log_x: FloatArray, first: int, phi: FloatArray, out: FloatArray
) -> None:
    """The columns of the levels and changes at phi, ``(K, 4)``: each cell type's
    level, then the shared change, or each cell type's change; the rows of cell type 1
    come first."""
    for i in range(log_x.size):
        mine = i < first
        h = hill_terms(
            log_x[i], phi[0] if mine else phi[1], phi[2] if mine else phi[3]
        )[0]
        out[i, 0] = 1.0 if mine else 0.0
        out[i, 1] = 0.0 if mine else 1.0
        if fit == SHARED_SHAPE:
            out[i, 2] = h
            out[i, 3] = 0.0
        else:
            out[i, 2] = h if mine else 0.0
            out[i, 3] = 0.0 if mine else h


@jit_numpy_errors
def mean_jacobian(
    fit: int,
    log_x: FloatArray,
    first: int,
    phi: FloatArray,
    alpha: FloatArray,
    out: FloatArray,
) -> None:
    """The derivatives of the means in phi = (s_1, s_2, ln e_1, ln e_2) at the levels
    and changes alpha, ``(K, 4)``."""
    v1 = alpha[2]
    v2 = alpha[2] if fit == SHARED_SHAPE else alpha[3]
    for i in range(log_x.size):
        for j in range(4):
            out[i, j] = 0.0
        if i < first:
            spread = hill_terms(log_x[i], phi[0], phi[2])[1]
            if spread > 0.0:
                out[i, 0] = v1 * spread * (log_x[i] - phi[2])
                out[i, 2] = -v1 * spread * phi[0]
        else:
            spread = hill_terms(log_x[i], phi[1], phi[3])[1]
            if spread > 0.0:
                out[i, 1] = v2 * spread * (log_x[i] - phi[3])
                out[i, 3] = -v2 * spread * phi[1]


# ---------------------------------------------------------------------------------------
# The free nonlinear parameters psi of a fit, profiled at a log ratio or not
# ---------------------------------------------------------------------------------------


@jit_numpy_errors
def n_free(fit: int, profiled: bool) -> int:
    """The free nonlinear parameters: one slope, or two for free shapes, then the log
    EC50 of cell type 1, and of cell type 2 unless the ratio is held."""
    return (2 if fit == FREE_SHAPES else 1) + (1 if profiled else 2)


@jit_numpy_errors
def phi_of(
    fit: int, profiled: bool, log_ratio: float, psi: FloatArray, phi: FloatArray
) -> None:
    """phi = (s_1, s_2, ln e_1, ln e_2) of the free parameters psi."""
    slopes = 2 if fit == FREE_SHAPES else 1
    phi[0] = psi[0]
    phi[1] = psi[1] if slopes == 2 else psi[0]
    phi[2] = psi[slopes]
    phi[3] = phi[2] - log_ratio if profiled else psi[slopes + 1]


@jit_numpy_errors
def psi_of(fit: int, profiled: bool, phi: FloatArray, psi: FloatArray) -> None:
    """The free parameters psi of phi; a held ratio reads ln e_1 alone."""
    slopes = 2 if fit == FREE_SHAPES else 1
    psi[0] = phi[0]
    if slopes == 2:
        psi[1] = phi[1]
    psi[slopes] = phi[2]
    if not profiled:
        psi[slopes + 1] = phi[3]


@jit_numpy_errors
def psi_bounds(
    fit: int,
    profiled: bool,
    log_ratio: float,
    bounds: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> None:
    """The box of psi: the slopes' bounds, and each log EC50's, or with a held ratio
    the log EC50s of cell type 1 whose partner lies within cell type 2's bounds."""
    slopes = 2 if fit == FREE_SHAPES else 1
    for j in range(slopes):
        lower[j], upper[j] = bounds[SLOPE_LOW], bounds[SLOPE_HIGH]
    low1, high1 = bounds[LOG_EC50_LOW_1], bounds[LOG_EC50_HIGH_1]
    low2, high2 = bounds[LOG_EC50_LOW_2], bounds[LOG_EC50_HIGH_2]
    if profiled:
        lower[slopes] = max(low1, low2 + log_ratio)
        # At the ends of the ratios, rounding can put the two bounds a unit apart.
        upper[slopes] = max(min(high1, high2 + log_ratio), lower[slopes])
    else:
        lower[slopes], upper[slopes] = low1, high1
        lower[slopes + 1], upper[slopes + 1] = low2, high2


@jit_numpy_errors
def psi_jacobian(
    fit: int, profiled: bool, jac_phi: FloatArray, out: FloatArray
) -> None:
    """The derivatives in psi of the derivatives in phi: a shared slope moves both
    slopes, and a held ratio both log EC50s."""
    slopes = 2 if fit == FREE_SHAPES else 1
    for i in range(jac_phi.shape[0]):
        if slopes == 2:
            out[i, 0], out[i, 1] = jac_phi[i, 0], jac_phi[i, 1]
        else:
            out[i, 0] = jac_phi[i, 0] + jac_phi[i, 1]
        if profiled:
            out[i, slopes] = jac_phi[i, 2] + jac_phi[i, 3]
        else:
            out[i, slopes], out[i, slopes + 1] = jac_phi[i, 2], jac_phi[i, 3]


# ---------------------------------------------------------------------------------------
# The objective at a point, and its refinement
# ---------------------------------------------------------------------------------------


@jit_numpy_errors
def evaluate(
    fit: int,
    profiled: bool,
    log_ratio: float,
    psi: FloatArray,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    z: FloatArray,
    phi: FloatArray,
    columns: FloatArray,
    whitened: FloatArray,
    alpha: FloatArray,
    r: FloatArray,
) -> float:
    """Q at psi, with phi, the whitened columns, the levels and changes alpha and the
    whitened residuals r written; infinite when not finite."""
    phi_of(fit, profiled, log_ratio, psi, phi)
    mean_columns(fit, log_x, first, phi, columns)
    whiten(root, columns, whitened)
    q = n_linear(fit)
    for j in range(4):
        alpha[j] = 0.0
    value = point_fit(FREE, whitened, z, q, alpha)
    for i in range(z.size):
        total = z[i]
        for j in range(q):
            total -= whitened[i, j] * alpha[j]
        r[i] = total
    if not math.isfinite(value):
        return math.inf
    return value


@jit_numpy_errors
def gradient_at(
    fit: int,
    profiled: bool,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    phi: FloatArray,
    alpha: FloatArray,
    whitened: FloatArray,
    r: FloatArray,
    gradient: FloatArray,
    normal: FloatArray,
) -> None:
    """The gradient of Q in psi, 2 J'r with J the whitened residuals' Jacobian at the
    levels and changes solved (the envelope theorem), and the Gauss-Newton matrix 2
    N'N of variable projection, N the columns of J with the span of the level and
    change columns projected out (Kaufman 1975), with a ridge of 1e-12 of its
    trace."""
    k = log_x.size
    q = n_linear(fit)
    p = gradient.size
    m = q + p
    jac_phi = np.zeros((k, 4))
    raw, jr = np.zeros((k, p)), np.zeros((k, p))
    jac, projected = np.zeros((k, m)), np.zeros((k, m))
    linear_free = np.zeros(m, dtype=np.bool_)
    moving = np.zeros(m, dtype=np.bool_)
    mean_jacobian(fit, log_x, first, phi, alpha, jac_phi)
    psi_jacobian(fit, profiled, jac_phi, raw)
    whiten(root, raw, jr)
    for i in range(k):
        for j in range(q):
            jac[i, j] = -whitened[i, j]
        for j in range(p):
            jac[i, q + j] = -jr[i, j]
    for j in range(m):
        norm = 0.0
        for i in range(k):
            norm += jac[i, j] * jac[i, j]
        linear_free[j] = j < q and norm > 0.0
        moving[j] = j >= q
    projected_columns(jac, linear_free, moving, projected)
    trace = 0.0
    for a in range(p):
        total = 0.0
        for i in range(k):
            total += jac[i, q + a] * r[i]
        gradient[a] = 2.0 * total
        for b in range(p):
            total = 0.0
            for i in range(k):
                total += projected[i, q + a] * projected[i, q + b]
            normal[a, b] = 2.0 * total
        trace += normal[a, a]
    for a in range(p):
        normal[a, a] += 1e-12 * trace + 1e-300


@jit_numpy_errors
def newton_step(
    hessian: FloatArray,
    gradient: FloatArray,
    free: npt.NDArray[np.bool_],
    step: FloatArray,
) -> bool:
    """step = -H_ff^-1 g_f on the free parameters, 0 on the others, by the Cholesky
    factor of H_ff; False when H_ff is not positive definite."""
    p = gradient.size
    index = np.zeros(p, dtype=np.int64)
    n = 0
    for j in range(p):
        step[j] = 0.0
        if free[j]:
            index[n] = j
            n += 1
    factor = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1):
            total = hessian[index[a], index[b]]
            for c in range(b):
                total -= factor[a, c] * factor[b, c]
            if a == b:
                if not total > 0.0:
                    return False
                factor[a, a] = math.sqrt(total)
            else:
                factor[a, b] = total / factor[b, b]
    w = np.zeros(n)
    for a in range(n):
        total = -gradient[index[a]]
        for c in range(a):
            total -= factor[a, c] * w[c]
        w[a] = total / factor[a, a]
    for a in range(n - 1, -1, -1):
        total = w[a]
        for c in range(a + 1, n):
            total -= factor[c, a] * step[index[c]]
        step[index[a]] = total / factor[a, a]
    return True


@jit_numpy_errors
def refine(
    fit: int,
    profiled: bool,
    log_ratio: float,
    psi: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    z: FloatArray,
    phi: FloatArray,
    alpha: FloatArray,
) -> tuple[float, bool]:
    """Refine psi in place within [lower, upper] to the nearest minimum of Q; returns
    it and whether the refinement stopped before ``MAX_ITERATIONS``, with phi and the
    levels and changes alpha of the point written.

    A projected quasi-Newton (BFGS) method on the variable-projection objective, as
    the profiles of benchmark doses are refined: a parameter at a bound is held there
    while the gradient points outward, and one within ``HELD`` of its range from a
    bound, with the gradient pointing outward, moves onto it when that does not raise
    Q; the matrix starts as the Gauss-Newton matrix and starts again from it whenever
    the parameters held change or it is not positive definite on the free ones; a
    step moves no parameter by more than half its size or a tenth of its range, and
    backtracks by quadratic interpolation until Q falls by 1e-4 of the decrease the
    step predicts. It stops when that predicted decrease is at most 1e-13 of Q plus
    1, or when no step lowers Q. Gauss-Newton steps crawl here: a steep curve's
    objective is nearly flat along a curved valley towards the slope's bound."""
    k = log_x.size
    p = psi.size
    columns, whitened = np.zeros((k, 4)), np.zeros((k, 4))
    r = np.zeros(k)
    phi_t, alpha_t = np.zeros(4), np.zeros(4)
    columns_t, whitened_t = np.zeros((k, 4)), np.zeros((k, 4))
    r_t = np.zeros(k)
    gradient, new_gradient = np.zeros(p), np.zeros(p)
    hessian, normal = np.zeros((p, p)), np.zeros((p, p))
    step, trial, hs = np.zeros(p), np.zeros(p), np.zeros(p)
    free = np.zeros(p, dtype=np.bool_)
    was_free = np.zeros(p, dtype=np.bool_)
    for j in range(p):
        psi[j] = min(max(psi[j], lower[j]), upper[j])
    value = evaluate(
        fit,
        profiled,
        log_ratio,
        psi,
        log_x,
        first,
        root,
        z,
        phi,
        columns,
        whitened,
        alpha,
        r,
    )
    if not math.isfinite(value):
        return value, False
    gradient_at(
        fit, profiled, log_x, first, root, phi, alpha, whitened, r, gradient, normal
    )
    for a in range(p):
        for b in range(p):
            hessian[a, b] = normal[a, b]
    for iteration in range(MAX_ITERATIONS):
        # Onto a bound that the parameter nearly touches and the gradient pushes
        # towards, when that does not raise Q.
        snapped = False
        for j in range(p):
            reach = HELD * (upper[j] - lower[j])
            trial[j] = psi[j]
            if gradient[j] > 0.0 and lower[j] < psi[j] <= lower[j] + reach:
                trial[j], snapped = lower[j], True
            elif gradient[j] < 0.0 and upper[j] - reach <= psi[j] < upper[j]:
                trial[j], snapped = upper[j], True
        if snapped:
            new_value = evaluate(
                fit,
                profiled,
                log_ratio,
                trial,
                log_x,
                first,
                root,
                z,
                phi_t,
                columns_t,
                whitened_t,
                alpha_t,
                r_t,
            )
            if new_value <= value:
                for j in range(p):
                    psi[j] = trial[j]
                value = accept(
                    new_value, phi, alpha, whitened, r, phi_t, alpha_t, whitened_t, r_t
                )
                gradient_at(
                    fit,
                    profiled,
                    log_x,
                    first,
                    root,
                    phi,
                    alpha,
                    whitened,
                    r,
                    gradient,
                    normal,
                )
        n_free = 0
        changed = False
        for j in range(p):
            outward = (psi[j] <= lower[j] and gradient[j] > 0.0) or (
                psi[j] >= upper[j] and gradient[j] < 0.0
            )
            free[j] = not outward
            n_free += 1 if free[j] else 0
            changed = changed or (iteration > 0 and free[j] != was_free[j])
            was_free[j] = free[j]
        if n_free == 0:
            return value, True
        if changed:
            for a in range(p):
                for b in range(p):
                    hessian[a, b] = normal[a, b]
        if not newton_step(hessian, gradient, free, step):
            for a in range(p):
                for b in range(p):
                    hessian[a, b] = normal[a, b]
            newton_step(hessian, gradient, free, step)
        # No parameter moves by more than half its size or a tenth of its range.
        factor = 1.0
        for j in range(p):
            cap = max(0.5 * abs(psi[j]), 0.1 * (upper[j] - lower[j]))
            if abs(step[j]) * factor > cap:
                factor = cap / abs(step[j])
        predicted = 0.0
        for j in range(p):
            step[j] *= factor
            predicted -= gradient[j] * step[j]
        if not predicted > STOP * (abs(value) + 1.0):
            return value, True
        size = 1.0
        accepted = False
        new_value = value
        while size > 1e-12:
            moved = False
            for j in range(p):
                trial[j] = psi[j]
                if free[j]:
                    trial[j] = min(max(psi[j] + size * step[j], lower[j]), upper[j])
                    moved = moved or trial[j] != psi[j]
            if not moved:
                break
            new_value = evaluate(
                fit,
                profiled,
                log_ratio,
                trial,
                log_x,
                first,
                root,
                z,
                phi_t,
                columns_t,
                whitened_t,
                alpha_t,
                r_t,
            )
            if new_value <= value - ARMIJO * size * predicted:
                accepted = True
                break
            # The minimum of the parabola through Q(0), Q'(0) = -predicted and
            # Q(size).
            shrink = 0.5
            excess = new_value - value + size * predicted
            if math.isfinite(new_value) and excess > 0.0:
                shrink = min(max(0.5 * predicted * size / excess, 0.1), 0.5)
            size *= shrink
        if not accepted:
            return value, True
        gradient_at(
            fit,
            profiled,
            log_x,
            first,
            root,
            phi_t,
            alpha_t,
            whitened_t,
            r_t,
            new_gradient,
            normal,
        )
        # BFGS with s = trial - psi and y = the change of the gradient; without
        # positive curvature along the step, the Gauss-Newton matrix instead.
        sy, shs = 0.0, 0.0
        for a in range(p):
            total = 0.0
            for b in range(p):
                total += hessian[a, b] * (trial[b] - psi[b])
            hs[a] = total
            shs += (trial[a] - psi[a]) * total
            sy += (trial[a] - psi[a]) * (new_gradient[a] - gradient[a])
        if sy > 0.0 and shs > 0.0:
            for a in range(p):
                for b in range(p):
                    ya = new_gradient[a] - gradient[a]
                    yb = new_gradient[b] - gradient[b]
                    hessian[a, b] += ya * yb / sy - hs[a] * hs[b] / shs
        else:
            for a in range(p):
                for b in range(p):
                    hessian[a, b] = normal[a, b]
        for j in range(p):
            psi[j] = trial[j]
            gradient[j] = new_gradient[j]
        value = accept(
            new_value, phi, alpha, whitened, r, phi_t, alpha_t, whitened_t, r_t
        )
    return value, False


@jit_numpy_errors
def accept(
    value: float,
    phi: FloatArray,
    alpha: FloatArray,
    whitened: FloatArray,
    r: FloatArray,
    phi_t: FloatArray,
    alpha_t: FloatArray,
    whitened_t: FloatArray,
    r_t: FloatArray,
) -> float:
    """Copy a trial point's phi, levels and changes, columns and residuals over the
    current point's; returns its Q."""
    for j in range(4):
        phi[j], alpha[j] = phi_t[j], alpha_t[j]
    for i in range(r.size):
        r[i] = r_t[i]
        for j in range(4):
            whitened[i, j] = whitened_t[i, j]
    return value


# ---------------------------------------------------------------------------------------
# Grids of the log EC50s, with the levels projected out
# ---------------------------------------------------------------------------------------


@jit_numpy_errors
def level_projection(
    first: int, root: FloatArray, z: FloatArray, u: FloatArray, inverse: FloatArray
) -> tuple[FloatArray, float]:
    """The whitened level columns u = R (c_1, c_2), the inverse of their 2 x 2 Gram
    matrix, and the whitened means with the levels projected out, with their sum of
    squares."""
    k = z.size
    levels = np.zeros((k, 2))
    for i in range(k):
        levels[i, 0 if i < first else 1] = 1.0
    whiten(root, levels, u)
    a, b, c = 0.0, 0.0, 0.0
    for i in range(k):
        a += u[i, 0] * u[i, 0]
        b += u[i, 0] * u[i, 1]
        c += u[i, 1] * u[i, 1]
    det = a * c - b * b
    inverse[0, 0], inverse[0, 1] = c / det, -b / det
    inverse[1, 0], inverse[1, 1] = -b / det, a / det
    rest = z.copy()
    project_out_levels(u, inverse, rest)
    total = 0.0
    for i in range(k):
        total += rest[i] * rest[i]
    return rest, total


@jit_numpy_errors
def project_out_levels(u: FloatArray, inverse: FloatArray, v: FloatArray) -> None:
    """v minus its projection on the whitened level columns, in place."""
    a0, a1 = 0.0, 0.0
    for i in range(v.size):
        a0 += u[i, 0] * v[i]
        a1 += u[i, 1] * v[i]
    c0 = inverse[0, 0] * a0 + inverse[0, 1] * a1
    c1 = inverse[1, 0] * a0 + inverse[1, 1] * a1
    for i in range(v.size):
        v[i] -= u[i, 0] * c0 + u[i, 1] * c1


@jit_numpy_errors
def hill_column(
    cell: int,
    first: int,
    log_x: FloatArray,
    slope: float,
    log_ec50: float,
    root: FloatArray,
    u: FloatArray,
    inverse: FloatArray,
    work: FloatArray,
    out: FloatArray,
) -> None:
    """The whitened column of one cell type's Hill term h(x; s, e), 0 on the other
    cell type's rows, with the levels projected out."""
    k = log_x.size
    for i in range(k):
        mine = (i < first) == (cell == 0)
        work[i] = hill_terms(log_x[i], slope, log_ec50)[0] if mine else 0.0
    whiten(root, work.reshape((k, 1)), out.reshape((k, 1)))
    project_out_levels(u, inverse, out)


@jit_numpy_errors
def grid_value(
    fit: int, p1: float, p2: float, g1: float, g2: float, c: float, total: float
) -> float:
    """Q at a grid point from the dot products of the projected columns w_1, w_2 and
    means y: p_j = w_j'y, g_j = w_j'w_j, c = w_1'w_2, total = y'y. The shared shape
    has the one column w_1 + w_2; the other fits both, or the better one where they
    are nearly dependent."""
    if fit == SHARED_SHAPE:
        den = g1 + 2.0 * c + g2
        return total - (p1 + p2) * (p1 + p2) / den if den > 0.0 else total
    det = g1 * g2 - c * c
    if det > _DEPENDENT * g1 * g2:
        return total - (g2 * p1 * p1 - 2.0 * c * p1 * p2 + g1 * p2 * p2) / det
    best = 0.0
    if g1 > 0.0:
        best = p1 * p1 / g1
    if g2 > 0.0:
        best = max(best, p2 * p2 / g2)
    return total - best


@jit_numpy_errors
def slope_values(
    fit: int,
    columns1: FloatArray,
    columns2: FloatArray,
    rest: FloatArray,
    total: float,
    out: FloatArray,
) -> None:
    """The grid values at one pair of log EC50s over the slopes, written to ``out``:
    ``(n_slopes, n_slopes)`` for free shapes, each cell type's slope on its axis, and
    ``(n_slopes, 1)`` for the shared fits, one slope for both. ``columns1`` and
    ``columns2`` hold each slope's projected column, ``(n_slopes, K)``."""
    n_slopes, k = columns1.shape
    p1, p2 = np.zeros(n_slopes), np.zeros(n_slopes)
    g1, g2 = np.zeros(n_slopes), np.zeros(n_slopes)
    for a in range(n_slopes):
        for i in range(k):
            p1[a] += columns1[a, i] * rest[i]
            p2[a] += columns2[a, i] * rest[i]
            g1[a] += columns1[a, i] * columns1[a, i]
            g2[a] += columns2[a, i] * columns2[a, i]
    for a1 in range(n_slopes):
        low = 0 if fit == FREE_SHAPES else a1
        high = n_slopes if fit == FREE_SHAPES else a1 + 1
        for a2 in range(low, high):
            c = 0.0
            for i in range(k):
                c += columns1[a1, i] * columns2[a2, i]
            value = grid_value(fit, p1[a1], p2[a2], g1[a1], g2[a2], c, total)
            out[a1, a2 if fit == FREE_SHAPES else 0] = value


@jit_numpy_errors
def best_slopes(
    fit: int,
    columns1: FloatArray,
    columns2: FloatArray,
    rest: FloatArray,
    total: float,
) -> tuple[float, int, int]:
    """The lowest grid value over the slopes at one pair of log EC50s, with the slope
    of each cell type that gives it."""
    n_slopes = columns1.shape[0]
    values = np.full((n_slopes, n_slopes if fit == FREE_SHAPES else 1), math.inf)
    slope_values(fit, columns1, columns2, rest, total, values)
    best, best1, best2 = math.inf, 0, 0
    for a1 in range(values.shape[0]):
        for a2 in range(values.shape[1]):
            if values[a1, a2] < best:
                best = values[a1, a2]
                best1, best2 = a1, (a2 if fit == FREE_SHAPES else a1)
    return best, best1, best2


@jit_numpy_errors
def grid_minima_3d(values: FloatArray) -> npt.NDArray[np.int64]:
    """The flat positions of the lowest local minima of a grid of three axes, at most
    ``STARTS``, lowest first, -1 where there are fewer; a point is a local minimum when
    no neighbour along any axis is lower, and minima of one value, within 1e-9, count
    once."""
    n0, n1, n2 = values.shape
    starts = np.full(STARTS, -1, dtype=np.int64)
    found = np.full(STARTS, math.inf)
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                v = values[i, j, k]
                if (
                    (i > 0 and values[i - 1, j, k] < v)
                    or (i < n0 - 1 and values[i + 1, j, k] < v)
                    or (j > 0 and values[i, j - 1, k] < v)
                    or (j < n1 - 1 and values[i, j + 1, k] < v)
                    or (k > 0 and values[i, j, k - 1] < v)
                    or (k < n2 - 1 and values[i, j, k + 1] < v)
                ):
                    continue
                # A plateau, as of curves whose steps all lie beyond the doses, is
                # one start, not one per point.
                tied = False
                for slot in range(STARTS):
                    if abs(found[slot] - v) <= 1e-9 * max(abs(v), 1.0):
                        tied = True
                if tied:
                    continue
                for slot in range(STARTS):
                    if v < found[slot]:
                        for later in range(STARTS - 1, slot, -1):
                            found[later] = found[later - 1]
                            starts[later] = starts[later - 1]
                        found[slot] = v
                        starts[slot] = (i * n1 + j) * n2 + k
                        break
    return starts


@jit_numpy_errors
def surface(
    fit: int,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    rest: FloatArray,
    total: float,
    u: FloatArray,
    inverse: FloatArray,
    slopes: FloatArray,
    logs1: FloatArray,
    logs2: FloatArray,
    values: FloatArray,
    chosen: npt.NDArray[np.int64],
) -> None:
    """The grid values over every pair of log EC50s, ``logs2`` fastest, each at its
    best slopes, whose positions go to ``chosen``, ``(n_points, 2)``."""
    k = log_x.size
    n_slopes = slopes.size
    work = np.zeros(k)
    columns1 = np.zeros((logs1.size, n_slopes, k))
    columns2 = np.zeros((logs2.size, n_slopes, k))
    for b in range(logs1.size):
        for a in range(n_slopes):
            hill_column(
                0,
                first,
                log_x,
                slopes[a],
                logs1[b],
                root,
                u,
                inverse,
                work,
                columns1[b, a],
            )
    for b in range(logs2.size):
        for a in range(n_slopes):
            hill_column(
                1,
                first,
                log_x,
                slopes[a],
                logs2[b],
                root,
                u,
                inverse,
                work,
                columns2[b, a],
            )
    for b1 in range(logs1.size):
        for b2 in range(logs2.size):
            point = b1 * logs2.size + b2
            value, a1, a2 = best_slopes(fit, columns1[b1], columns2[b2], rest, total)
            values[point] = value
            chosen[point, 0], chosen[point, 1] = a1, a2


@jit_numpy_errors
def profile_grid(
    fit: int,
    log_ratio: float,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    rest: FloatArray,
    total: float,
    u: FloatArray,
    inverse: FloatArray,
    slopes: FloatArray,
    logs: FloatArray,
    values: FloatArray,
) -> None:
    """The grid values at a held log ratio over the log EC50s ``logs`` of cell type 1
    and the slopes, ``(n_logs, n_slopes, n_slopes)`` for free shapes and ``(n_logs,
    n_slopes, 1)`` for the shared fits: a slope basin at an EC50 where another slope
    fits better stays a local minimum, as a steep curve's narrow basin at a dose
    is."""
    k = log_x.size
    n_slopes = slopes.size
    work = np.zeros(k)
    columns1 = np.zeros((n_slopes, k))
    columns2 = np.zeros((n_slopes, k))
    for b in range(logs.size):
        for a in range(n_slopes):
            hill_column(
                0, first, log_x, slopes[a], logs[b], root, u, inverse, work, columns1[a]
            )
            hill_column(
                1,
                first,
                log_x,
                slopes[a],
                logs[b] - log_ratio,
                root,
                u,
                inverse,
                work,
                columns2[a],
            )
        slope_values(fit, columns1, columns2, rest, total, values[b])


# ---------------------------------------------------------------------------------------
# Fits and profiles from their starts
# ---------------------------------------------------------------------------------------


@jit_numpy_errors
def refine_starts(
    fit: int,
    profiled: bool,
    log_ratio: float,
    starts: FloatArray,
    n_starts: int,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    z: FloatArray,
    bounds: FloatArray,
    optima: FloatArray,
    optimum_values: FloatArray,
    alpha_out: FloatArray,
) -> tuple[float, bool]:
    """Refine each start, rows of phi in ``starts``; returns the lowest Q and whether
    its refinement converged, with its levels and changes in ``alpha_out``, and writes
    the distinct optima found, lowest first, at most ``optima.shape[0]``, to
    ``optima`` with their values (infinite where fewer)."""
    p = n_free(fit, profiled)
    lower, upper = np.zeros(p), np.zeros(p)
    psi_bounds(fit, profiled, log_ratio, bounds, lower, upper)
    psi = np.zeros(p)
    phi, alpha = np.zeros(4), np.zeros(4)
    for slot in range(optima.shape[0]):
        optimum_values[slot] = math.inf
    best, best_converged = math.inf, False
    for s in range(n_starts):
        if not np.all(np.isfinite(starts[s])):
            continue
        psi_of(fit, profiled, starts[s], psi)
        value, converged = refine(
            fit,
            profiled,
            log_ratio,
            psi,
            lower,
            upper,
            log_x,
            first,
            root,
            z,
            phi,
            alpha,
        )
        if not math.isfinite(value):
            continue
        if value < best:
            best, best_converged = value, converged
            for j in range(4):
                alpha_out[j] = alpha[j]
        # Keep the distinct optima, lowest first.
        same = False
        for slot in range(optima.shape[0]):
            if math.isfinite(optimum_values[slot]):
                close = True
                for j in range(4):
                    if abs(optima[slot, j] - phi[j]) > 1e-6 * max(1.0, abs(phi[j])):
                        close = False
                if close:
                    same = True
                    if value < optimum_values[slot]:
                        optimum_values[slot] = value
                        for j in range(4):
                            optima[slot, j] = phi[j]
        if same:
            continue
        for slot in range(optima.shape[0]):
            if value < optimum_values[slot]:
                for later in range(optima.shape[0] - 1, slot, -1):
                    optimum_values[later] = optimum_values[later - 1]
                    for j in range(4):
                        optima[later, j] = optima[later - 1, j]
                optimum_values[slot] = value
                for j in range(4):
                    optima[slot, j] = phi[j]
                break
    return best, best_converged


@jit_numpy_errors
def fit_pair(
    fit: int,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    z: FloatArray,
    rest: FloatArray,
    total: float,
    u: FloatArray,
    inverse: FloatArray,
    slopes: FloatArray,
    logs1: FloatArray,
    logs2: FloatArray,
    bounds: FloatArray,
    nested: FloatArray,
    n_nested: int,
    phi_out: FloatArray,
    alpha_out: FloatArray,
) -> tuple[float, bool]:
    """One fit of a gene: the lowest local minima of its grid and the ``nested``
    starts, rows of phi, each refined; writes the best phi and its levels and changes,
    and returns its Q and whether its refinement converged."""
    n_points = logs1.size * logs2.size
    values = np.full(n_points, math.inf)
    chosen = np.zeros((n_points, 2), dtype=np.int64)
    surface(
        fit,
        log_x,
        first,
        root,
        rest,
        total,
        u,
        inverse,
        slopes,
        logs1,
        logs2,
        values,
        chosen,
    )
    minima = grid_minima(values, logs2.size)
    starts = np.full((STARTS + n_nested, 4), math.nan)
    n = 0
    for start in minima:
        if start < 0:
            continue
        b1, b2 = start // logs2.size, start % logs2.size
        starts[n, 0] = slopes[chosen[start, 0]]
        starts[n, 1] = slopes[chosen[start, 1]]
        starts[n, 2], starts[n, 3] = logs1[b1], logs2[b2]
        n += 1
    for s in range(n_nested):
        for j in range(4):
            starts[n, j] = nested[s, j]
        n += 1
    optima = np.full((1, 4), math.nan)
    optimum_values = np.zeros(1)
    value, converged = refine_starts(
        fit,
        False,
        0.0,
        starts,
        n,
        log_x,
        first,
        root,
        z,
        bounds,
        optima,
        optimum_values,
        alpha_out,
    )
    for j in range(4):
        phi_out[j] = optima[0, j]
    return value, converged


@jit_numpy_errors
def profile_at(
    fit: int,
    log_ratio: float,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    z: FloatArray,
    rest: FloatArray,
    total: float,
    u: FloatArray,
    inverse: FloatArray,
    slopes: FloatArray,
    n_logs: int,
    bounds: FloatArray,
    separate: FloatArray,
    carried: FloatArray,
    n_carried: int,
    optima: FloatArray,
    optimum_values: FloatArray,
) -> float:
    """The profile of a fit at a held log ratio: the lowest Q from the local minima of
    the grid of ``n_logs`` log EC50s of cell type 1 over their feasible range and
    the slopes, each cell type's own Hill fit (``separate``, phi) moved to the ratio by either log EC50,
    and the carried optima, rows of phi; writes the distinct optima found to
    ``optima``. A steep curve's basin is narrower in log EC50 than the grid's step,
    and a cell type's own fit lies in it."""
    lower, upper = np.zeros(4), np.zeros(4)
    psi_bounds(fit, True, log_ratio, bounds, lower, upper)
    slots = 2 if fit == FREE_SHAPES else 1
    low, high = lower[slots], upper[slots]
    n = n_logs if high > low else 1
    logs = np.empty(n)
    for b in range(n):
        logs[b] = low + (high - low) * b / (n - 1) if n > 1 else low
    if n > 1:
        logs[n - 1] = high
    # Free shapes read every other slope of the grid, whose pairs would otherwise
    # cost four times as much.
    grid_slopes = np.ascontiguousarray(slopes[::2]) if fit == FREE_SHAPES else slopes
    n_slopes = grid_slopes.size
    values = np.full((n, n_slopes, n_slopes if fit == FREE_SHAPES else 1), math.inf)
    profile_grid(
        fit,
        log_ratio,
        log_x,
        first,
        root,
        rest,
        total,
        u,
        inverse,
        grid_slopes,
        logs,
        values,
    )
    minima = grid_minima_3d(values)
    starts = np.full((STARTS + 4 + log_x.size + n_carried, 4), math.nan)
    count = 0
    n2 = values.shape[2]
    for start in minima:
        if start < 0:
            continue
        b, a1, a2 = start // (n_slopes * n2), (start // n2) % n_slopes, start % n2
        starts[count, 0] = grid_slopes[a1]
        starts[count, 1] = grid_slopes[a2 if fit == FREE_SHAPES else a1]
        starts[count, 2] = logs[b]
        starts[count, 3] = logs[b] - log_ratio
        count += 1
    count = own_starts(separate, log_ratio, starts, count)
    count = steep_starts(
        log_x, first, log_ratio, low, high, bounds, starts[0], starts, count
    )
    for s in range(n_carried):
        for j in range(4):
            starts[count, j] = carried[s, j]
        count += 1
    alpha = np.zeros(4)
    value, _ = refine_starts(
        fit,
        True,
        log_ratio,
        starts,
        count,
        log_x,
        first,
        root,
        z,
        bounds,
        optima,
        optimum_values,
        alpha,
    )
    return value


@jit_numpy_errors
def steep_starts(
    log_x: FloatArray,
    first: int,
    log_ratio: float,
    low: float,
    high: float,
    bounds: FloatArray,
    best: FloatArray,
    starts: FloatArray,
    count: int,
) -> int:
    """Starts at a held log ratio with one cell type's curve a step at
    one of its positive doses: its slope at the upper bound and its EC50 at the dose,
    the other slope from ``best``, the grid's lowest start (both slopes the bound for
    the shared fits, which read the first). A steep curve's basin lies
    within a few hundredths of a log unit of the level it gives that dose, too narrow
    for a grid to sample; from its dose the slope stays at the bound and the EC50
    moves into it. Written from row ``count``, which is returned advanced."""
    for i in range(log_x.size):
        if log_x[i] == -math.inf:
            continue
        mine = i < first
        at = log_x[i] if mine else log_x[i] + log_ratio
        if not low <= at <= high:
            continue
        starts[count, 0] = bounds[SLOPE_HIGH] if mine else best[0]
        starts[count, 1] = best[1] if mine else bounds[SLOPE_HIGH]
        starts[count, 2] = at
        starts[count, 3] = at - log_ratio
        count += 1
    return count


@jit_numpy_errors
def own_starts(
    separate: FloatArray, log_ratio: float, starts: FloatArray, count: int
) -> int:
    """Starts from each cell type's own Hill fit at a held log ratio: its slopes, in
    either order, and the log EC50 of either cell type kept, the other's moved to the
    ratio; written from row ``count``, which is returned advanced."""
    if not np.all(np.isfinite(separate)):
        return count
    for order in range(2):
        first, second = (0, 1) if order == 0 else (1, 0)
        for kept in range(2):
            starts[count, 0] = separate[first]
            starts[count, 1] = separate[second]
            if kept == 0:
                starts[count, 2] = separate[2]
            else:
                starts[count, 2] = separate[3] + log_ratio
            starts[count, 3] = starts[count, 2] - log_ratio
            count += 1
    return count


@jit_numpy_errors
def ratio_profile(
    fit: int,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    z: FloatArray,
    rest: FloatArray,
    total: float,
    u: FloatArray,
    inverse: FloatArray,
    slopes: FloatArray,
    n_logs: int,
    bounds: FloatArray,
    scan: FloatArray,
    separate: FloatArray,
    phi_hat: FloatArray,
    objective: float,
    threshold: float,
    margin: float,
    ends: FloatArray,
    equivalence: FloatArray,
) -> tuple[float, bool]:
    """The interval of a fit's EC50 ratio, written to ``ends`` as ratios, the
    deviance at a ratio of 1, returned, and with a margin, the signed roots of the
    equivalence statistics, written to ``equivalence``; returns also whether a
    profile found a curve better than the fit by more than ``ABOVE_FIT``."""
    m = scan.size
    deviance = np.full(m, math.inf)
    optima = np.full((m, MAX_CARRIED, 4), math.nan)
    optimum_values = np.full((m, MAX_CARRIED), math.inf)
    estimate = phi_hat[2] - phi_hat[3]
    short = False
    from_fit = np.zeros((1, 4))
    for j in range(4):
        from_fit[0, j] = phi_hat[j]
    # Outward from the estimate, each point starting from its neighbour's optima.
    above = 0
    while above < m and scan[above] < estimate:
        above += 1
    for direction in range(2):
        if direction == 0:
            begin, stop, move = above, m, 1
        else:
            begin, stop, move = above - 1, -1, -1
        previous = -1
        point = begin
        while point != stop:
            if previous < 0:
                carried, n_carried = from_fit, 1
            else:
                carried = optima[previous]
                n_carried = 0
                for slot in range(MAX_CARRIED):
                    if math.isfinite(optimum_values[previous, slot]):
                        n_carried += 1
            value = profile_at(
                fit,
                scan[point],
                log_x,
                first,
                root,
                z,
                rest,
                total,
                u,
                inverse,
                slopes,
                n_logs,
                bounds,
                separate,
                carried,
                n_carried,
                optima[point],
                optimum_values[point],
            )
            deviance[point] = value - objective
            short = short or deviance[point] < -ABOVE_FIT
            previous = point
            point += move
    # Inward from the ends, each point refined again from its outer neighbour's
    # optima, keeping the lower profile: a basin that enters the profile from far out
    # reaches every point on the way back.
    inner_optima = np.zeros((MAX_CARRIED, 4))
    inner_values = np.zeros(MAX_CARRIED)
    alpha = np.zeros(4)
    for direction in range(2):
        if direction == 0:
            begin, stop, move = m - 2, above - 1, -1
        else:
            begin, stop, move = 1, above, 1
        point = begin
        while point != stop:
            outer = point - move
            n_carried = 0
            for slot in range(MAX_CARRIED):
                if math.isfinite(optimum_values[outer, slot]):
                    n_carried += 1
            value, _ = refine_starts(
                fit,
                True,
                scan[point],
                optima[outer],
                n_carried,
                log_x,
                first,
                root,
                z,
                bounds,
                inner_optima,
                inner_values,
                alpha,
            )
            if value - objective < deviance[point]:
                deviance[point] = value - objective
                short = short or deviance[point] < -ABOVE_FIT
                for slot in range(MAX_CARRIED):
                    optimum_values[point, slot] = inner_values[slot]
                    for j in range(4):
                        optima[point, slot, j] = inner_optima[slot, j]
            point += move
    # The region's extremes on the scan, and the estimate.
    low, high = estimate, estimate
    low_point, high_point = -1, -1
    for point in range(m):
        if deviance[point] <= threshold:
            if scan[point] < low:
                low, low_point = scan[point], point
            if scan[point] > high:
                high, high_point = scan[point], point
    state = np.zeros(8)
    trial_optima = np.zeros((MAX_CARRIED, 4))
    trial_values = np.zeros(MAX_CARRIED)
    bracket = np.full((2 * MAX_CARRIED + 1, 4), math.nan)
    for side in range(2):
        inside = low if side == 0 else high
        inside_point = low_point if side == 0 else high_point
        if side == 0 and inside <= scan[0]:
            ends[0] = 0.0
            continue
        if side == 1 and inside >= scan[m - 1]:
            ends[1] = math.inf
            continue
        beyond = 0
        if side == 0:
            beyond = m - 1
            while scan[beyond] >= inside:
                beyond -= 1
        else:
            while scan[beyond] <= inside:
                beyond += 1
        f_inside = (
            -threshold if inside_point < 0 else deviance[inside_point] - threshold
        )
        # The optima of both bracketing points start each profile of the search.
        n_carried = 0
        for source in (inside_point, beyond):
            if source < 0:
                for j in range(4):
                    bracket[n_carried, j] = phi_hat[j]
                n_carried += 1
                continue
            for slot in range(MAX_CARRIED):
                if math.isfinite(optimum_values[source, slot]):
                    for j in range(4):
                        bracket[n_carried, j] = optima[source, slot, j]
                    n_carried += 1
        root_start(state, scan[beyond], deviance[beyond] - threshold, inside, f_inside)
        x, done = root_point(state, ROOT_TOLERANCE)
        while not done:
            value = profile_at(
                fit,
                x,
                log_x,
                first,
                root,
                z,
                rest,
                total,
                u,
                inverse,
                slopes,
                n_logs,
                bounds,
                separate,
                bracket,
                n_carried,
                trial_optima,
                trial_values,
            )
            d = value - objective
            short = short or d < -ABOVE_FIT
            root_update(state, x, d - threshold)
            x, done = root_point(state, ROOT_TOLERANCE)
        ends[side] = math.exp(x)
    # The deviance at a ratio of 1, and at the margins, from the nearest scan point's
    # optima.
    special = np.array([0.0, -margin, margin])
    found = np.full(3, math.nan)
    for which in range(3):
        at = special[which]
        if not math.isfinite(at):
            continue
        if at < scan[0] or at > scan[m - 1]:
            found[which] = math.inf
            continue
        # The optima of the scan points either side of the point.
        above_at = 0
        while above_at < m - 1 and scan[above_at] < at:
            above_at += 1
        n_carried = 1
        for j in range(4):
            bracket[0, j] = phi_hat[j]
        for source in (max(above_at - 1, 0), above_at):
            for slot in range(MAX_CARRIED):
                if math.isfinite(optimum_values[source, slot]):
                    for j in range(4):
                        bracket[n_carried, j] = optima[source, slot, j]
                    n_carried += 1
        value = profile_at(
            fit,
            at,
            log_x,
            first,
            root,
            z,
            rest,
            total,
            u,
            inverse,
            slopes,
            n_logs,
            bounds,
            separate,
            bracket,
            n_carried,
            trial_optima,
            trial_values,
        )
        found[which] = value - objective
        short = short or found[which] < -ABOVE_FIT
    if math.isfinite(margin):
        for side in range(2):
            equivalence[side] = equivalence_root(
                side, estimate, margin, found[1 + side], scan, deviance
            )
    return found[0], short


@jit_numpy_errors
def equivalence_root(
    side: int,
    estimate: float,
    margin: float,
    at_edge: float,
    scan: FloatArray,
    deviance: FloatArray,
) -> float:
    """The signed root of the likelihood-ratio statistic of one one-sided null
    hypothesis of equivalence, the log ratio at or below -ln m (side 0) or at or above
    ln m (side 1): the square root of the smallest deviance over the null region, the
    margin's own (``at_edge``) and that of every scan point beyond it, positive where
    the estimate lies outside the null region; minus the root of the margin's
    deviance where the estimate lies inside it."""
    edge = -margin if side == 0 else margin
    inside_null = estimate <= edge if side == 0 else estimate >= edge
    if inside_null:
        return -math.sqrt(max(at_edge, 0.0))
    smallest = at_edge
    for point in range(scan.size):
        beyond_edge = scan[point] < edge if side == 0 else scan[point] > edge
        if beyond_edge and deviance[point] < smallest:
            smallest = deviance[point]
    return math.sqrt(max(smallest, 0.0))


# ---------------------------------------------------------------------------------------
# Every gene
# ---------------------------------------------------------------------------------------


@jit_numpy_errors
def gene_ratios(
    pair: tuple,  # type: ignore[type-arg]
    root: FloatArray,
    means: FloatArray,
    separate: FloatArray,
    threshold: float,
    phi: FloatArray,
    alpha: FloatArray,
    values: FloatArray,
    converged: npt.NDArray[np.bool_],
    ends: FloatArray,
    zero: FloatArray,
    equivalence: FloatArray,
    short: npt.NDArray[np.bool_],
) -> None:
    """The three fits of one gene, each with its interval, deviance at a ratio of 1
    and equivalence statistics; ``separate`` is phi of each cell type's own fit."""
    log_x, first, slopes, logs1, logs2, bounds, scan, n_logs, margin = pair
    k = log_x.size
    z = np.zeros(k)
    whiten(root, means.reshape((k, 1)), z.reshape((k, 1)))
    u, inverse = np.zeros((k, 2)), np.zeros((2, 2))
    rest, total = level_projection(first, root, z, u, inverse)
    # Starts that each fit nests: each cell type's own fit with either cell type's
    # slope for both (rows 0 and 1), the shared shape's optimum (2), the shared
    # slope's (3), and for free shapes each cell type's own fit as it is (4).
    nested = np.full((5, 4), math.nan)
    for row in (0, 1, 4):
        for j in range(4):
            nested[row, j] = separate[j]
    nested[0, 1] = separate[0]
    nested[1, 0] = separate[1]
    for fit in range(N_FITS):
        n_nested = 5 if fit == FREE_SHAPES else 2 + fit
        values[fit], converged[fit] = fit_pair(
            fit,
            log_x,
            first,
            root,
            z,
            rest,
            total,
            u,
            inverse,
            slopes,
            logs1,
            logs2,
            bounds,
            nested,
            n_nested,
            phi[fit],
            alpha[fit],
        )
        if fit < 2:
            for j in range(4):
                nested[2 + fit, j] = phi[fit, j]
    for fit in range(N_FITS):
        if not math.isfinite(values[fit]):
            continue
        zero[fit], short[fit] = ratio_profile(
            fit,
            log_x,
            first,
            root,
            z,
            rest,
            total,
            u,
            inverse,
            slopes,
            n_logs,
            bounds,
            scan,
            separate,
            phi[fit],
            values[fit],
            threshold,
            margin,
            ends[fit],
            equivalence[fit],
        )


@jit_numpy_errors
def _genes_range(
    pair: tuple,  # type: ignore[type-arg]
    roots: FloatArray,
    means: FloatArray,
    separate: FloatArray,
    thresholds: FloatArray,
    active: npt.NDArray[np.bool_],
    phi: FloatArray,
    alpha: FloatArray,
    values: FloatArray,
    converged: npt.NDArray[np.bool_],
    ends: FloatArray,
    zero: FloatArray,
    equivalence: FloatArray,
    short: npt.NDArray[np.bool_],
    start: int,
    stop: int,
) -> None:
    for g in range(start, stop):
        if active[g]:
            gene_ratios(
                pair,
                roots[g],
                means[g],
                separate[g],
                thresholds[g],
                phi[g],
                alpha[g],
                values[g],
                converged[g],
                ends[g],
                zero[g],
                equivalence[g],
                short[g],
            )


@jit(parallel=True)
def potency_ratios_parallel(
    pair: tuple,  # type: ignore[type-arg]
    roots: FloatArray,
    means: FloatArray,
    separate: FloatArray,
    thresholds: FloatArray,
    active: npt.NDArray[np.bool_],
    phi: FloatArray,
    alpha: FloatArray,
    values: FloatArray,
    converged: npt.NDArray[np.bool_],
    ends: FloatArray,
    zero: FloatArray,
    equivalence: FloatArray,
    short: npt.NDArray[np.bool_],
    n_runs: int,
) -> None:
    """Every gene's fits and profiles in ``n_runs`` runs of genes on numba's
    threads."""
    n = means.shape[0]
    for run in prange(n_runs):
        _genes_range(
            pair,
            roots,
            means,
            separate,
            thresholds,
            active,
            phi,
            alpha,
            values,
            converged,
            ends,
            zero,
            equivalence,
            short,
            run * n // n_runs,
            (run + 1) * n // n_runs,
        )


@jit
def potency_ratios_serial(
    pair: tuple,  # type: ignore[type-arg]
    roots: FloatArray,
    means: FloatArray,
    separate: FloatArray,
    thresholds: FloatArray,
    active: npt.NDArray[np.bool_],
    phi: FloatArray,
    alpha: FloatArray,
    values: FloatArray,
    converged: npt.NDArray[np.bool_],
    ends: FloatArray,
    zero: FloatArray,
    equivalence: FloatArray,
    short: npt.NDArray[np.bool_],
) -> None:
    """Every gene's fits and profiles on the calling thread."""
    _genes_range(
        pair,
        roots,
        means,
        separate,
        thresholds,
        active,
        phi,
        alpha,
        values,
        converged,
        ends,
        zero,
        equivalence,
        short,
        0,
        means.shape[0],
    )
