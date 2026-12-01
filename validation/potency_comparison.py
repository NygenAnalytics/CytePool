"""Check compare_potency against R's multivariate linear model, the covariance between
cell types coded in R, scipy and drc, and give its coverage and error rates on
simulated pairs of cell types and on published TCDD-dosed livers.

Data, from fixed seeds (20261250 onward):

- ``pairs``: two cell types drawn here, each sample's two errors normal with SD 0.25
  and correlation r between them, around Hill curves h = 1 / (1 + (e / x)^s) with
  levels of 4 to 8, a slope s of 1 to 3, a change v of 1.5 to 3 log2 units up or down
  and EC50s from 0.03 to 10 ug/kg, the EC50 ratio 1/3, 1 or 3. Designs: the vehicle
  and 8 half-log doses from 0.01 to 30 ug/kg x 3 (the default), x 2, the vehicle and
  0.1 to 10 ug/kg (5 doses) x 3, the default with 3 samples of the second cell type
  missing, SDs of 0.25 and 0.6, and r = -0.3. The genes of the agreement checks add
  one that does not respond in the second cell type and one that responds in
  neither. CytePool's constant-variance curves of the values (``fit_dose_curves``)
  and the covariance of their means (``potency_comparisons``) are compared;
  ``simulate_dose_series`` draws each cell type's replicate effects apart, so it is
  not used here.
- ``counts``: a cube built here with negative binomial counts (dispersion 0.02) of the
  same curves, each sample's effect (SD 0.25 in log2 units) shared by its two cell
  types, run through ``dose_response(models="ll4")`` in the three variance modes and
  ``compare_potency``.
- ``tcdd``: the GSE184506 fixture of ``tests/data/tcdd_liver_dose_response/`` (306
  genes: 300 drawn at random among those the central hepatocytes test and 6 AhR
  targets; 24 mice; 11 cell types), whose gate and voom run over these 306 genes, not
  the cube's 13,478.

References, each a separate program that sees the values or means and covariance:

- R 4.4.3 ``vcov(lm(cbind(y1, y2) ~ 0 + group))``: the covariance of the stacked means
  of balanced pairs whose samples are all shared, under constant variance (exact,
  1e-10).
- The covariance from shared samples coded in R with ``lm.wfit`` (the correlation over
  the shared samples, tau and the cross block), on the counts' weighted and moderated
  fits, with three samples of one cell type left out of the other (exact).
- scipy 1.18.1, in a process of this script that never imports CytePool: the three
  fits from a grid and 40 random starts each polished by L-BFGS-B, the profile of the
  log ratio at the documented scan from a grid and the neighbouring point's optimum,
  the interval's ends by brentq, and the tests from ``scipy.stats``: the fits within
  1e-8 relative of scipy's minimum and not above it, finite ends close (1e-6),
  identical open ends and p-values close (1e-6 relative, on the log scale near 0).
  It computes the means, covariance and degrees of freedom itself from the values,
  except for the two genes of the counts' weighted fit, whose means, covariance and
  degrees of freedom (from tau) it takes from CytePool; the rows of tau and the cross
  block check those against R.
- drc 4.0-0 (``DOSE_RSCRIPT``): ``drm(resp ~ dose, curveid, pmodels, varcov)`` for the
  shared slope and free shapes, and a function with parameters (b, d, v, e) for the
  shared shape, on the means with their covariance, for the genes that respond in
  both cell types (drc's parameters are unbounded); its weighted sum of squares, not
  below CytePool's by more than 1e-8 relative, and its ratios (``EDcomp``,
  ``compParm``) where drc reaches CytePool's minimum within 1e-6: a fit within dQ of
  the minimum puts the log ratio within sqrt(dQ) standard errors of it, so the ratios
  agree within 10 standard errors scaled by sqrt(dQ), as the curves' parameters are
  compared with drc's (close, at drc's convergence); drc stopping higher is a
  deliberate difference. drc starts from CytePool's estimates moved away (slopes x
  1.3, EC50s x 2), so its rows check the joint model and CytePool's minimum near it;
  scipy's 40 random starts look for a lower minimum elsewhere. drc's delta intervals,
  which scale the covariance by drc's residual variance Q / (n - p) and read t(n - p),
  and the delta method's intervals from the covariance as given at CytePool's
  estimates, read on t(df), beside the profile intervals (information).
- Simulation: the cross block against the covariance of the means over 4,000 draws
  with the weights held, and the mean cross-product of the residuals against tau rho
  s1 s2 (calibrated: 4 Monte Carlo standard errors).

Calibration rows, from ``pairs``: the coverage of the shared-shape interval at r = 0,
0.4, 0.7 and 0.9 and the size of the test of equal potency at a ratio of 1, in the
default design (calibrated: within 4 Monte Carlo standard errors of 95% and 5%, one
sided, with the one-sided 95% bounds against 93% and 6% printed); the equivalence
test at a true ratio equal to its margin (calibrated, one-sided); the intervals with
the cross block left out at r = 0.7 (control: coverage above 95% by more than 4
standard errors); and as information the other designs, the size of each fit's test
of equal potency at a ratio of 1 with 900 genes at 2 replicates, at 5 doses and with
changes of 0.5 to 1 log2 units (2 to 4 SDs), the shape test's size and power, the
coverage of the row the reading order picks, and the joint fits' shift of a cell
type's EC50 when the other cell type's curve is not a Hill curve. ``counts`` gives the
ratios' recovery per mode, and ``tcdd`` per pair of cell types the share of genes
passing both gates whose shared shape and shared slope are rejected at 5% FDR, and how
far the free shapes' ratio of the hepatocyte zones lies from the ratio of the zones'
own EC50s.

Requirements:
    Python 3.13 with numpy and numba, run from the repository root, with scipy 1.18.1
    (the reference process runs under the same interpreter). R 4.4.3 with drc 4.0-0
    and jsonlite (``DOSE_RSCRIPT``; default ``Rscript``).

Usage:
    PYTHONPATH=. python validation/potency_comparison.py
    PYTHONPATH=. python validation/potency_comparison.py --write-fixtures
    PYTHONPATH=. python validation/potency_comparison.py --benchmark
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIRECTORY = ROOT / "tests" / "data" / "potency_comparison"
TCDD = ROOT / "tests" / "data" / "tcdd_liver_dose_response"
EXACT, CLOSE, AT_MINIMUM = 1e-10, 1e-6, 1e-8
LEVEL = 0.95
HALF_LOG = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
FIVE = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]
SLOPE_BOUNDS = (0.1, 18.0)  # the log-logistic slope's documented bounds
FITS = ("shared_shape", "shared_slope", "free_shapes")
SCAN_PER_DECADE = 8
SEED = 20261250

# ---------------------------------------------------------------------------------------
# The reference process, which never imports CytePool: the joint fits, profiles,
# intervals and tests from the documented model, by scipy.
# ---------------------------------------------------------------------------------------


def hill(x: np.ndarray, slope: float, log_ec50: float) -> np.ndarray:
    """1 / (1 + exp(-s (ln x - ln e))) above dose 0, 0 at dose 0."""
    out = np.zeros(x.size)
    positive = x > 0
    out[positive] = 0.5 * (
        1.0 + np.tanh(0.5 * slope * (np.log(x[positive]) - log_ec50))
    )
    return out


class Joint:
    """One gene's stacked means with their whitening factor, and the documented
    bounds: the slope's, and each cell type's EC50 from a hundredth of its lowest
    positive dose to 5 times its top dose."""

    def __init__(self, task: dict[str, Any]) -> None:
        self.x1 = np.array(task["doses1"], dtype=float)
        self.x2 = np.array(task["doses2"], dtype=float)
        self.k1 = self.x1.size
        self.means = np.array(task["means"], dtype=float)
        covariance = np.array(task["covariance"], dtype=float)
        self.root = np.linalg.inv(np.linalg.cholesky(covariance))
        self.z = self.root @ self.means
        self.slope = SLOPE_BOUNDS
        self.logs = []
        for x in (self.x1, self.x2):
            positive = x[x > 0]
            self.logs.append((math.log(positive[0] / 100.0), math.log(5.0 * x[-1])))

    def columns(self, fit: int, phi: np.ndarray) -> np.ndarray:
        s1, s2, l1, l2 = phi
        h1, h2 = hill(self.x1, s1, l1), hill(self.x2, s2, l2)
        one1 = np.r_[np.ones(self.k1), np.zeros(self.x2.size)]
        one2 = 1.0 - one1
        if fit == 0:
            return np.column_stack([one1, one2, np.r_[h1, h2]])
        return np.column_stack(
            [
                one1,
                one2,
                np.r_[h1, np.zeros(self.x2.size)],
                np.r_[np.zeros(self.k1), h2],
            ]
        )

    def objective(self, fit: int, phi: np.ndarray) -> float:
        whitened = self.root @ self.columns(fit, phi)
        coefficients, *_ = np.linalg.lstsq(whitened, self.z, rcond=None)
        residual = self.z - whitened @ coefficients
        return float(residual @ residual)

    def phi(self, fit: int, free: np.ndarray, log_ratio: float | None) -> np.ndarray:
        """phi from the free parameters: one slope or two, l1, and l2 unless held."""
        slopes = 2 if fit == 2 else 1
        s1 = free[0]
        s2 = free[1] if slopes == 2 else free[0]
        l1 = free[slopes]
        l2 = l1 - log_ratio if log_ratio is not None else free[slopes + 1]
        return np.array([s1, s2, l1, l2])

    def box(self, fit: int, log_ratio: float | None) -> list[tuple[float, float]]:
        slopes = 2 if fit == 2 else 1
        box = [self.slope] * slopes
        (low1, high1), (low2, high2) = self.logs
        if log_ratio is None:
            return box + [(low1, high1), (low2, high2)]
        return box + [(max(low1, low2 + log_ratio), min(high1, high2 + log_ratio))]

    def minimum(
        self,
        fit: int,
        log_ratio: float | None,
        starts: list[np.ndarray],
        rng: np.random.Generator,
        n_random: int,
    ) -> tuple[float, np.ndarray]:
        """The lowest objective from a grid of the free parameters, ``n_random``
        random starts and the given phi starts, each polished by L-BFGS-B."""
        from scipy import optimize

        box = self.box(fit, log_ratio)
        low = np.array([b[0] for b in box])
        high = np.array([b[1] for b in box])
        high = np.maximum(high, low)
        slopes = np.geomspace(*self.slope, 10)
        candidates = []
        logs1 = np.linspace(
            low[-2 if log_ratio is None else -1],
            high[-2 if log_ratio is None else -1],
            16,
        )
        if log_ratio is None:
            logs2 = np.linspace(low[-1], high[-1], 16)
        for s in slopes:
            for l1 in logs1:
                pairs = [(s, s)] if fit < 2 else [(s, t) for t in slopes[::3]]
                for s1, s2 in pairs:
                    if log_ratio is None:
                        for l2 in logs2:
                            free = [s1] + ([s2] if fit == 2 else []) + [l1, l2]
                            candidates.append(np.array(free))
                    else:
                        free = [s1] + ([s2] if fit == 2 else []) + [l1]
                        candidates.append(np.array(free))
        values = [self.objective(fit, self.phi(fit, c, log_ratio)) for c in candidates]
        order = np.argsort(values)[:12]
        chosen = [candidates[i] for i in order]
        chosen += [
            low + (high - low) * rng.uniform(size=low.size) for _ in range(n_random)
        ]
        for phi in starts:
            if not np.all(np.isfinite(phi)):
                continue
            slopes_part = [phi[0]] + ([phi[1]] if fit == 2 else [])
            logs_part = [phi[2]] + ([phi[3]] if log_ratio is None else [])
            chosen.append(np.array(slopes_part + logs_part))
        best, best_phi = math.inf, np.full(4, np.nan)
        for start in chosen:
            start = np.clip(start, low, high)
            result = optimize.minimize(
                lambda free: self.objective(fit, self.phi(fit, free, log_ratio)),
                start,
                method="L-BFGS-B",
                bounds=list(zip(low, high, strict=True)),
                options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 3000},
            )
            if result.fun < best:
                best, best_phi = float(result.fun), self.phi(fit, result.x, log_ratio)
        return best, best_phi


def from_values(task: dict[str, Any]) -> dict[str, Any]:
    """The dose-group means of a gene's sample values in two cell types under constant
    variance, their covariance and the tests' degrees of freedom, from the model: each
    cell type's pooled within-group variance over n - K, and between the cell types
    the correlation of the residuals about the group means over the shared samples,
    with tau summed over dose groups as n_12 (1 - 1/n_1 - 1/n_2 + n_12 / (n_1 n_2))."""
    parts = []
    for j in (1, 2):
        doses = np.array(task[f"sample_doses{j}"], dtype=float)
        values = np.array(task[f"values{j}"], dtype=float)
        levels = np.unique(doses)
        group = np.searchsorted(levels, doses)
        counts = np.bincount(group, minlength=levels.size).astype(float)
        means = np.bincount(group, weights=values, minlength=levels.size) / counts
        residuals = values - means[group]
        variance = float(residuals @ residuals) / (values.size - levels.size)
        parts.append(
            (levels, group, counts, means, residuals, variance, task[f"samples{j}"])
        )
    (levels1, group1, n1, m1, r1, v1, ids1), (levels2, group2, n2, m2, r2, v2, ids2) = (
        parts
    )
    position2 = {sample: i for i, sample in enumerate(ids2)}
    pairs = [(i, position2[s]) for i, s in enumerate(ids1) if s in position2]
    cross = np.zeros((levels1.size, levels2.size))
    tau = 0.0
    df = min(r1.size - levels1.size, r2.size - levels2.size)
    if pairs:
        a = np.array([i for i, _ in pairs])
        b = np.array([k for _, k in pairs])
        rho = float(r1[a] @ r2[b] / math.sqrt((r1[a] @ r1[a]) * (r2[b] @ r2[b])))
        shared = np.zeros((levels1.size, levels2.size))
        for i, k in pairs:
            shared[group1[i], group2[k]] += 1.0
        cross = rho * math.sqrt(v1 * v2) * shared / np.outer(n1, n2)
        for k1 in range(levels1.size):
            for k2 in range(levels2.size):
                both = shared[k1, k2]
                if both:
                    tau += both * (
                        1 - 1 / n1[k1] - 1 / n2[k2] + both / (n1[k1] * n2[k2])
                    )
        df = min(df, tau)
    covariance = np.block([[np.diag(v1 / n1), cross], [cross.T, np.diag(v2 / n2)]])
    return task | {
        "doses1": levels1.tolist(),
        "doses2": levels2.tolist(),
        "means": np.r_[m1, m2].tolist(),
        "covariance": covariance.tolist(),
        "df": df,
    }


def reference_gene(task: dict[str, Any]) -> dict[str, Any]:
    """One gene's three fits, profiles, intervals and tests by scipy."""
    from scipy import optimize, stats

    if "values1" in task:
        task = from_values(task)
    joint = Joint(task)
    rng = np.random.default_rng(task["seed"])
    df = float(task["df"])
    threshold = float(stats.f.ppf(LEVEL, 1, df))
    margin = task.get("margin")
    (low1, high1), (low2, high2) = joint.logs
    lowest, highest = low1 - high2, high1 - low2
    n_scan = int(math.ceil((highest - lowest) / math.log(10.0) * SCAN_PER_DECADE))
    scan = np.linspace(lowest, highest, n_scan + 1)
    out: dict[str, Any] = {"key": task["key"], "df": df, "fits": []}
    objectives = []
    nested: list[np.ndarray] = []
    for fit in range(3):
        q_hat, phi_hat = joint.minimum(fit, None, list(nested), rng, 40)
        nested.append(phi_hat)
        objectives.append(q_hat)
        estimate = phi_hat[2] - phi_hat[3]
        # The profile outward from the estimate, each point from its neighbour's optimum.
        deviance = np.full(scan.size, np.inf)
        optima: list[np.ndarray | None] = [None] * scan.size
        above = int(np.searchsorted(scan, estimate))
        for order in (range(above, scan.size), range(above - 1, -1, -1)):
            previous = phi_hat
            for point in order:
                value, phi = joint.minimum(
                    fit, scan[point], [previous, phi_hat], rng, 3
                )
                deviance[point] = value - q_hat
                optima[point] = phi
                previous = phi

        def profile(log_ratio: float, near: list[np.ndarray]) -> float:
            value, _ = joint.minimum(fit, log_ratio, near, rng, 3)
            return value - q_hat

        inside = deviance <= threshold
        low_end, high_end = estimate, estimate
        low_point, high_point = None, None
        for point in np.flatnonzero(inside):
            if scan[point] < low_end:
                low_end, low_point = scan[point], point
            if scan[point] > high_end:
                high_end, high_point = scan[point], point
        ends = []
        for side, (extreme, point) in enumerate(
            ((low_end, low_point), (high_end, high_point))
        ):
            if side == 0 and extreme <= scan[0]:
                ends.append(0.0)
                continue
            if side == 1 and extreme >= scan[-1]:
                ends.append(math.inf)
                continue
            beyond = (
                int(np.flatnonzero(scan < extreme)[-1])
                if side == 0
                else int(np.flatnonzero(scan > extreme)[0])
            )
            near = [phi_hat] + [optima[p] for p in (point, beyond) if p is not None]
            root = optimize.brentq(
                lambda u: profile(u, near) - threshold,
                min(scan[beyond], extreme),
                max(scan[beyond], extreme),
                xtol=1e-13,
                rtol=1e-12,
            )
            ends.append(math.exp(root))
        nearest = lambda at: optima[int(np.argmin(np.abs(scan - at)))]  # noqa: E731
        d_zero = profile(0.0, [phi_hat, nearest(0.0)])
        entry: dict[str, Any] = {
            "objective": q_hat,
            "phi": phi_hat.tolist(),
            "ratio": math.exp(estimate),
            "ends": ends,
            "p_value": float(stats.f.sf(max(d_zero, 0.0), 1, df)),
            "short": bool(np.min(deviance) < -1e-6 or d_zero < -1e-6),
        }
        if margin is not None:
            sides = []
            for sign in (-1.0, 1.0):
                edge = sign * math.log(margin)
                at_edge = profile(edge, [phi_hat, nearest(edge)])
                in_null = estimate <= edge if sign < 0 else estimate >= edge
                if in_null:
                    statistic = -math.sqrt(max(at_edge, 0.0))
                else:
                    beyond = scan < edge if sign < 0 else scan > edge
                    smallest = min([at_edge, *deviance[beyond].tolist()])
                    statistic = math.sqrt(max(smallest, 0.0))
                sides.append(float(stats.t.sf(statistic, df)))
            entry["equivalence_p_value"] = max(sides)
        out["fits"].append(entry)
    k = joint.means.size
    for fit, parameters in enumerate((6, 7, 8)):
        entry = out["fits"][fit]
        if fit < 2:
            q = 2.0 if fit == 0 else 1.0
            gap = max(objectives[fit] - objectives[2], 0.0)
            entry["shape_p_value"] = float(stats.f.sf(gap / q, q, df))
        spare = k - parameters
        entry["lack_of_fit_p_value"] = float(
            stats.f.sf(objectives[fit] / spare, spare, df)
        )
    return out


def reference_main(directory: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor

    import scipy

    tasks = json.loads((directory / "reference_inputs.json").read_text())
    workers = min(len(tasks["genes"]), len(os.sched_getaffinity(0)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        genes = list(pool.map(reference_gene, tasks["genes"]))
    out = {"versions": {"scipy": scipy.__version__}, "genes": genes}
    (directory / "reference.json").write_text(json.dumps(out))


def run_reference(payload: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "reference_inputs.json").write_text(json.dumps(payload))
        subprocess.run(
            [sys.executable, "-I", __file__, "--reference", str(root)], check=True
        )
        return json.loads((root / "reference.json").read_text())


# ---------------------------------------------------------------------------------------
# R: the multivariate linear model, the covariance formula and drc
# ---------------------------------------------------------------------------------------

R_PROGRAM = r"""
suppressPackageStartupMessages({library(drc); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = TRUE, simplifyDataFrame = FALSE)
out <- list(versions = list(R = as.character(getRversion()),
                            drc = as.character(packageVersion("drc"))))
# The multivariate linear model of balanced pairs whose samples are all shared.
out$mlm <- lapply(input$mlm, function(case) {
  group <- factor(case$group)
  fit <- lm(cbind(case$y1, case$y2) ~ 0 + group)
  list(key = case$key, covariance = unname(vcov(fit)))
})
# The covariance from shared samples, coded from the weighted fits.
operator <- function(X, w, E) {
  Xw <- X * sqrt(w)
  M <- solve(crossprod(Xw))
  list(L = E %*% M %*% t(Xw), H = Xw %*% M %*% t(Xw))
}
out$formula <- lapply(input$formula, function(case) {
  one <- operator(case$X1, case$w1, case$E1)
  two <- operator(case$X2, case$w2, case$E2)
  f1 <- lm.wfit(case$X1, case$y1, case$w1)
  f2 <- lm.wfit(case$X2, case$y2, case$w2)
  r1 <- sqrt(case$w1) * f1$residuals
  r2 <- sqrt(case$w2) * f2$residuals
  a <- case$shared1 + 1; b <- case$shared2 + 1
  rho <- sum(r1[a] * r2[b]) / sqrt(sum(r1[a]^2) * sum(r2[b]^2))
  P1 <- diag(nrow(one$H)) - one$H; P2 <- diag(nrow(two$H)) - two$H
  tau <- sum(P1[a, a] * P2[b, b])
  cross <- rho * sqrt(case$s1 * case$s2) * one$L[, a, drop = FALSE] %*% t(two$L[, b, drop = FALSE])
  list(key = case$key, rho = rho, tau = tau, cross = unname(cross),
       C1 = unname(one$L %*% t(one$L)), C2 = unname(two$L %*% t(two$L)))
})
# drc: the joint fits on the stacked means with their covariance.
shape <- list(
  fct = function(dose, parm) {
    h <- ifelse(dose > 0, 1 / (1 + exp(parm[, 1] * (log(parm[, 4]) - log(pmax(dose, 1e-300))))), 0)
    parm[, 2] + parm[, 3] * h
  },
  ssfct = function(data) {
    y <- data[, 2]
    c(1.5, min(y), max(y) - min(y), median(data[data[, 1] > 0, 1]))
  },
  names = c("b", "d", "v", "e"))
gls <- function(V, resp, fitted) {
  R <- solve(t(chol(V)))
  sum((R %*% (resp - fitted))^2)
}
out$drc <- lapply(input$drc, function(case) {
  data <- data.frame(dose = case$dose, resp = case$means,
                     curve = factor(case$curve, levels = c("A", "B")))
  V <- case$covariance
  control <- drmc(relTol = 1e-12, maxIt = 10000, errorm = FALSE, noMessage = TRUE)
  res <- list(key = case$key)
  fits <- list(
    shared_slope = function() drm(resp ~ dose, curveid = curve, data = data, fct = LL.4(),
      pmodels = list(~1, ~curve - 1, ~curve - 1, ~curve - 1), varcov = V,
      start = case$start_ll4_slope, control = control),
    free_shapes = function() drm(resp ~ dose, curveid = curve, data = data, fct = LL.4(),
      pmodels = list(~curve - 1, ~curve - 1, ~curve - 1, ~curve - 1), varcov = V,
      start = case$start_ll4_free, control = control),
    shared_shape = function() drm(resp ~ dose, curveid = curve, data = data, fct = shape,
      pmodels = list(~1, ~curve - 1, ~1, ~curve - 1), varcov = V,
      start = case$start_shape, control = control))
  for (name in names(fits)) {
    fit <- tryCatch(fits[[name]](), error = function(e) conditionMessage(e))
    if (is.character(fit)) { res[[name]] <- list(error = fit); next }
    entry <- list(coefficients = as.list(coef(fit)),
                  objective = gls(V, data$resp, fitted(fit)))
    if (name == "shared_shape") {
      cp <- tryCatch(compParm(fit, "e", "/", display = FALSE), error = function(e) NULL)
      if (!is.null(cp)) entry$ratio <- unname(cp[1, 1])
    } else {
      ed <- tryCatch(EDcomp(fit, c(50, 50), interval = "delta", display = FALSE),
                     error = function(e) NULL)
      if (!is.null(ed)) {
        entry$ratio <- unname(ed[1, 1])
        entry$delta <- unname(ed[1, c(2, 3)])
      }
    }
    res[[name]] <- entry
  }
  res
})
write_json(out, args[[2]], digits = NA, auto_unbox = TRUE, na = "null")
"""


def run_r(payload: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "program.R").write_text(R_PROGRAM)
        (root / "input.json").write_text(json.dumps(payload))
        command = [
            os.environ.get("DOSE_RSCRIPT", "Rscript"),
            "--vanilla",
            str(root / "program.R"),
            str(root / "input.json"),
            str(root / "output.json"),
        ]
        subprocess.run(command, check=True)
        return json.loads((root / "output.json").read_text())


# ---------------------------------------------------------------------------------------
# CytePool
# ---------------------------------------------------------------------------------------


class Rows:
    """The table's rows: check, reference, value, tolerance, result."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str, str, str]] = []
        self.failures = 0
        self.worst: dict[str, str] = {}

    def check(
        self,
        check: str,
        reference: str,
        value: float,
        tolerance: float,
        count: int,
        worst: str = "",
    ) -> None:
        passed = bool(value <= tolerance)
        self.failures += not passed
        if not passed:
            self.worst[check] = worst
        self.rows.append(
            (
                f"{check} ({count:,})",
                reference,
                f"{value:.1e}",
                f"{tolerance:g}",
                "pass" if passed else "FAIL",
            )
        )

    def identical(
        self, check: str, reference: str, mismatches: int, count: int
    ) -> None:
        self.failures += mismatches > 0
        self.rows.append(
            (
                f"{check} ({count:,})",
                reference,
                f"{mismatches} mismatches",
                "0",
                "pass" if mismatches == 0 else "FAIL",
            )
        )

    def calibrated(
        self,
        check: str,
        reference: str,
        value: float,
        low: float,
        high: float,
        text: str,
        outcome: str = "pass",
    ) -> None:
        passed = low <= value <= high
        self.failures += not passed
        self.rows.append(
            (
                check,
                reference,
                text,
                f"{low:.4f} to {high:.4f}",
                outcome if passed else "FAIL",
            )
        )

    def note(self, check: str, reference: str, value: str) -> None:
        self.rows.append((check, reference, value, "n/a", "information"))

    def deliberate(self, check: str, reference: str, value: str) -> None:
        self.rows.append((check, reference, value, "n/a", "deliberate difference"))

    def print(self) -> None:
        print("| check | reference | value | tolerance | result |")
        print("| --- | --- | --- | --- | --- |")
        for row in self.rows:
            print("| " + " | ".join(row) + " |")
        for check, worst in self.worst.items():
            print(f"differs: {check}: {worst}")


def hill_values(x: np.ndarray, slope: float, ec50: float) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.where(
            x > 0, 1.0 / (1.0 + (ec50 / np.where(x > 0, x, 1.0)) ** slope), 0.0
        )


class Pair:
    """A pair of cell types' sample values: each cell type's doses, samples and
    values, samples x genes, with the truth of each gene."""

    def __init__(self, doses1, samples1, values1, doses2, samples2, values2, truth):
        self.doses = (np.asarray(doses1, float), np.asarray(doses2, float))
        self.samples = (list(samples1), list(samples2))
        self.values = (np.asarray(values1, float), np.asarray(values2, float))
        self.truth = truth  # per gene: ratio, shared (True for a shared shape)


def draw_pairs(
    rng: np.random.Generator,
    n_genes: int,
    doses: list[float],
    replicates: int,
    r: float,
    sd: tuple[float, float] = (0.25, 0.25),
    missing: int = 0,
    ratios: tuple[float, ...] = (1 / 3, 1.0, 3.0),
    shape: str = "shared",
    changes: tuple[float, float] = (1.5, 3.0),
) -> Pair:
    """Genes of two cell types around Hill curves, each sample's two errors
    correlated r. ``shape``: "shared" (one slope and change), "change" (the changes
    differ by a factor of 1.5 to 2), "slope" (the slopes differ by 2 to 3-fold),
    "other" (the second cell type's curve rises along a straight line in log dose),
    "flat" (the second cell type does not respond), "none" (neither responds) or
    "early" (the first cell type's EC50 a thirtieth of the lowest dose, so that its
    change is complete there, and the second flat)."""
    x = np.repeat(np.asarray(doses, float), replicates)
    n = x.size
    samples = [f"s{i:02d}" for i in range(n)]
    positive = np.asarray(doses, float)[1:]
    y1 = np.empty((n, n_genes))
    y2 = np.empty((n, n_genes))
    truth = []
    for g in range(n_genes):
        ratio = ratios[g % len(ratios)]
        slope = rng.uniform(1.0, 3.0)
        change = rng.uniform(*changes) * rng.choice([-1.0, 1.0])
        # Both EC50s within 0.03 to 10 ug/kg, or the doses' own range.
        low, high = max(0.03, positive[0] * 3), min(10.0, positive[-1] / 3)
        e2 = math.exp(
            rng.uniform(
                math.log(low * max(1.0, 1 / ratio)),
                math.log(high * min(1.0, 1 / ratio)),
            )
        )
        e1 = ratio * e2
        slope2, change2 = slope, change
        if shape == "change":
            change2 = change * rng.uniform(1.5, 2.0)
        elif shape == "slope":
            slope2 = slope * rng.uniform(2.0, 3.0)
        elif shape in ("flat", "none", "early"):
            change2 = 0.0
        if shape == "none":
            change = 0.0
        if shape == "early":
            e1 = positive[0] / 30.0
            ratio = e1 / e2
        mean1 = rng.uniform(4, 8) + change * hill_values(x, slope, e1)
        if shape == "other":
            mean2 = rng.uniform(4, 8) + change * np.where(
                x > 0, (np.log10(np.where(x > 0, x, 1)) + 2.0) / 3.5, 0.0
            )
        else:
            mean2 = rng.uniform(4, 8) + change2 * hill_values(x, slope2, e2)
        z1 = rng.standard_normal(n)
        z2 = r * z1 + math.sqrt(1.0 - r * r) * rng.standard_normal(n)
        y1[:, g] = mean1 + sd[0] * z1
        y2[:, g] = mean2 + sd[1] * z2
        truth.append({"ratio": ratio, "e1": e1, "e2": e2, "shape": shape})
    keep = np.ones(n, dtype=bool)
    if missing:
        # The second cell type lacks one sample of each of the first treated doses.
        for k in range(1, missing + 1):
            keep[np.flatnonzero(x == doses[k])[0]] = False
    return Pair(
        x,
        samples,
        y1,
        x[keep],
        [s for s, k in zip(samples, keep) if k],
        y2[keep],
        truth,
    )


def pair_covariance(pair: Pair) -> tuple[list[Any], Any]:
    """Each cell type's constant-variance curves of its values, and the covariance of
    their means from the shared samples, as compare_potency builds them."""
    from cytepool.potency_comparisons import _constant_pair

    return _constant_pair(pair.doses, pair.values, pair.samples)


def compare_pair(pair: Pair, fold: float | None = None, cross: bool = True) -> Any:
    """CytePool's comparison of a pair's genes, with the covariance from the shared
    samples or without its cross block."""
    from cytepool.potency_comparisons import _compare_curves, _Covariance

    sides, covariance = pair_covariance(pair)
    if not cross:
        n_genes = covariance.covariance.shape[0]
        k1 = sides[0].fits.doses.size
        blocks = covariance.covariance.copy()
        blocks[:, :k1, k1:] = 0.0
        blocks[:, k1:, :k1] = 0.0
        covariance = _Covariance(blocks, np.full(n_genes, np.nan), np.zeros(n_genes), 0)
    return _compare_curves(sides, covariance, fold, None, "ug/kg", "constant")


def covered(found: Any, fit: int, truth: list[dict[str, Any]]) -> np.ndarray:
    ratio = np.array([t["ratio"] for t in truth])
    low, high = found.ec50_ratio_lower[:, fit], found.ec50_ratio_upper[:, fit]
    return (low <= ratio) & (ratio <= high)


def coverage_rows(rows: Rows, rng: np.random.Generator) -> dict[str, Any]:
    """The calibrated coverage and size rows, the control and the information rows of
    the other designs."""
    results: dict[str, Any] = {}
    for r in (0.0, 0.4, 0.7, 0.9):
        pair = draw_pairs(rng, 1000, HALF_LOG, 3, r)
        found = compare_pair(pair)
        inside = covered(found, 0, pair.truth)
        computed = np.isfinite(found.ec50_ratio_lower[:, 0])
        n = int(computed.sum())
        share = float(inside[computed].mean())
        se = math.sqrt(0.95 * 0.05 / n)
        bound = share - 1.645 * math.sqrt(share * (1 - share) / n)
        rows.calibrated(
            f"shared shape: coverage of the 95% interval, r = {r:g}, 9 x 3",
            "truth",
            share,
            0.95 - 4 * se,
            1.0,
            f"{share:.4f} (SE {se:.4f}; one-sided 95% bound {bound:.4f} against 0.93; {n:,} genes)",
        )
        ones = np.array([t["ratio"] == 1.0 for t in pair.truth]) & computed
        results[r] = (found, pair)
        results.setdefault("size", []).append(found.p_value[ones, 0] <= 0.05)
    rejected = np.concatenate(results["size"])
    share = float(rejected.mean())
    se = math.sqrt(0.05 * 0.95 / rejected.size)
    bound = share + 1.645 * math.sqrt(share * (1 - share) / rejected.size)
    rows.calibrated(
        "shared shape: size of the test of equal potency at a ratio of 1, 9 x 3, r = 0 to 0.9",
        "truth",
        share,
        0.0,
        0.05 + 4 * se,
        f"{share:.4f} (SE {se:.4f}; one-sided 95% bound {bound:.4f} against 0.06; {rejected.size:,} genes)",
    )
    # The cross block left out at r = 0.7: intervals too wide.
    found = compare_pair(results[0.7][1], cross=False)
    inside = covered(found, 0, results[0.7][1].truth)
    share = float(inside.mean())
    se = math.sqrt(0.95 * 0.05 / inside.size)
    rows.calibrated(
        "the cross block left out at r = 0.7: coverage above 95% by 4 SE",
        "truth",
        share,
        0.95 + 4 * se,
        1.0,
        f"{share:.4f} (SE {se:.4f})",
        "control",
    )
    # The other designs, as information.
    designs = (
        ("9 x 2, r = 0.7", dict(doses=HALF_LOG, replicates=2, r=0.7)),
        ("6 x 3 (5 doses), r = 0.7", dict(doses=FIVE, replicates=3, r=0.7)),
        (
            "9 x 3, 3 samples unshared, r = 0.7",
            dict(doses=HALF_LOG, replicates=3, r=0.7, missing=3),
        ),
        (
            "9 x 3, SDs 0.25 and 0.6, r = 0.7",
            dict(doses=HALF_LOG, replicates=3, r=0.7, sd=(0.25, 0.6)),
        ),
        ("9 x 3, r = -0.3", dict(doses=HALF_LOG, replicates=3, r=-0.3)),
    )
    for label, settings in designs:
        pair = draw_pairs(rng, 300, **settings)
        found = compare_pair(pair)
        parts = []
        for fit in range(3):
            inside = covered(found, fit, pair.truth)
            ok = np.isfinite(found.ec50_ratio_lower[:, fit])
            parts.append(f"{FITS[fit]} {inside[ok].mean():.3f}")
        ones = np.array([t["ratio"] == 1.0 for t in pair.truth])
        size = float(np.mean(found.p_value[ones, 0] <= 0.05))
        rows.note(
            f"coverage of the 95% intervals, {label} (300 genes)",
            "truth",
            "; ".join(parts) + f"; size of the shared shape's test {size:.3f}",
        )
    return results


def size_rows(rows: Rows, rng: np.random.Generator) -> None:
    """The size of each fit's test of equal potency at a true ratio of 1 beyond the
    calibrated design: at 2 replicates, at 5 doses, and with changes of 0.5 to 1 log2
    units, 2 to 4 SDs (information; 900 genes each, r = 0.7)."""
    designs = (
        ("9 x 2", dict(doses=HALF_LOG, replicates=2)),
        ("6 x 3 (5 doses)", dict(doses=FIVE, replicates=3)),
        (
            "9 x 3, changes of 0.5 to 1 log2 units (2 to 4 SDs)",
            dict(doses=HALF_LOG, replicates=3, changes=(0.5, 1.0)),
        ),
    )
    for label, settings in designs:
        pair = draw_pairs(rng, 900, r=0.7, ratios=(1.0,), **settings)
        found = compare_pair(pair)
        parts = []
        for fit in range(3):
            p = found.p_value[:, fit]
            computed = p[np.isfinite(p)]
            share = float(np.mean(computed <= 0.05))
            se = math.sqrt(share * (1 - share) / computed.size)
            parts.append(
                f"{FITS[fit]} {share:.3f} (SE {se:.3f}, {computed.size:,} genes)"
            )
        rows.note(
            f"size of the test of equal potency at 5% at a ratio of 1, {label}, r = 0.7",
            "truth",
            "; ".join(parts),
        )


def shape_rows(rows: Rows, rng: np.random.Generator, shared: Any) -> None:
    """The shape tests' size and power, the reading order's coverage, and the shift
    of a cell type's EC50 when the other's curve is not a Hill curve (information)."""
    found, pair = shared
    for fit in (0, 1):
        size = float(np.mean(found.shape_p_value[:, fit] <= 0.05))
        rows.note(
            f"{FITS[fit]}: size of the shape test at 5%, shared shapes, r = 0.7 (1,000 genes)",
            "truth",
            f"{size:.3f}",
        )
    for label, kind in (
        ("changes differ 1.5 to 2-fold", "change"),
        ("slopes differ 2 to 3-fold", "slope"),
    ):
        other = draw_pairs(rng, 300, HALF_LOG, 3, 0.7, shape=kind)
        result = compare_pair(other)
        powers = [
            float(np.mean(result.shape_p_value[:, fit] <= 0.05)) for fit in (0, 1)
        ]
        order = reading_order(result)
        inside = np.array(
            [
                bool(
                    result.ec50_ratio_lower[g, order[g]]
                    <= t["ratio"]
                    <= result.ec50_ratio_upper[g, order[g]]
                )
                if kind == "change" or order[g] == 2
                else False
                for g, t in enumerate(other.truth)
            ]
        )
        picked = np.bincount(order, minlength=3) / order.size
        rows.note(
            f"shape tests' power at 5%, {label}, r = 0.7 (300 genes)",
            "truth",
            f"shared shape {powers[0]:.3f}, shared slope {powers[1]:.3f}",
        )
        if kind == "change":
            rows.note(
                f"reading order (shape and lack-of-fit tests at 0.1), {label}: rows picked and coverage of the ratio (300 genes)",
                "truth",
                f"shared shape {picked[0]:.2f}, shared slope {picked[1]:.2f}, free {picked[2]:.2f}; coverage {inside.mean():.3f}",
            )
    order = reading_order(found)
    inside = np.array(
        [
            bool(
                found.ec50_ratio_lower[g, order[g]]
                <= t["ratio"]
                <= found.ec50_ratio_upper[g, order[g]]
            )
            for g, t in enumerate(pair.truth)
        ]
    )
    rows.note(
        "reading order on shared shapes, r = 0.7: coverage of the row picked (1,000 genes)",
        "truth",
        f"{inside.mean():.3f}",
    )
    # A curve of the second cell type that is not a Hill curve moves the first cell
    # type's EC50 under the joint free fit.
    other = draw_pairs(rng, 200, HALF_LOG, 3, 0.7, shape="other")
    joint = compare_pair(other)
    apart = compare_pair(other, cross=False)
    shift = np.abs(np.log10(joint.ec50[:, 2, 0] / apart.ec50[:, 2, 0]))
    rows.note(
        "free shapes: shift of cell type 1's EC50 by the cross block when cell type 2's curve is a line in log dose, r = 0.7 (200 genes)",
        "the fit without the cross block",
        f"median {np.nanmedian(shift):.3f} log10 units, 90th percentile {np.nanquantile(shift, 0.9):.3f}",
    )


def reading_order(found: Any) -> np.ndarray:
    """The row the documented reading order picks: the shared shape where its shape
    and lack-of-fit tests give p above 0.1, the shared slope where its shape test
    does, free shapes otherwise."""
    shape_ok = (found.shape_p_value[:, 0] > 0.1) & (
        found.lack_of_fit_p_value[:, 0] > 0.1
    )
    slope_ok = found.shape_p_value[:, 1] > 0.1
    return np.where(shape_ok, 0, np.where(slope_ok, 1, 2))


def equivalence_rows(rows: Rows, rng: np.random.Generator) -> None:
    """The equivalence test at a true ratio equal to its margin, 3 (calibrated)."""
    pair = draw_pairs(rng, 600, HALF_LOG, 3, 0.7, ratios=(3.0,))
    found = compare_pair(pair, fold=3.0)
    p = found.equivalence_p_value[:, 0]
    ok = np.isfinite(p)
    share = float(np.mean(p[ok] <= 0.05))
    se = math.sqrt(0.05 * 0.95 / int(ok.sum()))
    rows.calibrated(
        "shared shape: equivalence within 3-fold declared at 5% when the ratio is 3, r = 0.7",
        "truth",
        share,
        0.0,
        0.05 + 4 * se,
        f"{share:.4f} (SE {se:.4f}; {int(ok.sum()):,} genes)",
    )


def monte_carlo_rows(rows: Rows, rng: np.random.Generator) -> dict[str, Any]:
    """The cross block against the covariance of the means over 4,000 draws, through
    CytePool's linear model with the weights held, and the mean cross-product of the
    residuals against tau rho s1 s2 (calibrated)."""
    from cytepool.potency_comparisons import (
        _correlation_df,
        _cross_block,
        _mean_operators,
        _shared_positions,
    )
    from cytepool.stats.linear_models import fit_linear_model

    doses = np.repeat([0.0, 0.1, 1.0, 10.0], 3)
    n = doses.size
    batch = np.tile([0.0, 1.0, 0.0], 4)
    design = np.column_stack(
        [np.ones(n), *[(doses == d).astype(float) for d in (0.1, 1.0, 10.0)], batch]
    )
    to_means = np.zeros((4, 5))
    to_means[:, 0] = 1.0
    to_means[:, 4] = batch.mean()
    for k in range(1, 4):
        to_means[k, k] = 1.0
    weights1 = rng.uniform(0.5, 2.0, n)
    weights2 = rng.uniform(0.5, 2.0, n)
    samples1 = [f"s{i}" for i in range(n)]
    keep = np.ones(n, dtype=bool)
    keep[[1, 4, 7]] = False  # three samples of cell type 1 missing from cell type 2
    samples2 = [s for s, k in zip(samples1, keep) if k]
    rho, sd1, sd2 = 0.6, 0.3, 0.5
    draws = 4000
    z1 = rng.standard_normal((n, draws))
    z2 = rng.standard_normal((n, draws))
    e2_full = rho * z1 + math.sqrt(1 - rho * rho) * z2
    y1 = sd1 * z1 / np.sqrt(weights1)[:, None]
    y2 = (sd2 * e2_full / np.sqrt(weights2)[:, None])[keep]
    design2 = design[keep]
    w1 = np.broadcast_to(weights1[:, None], y1.shape)
    w2 = np.broadcast_to(weights2[keep][:, None], y2.shape)
    means = []
    for X, y, w in ((design, y1, w1), (design2, y2, w2)):
        fit = fit_linear_model(y, X, weights=np.ascontiguousarray(w))
        means.append(fit.coefficients @ to_means.T)
    m1, m2 = means
    empirical = (m1 - m1.mean(axis=0)).T @ (m2 - m2.mean(axis=0)) / (draws - 1)
    operators1, projection1, residuals1 = _mean_operators(
        design, to_means, weights1, y1[:, :1]
    )
    operators2, projection2, residuals2 = _mean_operators(
        design2, to_means, weights2[keep], y2[:, :1]
    )
    shared1, shared2 = _shared_positions(samples1, samples2)
    formula = _cross_block(
        operators1,
        operators2,
        shared1,
        shared2,
        np.array([rho]),
        np.array([sd1]),
        np.array([sd2]),
    )[0]
    # The Monte Carlo SE of each element of a covariance of two means.
    var1 = m1.var(axis=0, ddof=1)
    var2 = m2.var(axis=0, ddof=1)
    se = np.sqrt((np.outer(var1, var2) + empirical**2) / draws)
    worst = float(np.max(np.abs(empirical - formula) / se))
    rows.check(
        "cross block of a weighted fit with a design term and 3 unshared samples, against the means' covariance over 4,000 draws, in Monte Carlo SEs",
        "simulation",
        worst,
        4.0,
        formula.size,
    )
    # The residuals' cross-product over the shared samples, against tau rho s1 s2.
    _, p1, r1 = _mean_operators(design, to_means, weights1, y1)
    _, p2, r2 = _mean_operators(design2, to_means, weights2[keep], y2)
    products = np.einsum("gs,gs->g", r1[:, shared1], r2[:, shared2])
    tau = float(_correlation_df(projection1, projection2, shared1, shared2)[0])
    expected = tau * rho * sd1 * sd2
    se = float(products.std(ddof=1) / math.sqrt(draws))
    rows.check(
        f"mean cross-product of the standardised residuals against tau rho s1 s2 (tau {tau:.3f}), in Monte Carlo SEs",
        "simulation",
        abs(float(products.mean()) - expected) / se,
        4.0,
        draws,
    )
    return {"tau": tau}


# ---------------------------------------------------------------------------------------
# Counts through dose_response, and the TCDD livers
# ---------------------------------------------------------------------------------------


def counts_cube(rng: np.random.Generator) -> tuple[Any, list[str], dict[str, float]]:
    """Two cell types of the vehicle and 8 half-log doses x 3 in two batches, 300
    genes along Hill curves of one shape with EC50 ratios 1/3, 1 and 3 and 300 flat
    ones; each sample's effect in log2 units (SD 0.25) is shared by its two cell
    types, and three samples of the second cell type have no cells."""
    from cytepool import Cube

    x = np.repeat(np.asarray(HALF_LOG), 3)
    n = x.size
    n_genes = 600
    samples = {
        "sample_id": [f"m{i:02d}" for i in range(n)],
        "dose": x,
        "batch": np.array(["a", "b", "c"] * 9),
    }
    counts = np.zeros((2, n, n_genes), dtype=np.int64)
    log_means = np.zeros((2, n, n_genes))
    ratios = {}
    for g in range(n_genes):
        base = rng.uniform(3.0, 8.0, 2)
        shared = rng.normal(0.0, 0.25, n)
        if g < 300:
            ratio = (1 / 3, 1.0, 3.0)[g % 3]
            slope = rng.uniform(1.0, 3.0)
            change = rng.uniform(1.5, 3.0) * rng.choice([-1.0, 1.0])
            e2 = math.exp(
                rng.uniform(
                    math.log(0.1 * max(1, 1 / ratio)), math.log(3.0 * min(1, 1 / ratio))
                )
            )
            curves = [
                change * hill_values(x, slope, ratio * e2),
                change * hill_values(x, slope, e2),
            ]
            ratios[f"gene_{g:03d}"] = ratio
        else:
            curves = [np.zeros(n), np.zeros(n)]
        for j in range(2):
            log_means[j, :, g] = base[j] + curves[j] + shared + rng.normal(0.0, 0.1, n)
    library = rng.uniform(2e6, 4e6, (2, n))
    mu = library[:, :, None] * np.exp2(log_means) / 1e6
    dispersion = 0.02
    shape = 1.0 / dispersion
    counts = rng.poisson(rng.gamma(shape, mu / shape))
    n_cells = np.full((n, 2), 200, dtype=np.int64)
    missing = [3, 4, 5]  # three samples of the second cell type without cells
    n_cells[missing, 1] = 0
    counts[1, missing, :] = 0
    cube = Cube(
        {"counts": counts},
        samples=samples,
        groups={"group_id": ["A", "B"]},
        features={"feature_id": [f"gene_{g:03d}" for g in range(n_genes)]},
        n_cells=n_cells,
    )
    return cube, list(ratios), ratios


def axis() -> Any:
    from cytepool.dose_axes import DoseAxis

    return DoseAxis("dose", unit="ug/kg", metric="administered")


def counts_rows(rows: Rows, rng: np.random.Generator) -> dict[str, Any]:
    """compare_potency on the counts in the three variance modes: the ratios'
    recovery (information), and the inputs of the covariance formula in R."""
    from cytepool.design import Design
    from cytepool.dose_responses import dose_response
    from cytepool.potency_comparisons import (
        _cell_types,
        _fit_data,
        _shared_covariance,
        compare_potency,
    )

    cube, genes, ratios = counts_cube(rng)
    out: dict[str, Any] = {"formula": [], "weighted": []}
    for variance in ("constant", "weighted", "moderated"):
        formula = "~ 1" if variance == "constant" else "~ batch"
        result = dose_response(
            cube,
            Design(cube.samples, formula),
            dose=axis(),
            models="ll4",
            variance=variance,
        )
        in_both = set(result.table("A", "curves")["feature_id"].tolist()) & set(
            result.table("B", "curves")["feature_id"].tolist()
        )
        named = [g for g in genes if g in in_both]
        found = compare_potency(result, ["A", "B"], genes=named)
        truth = np.array([ratios[g] for g in named])
        both = found.passes_gate.all(axis=1)
        error = np.abs(np.log10(found.ec50_ratio[both, 0] / truth[both]))
        inside = (found.ec50_ratio_lower[both, 0] <= truth[both]) & (
            truth[both] <= found.ec50_ratio_upper[both, 0]
        )
        rows.note(
            f"counts, {variance} variance: shared-shape ratio against the truth, genes passing both gates ({int(both.sum())})",
            "truth",
            f"median |log10 error| {np.median(error):.3f}; coverage {inside.mean():.3f}; median residual correlation {np.nanmedian(found.residual_correlation):.2f}",
        )
        if variance == "constant":
            continue
        # The inputs of the formula in R: each cell type's design, weights, values and
        # the map from coefficients to dose-group means, for 4 genes.
        chosen = named[:4]
        sides = _cell_types(result, ("A", "B"), chosen)
        data = [_fit_data(result, side) for side in sides]
        covariance = _shared_covariance(sides, data)
        for g, gene in enumerate(chosen):
            case: dict[str, Any] = {"key": f"{variance}/{gene}"}
            for j, (side, group) in enumerate(zip(sides, ("A", "B"))):
                fit = result.fit(group)
                linear = fit.moderated.fit
                doses = np.asarray(side.fits.doses)
                names = ["vehicle_mean"] + [
                    f"dose_{label}" for label in dose_labels(doses[1:])
                ]
                contrasts = np.asarray(linear.contrasts)[
                    :, [linear.coefficient_names.index(n) for n in names]
                ]
                to_means = np.eye(doses.size)
                to_means[:, 0] = 1.0
                column = fit.features["feature_id"].tolist().index(gene)
                case[f"X{j + 1}"] = np.asarray(linear.design).tolist()
                case[f"w{j + 1}"] = np.asarray(fit.weights)[:, column].tolist()
                case[f"y{j + 1}"] = np.asarray(fit.log2_cpm)[:, column].tolist()
                case[f"E{j + 1}"] = (to_means @ contrasts.T).tolist()
                case[f"s{j + 1}"] = float(side.fits.covariance_scale[side.rows[g]])
                case[f"samples{j + 1}"] = fit.samples["sample_id"].tolist()
                case[f"C{j + 1}_curve"] = np.asarray(
                    side.fits.covariance[side.rows[g]]
                ).tolist()
            ids1, ids2 = case["samples1"], case["samples2"]
            case["shared1"] = [i for i, s in enumerate(ids1) if s in ids2]
            case["shared2"] = [ids2.index(ids1[i]) for i in case["shared1"]]
            k1 = len(case["C1_curve"])
            case["cytepool"] = {
                "rho": float(covariance.correlation[g]),
                "tau": float(covariance.tau[g]),
                "cross": covariance.covariance[g][:k1, k1:].tolist(),
            }
            out["formula"].append(case)
        if variance == "weighted":
            # Two genes for scipy, with CytePool's means and covariance.
            for g, gene in enumerate(chosen[:2]):
                k1 = sides[0].fits.doses.size
                out["weighted"].append(
                    {
                        "key": f"counts weighted/{gene}",
                        "doses1": np.asarray(sides[0].fits.doses).tolist(),
                        "doses2": np.asarray(sides[1].fits.doses).tolist(),
                        "means": np.r_[
                            sides[0].fits.means[sides[0].rows[g]],
                            sides[1].fits.means[sides[1].rows[g]],
                        ].tolist(),
                        "covariance": covariance.covariance[g].tolist(),
                        "df": float(
                            min(
                                sides[0].fits.df[sides[0].rows[g]],
                                sides[1].fits.df[sides[1].rows[g]],
                                covariance.tau[g],
                            )
                        ),
                        "gene": gene,
                        "k1": k1,
                    }
                )
        out.setdefault("results", {})[variance] = (result, found)
    return out


def dose_labels(doses: np.ndarray) -> list[str]:
    """The labels dose_response gives the indicators of treated doses."""
    from cytepool._doses import dose_label

    return [dose_label(float(d)) for d in doses]


def tcdd_cube() -> Any:
    from cytepool import Cube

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


TCDD_GROUPS = ("Central Hepatocytes", "Portal Hepatocytes", "Macrophage")
TCDD_GENES = ("Cyp1a1", "Tiparp")


def free_shift_row(
    rows: Rows, result: Any, groups: tuple[str, str], genes: list[str], found: Any
) -> None:
    """How far the joint free shapes' EC50 ratio lies from the ratio of each cell
    type's own EC50s, as table(group, "ec50s") reads them (information)."""
    own = []
    for group in groups:
        table = result.table(group, "ec50s")
        where = {f: r for r, f in enumerate(table["feature_id"].tolist())}
        own.append(np.array([table["ec50"][where[g]] for g in genes], dtype=float))
    free = FITS.index("free_shapes")
    moved = np.abs(np.log10(found.ec50_ratio[:, free] / (own[0] / own[1])))
    fitting = (
        (found.lack_of_fit_p_value[:, free] >= 0.1)
        & (found.parameters_at_bounds[:, free] == "").all(axis=1)
        & (found.ec50_status[:, free] == "within the doses").all(axis=1)
    )
    rows.note(
        f"GSE184506 fixture, {groups[0]} over {groups[1]}: free shapes' EC50 ratio against the ratio of the zones' own EC50s (table(group, 'ec50s')), genes passing both gates ({len(genes)})",
        "each zone's own fit",
        f"more than 3-fold apart for {int(np.sum(moved > math.log10(3.0)))}; the shift in log10 units: median {np.nanmedian(moved):.3f}, 90th percentile {np.nanquantile(moved, 0.9):.2f}; where free shapes fit their means (lack-of-fit p of 0.1 or more), with no parameter at a bound and both EC50s within the doses ({int(fitting.sum())} genes): median {np.nanmedian(moved[fitting]):.3f}, 90th percentile {np.nanquantile(moved[fitting], 0.9):.3f}",
    )


def tcdd_rows(rows: Rows) -> dict[str, Any]:
    """On the GSE184506 fixture: per pair of cell types, among genes passing both
    gates, the share whose shared shape and shared slope differ from free shapes at 5%
    FDR, and the median residual correlation (information); and the values of the two
    AhR targets for scipy."""
    from cytepool.design import Design
    from cytepool.dose_responses import dose_response
    from cytepool.potency_comparisons import compare_potency
    from cytepool.stats.multiple_testing import adjust_p_values

    cube = tcdd_cube()
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=axis(),
        models="ll4",
        groups=list(TCDD_GROUPS),
    )
    out: dict[str, Any] = {"result": result}
    for first, second in (
        (TCDD_GROUPS[0], TCDD_GROUPS[1]),
        (TCDD_GROUPS[0], TCDD_GROUPS[2]),
    ):
        curves = [result.table(group, "curves") for group in (first, second)]
        passing = [
            set(
                np.asarray(t["feature_id"].tolist())[
                    np.asarray(t["passes_gate"], bool)
                ].tolist()
            )
            for t in curves
        ]
        genes = sorted(passing[0] & passing[1])
        found = compare_potency(result, [first, second], genes=genes)
        parts = []
        for fit in (0, 1):
            adjusted = adjust_p_values(found.shape_p_value[:, fit], "bh")
            parts.append(f"{FITS[fit]} rejected {np.nanmean(adjusted <= 0.05):.2f}")
        rows.note(
            f"GSE184506 fixture, {first} over {second}: genes passing both gates ({len(genes)}), shapes against free shapes at 5% FDR",
            "none",
            "; ".join(parts)
            + f"; median residual correlation {np.nanmedian(found.residual_correlation):.2f}",
        )
        if second == TCDD_GROUPS[1]:
            free_shift_row(rows, result, (first, second), genes, found)
    # The two AhR targets of the zones, as values for scipy.
    fits = {group: result.fit(group) for group in TCDD_GROUPS[:2]}
    symbols = cube.features["symbol"].tolist()
    ids = cube.features["feature_id"].tolist()
    tasks = []
    for symbol in TCDD_GENES:
        gene = ids[symbols.index(symbol)]
        task: dict[str, Any] = {"key": f"tcdd/{symbol}", "symbol": symbol}
        for j, group in enumerate(TCDD_GROUPS[:2]):
            fit = fits[group]
            column = fit.features["feature_id"].tolist().index(gene)
            task[f"sample_doses{j + 1}"] = np.asarray(
                fit.samples["dose"], float
            ).tolist()
            task[f"samples{j + 1}"] = fit.samples["sample_id"].tolist()
            task[f"values{j + 1}"] = np.asarray(fit.log2_cpm)[:, column].tolist()
        tasks.append(task)
    out["tasks"] = tasks
    return out


# ---------------------------------------------------------------------------------------
# The agreement with scipy, R and drc
# ---------------------------------------------------------------------------------------


def reference_pairs(rng: np.random.Generator) -> list[tuple[str, Pair]]:
    """Genes for scipy and drc, one per pair; drc leaves out the three that do not
    respond in a cell type, where its unbounded fits can run below CytePool's
    bounded minimum. The last one's interval reaches the scan's lower end."""
    settings = (
        ("ratio 1/3, r = 0.7", dict(r=0.7, ratios=(1 / 3,))),
        ("ratio 1, r = 0", dict(r=0.0, ratios=(1.0,))),
        ("ratio 3, r = 0.9", dict(r=0.9, ratios=(3.0,))),
        ("3 samples unshared, r = 0.7", dict(r=0.7, ratios=(1 / 3,), missing=3)),
        ("SDs 0.25 and 0.6, r = 0.4", dict(r=0.4, ratios=(3.0,), sd=(0.25, 0.6))),
        ("changes differ, r = 0.7", dict(r=0.7, ratios=(1.0,), shape="change")),
        ("slopes differ, r = 0.7", dict(r=0.7, ratios=(1 / 3,), shape="slope")),
        ("6 x 3, r = 0.7", dict(r=0.7, ratios=(3.0,), doses=FIVE)),
        ("second cell type flat, r = 0.7", dict(r=0.7, ratios=(1.0,), shape="flat")),
        ("neither responds, r = 0.7", dict(r=0.7, ratios=(1.0,), shape="none")),
        (
            "complete by the lowest dose in the first, flat in the second, r = 0.7",
            dict(r=0.7, ratios=(1.0,), shape="early"),
        ),
    )
    out = []
    for label, setting in settings:
        doses = setting.pop("doses", HALF_LOG)
        out.append((label, draw_pairs(rng, 1, doses, 3, **setting)))
    return out


def pair_task(label: str, pair: Pair, seed: int) -> dict[str, Any]:
    return {
        "key": f"pairs/{label}",
        "sample_doses1": pair.doses[0].tolist(),
        "sample_doses2": pair.doses[1].tolist(),
        "samples1": pair.samples[0],
        "samples2": pair.samples[1],
        "values1": pair.values[0][:, 0].tolist(),
        "values2": pair.values[1][:, 0].tolist(),
        "margin": 3.0,
        "seed": seed,
    }


def relative(ours: float, theirs: float) -> float:
    if math.isinf(ours) or math.isinf(theirs):
        return 0.0 if ours == theirs else math.inf
    return abs(ours - theirs) / max(abs(theirs), 1e-300)


def p_difference(ours: float, theirs: float) -> float:
    """A p-value's difference, relative and on the log scale near 0."""
    if math.isnan(ours) or math.isnan(theirs):
        return 0.0 if math.isnan(ours) == math.isnan(theirs) else math.inf
    scale = max(theirs, 1e-300) * max(1.0, abs(math.log(max(theirs, 1e-300))))
    return abs(ours - theirs) / scale


def compare_scipy(
    rows: Rows, ours: list[tuple[str, Any, int]], reference: dict[str, Any]
) -> None:
    """CytePool's fits, intervals and tests against scipy's, gene by gene."""
    by_key = {gene["key"]: gene for gene in reference["genes"]}
    objective, ends, p_values, opens, shorts = [], [], [], [], []
    worst: dict[str, tuple[float, str]] = {}

    def keep(name: str, value: float, where: str) -> None:
        if value > worst.get(name, (-1.0, ""))[0]:
            worst[name] = (value, where)

    for key, found, g in ours:
        theirs = by_key[key]
        for fit in range(3):
            entry = theirs["fits"][fit]
            where = f"{key} {FITS[fit]}"
            mine = float(found.weighted_sum_of_squares[g, fit])
            # CytePool's minimum not above scipy's, nor far below it.
            excess = (mine - entry["objective"]) / max(entry["objective"], 1.0)
            objective.append(max(excess, 0.0))
            keep("objective", max(excess, 0.0), where)
            if bool(found.interval_not_computed[g, fit]) or entry["short"]:
                shorts.append(
                    bool(found.interval_not_computed[g, fit]) != entry["short"]
                )
                continue
            for side, their_end in enumerate(entry["ends"]):
                end = float(
                    (found.ec50_ratio_lower, found.ec50_ratio_upper)[side][g, fit]
                )
                if their_end in (0.0, math.inf) or end in (0.0, math.inf):
                    opens.append(end != their_end)
                    continue
                ends.append(relative(end, their_end))
                keep(
                    "ends",
                    ends[-1],
                    f"{where} end {side}: {end!r} against {their_end!r}",
                )
            pairs = [
                (found.p_value[g, fit], entry["p_value"]),
                (found.lack_of_fit_p_value[g, fit], entry["lack_of_fit_p_value"]),
            ]
            if fit < 2:
                pairs.append((found.shape_p_value[g, fit], entry["shape_p_value"]))
            if "equivalence_p_value" in entry and found.equivalence_p_value is not None:
                pairs.append(
                    (found.equivalence_p_value[g, fit], entry["equivalence_p_value"])
                )
            for mine_p, their_p in pairs:
                p_values.append(p_difference(float(mine_p), float(their_p)))
                keep(
                    "p", p_values[-1], f"{where}: {float(mine_p)!r} against {their_p!r}"
                )
    rows.check(
        "the three fits' minima: CytePool's above scipy's by at most, relative",
        "scipy 1.18.1 L-BFGS-B from a grid and 40 starts",
        max(objective),
        AT_MINIMUM,
        len(objective),
        str(worst.get("objective")),
    )
    rows.check(
        "interval ends of the EC50 ratio (finite)",
        "scipy brentq on the profile at the documented scan",
        max(ends),
        CLOSE,
        len(ends),
        str(worst.get("ends")),
    )
    rows.identical(
        "open interval ends (0 or infinity)", "scipy", int(sum(opens)), len(opens)
    )
    rows.identical(
        "intervals not computed (a profile below the fit)",
        "scipy",
        int(sum(shorts)),
        len(shorts),
    )
    rows.check(
        "p-values: equal potency, shape, lack of fit and equivalence (relative, log scale near 0)",
        "scipy.stats F and t",
        max(p_values),
        CLOSE,
        len(p_values),
        str(worst.get("p")),
    )


def compare_mlm(
    rows: Rows, ours: list[np.ndarray], theirs: list[dict[str, Any]]
) -> None:
    differences = [
        float(
            np.max(np.abs(mine - np.array(their["covariance"])))
            / np.max(np.abs(their["covariance"]))
        )
        for mine, their in zip(ours, theirs, strict=True)
    ]
    rows.check(
        "joint covariance of balanced pairs, every sample shared, constant variance",
        "R 4.4.3 vcov(lm(cbind(y1, y2) ~ 0 + group))",
        max(differences),
        EXACT,
        len(differences),
    )


def compare_formula(
    rows: Rows, cases: list[dict[str, Any]], theirs: list[dict[str, Any]]
) -> None:
    rho, tau, cross, own = [], [], [], []
    for case, their in zip(cases, theirs, strict=True):
        mine = case["cytepool"]
        rho.append(abs(mine["rho"] - their["rho"]))
        tau.append(relative(mine["tau"], their["tau"]))
        theirs_cross = np.array(their["cross"])
        cross.append(
            float(
                np.max(np.abs(np.array(mine["cross"]) - theirs_cross))
                / np.max(np.abs(theirs_cross))
            )
        )
        for j in (1, 2):
            curve = np.array(case[f"C{j}_curve"])
            own.append(
                float(
                    np.max(np.abs(np.array(their[f"C{j}"]) - curve))
                    / np.max(np.abs(curve))
                )
            )
    rows.check(
        "correlation over the shared samples, weighted and moderated fits with a design term and 3 unshared samples",
        "the formula coded in R with lm.wfit",
        max(rho),
        EXACT,
        len(rho),
    )
    rows.check(
        "tau, the correlation's degrees of freedom",
        "the formula coded in R",
        max(tau),
        EXACT,
        len(tau),
    )
    rows.check(
        "cross block of the joint covariance",
        "the formula coded in R",
        max(cross),
        EXACT,
        len(cross),
    )
    rows.check(
        "L L' of each cell type's operator against its curves' covariance",
        "R: E (X'WX)^-1 X'W^(1/2), times its transpose",
        max(own),
        EXACT,
        len(own),
    )


def drc_start(found: Any, g: int, fit: int) -> dict[str, list[float]]:
    """A start for drc from CytePool's estimates of a fit moved away (slopes x 1.3,
    EC50s x 2): each cell type's slope, level at dose 0, level at high doses and
    EC50."""
    parts: dict[str, list[float]] = {"b": [], "d": [], "c": [], "e": []}
    for j in range(2):
        slope = float(found.hill_slope[g, fit, j])
        bottom, top = (
            float(found.bottom_plateau[g, fit, j]),
            float(found.top_plateau[g, fit, j]),
        )
        start, end = (bottom, top) if slope > 0 else (top, bottom)
        parts["b"].append(1.3 * abs(slope))
        parts["d"].append(start)
        parts["c"].append(end)
        parts["e"].append(2.0 * float(found.ec50[g, fit, j]))
    return parts


def drc_case(
    key: str,
    found: Any,
    g: int,
    k1: int,
    doses1: np.ndarray,
    doses2: np.ndarray,
    means: np.ndarray,
    covariance: np.ndarray,
) -> dict[str, Any]:
    """drc's input: the stacked means with their covariance, and starts from
    CytePool's estimates moved away: LL.4's (b, c, d, e) in drc's order of pmodels,
    and the shared shape's (b, d, v, e)."""
    shape, slope, free = (drc_start(found, g, fit) for fit in range(3))
    return {
        "key": key,
        "dose": np.r_[doses1, doses2].tolist(),
        "curve": ["A"] * k1 + ["B"] * (means.size - k1),
        "means": means.tolist(),
        "covariance": covariance.tolist(),
        "start_shape": [
            shape["b"][0],
            *shape["d"],
            shape["c"][0] - shape["d"][0],
            *shape["e"],
        ],
        "start_ll4_slope": [slope["b"][0], *slope["c"], *slope["d"], *slope["e"]],
        "start_ll4_free": [*free["b"], *free["c"], *free["d"], *free["e"]],
    }


def compare_drc(
    rows: Rows, cases: list[tuple[str, Any, int]], drc: list[dict[str, Any]]
) -> None:
    """CytePool's minima and ratios against drc's, where drc reaches the minimum: a
    fit within dQ of the minimum of Q puts the log ratio within sqrt(dQ) standard
    errors of it, so the ratios are compared in standard errors scaled by the gap,
    |d ln ratio| / (SE sqrt(max(dQ, 1e-12))), the SE from CytePool's profile, the
    nearer end's distance on the log scale over the square root of the threshold."""
    from cytepool.stats.distributions import f_ppf

    by_key = {case["key"]: case for case in drc}
    gaps, scaled, lower, notes, worst = [], [], 0, [], ""
    for key, found, g in cases:
        theirs = by_key[key]
        threshold = float(f_ppf(LEVEL, 1.0, float(found.df[g])))
        for fit, name in enumerate(FITS):
            entry = theirs.get(name, {})
            if "objective" not in entry:
                notes.append(f"{key} {name}: {entry.get('error', 'no fit')}")
                continue
            mine = float(found.weighted_sum_of_squares[g, fit])
            gap = entry["objective"] - mine
            if gap < -AT_MINIMUM * max(mine, 1.0):
                gaps.append(-gap / max(mine, 1.0))
            if gap > CLOSE * max(mine, 1.0):
                lower += 1
                continue
            if "ratio" not in entry:
                continue
            ratio = float(found.ec50_ratio[g, fit])
            low, high = (
                float(found.ec50_ratio_lower[g, fit]),
                float(found.ec50_ratio_upper[g, fit]),
            )
            if not (low > 0.0 and math.isfinite(high)):
                continue
            se = min(math.log(ratio / low), math.log(high / ratio)) / math.sqrt(
                threshold
            )
            value = abs(math.log(ratio) - math.log(float(entry["ratio"]))) / (
                se * math.sqrt(max(gap, 1e-12))
            )
            scaled.append(value)
            if value >= max(scaled):
                worst = (
                    f"{key} {name}: {ratio!r} against {entry['ratio']!r}, gap {gap:.2e}"
                )
    rows.check(
        "minima: drc's below CytePool's by at most, relative",
        "drc 4.0-0 drm(curveid, pmodels, varcov)",
        max(gaps, default=0.0),
        AT_MINIMUM,
        len(cases) * 3,
    )
    rows.check(
        "EC50 ratios where drc reaches CytePool's minimum within 1e-6, in standard errors scaled by the gap: |d ln ratio| / (SE sqrt(max(dQ, 1e-12)))",
        "drc EDcomp(c(50, 50)), compParm(e, '/')",
        max(scaled, default=0.0),
        10.0,
        len(scaled),
        worst,
    )
    rows.deliberate(
        "drc stops above CytePool's minimum by more than 1e-6",
        "drc 4.0-0",
        f"{lower} fits",
    )
    for note in notes:
        rows.note("drc did not fit", "drc 4.0-0", note)


def delta_interval(
    found: Any, g: int, fit: int, doses: np.ndarray, k1: int, covariance: np.ndarray
) -> tuple[float, float]:
    """The delta method's 95% interval of a fit's EC50 ratio on the ratio's scale, as
    drc's EDcomp gives it, but from the covariance of the means as given, (J'V^-1
    J)^-1 at CytePool's estimates of the log-logistic curves, read on t(df) as the
    profile interval is: ratio (1 +- t SE(ln ratio)). The parameters are the log
    EC50s, the slope or slopes, the levels at dose 0 and the changes."""
    from cytepool.stats.distributions import f_ppf

    levels, changes, slopes = [], [], []
    for j in range(2):
        slope = float(found.hill_slope[g, fit, j])
        bottom = float(found.bottom_plateau[g, fit, j])
        top = float(found.top_plateau[g, fit, j])
        levels.append(bottom if slope > 0 else top)
        changes.append(top - bottom if slope > 0 else bottom - top)
        slopes.append(abs(slope))
    shared = fit == 1
    logs = [math.log(float(found.ec50[g, fit, j])) for j in range(2)]
    theta = np.array([*logs, *(slopes[:1] if shared else slopes), *levels, *changes])

    def means(t: np.ndarray) -> np.ndarray:
        b1, b2 = (t[2], t[2]) if shared else (t[2], t[3])
        d1, d2, v1, v2 = t[3:] if shared else t[4:]
        return np.r_[
            d1 + v1 * hill(doses[:k1], b1, t[0]), d2 + v2 * hill(doses[k1:], b2, t[1])
        ]

    jacobian = np.empty((doses.size, theta.size))
    for k in range(theta.size):
        step = 1e-6 * max(1.0, abs(theta[k]))
        up, down = theta.copy(), theta.copy()
        up[k] += step
        down[k] -= step
        jacobian[:, k] = (means(up) - means(down)) / (2.0 * step)
    variance = np.linalg.inv(jacobian.T @ np.linalg.solve(covariance, jacobian))
    se = math.sqrt(variance[0, 0] + variance[1, 1] - 2.0 * variance[0, 1])
    ratio = float(found.ec50_ratio[g, fit])
    t = math.sqrt(float(f_ppf(LEVEL, 1.0, float(found.df[g]))))
    return ratio * (1.0 - t * se), ratio * (1.0 + t * se)


def delta_rows(
    rows: Rows,
    cases: list[tuple[str, Any, int]],
    drc: list[dict[str, Any]],
    deltas: dict[str, dict[int, tuple[float, float]]],
) -> None:
    """drc's delta intervals, which scale the covariance by drc's own residual
    variance and read t(n - p), and the delta method's from the covariance as given,
    beside the profile intervals (information)."""
    by_key = {case["key"]: case for case in drc}
    drc_below, below, widths = 0, 0, []
    for key, found, g in cases:
        for fit, name in ((1, "shared_slope"), (2, "free_shapes")):
            entry = by_key[key].get(name, {})
            if "delta" in entry and None not in entry["delta"]:
                drc_below += entry["delta"][0] < 0
            low, high = deltas[key][fit]
            below += low < 0
            ours = math.log(
                found.ec50_ratio_upper[g, fit] / found.ec50_ratio_lower[g, fit]
            )
            if low > 0 and math.isfinite(ours) and ours > 0:
                widths.append(math.log(high / low) / ours)
    rows.note(
        "delta intervals of the ratio beside the profile intervals",
        "drc EDcomp(interval = 'delta'); the delta method from V",
        f"drc's, on its own residual variance and t(n - p): {drc_below} with a lower end below 0; from V as given, on t(df): {below} with a lower end below 0, median width on the log scale {np.median(widths) if widths else math.nan:.2f} times the profile interval's ({len(widths)} intervals)",
    )


# ---------------------------------------------------------------------------------------
# Fixtures, the benchmark and the run
# ---------------------------------------------------------------------------------------


def write_fixtures(payloads: dict[str, Any]) -> None:
    """Small inputs and the references' outputs for the tests, CytePool-free."""
    FIXTURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        path = FIXTURE_DIRECTORY / name
        path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
        print(f"wrote {name} to {FIXTURE_DIRECTORY.relative_to(ROOT)}")


def benchmark() -> None:
    """The comparison of 100 genes of a 9 x 3 pair under constant variance on 2
    threads, the median of three after a compiling call, with the ordinary least
    squares fit of 20,000 genes x 200 samples as the machine's baseline."""
    import numba

    from cytepool.stats.linear_models import fit_linear_model

    rng = np.random.default_rng(SEED + 9)
    pair = draw_pairs(rng, 100, HALF_LOG, 3, 0.7)
    y = rng.normal(size=(200, 20_000))
    design = np.column_stack([np.ones(200), rng.normal(size=(200, 3))])
    numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
    timings = {}
    for name, run in (
        ("compare", lambda: compare_pair(pair, fold=3.0)),
        ("ols", lambda: fit_linear_model(y, design)),
    ):
        run()
        times = []
        for _ in range(3):
            start = time.perf_counter()
            run()
            times.append(time.perf_counter() - start)
        timings[name] = float(np.median(times))
    print("| run | seconds |")
    print("| --- | --- |")
    print(
        f"| comparison of 100 genes, three fits with intervals and equivalence, 2 threads | {timings['compare']:.1f} |"
    )
    print(
        f"| fit_linear_model, 20,000 genes x 200 samples (baseline) | {timings['ols']:.3f} |"
    )
    print(f"{timings['compare'] / 100:.2f} s per gene")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write-fixtures", action="store_true", help="write fixtures")
    parser.add_argument("--benchmark", action="store_true", help="time compare_potency")
    parser.add_argument("--reference", type=Path, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.reference is not None:
        reference_main(arguments.reference)
        return 0
    if arguments.benchmark:
        benchmark()
        return 0
    started = time.perf_counter()
    rows = Rows()
    # Agreement: CytePool on the genes the references see.
    pairs = reference_pairs(np.random.default_rng(SEED + 1))
    ours: list[tuple[str, Any, int]] = []
    tasks: list[dict[str, Any]] = []
    drc_cases: list[dict[str, Any]] = []
    deltas: dict[str, dict[int, tuple[float, float]]] = {}
    for i, (label, pair) in enumerate(pairs):
        found = compare_pair(pair, fold=3.0)
        task = pair_task(label, pair, SEED + 100 + i)
        tasks.append(task)
        ours.append((task["key"], found, 0))
        if pair.truth[0]["shape"] in ("flat", "none", "early"):
            # drc's EC50s and slopes are unbounded, so where a cell type does not
            # respond its fit can run below CytePool's bounded minimum.
            continue
        sides, covariance = pair_covariance(pair)
        k1 = sides[0].fits.doses.size
        means = np.r_[sides[0].fits.means[0], sides[1].fits.means[0]]
        drc_cases.append(
            drc_case(
                task["key"],
                found,
                0,
                k1,
                np.asarray(sides[0].fits.doses),
                np.asarray(sides[1].fits.doses),
                means,
                covariance.covariance[0],
            )
        )
        doses = np.r_[np.asarray(sides[0].fits.doses), np.asarray(sides[1].fits.doses)]
        deltas[task["key"]] = {
            fit: delta_interval(found, 0, fit, doses, k1, covariance.covariance[0])
            for fit in (1, 2)
        }
    balanced = draw_pairs(np.random.default_rng(SEED + 2), 3, HALF_LOG, 3, 0.7)
    sides, covariance = pair_covariance(balanced)
    mlm_inputs = [
        {
            "key": f"balanced/{g}",
            "group": [str(d) for d in balanced.doses[0]],
            "y1": balanced.values[0][:, g].tolist(),
            "y2": balanced.values[1][:, g].tolist(),
        }
        for g in range(3)
    ]
    counts = counts_rows(rows, np.random.default_rng(SEED + 3))
    tcdd = tcdd_rows(rows)
    from cytepool.potency_comparisons import compare_potency

    zones = compare_potency(
        tcdd["result"],
        list(TCDD_GROUPS[:2]),
        genes=list(TCDD_GENES),
        equivalence_fold=3.0,
    )
    for g, task in enumerate(tcdd["tasks"]):
        tasks.append(task | {"margin": 3.0, "seed": SEED + 200 + g})
        ours.append((task["key"], zones, g))
    weighted_result, weighted_found = counts["results"]["weighted"]
    for case in counts["weighted"]:
        found = compare_potency(
            weighted_result, ["A", "B"], genes=[case["gene"]], equivalence_fold=3.0
        )
        tasks.append(
            {k: v for k, v in case.items() if k not in ("gene", "k1")}
            | {"margin": 3.0, "seed": SEED + 300}
        )
        ours.append((case["key"], found, 0))
    print(
        f"CytePool's agreement cases ran in {time.perf_counter() - started:.0f} s",
        flush=True,
    )
    reference = run_reference({"genes": tasks})
    r_output = run_r(
        {
            "mlm": mlm_inputs,
            "formula": [
                {k: v for k, v in case.items() if k != "cytepool"}
                for case in counts["formula"]
            ],
            "drc": drc_cases,
        }
    )
    print(f"References ran after {time.perf_counter() - started:.0f} s", flush=True)
    versions = reference["versions"] | r_output["versions"]
    print("Reference: " + ", ".join(f"{k} {v}" for k, v in versions.items()))
    compare_mlm(rows, [covariance.covariance[g] for g in range(3)], r_output["mlm"])
    compare_formula(rows, counts["formula"], r_output["formula"])
    compare_scipy(rows, ours, reference)
    drc_keys = {case["key"] for case in drc_cases}
    pair_ours = [entry for entry in ours if entry[0] in drc_keys]
    compare_drc(rows, pair_ours, r_output["drc"])
    delta_rows(rows, pair_ours, r_output["drc"], deltas)
    monte_carlo_rows(rows, np.random.default_rng(SEED + 4))
    # Calibration.
    results = coverage_rows(rows, np.random.default_rng(SEED + 5))
    size_rows(rows, np.random.default_rng(SEED + 8))
    shape_rows(rows, np.random.default_rng(SEED + 6), results[0.7])
    equivalence_rows(rows, np.random.default_rng(SEED + 7))
    print(
        f"Calibration finished after {time.perf_counter() - started:.0f} s", flush=True
    )
    print()
    rows.print()
    if arguments.write_fixtures:
        if rows.failures:
            print("not writing fixtures: some checks failed")
        else:
            by_key = {gene["key"]: gene for gene in reference["genes"]}
            write_fixtures(
                {
                    "mlm.json": {
                        "versions": versions,
                        "cases": [
                            c | {"covariance": t["covariance"]}
                            for c, t in zip(mlm_inputs, r_output["mlm"], strict=True)
                        ],
                    },
                    "covariance.json": {
                        "versions": versions,
                        "cases": [
                            {k: v for k, v in case.items() if k != "cytepool"}
                            | {"r": their}
                            for case, their in zip(
                                counts["formula"], r_output["formula"], strict=True
                            )
                        ],
                    },
                    "drc.json": {
                        "versions": versions,
                        "cases": [
                            case | {"drc": their}
                            for case, their in zip(
                                drc_cases, r_output["drc"], strict=True
                            )
                        ],
                    },
                    "profiles.json": {
                        "versions": versions,
                        "cases": [
                            task | {"scipy": by_key[task["key"]]}
                            for task in tasks
                            if task["key"].startswith("pairs/")
                        ],
                    },
                    "tcdd.json": {
                        "versions": versions,
                        "groups": list(TCDD_GROUPS[:2]),
                        "cases": [
                            task | {"scipy": by_key[task["key"]]}
                            for task in tasks
                            if task["key"].startswith("tcdd/")
                        ],
                    },
                }
            )
    print(
        f"{len(rows.rows)} checks, {rows.failures} failed; {time.perf_counter() - started:.0f} s"
    )
    return 1 if rows.failures else 0


if __name__ == "__main__":
    sys.exit(main())
