"""Check Akaike weights, averaged curves, their benchmark doses and bootstrap bounds,
DoseFinding's models and target doses against MuMIn, R and DoseFinding.

Data from fixed seeds (20261250 to 20261254): ``ladder``, simulated by
``simulate_dose_series``, the vehicle and 8 half-log doses from 0.01 to 30 ug/kg x 3,
150 genes, half of them responsive, a cell type of 500 cells per profile and one of
30, whose curves of ``"epa"`` and ``"dosefinding"`` dose_response fits under constant
variance, and of ``"dosefinding"`` under weighted variance; ``four_groups``, the vehicle
and 0.1, 1 and 10 ug/kg x 3, where the sigmoid Emax model has no spare dose group; and
``normal``, genes drawn in this script with normal errors of SD 0.25 around Emax,
sigmoid Emax, exponential, rising-and-falling quadratic and flat curves at the ladder's
doses x 3.

References, each in another program that sees the data and the parameters it is given:

- MuMIn 1.48.19 (``DOSE_RSCRIPT``, R 4.4.3): ``Weights()`` of CytePool's AICc against
  the Akaike weights of every gene (exact, 1e-10), and ``AICc()`` of R's ``lm`` against
  the AICc of ``"epa"``'s line and ``"dosefinding"``'s quadratic (exact).
- R's own arithmetic, from the documented means (BMDS's forms coded in R, DoseFinding's
  model functions) with CytePool's parameters and weights: the averaged curve at 50
  doses (exact), and its benchmark doses at a change of log2(1.5) and at 1 SD of the
  averaged curve, scanned at 10,000 doses per decade from a hundredth of the lowest
  dose to 50 times the top dose and refined by ``uniroot`` at 1e-14 on log dose
  (exact; statuses identical).
- DoseFinding 1.4-2's ``fitMod`` (``type = "normal"`` on the samples under constant
  variance, ``type = "general"`` with S = s^2 C in the weighted mode), with CytePool's
  bounds as ``bnds``: R's objective at CytePool's parameters may not exceed
  DoseFinding's minimum by more than 1e-8 of the residual variance, or of K in the
  weighted mode, whose objective is in units of s^2; parameters of fits that reach the
  same minimum agree within 1e-4 (close); a DoseFinding minimum above CytePool's is a
  deliberate difference.
- DoseFinding's ``TD`` of ``Mods(..., fullMod = TRUE)`` with CytePool's parameters
  against the target doses of each named model (exact; NA identical to "not
  reached"); a target dose beyond 50 times the top dose, where CytePool stops, or
  below a hundredth of the lowest dose, which CytePool gives as that dose, is a
  deliberate difference.
- DoseFinding's ``bFitMod(type = "bootstrap", nSim = 4000)`` with ``TD()`` of every
  draw, NA as infinity, against CytePool's intervals of each named model from 4,000
  resamples, and the bootstrap bounds of the sigmoid Emax model's BMD at the same
  change: the share of DoseFinding's draws below each lower end and above each upper
  end lies within 4 Monte Carlo SEs of 0.025 (intervals) or 0.05 (bounds)
  (calibrated).
- R's percentiles of its own averaged crossings of CytePool's resample fits, each
  resample's AICc and Akaike weights recomputed in R from the resample's means and
  variance, against CytePool's bootstrap bounds of averaged curves (close, 1e-8);
  R's ``quantile(type = 7)`` of draws with infinities against CytePool's percentile
  rule (exact).
- DoseFinding's ``maFitMod`` (the target dose of the median curve of bootstrap fits,
  each draw's model chosen by its gAIC) and ``MCPMod(selModel = "aveAIC")`` beside
  CytePool's averaged target doses (information).

Requirements:
    Python 3.13 with numpy and numba, run from the repository root.
    R 4.4 with DoseFinding 1.4-2, MuMIn 1.48.19 and jsonlite (``DOSE_RSCRIPT``, an
    Rscript executable; default ``Rscript``).

Usage:
    PYTHONPATH=. python validation/model_averaging.py
    PYTHONPATH=. python validation/model_averaging.py --write-fixtures
    PYTHONPATH=. python validation/model_averaging.py --benchmark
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

FIXTURE_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "tests" / "data" / "model_averaging"
)
EXACT, CLOSE, LIKELIHOOD, PARAMETERS = 1e-10, 1e-6, 1e-8, 1e-4
STANDARD_ERRORS = 4.0
HALF_LOG = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
BOOTSTRAP_DRAWS = 4000
RESAMPLE_DRAWS = 200
CHANGES = (0.2, 0.5, 1.0, -0.2, -0.5, -1.0)
# CytePool's model names of "dosefinding", and DoseFinding's, with the order of
# DoseFinding's parameters among CytePool's columns.
DOSEFINDING = {
    "emax": ("emax", ("e0", "emax", "ed50")),
    "sigmoid_emax": ("sigEmax", ("e0", "emax", "ed50", "h")),
    "exponential": ("exponential", ("e0", "e1", "delta")),
    "quadratic": ("quadratic", ("e0", "b1", "b2")),
}
EPA_PARAMETERS = {
    "linear": ("g", "b1"),
    "polynomial_2": ("g", "b1", "b2"),
    "power": ("g", "v", "n"),
    "hill": ("g", "v", "k", "n"),
    "exponential_2": ("a", "b"),
    "exponential_3": ("a", "b", "d"),
    "exponential_4": ("a", "b", "c"),
    "exponential_5": ("a", "b", "c", "d"),
}


# ---------------------------------------------------------------------------------------
# The R reference, which sees the data and the parameters it is given
# ---------------------------------------------------------------------------------------

DOSE_R = r"""
suppressPackageStartupMessages({
  library(jsonlite); library(DoseFinding); library(MuMIn)
})
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = FALSE)
num <- function(x) as.numeric(unlist(x))
# Doses are at least 0: -1 codes infinity and -2 a missing value in JSON.
code <- function(x) { x[is.na(x)] <- -2; x[is.infinite(x)] <- -1; x }
LARGEST <- 1e300

# The documented means of each model, from its reported parameters.
mean_of <- function(model, p, x) {
  switch(model,
    linear = p[1] + p[2] * x,
    polynomial_2 = p[1] + p[2] * x + p[3] * x^2,
    power = p[1] + p[2] * x^p[3],
    hill = p[1] + p[2] * ifelse(x > 0, x^p[4] / (p[3]^p[4] + x^p[4]), 0),
    exponential_2 = p[1] * exp(p[2] * x),
    exponential_3 = p[1] * exp(sign(p[2]) * (abs(p[2]) * x)^p[3]),
    exponential_4 = p[1] * (p[3] - (p[3] - 1) * exp(-p[2] * x)),
    exponential_5 = p[1] * (p[3] - (p[3] - 1) * exp(-(p[2] * x)^p[4])),
    emax = DoseFinding::emax(x, p[1], p[2], p[3]),
    sigEmax = DoseFinding::sigEmax(x, p[1], p[2], p[3], p[4]),
    exponential = DoseFinding::exponential(x, p[1], p[2], p[3]),
    quadratic = DoseFinding::quadratic(x, p[1], p[2], p[3]),
    stop("no model ", model))
}

# The change from dose 0 of a weighted sum of curves, each within +-1e300.
change_of <- function(gene, x) {
  total <- 0
  for (m in seq_along(gene$models)) {
    w <- as.numeric(gene$weights[[m]])
    if (w > 0) {
      p <- num(gene$parameters[[m]])
      ch <- mean_of(gene$models[[m]], p, x) - mean_of(gene$models[[m]], p, 0)
      total <- total + w * pmin(pmax(ch, -LARGEST), LARGEST)
    }
  }
  total
}

# The first crossing of size R (either way when s is 0) on a scan of 10,000 doses per
# decade from L to U, refined by uniroot on ln dose: the dose, its direction and how
# it was found.
first_crossing <- function(gene, R, s, L, U) {
  n <- ceiling(log10(U / L) * 10000) + 1
  x <- exp(seq(log(L), log(U), length.out = n)); x[1] <- L; x[n] <- U
  ch <- change_of(gene, x)
  reached <- if (s == 0) abs(ch) >= R else s * ch >= R
  i <- which(reached)[1]
  if (is.na(i)) return(list(dose = NA, sign = 0, how = "never"))
  sign_i <- if (s == 0) sign(ch[i]) else s
  if (i == 1) {
    return(list(dose = L, sign = sign_i, how = if (sign_i * ch[1] > R) "below" else "crossed"))
  }
  g <- function(u) sign_i * change_of(gene, exp(u)) - R
  root <- uniroot(g, lower = log(x[i - 1]), upper = log(x[i]), tol = 1e-14, maxiter = 10000)
  list(dose = exp(root$root), sign = sign_i, how = "crossed")
}

# The weighted sum of squares of means about a curve, and its likelihood's variance.
fitted_of <- function(gene, doses) {
  total <- 0
  for (m in seq_along(gene$models)) {
    w <- as.numeric(gene$weights[[m]])
    if (w > 0) total <- total + w * mean_of(gene$models[[m]], num(gene$parameters[[m]]), doses)
  }
  total
}
q_of <- function(residual, weight) as.numeric(t(residual) %*% weight %*% residual)
weight_of <- function(gene) {
  if (gene$variance == "constant") diag(num(gene$n_samples)) else solve(matrix(num(gene$covariance), nrow = length(gene$doses)))
}
size_of <- function(gene, q) {
  if (gene$bmr_kind == "absolute") return(as.numeric(gene$bmr_value))
  if (gene$variance == "constant") {
    sigma2 <- (as.numeric(gene$within) + q) / sum(num(gene$n_samples))
    return(as.numeric(gene$bmr_value) * sqrt(sigma2))
  }
  K <- length(gene$doses); df <- as.numeric(gene$df); s2 <- as.numeric(gene$s2)
  sigma2 <- if (is.finite(df)) (df * s2 + q) / (df + K) else s2
  C <- matrix(num(gene$covariance), nrow = K)
  as.numeric(gene$bmr_value) * sqrt(sigma2) * sqrt(num(gene$n_samples)[1] * C[1, 1])
}

out <- list(versions = list(R = as.character(getRversion()),
                            DoseFinding = as.character(packageVersion("DoseFinding")),
                            MuMIn = as.character(packageVersion("MuMIn"))))

# Akaike weights of AICc values: MuMIn's Weights().
out$weights <- lapply(input$weights, function(item) {
  a <- num(item$aicc); a[unlist(item$infinite)] <- Inf
  as.numeric(Weights(a))
})

# AICc of R's lm fits of the line and the quadratic.
out$aicc_lm <- lapply(input$aicc_lm, function(item) {
  x <- num(item$doses); y <- num(item$values)
  c(linear = AICc(lm(y ~ x)), quadratic = AICc(lm(y ~ x + I(x^2))))
})

# Averaged curves at given doses, minus the vehicle's mean.
out$curves <- lapply(input$curves, function(gene) {
  fitted_of(gene, num(gene$at)) - as.numeric(gene$vehicle_mean)
})

# Averaged BMDs: the SD of the averaged curve, its size and its first crossing.
out$bmds <- lapply(input$bmds, function(gene) {
  doses <- num(gene$doses)
  residual <- num(gene$means) - fitted_of(gene, doses)
  q <- q_of(residual, weight_of(gene))
  R <- size_of(gene, q)
  L <- as.numeric(gene$lowest) / 100; U <- 50 * as.numeric(gene$top)
  found <- first_crossing(gene, R, 0, L, U)
  list(size = R, q = q, dose = code(found$dose), sign = found$sign, how = found$how)
})

# DoseFinding's fits, with R's objective at CytePool's parameters.
out$fits <- lapply(input$fits, function(item) {
  model <- item$model
  bnds <- if (is.null(item$bnds)) NULL else {
    b <- matrix(num(item$bnds), ncol = 2, byrow = TRUE)
    if (nrow(b) == 1) as.numeric(b) else b
  }
  ours <- num(item$cytepool)
  res <- tryCatch({
    if (item$type == "normal") {
      dose <- num(item$dose); resp <- num(item$resp)
      f <- if (is.null(bnds)) fitMod(dose, resp, model = model) else fitMod(dose, resp, model = model, bnds = bnds)
      levels <- sort(unique(dose))
      list(coefficients = as.numeric(coef(f)), objective = f$RSS,
           at_cytepool = sum((resp - mean_of(model, ours, dose))^2),
           fitted = mean_of(model, as.numeric(coef(f)), levels),
           fitted_cytepool = mean_of(model, ours, levels),
           sd = sqrt(f$RSS / length(dose)))
    } else {
      doses <- num(item$doses); mu <- num(item$mu)
      S <- matrix(num(item$S), nrow = length(doses))
      f <- if (is.null(bnds)) fitMod(doses, mu, S = S, model = model, type = "general") else
        fitMod(doses, mu, S = S, model = model, type = "general", bnds = bnds)
      r <- mu - mean_of(model, ours, doses)
      list(coefficients = as.numeric(coef(f)), objective = f$gRSS,
           at_cytepool = as.numeric(t(r) %*% solve(S) %*% r),
           fitted = mean_of(model, as.numeric(coef(f)), doses),
           fitted_cytepool = mean_of(model, ours, doses),
           sd = sqrt(mean(diag(S))))
    }
  }, error = function(e) list(error = conditionMessage(e)))
  res
})
out$defbnds <- defBnds(30)

# Target doses given parameters: TD of Mods with fullMod.
out$td <- lapply(input$td, function(item) {
  p <- num(item$parameters)
  arguments <- list(doses = num(item$doses), fullMod = TRUE)
  arguments[[item$model]] <- p
  tryCatch({
    mm <- do.call(Mods, arguments)
    sapply(seq_along(item$deltas), function(i) {
      code(as.numeric(TD(mm, Delta = as.numeric(item$deltas[[i]]),
                         direction = item$directions[[i]])))
    })
  }, error = function(e) list(error = conditionMessage(e)))
})

# bFitMod's bootstrap of one model and the target dose of each draw.
out$bootstrap <- lapply(input$bootstrap, function(item) {
  doses <- num(item$doses)
  S <- matrix(num(item$S), nrow = length(doses))
  bnds <- if (is.null(item$bnds)) NULL else {
    b <- matrix(num(item$bnds), ncol = 2, byrow = TRUE)
    if (nrow(b) == 1) as.numeric(b) else b
  }
  set.seed(as.integer(item$seed))
  bf <- if (is.null(bnds)) bFitMod(doses, num(item$mu), model = item$model, S = S,
                                   type = "bootstrap", nSim = as.integer(item$n)) else
    bFitMod(doses, num(item$mu), model = item$model, S = S, type = "bootstrap",
            nSim = as.integer(item$n), bnds = bnds)
  code(as.numeric(TD(bf, Delta = as.numeric(item$delta), direction = item$direction)))
})

# Averaged bounds given resamples: each resample's AICc, weights, averaged curve and
# first crossing within the doses, then R's percentiles.
read_dose <- function(found, top) {
  if (found$how == "never") return(Inf)
  if (found$how == "below") return(0)
  if (found$dose > top) Inf else found$dose
}
out$resamples <- lapply(input$resamples, function(gene) {
  doses <- num(gene$doses); K <- length(doses); n <- sum(num(gene$n_samples))
  C <- matrix(num(gene$covariance), nrow = K)
  logdet <- as.numeric(determinant(C, logarithm = TRUE)$modulus)
  W <- if (gene$variance == "constant") diag(num(gene$n_samples)) else solve(C)
  L <- as.numeric(gene$lowest) / 100; U <- 50 * as.numeric(gene$top); top <- as.numeric(gene$top)
  draws <- sapply(gene$resamples, function(r) {
    means <- num(r$means); s2 <- as.numeric(r$s2); within <- as.numeric(r$within)
    fitted <- !sapply(r$parameters, is.null)
    aicc <- rep(NA_real_, length(gene$models))
    for (m in which(fitted)) {
      p <- num(r$parameters[[m]])
      q <- q_of(means - mean_of(gene$models[[m]], p, doses), W)
      ll <- if (gene$variance == "constant") -n / 2 * (log(2 * pi * (within + q) / n) + 1) else
        -K / 2 * log(2 * pi) - (K * log(s2) + logdet) / 2 - q / (2 * s2)
      k <- length(p) + 1
      aicc[m] <- -2 * ll + 2 * k + if (n - k - 1 > 0) 2 * k * (k + 1) / (n - k - 1) else Inf
    }
    w <- rep(0, length(gene$models))
    w[fitted] <- as.numeric(Weights(aicc[fitted]))
    curve <- list(models = gene$models, parameters = r$parameters, weights = as.list(w))
    for (m in which(!fitted)) curve$parameters[[m]] <- rep(0, 3)
    R <- if (gene$bmr_kind == "absolute") as.numeric(gene$bmr_value) else {
      residual <- means - fitted_of(curve, doses)
      size_of(c(gene[c("bmr_kind", "bmr_value", "variance", "n_samples", "df", "covariance", "doses")],
                list(within = within, s2 = s2)), q_of(residual, W))
    }
    read_dose(first_crossing(curve, R, as.numeric(gene$direction), L, U), top)
  })
  list(draws = code(draws),
       percentiles = code(as.numeric(quantile(draws, c(0.05, 0.95), type = 7, names = FALSE))))
})

# R's percentiles of draws with infinities, type 7.
out$percentiles <- lapply(input$percentiles, function(item) {
  x <- num(item$draws); x[unlist(item$infinite)] <- Inf
  code(as.numeric(quantile(x, num(item$probs), type = 7, names = FALSE)))
})

# DoseFinding's model averaging: maFitMod's bagging and MCPMod's AIC weights.
out$averaging <- lapply(input$averaging, function(item) {
  doses <- num(item$doses); mu <- num(item$mu)
  S <- matrix(num(item$S), nrow = length(doses))
  tryCatch({
    set.seed(as.integer(item$seed))
    ma <- maFitMod(doses, mu, S = S, models = c("emax", "sigEmax", "exponential", "quadratic"),
                   nSim = as.integer(item$n))
    td <- TD(ma, Delta = as.numeric(item$delta), direction = item$direction)
    selected <- table(factor(ma$selModels, levels = c("emax", "sigEmax", "exponential", "quadratic")))
    cand <- Mods(emax = 0.3, sigEmax = c(1, 3), exponential = 10, quadratic = -0.02,
                 doses = doses, direction = item$direction)
    mm <- MCPMod(doses, mu, S = S, type = "general", models = cand, selModel = "aveAIC",
                 Delta = as.numeric(item$delta), df = Inf, alpha = 0.5)
    list(ma_td = code(as.numeric(td)), selected = as.numeric(selected),
         mcpmod_weights = as.numeric(mm$selMod), mcpmod_dose = code(as.numeric(mm$doseEst)))
  }, error = function(e) list(error = conditionMessage(e)))
})

write_json(out, args[[2]], digits = NA, auto_unbox = TRUE, null = "null", na = "null")
"""


def run_r(payload: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "program.R").write_text(DOSE_R)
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


def decoded(values: Any) -> np.ndarray:
    """R's doses, with -1 for infinity and -2 (or null) for a missing value."""
    if not isinstance(values, list):
        values = [values]
    out = np.array([math.nan if v is None else v for v in values], dtype=float)
    out[out == -1.0] = math.inf
    out[out == -2.0] = math.nan
    return out


# ---------------------------------------------------------------------------------------
# The table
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
        self, check: str, reference: str, mismatches: int, count: int, worst: str = ""
    ) -> None:
        self.failures += mismatches > 0
        if mismatches:
            self.worst[check] = worst
        self.rows.append(
            (
                f"{check} ({count:,})",
                reference,
                f"{mismatches} mismatches",
                "0",
                "pass" if mismatches == 0 else "FAIL",
            )
        )

    def within(
        self, check: str, reference: str, value: float, bound: float, count: int
    ) -> None:
        """A calibrated row: ``value`` standard errors from the expected share."""
        passed = bool(value <= bound)
        self.failures += not passed
        self.rows.append(
            (
                f"{check} ({count:,})",
                reference,
                f"{value:.2f} SE",
                f"{bound:g} SE",
                "pass" if passed else "FAIL",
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


# ---------------------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------------------


def axis() -> Any:
    from cytepool.dose_axes import DoseAxis

    return DoseAxis("dose", unit="ug/kg", metric="administered")


class Case:
    """Curves of one set of models, with the samples they were fitted to under
    constant variance, or the result whose curves they are."""

    def __init__(self, name, fits, samples=None, result=None, group=None):
        self.name = name
        self.fits = fits
        self.samples = samples  # (doses, values) under constant variance
        self.result = result  # the dose_response result of ladder cases
        self.group = group


LADDER_MODES = (
    ("epa", "constant"),
    ("dosefinding", "constant"),
    ("dosefinding", "weighted"),
)


def ladder_cases() -> list[Case]:
    from cytepool.design import Design
    from cytepool.dose_responses import dose_response
    from cytepool.simulated_dose_series import simulate_dose_series

    cube, _ = simulate_dose_series(
        HALF_LOG,
        rng=20261250,
        replicates=3,
        cell_types=["many", "few"],
        cells=[500.0, 30.0],
        n_genes=150,
        responsive=0.5,
    )
    design = Design(cube.samples, "~ 1")
    found = []
    for models, variance in LADDER_MODES:
        result = dose_response(
            cube, design, dose=axis(), models=models, variance=variance
        )
        for ct in ("many", "few"):
            fits = result.curve_fits(ct)
            samples = None
            if variance == "constant":
                fit = result.fit(ct)
                samples = (
                    np.asarray(fit.samples["dose"], dtype=float),
                    np.asarray(fit.log2_cpm, dtype=float),
                )
            found.append(
                Case(f"ladder, {ct}, {models}, {variance}", fits, samples, result, ct)
            )
    return found


def four_group_cases() -> list[Case]:
    from cytepool.design import Design
    from cytepool.dose_responses import dose_response
    from cytepool.simulated_dose_series import simulate_dose_series

    cube, _ = simulate_dose_series(
        [0.0, 0.1, 1.0, 10.0],
        rng=20261251,
        replicates=3,
        cell_types=1,
        cells=300.0,
        n_genes=60,
        responsive=0.5,
    )
    design = Design(cube.samples, "~ 1")
    found = []
    for models in ("epa", "dosefinding"):
        result = dose_response(cube, design, dose=axis(), models=models)
        ct = result.groups[0]
        fit = result.fit(ct)
        samples = (
            np.asarray(fit.samples["dose"], dtype=float),
            np.asarray(fit.log2_cpm, dtype=float),
        )
        found.append(
            Case(f"four_groups, {models}", result.curve_fits(ct), samples, result, ct)
        )
    return found


# The genes of the normal series: their documented curves, with DoseFinding's
# parameters.
NORMAL_GENES = {
    "emax, rise": ("emax", (6.0, 1.5, 0.5)),
    "emax, fall": ("emax", (6.0, -1.2, 3.0)),
    "sigmoid Emax, steep": ("sigEmax", (6.0, 1.4, 1.0, 2.0)),
    "sigmoid Emax, low ED50": ("sigEmax", (6.0, 1.2, 0.1, 0.8)),
    "sigmoid Emax, fall": ("sigEmax", (6.0, -1.6, 3.0, 1.5)),
    "exponential, rise": ("exponential", (6.0, 0.3, 10.0)),
    "exponential, fall": ("exponential", (6.0, -0.2, 8.0)),
    "quadratic, rise and fall": ("quadratic", (6.0, 0.2, -0.006)),
    "flat 1": ("flat", (6.0,)),
    "flat 2": ("flat", (6.0,)),
}


def normal_curve(model: str, p: tuple[float, ...], x: np.ndarray) -> np.ndarray:
    """DoseFinding's documented means."""
    if model == "emax":
        return p[0] + p[1] * x / (p[2] + x)
    if model == "sigEmax":
        return p[0] + p[1] * x ** p[3] / (p[2] ** p[3] + x ** p[3])
    if model == "exponential":
        return p[0] + p[1] * (np.exp(x / p[2]) - 1.0)
    if model == "quadratic":
        return p[0] + p[1] * x + p[2] * x * x
    return np.full(x.shape, p[0])


def normal_cases() -> list[Case]:
    from cytepool.stats.dose_curves import fit_dose_curves

    rng = np.random.default_rng(20261252)
    x = np.repeat(HALF_LOG, 3)
    values = np.column_stack(
        [
            normal_curve(model, p, x) + rng.normal(0.0, 0.25, x.size)
            for model, p in NORMAL_GENES.values()
        ]
    )
    return [
        Case(
            f"normal, {models}", fit_dose_curves(x, values, models=models), (x, values)
        )
        for models in ("epa", "dosefinding")
    ]


# ---------------------------------------------------------------------------------------
# What R reads of CytePool's curves
# ---------------------------------------------------------------------------------------


def documented(fits: Any, m: int) -> tuple[str, tuple[str, ...]]:
    """The model's name in R and its parameter letters in R's order."""
    model = fits.models[m]
    if fits.model_set == "dosefinding":
        return DOSEFINDING[model]
    return model, EPA_PARAMETERS[model]


def parameters_of(fits: Any, g: int, m: int) -> list[float]:
    _, letters = documented(fits, m)
    return [
        float(fits.parameters[g, m, fits.parameter_names.index(p)]) for p in letters
    ]


def curve_record(fits: Any, g: int) -> dict[str, Any]:
    """A gene's averaged curve as R reads it: each model with its parameters and
    weight, 0 where not fitted."""
    weights = np.nan_to_num(fits.akaike_weight[g])
    return {
        "models": [documented(fits, m)[0] for m in range(len(fits.models))],
        "parameters": [
            parameters_of(fits, g, m) if weights[m] > 0 else [0.0]
            for m in range(len(fits.models))
        ],
        "weights": weights.tolist(),
    }


def likelihood_record(fits: Any, g: int) -> dict[str, Any]:
    """What R needs for an averaged curve's SD: its doses, samples, means, the
    variance mode and the means' covariance with its variance."""
    within = (
        fits.covariance_scale[g] * fits.df[g] if fits.variance == "constant" else 0.0
    )
    return {
        "doses": fits.doses.tolist(),
        "n_samples": fits.n_samples.tolist(),
        "means": fits.means[g].tolist(),
        "variance": fits.variance,
        "covariance": fits.covariance[g].ravel().tolist(),
        "within": float(within),
        "s2": float(fits.covariance_scale[g]),
        "df": float(fits.df[g]),
        "lowest": float(fits.doses[fits.doses > 0][0]),
        "top": float(fits.doses[-1]),
    }


def curve_genes(fits: Any) -> list[int]:
    """The genes with an averaged curve."""
    return [
        g for g in range(fits.means.shape[0]) if np.nansum(fits.akaike_weight[g]) > 0
    ]


def gene_case(case: Case, g: int) -> Case:
    """One gene of a case as a case of its own, its row 0, as a test refits it from a
    fixture: a gene's resamples follow its row."""
    from dataclasses import fields, replace

    fits = case.fits
    per_gene = {
        item.name: getattr(fits, item.name)[[g]]
        for item in fields(fits)
        if isinstance(getattr(fits, item.name), np.ndarray)
        and item.name not in ("doses", "n_samples")
    }
    samples = None
    if case.samples is not None:
        samples = (case.samples[0], case.samples[1][:, [g]])
    return Case(f"{case.name}, gene {g}", replace(fits, **per_gene), samples)


def relative(ours: float, theirs: float, scale: float = 0.0) -> float:
    if ours == theirs:
        return 0.0
    if not (math.isfinite(ours) and math.isfinite(theirs)):
        return math.inf
    return abs(ours - theirs) / max(abs(theirs), scale, 1e-300)


# ---------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------

STATUS = {
    "never": "not reached",
    "below": "below a hundredth of the lowest dose",
}


def r_status(found: dict[str, Any], lowest: float, top: float) -> tuple[str, float]:
    """The status and BMD of R's crossing, as CytePool's averaged curves name them."""
    if found["how"] in STATUS:
        dose = lowest / 100.0 if found["how"] == "below" else math.nan
        return STATUS[found["how"]], dose
    dose = float(decoded(found["dose"])[0])
    if dose < lowest:
        return "below the lowest dose", dose
    if dose <= top:
        return "within the doses", dose
    return "above the top dose", math.nan


def averaged_payload(cases: list[Case]) -> dict[str, Any]:
    """The weights, AICc, averaged curves and averaged BMDs that R recomputes."""
    from cytepool.benchmark_responses import BenchmarkResponse

    weights, aicc_lm, curves, bmds = [], [], [], []
    for c, case in enumerate(cases):
        fits = case.fits
        for g in range(fits.means.shape[0]):
            fitted = np.isfinite(fits.aicc[g]) | np.isinf(fits.aicc[g])
            fitted &= fits.not_fitted_reason[g] == ""
            if fitted.any():
                aicc = fits.aicc[g, fitted]
                weights.append(
                    {
                        "case": c,
                        "gene": g,
                        "aicc": np.where(np.isfinite(aicc), aicc, 0.0).tolist(),
                        "infinite": [bool(v) for v in np.isinf(aicc)],
                    }
                )
        if case.samples is not None and case.fits.model_set in ("epa", "dosefinding"):
            doses, values = case.samples
            for g in range(min(values.shape[1], 30)):
                aicc_lm.append(
                    {
                        "case": c,
                        "gene": g,
                        "doses": doses.tolist(),
                        "values": values[:, g].tolist(),
                    }
                )
        genes = curve_genes(fits)
        if case.result is not None:
            at = np.r_[0.0, np.geomspace(fits.doses[1], fits.doses[-1], 49)]
            for g in genes[:40]:
                curves.append(
                    {
                        "case": c,
                        "gene": g,
                        "at": at.tolist(),
                        "vehicle_mean": float(fits.means[g, 0]),
                    }
                    | curve_record(fits, g)
                )
        for bmr in (
            BenchmarkResponse.absolute(math.log2(1.5)),
            BenchmarkResponse.sd(1.0),
        ):
            for g in genes:
                bmds.append(
                    {
                        "case": c,
                        "gene": g,
                        "bmr_kind": bmr.kind,
                        "bmr_value": bmr.value,
                    }
                    | curve_record(fits, g)
                    | likelihood_record(fits, g)
                )
    return {"weights": weights, "aicc_lm": aicc_lm, "curves": curves, "bmds": bmds}


def compare_averaged(
    rows: Rows, cases: list[Case], payload: dict[str, Any], reference: dict[str, Any]
) -> None:
    from cytepool.benchmark_responses import BenchmarkResponse
    from cytepool.stats.potency import benchmark_doses

    worst, where = 0.0, ""
    for item, theirs in zip(payload["weights"], reference["weights"], strict=True):
        fits = cases[item["case"]].fits
        g = item["gene"]
        ours = fits.akaike_weight[g, fits.not_fitted_reason[g] == ""]
        gap = float(np.max(np.abs(ours - np.array(theirs, dtype=float))))
        if gap > worst:
            worst, where = gap, f"{cases[item['case']].name}, gene {g}"
    rows.check(
        "Akaike weights, absolute",
        "MuMIn 1.48.19 Weights() of CytePool's AICc",
        worst,
        EXACT,
        len(payload["weights"]),
        where,
    )
    worst, where = 0.0, ""
    for item, theirs in zip(payload["aicc_lm"], reference["aicc_lm"], strict=True):
        fits = cases[item["case"]].fits
        model = "linear" if fits.model_set == "epa" else "quadratic"
        r_value = theirs[0] if model == "linear" else theirs[1]
        gap = relative(
            float(fits.aicc[item["gene"], fits.models.index(model)]), r_value
        )
        if gap > worst:
            worst, where = gap, f"{cases[item['case']].name}, gene {item['gene']}"
    rows.check(
        "AICc of 'epa''s line and 'dosefinding''s quadratic, relative",
        "MuMIn AICc() of R 4.4.3's lm",
        worst,
        EXACT,
        len(payload["aicc_lm"]),
        where,
    )
    worst, where = 0.0, ""
    for item, theirs in zip(payload["curves"], reference["curves"], strict=True):
        case = cases[item["case"]]
        ids = case.result.table(case.group, "curves")["feature_id"].tolist()
        gene = ids[item["gene"] * len(case.fits.models)]
        curve = case.result.curve(
            case.group, gene, model="average", at=np.array(item["at"])
        )
        ours = np.asarray(curve["log2_fold_change"], dtype=float)
        expected = np.array(theirs, dtype=float)
        scale = max(float(np.max(np.abs(expected))), 1e-8)
        gap = float(np.max(np.abs(ours - expected))) / scale
        if gap > worst:
            worst, where = gap, f"{case.name}, {gene}"
    rows.check(
        "averaged curves at 50 doses, relative to the curve's largest change",
        "R 4.4.3: the documented means (DoseFinding's model functions, BMDS's forms)",
        worst,
        EXACT,
        len(payload["curves"]),
        where,
    )
    found = {
        c: benchmark_doses(
            case.fits,
            BenchmarkResponse.absolute(math.log2(1.5)),
            model="average",
            bounds=False,
        )
        for c, case in enumerate(cases)
    }
    worst_size = worst_dose = 0.0
    mismatches, count, statuses = 0, 0, {}
    where = ""
    for item, theirs in zip(payload["bmds"], reference["bmds"], strict=True):
        doses = found[item["case"]]
        row = 0 if item["bmr_kind"] == "absolute" else 1
        g = item["gene"]
        status, dose = r_status(theirs, item["lowest"], item["top"])
        count += 1
        statuses[status] = statuses.get(status, 0) + 1
        worst_size = max(
            worst_size, relative(float(doses.bmr_change[row, g]), theirs["size"])
        )
        if doses.status[row, g] != status:
            mismatches += 1
            where = f"{cases[item['case']].name}, gene {g}: {doses.status[row, g]} against {status}"
            continue
        if math.isfinite(dose):
            gap = relative(float(doses.bmd[row, g]), dose)
            if gap > worst_dose:
                worst_dose = gap
    rows.check(
        "averaged curves' BMR sizes, the curve's SD for 1 SD, relative",
        "R 4.4.3: the documented SD of the averaged curve",
        worst_size,
        EXACT,
        count,
    )
    rows.identical(
        "averaged BMDs' statuses",
        "R 4.4.3: a scan of 10,000 doses per decade",
        mismatches,
        count,
        where,
    )
    rows.check(
        "averaged BMDs, relative",
        "R 4.4.3: the scan and uniroot at 1e-14 on log dose",
        worst_dose,
        EXACT,
        count - statuses.get("not reached", 0) - statuses.get("above the top dose", 0),
    )
    rows.note(
        "averaged BMDs by status",
        "R 4.4.3",
        ", ".join(f"{n:,} {s}" for s, n in sorted(statuses.items())),
    )


def dosefinding_bounds(
    name: str, low: np.ndarray, high: np.ndarray
) -> list[float] | None:
    """CytePool's bounds of a "dosefinding" model as fitMod's ``bnds``, the ED50, the
    slope h and delta, rows of (lower, upper); None for the quadratic."""
    if name == "emax":
        return [low[2], high[2]]
    if name == "sigmoid_emax":
        return [low[2], high[2], low[3], high[3]]
    if name == "exponential":
        return [1.0 / high[2], 1.0 / low[2]]
    return None


def fit_payload(cases: list[Case]) -> list[dict[str, Any]]:
    """The "dosefinding" fits that DoseFinding's fitMod refits."""
    from cytepool.stats._dose_curve_models import DoseScale, bounds, model_of

    tasks = []
    for c, case in enumerate(cases):
        fits = case.fits
        if fits.model_set != "dosefinding" or case.name.startswith("four_groups"):
            continue
        scale = DoseScale.of(fits.doses)
        genes = (
            range(fits.means.shape[0]) if case.name.startswith("normal") else range(12)
        )
        for g in genes:
            for m, name in enumerate(fits.models):
                if fits.not_fitted_reason[g, m]:
                    continue
                model = model_of("dosefinding", name)
                low, high = bounds(model.kind, scale, "dosefinding")
                bnds = dosefinding_bounds(name, low, high)
                task = {
                    "case": c,
                    "gene": g,
                    "m": m,
                    "model": DOSEFINDING[name][0],
                    "bnds": bnds,
                    "cytepool": parameters_of(fits, g, m),
                }
                if fits.variance == "constant":
                    doses, values = case.samples
                    task |= {
                        "type": "normal",
                        "dose": doses.tolist(),
                        "resp": values[:, g].tolist(),
                    }
                else:
                    task |= {
                        "type": "general",
                        "doses": fits.doses.tolist(),
                        "mu": fits.means[g].tolist(),
                        "S": (fits.covariance_scale[g] * fits.covariance[g])
                        .ravel()
                        .tolist(),
                    }
                tasks.append(task)
    return tasks


def compare_fits(
    rows: Rows, cases: list[Case], tasks: list[dict[str, Any]], reference: list[Any]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """R's objective at CytePool's fit against DoseFinding's minimum, and the fitted
    means of fits at the same minimum, which a flat gene's arbitrary ED50 leaves
    determined where its parameters are not."""
    worst_gap, worst_means, short, agreed, errors = 0.0, 0.0, 0, 0, 0
    where = where_means = ""
    matched = []
    for task, theirs in zip(tasks, reference, strict=True):
        if "error" in theirs:
            errors += 1
            continue
        fits = cases[task["case"]].fits
        g = task["gene"]
        name = f"{cases[task['case']].name}, gene {g}, {task['model']}"
        scale = theirs["objective"] if task["type"] == "normal" else fits.doses.size
        gap = (theirs["at_cytepool"] - theirs["objective"]) / max(scale, 1e-300)
        matched.append((task, theirs))
        if gap > worst_gap:
            worst_gap, where = gap, name
        if gap < -LIKELIHOOD:
            short += 1
            continue
        agreed += 1
        ours = np.array(theirs["fitted_cytepool"], dtype=float)
        found = np.array(theirs["fitted"], dtype=float)
        gap_means = float(np.max(np.abs(ours - found))) / theirs["sd"]
        if gap_means > worst_means:
            worst_means, where_means = gap_means, name
    rows.check(
        "'dosefinding' fits: R's objective at CytePool's fit above DoseFinding's minimum",
        "DoseFinding 1.4-2 fitMod (normal; general with S = s^2 C), CytePool's bounds",
        max(worst_gap, 0.0),
        LIKELIHOOD,
        len(matched),
        where,
    )
    rows.check(
        "'dosefinding' fitted means of fits at the same minimum, in residual SDs",
        "DoseFinding 1.4-2 fitMod",
        worst_means,
        PARAMETERS,
        agreed,
        where_means,
    )
    if short:
        rows.deliberate(
            "DoseFinding's minimum above CytePool's by more than 1e-8",
            "DoseFinding 1.4-2 fitMod",
            f"{short:,} of {len(matched):,} fits",
        )
    if errors:
        rows.note(
            "fitMod stopped with an error", "DoseFinding 1.4-2", f"{errors:,} fits"
        )
    return matched


def td_payload(cases: list[Case]) -> list[dict[str, Any]]:
    tasks = []
    for c, case in enumerate(cases):
        fits = case.fits
        if fits.model_set != "dosefinding" or case.name.startswith("four_groups"):
            continue
        if fits.variance != "constant":
            continue
        for g in range(min(fits.means.shape[0], 30)):
            for m, name in enumerate(fits.models):
                if fits.not_fitted_reason[g, m]:
                    continue
                tasks.append(
                    {
                        "case": c,
                        "gene": g,
                        "name": name,
                        "model": DOSEFINDING[name][0],
                        "parameters": parameters_of(fits, g, m),
                        "doses": fits.doses.tolist(),
                        "deltas": [abs(v) for v in CHANGES],
                        "directions": [
                            "increasing" if v > 0 else "decreasing" for v in CHANGES
                        ],
                    }
                )
    return tasks


def compare_td(
    rows: Rows, cases: list[Case], tasks: list[dict[str, Any]], reference: list[Any]
) -> None:
    from cytepool.stats.potency import target_doses

    found: dict[tuple[int, str], Any] = {}
    worst, mismatches, beyond, below, count, errors = 0.0, 0, 0, 0, 0, 0
    where = ""
    for task, theirs in zip(tasks, reference, strict=True):
        if isinstance(theirs, dict):
            errors += 1
            continue
        key = (task["case"], task["name"])
        if key not in found:
            found[key] = target_doses(
                cases[task["case"]].fits,
                list(CHANGES),
                model=task["name"],
                intervals=False,
            )
        ours = found[key]
        fits = cases[task["case"]].fits
        lowest, top = float(fits.doses[fits.doses > 0][0]), float(fits.doses[-1])
        r_values = decoded(theirs)
        for i in range(len(CHANGES)):
            count += 1
            value, dose = r_values[i], float(ours.target_dose[i, task["gene"]])
            status = ours.status[i, task["gene"]]
            if math.isnan(value):
                if not (math.isnan(dose) and status == "not reached"):
                    mismatches += 1
                    where = f"{cases[task['case']].name}, gene {task['gene']}, {task['name']}"
                continue
            if value > 50.0 * top:
                beyond += 1
                mismatches += not (math.isnan(dose) and status == "not reached")
                continue
            if value < lowest / 100.0:
                below += 1
                mismatches += status != "below a hundredth of the lowest dose"
                continue
            gap = relative(dose, value)
            if gap > worst:
                worst = gap
    rows.check(
        "target doses given parameters, relative",
        "DoseFinding 1.4-2 TD of Mods(fullMod = TRUE), CytePool's parameters",
        worst,
        EXACT,
        count - beyond - below,
    )
    rows.identical(
        "target doses not reached (NA), beyond 50 times the top dose, below a hundredth of the lowest dose",
        "DoseFinding 1.4-2 TD",
        mismatches,
        count,
        where,
    )
    if beyond or below:
        rows.deliberate(
            "target doses beyond 50 times the top dose or below a hundredth of the lowest dose",
            "DoseFinding 1.4-2 TD, which extrapolates",
            f"{beyond:,} beyond, {below:,} below, of {count:,}",
        )
    if errors:
        rows.note(
            "Mods refused the parameters", "DoseFinding 1.4-2", f"{errors:,} fits"
        )


# ---------------------------------------------------------------------------------------
# The bootstrap
# ---------------------------------------------------------------------------------------

BOOTSTRAP_SEED = 20261253


def bootstrap_genes(case: Case) -> list[tuple[int, float]]:
    """Two genes with a clear change, and a change that most of their resamples
    reach: half the best curve's change at the top dose, in its direction."""
    fits = case.fits
    found = []
    for g in range(fits.means.shape[0]):
        m = int(fits.best[g])
        if m < 0:
            continue
        change = float(fits.means[g, -1] - fits.means[g, 0])
        p = fits.lack_of_fit_p_value[g, m]
        if abs(change) > 1.0 and p > 0.2:
            found.append((g, 0.5 * change))
        if len(found) == 2:
            break
    return found


def bootstrap_payload(genes: list[tuple[Case, float]]) -> list[dict[str, Any]]:
    """Each named model of each gene, which bFitMod bootstraps."""
    from cytepool.stats._dose_curve_models import DoseScale, bounds, model_of

    tasks = []
    for c, (case, change) in enumerate(genes):
        fits = case.fits
        scale = DoseScale.of(fits.doses)
        for name in fits.models:
            low, high = bounds(model_of("dosefinding", name).kind, scale, "dosefinding")
            tasks.append(
                {
                    "case": c,
                    "name": name,
                    "model": DOSEFINDING[name][0],
                    "change": change,
                    "doses": fits.doses.tolist(),
                    "mu": fits.means[0].tolist(),
                    "S": (fits.covariance_scale[0] * fits.covariance[0])
                    .ravel()
                    .tolist(),
                    "bnds": dosefinding_bounds(name, low, high),
                    "delta": abs(change),
                    "direction": "increasing" if change > 0 else "decreasing",
                    "n": BOOTSTRAP_DRAWS,
                    "seed": BOOTSTRAP_SEED + c,
                }
            )
    return tasks


def r_draws(values: Any, fits: Any) -> np.ndarray:
    """DoseFinding's draws as CytePool reads one model's: NA and beyond 50 times the top
    dose as infinity, below a hundredth of the lowest dose as 0."""
    draws = decoded(values)
    lowest, top = float(fits.doses[fits.doses > 0][0]), float(fits.doses[-1])
    draws[np.isnan(draws) | (draws > 50.0 * top)] = math.inf
    draws[draws < lowest / 100.0] = 0.0
    return draws


def share_off(draws: np.ndarray, end: float, below: bool) -> float:
    """The share of draws beyond an end; at an end of 0 or infinity, the share at it."""
    if below:
        return (
            float(np.mean(draws <= 0.0)) if end == 0.0 else float(np.mean(draws < end))
        )
    return (
        float(np.mean(np.isinf(draws)))
        if math.isinf(end)
        else float(np.mean(draws > end))
    )


def calibration_distance(share: float, expected: float, end: float, n: int) -> float:
    """The share's distance from the expected in Monte Carlo SEs; an open end only
    needs the share at it to reach the expected."""
    se = math.sqrt(expected * (1.0 - expected) * 2.0 / n)
    if end == 0.0 or math.isinf(end):
        return max(expected - share, 0.0) / se
    return abs(share - expected) / se


def compare_bootstrap(
    rows: Rows,
    genes: list[tuple[Case, float]],
    tasks: list[dict[str, Any]],
    reference: list[Any],
) -> list[dict[str, Any]]:
    from cytepool.benchmark_responses import BenchmarkResponse
    from cytepool.stats.potency import benchmark_doses, target_doses

    worst_td, worst_bmd, n_td, n_bmd = 0.0, 0.0, 0, 0
    kept = []
    for task, theirs in zip(tasks, reference, strict=True):
        fits, name = genes[task["case"]][0].fits, task["name"]
        draws = r_draws(theirs, fits)
        found = target_doses(
            fits,
            task["change"],
            model=name,
            n_resamples=BOOTSTRAP_DRAWS,
            rng=BOOTSTRAP_SEED,
        )
        lower = float(found.target_dose_lower[0, 0])
        upper = float(found.target_dose_upper[0, 0])
        for end, below in ((lower, True), (upper, False)):
            share = share_off(draws, end, below)
            worst_td = max(
                worst_td, calibration_distance(share, 0.025, end, BOOTSTRAP_DRAWS)
            )
            n_td += 1
        record = {"task": task, "draws": theirs, "lower": lower, "upper": upper}
        if name == "sigmoid_emax":
            doses = benchmark_doses(
                fits,
                BenchmarkResponse.absolute(task["delta"]),
                model=name,
                bounds="bootstrap",
                n_resamples=BOOTSTRAP_DRAWS,
                rng=BOOTSTRAP_SEED,
            )
            same_way = doses.direction[0, 0] == ("up" if task["change"] > 0 else "down")
            bmdl, bmdu = float(doses.bmdl[0, 0]), float(doses.bmdu[0, 0])
            for end, below in ((bmdl, True), (bmdu, False)):
                share = share_off(draws, end, below)
                distance = calibration_distance(share, 0.05, end, BOOTSTRAP_DRAWS)
                worst_bmd = max(worst_bmd, distance if same_way else math.inf)
                n_bmd += 1
            record |= {"bmdl": bmdl, "bmdu": bmdu}
        kept.append(record)
    rows.within(
        "target-dose intervals of each named model: share of draws beyond each end",
        "DoseFinding 1.4-2 bFitMod(type = 'bootstrap', nSim = 4000) and TD()",
        worst_td,
        STANDARD_ERRORS,
        n_td,
    )
    rows.within(
        "bootstrap BMDL and BMDU of the sigmoid Emax model: share of draws beyond each end",
        "DoseFinding 1.4-2 bFitMod and TD() at the BMR",
        worst_bmd,
        STANDARD_ERRORS,
        n_bmd,
    )
    return kept


def resample_payload(cases: list[Case]) -> tuple[list[Case], list[dict[str, Any]]]:
    """CytePool's resample fits of a few genes of the ladder, each a case of its own,
    which R averages again."""
    from cytepool.benchmark_responses import BenchmarkResponse
    from cytepool.stats.dose_curves import _refit_resamples
    from cytepool.stats.potency import _GeneResampleCurves, benchmark_doses

    chosen, tasks = [], []
    for case in cases:
        if not case.name.startswith("ladder, many"):
            continue
        fits = case.fits
        genes = [g for g, _ in bootstrap_genes(case)][:1] + [
            g for g in curve_genes(fits) if fits.best[g] >= 0
        ][:1]
        for g in genes:
            one = gene_case(case, g)
            chosen.append(one)
            sub = one.fits
            found = _refit_resamples(sub, 0, RESAMPLE_DRAWS, BOOTSTRAP_SEED)
            doses = benchmark_doses(
                sub,
                BenchmarkResponse.absolute(math.log2(1.5)),
                model="average",
                n_resamples=RESAMPLE_DRAWS,
                rng=BOOTSTRAP_SEED,
            )
            names = SET_NAMES[sub.model_set]
            letters = {
                m.name: documented_letters(sub.model_set, m.name) for m in found.models
            }
            curves = _GeneResampleCurves.of(
                sub, 0, "average", RESAMPLE_DRAWS, BOOTSTRAP_SEED
            )
            for row, bmr in enumerate(doses.benchmark_responses):
                if not math.isfinite(doses.bmd[row, 0]):
                    continue
                s = 1.0 if doses.direction[row, 0] == "up" else -1.0
                ours = curves.doses(curves.sizes(bmr), s)
                resamples = []
                for r in range(RESAMPLE_DRAWS):
                    parameters: list[list[float] | None] = []
                    for m, model in enumerate(found.models):
                        theta = found.theta[m][r]
                        if not np.all(np.isfinite(theta)):
                            parameters.append(None)
                            continue
                        values = reported_parameters(model, theta)
                        parameters.append([values[p] for p in letters[model.name]])
                    resamples.append(
                        {
                            "means": found.means[r].tolist(),
                            "within": float(np.nan_to_num(found.within[r])),
                            "s2": float(found.covariance_scale[r]),
                            "parameters": parameters,
                        }
                    )
                tasks.append(
                    {
                        "case": len(chosen) - 1,
                        "row": row,
                        "models": [names[m.name] for m in found.models],
                        "bmr_kind": bmr.kind,
                        "bmr_value": bmr.value,
                        "direction": s,
                        "resamples": resamples,
                        "cytepool_draws": [
                            -1.0
                            if math.isinf(v)
                            else -2.0
                            if math.isnan(v)
                            else float(v)
                            for v in ours
                        ],
                        "bmdl": float(doses.bmdl[row, 0]),
                        "bmdu": float(doses.bmdu[row, 0]),
                    }
                    | likelihood_record(sub, 0)
                )
    return chosen, tasks


SET_NAMES = {
    "dosefinding": {name: r for name, (r, _) in DOSEFINDING.items()},
    "epa": {name: name for name in EPA_PARAMETERS},
}


def documented_letters(model_set: str, name: str) -> tuple[str, ...]:
    return DOSEFINDING[name][1] if model_set == "dosefinding" else EPA_PARAMETERS[name]


def reported_parameters(model: Any, theta: np.ndarray) -> dict[str, float]:
    from cytepool.stats._dose_curve_models import reported

    values = reported(model.kind, theta[None, :])[0]
    return {p: float(v) for p, v in zip(model.parameters, values, strict=True)}


def compare_resamples(
    rows: Rows, tasks: list[dict[str, Any]], reference: list[Any]
) -> None:
    from cytepool.stats.potency import _percentiles

    worst_draw, worst, count, n_draws, mismatches = 0.0, 0.0, 0, 0, 0
    for task, theirs in zip(tasks, reference, strict=True):
        draws = decoded(theirs["draws"])
        ours = decoded(task["cytepool_draws"])
        for a, b in zip(ours, draws, strict=True):
            n_draws += 1
            if not (math.isfinite(a) and math.isfinite(b)) or a == 0.0 or b == 0.0:
                mismatches += not (a == b or (math.isnan(a) and math.isnan(b)))
            else:
                worst_draw = max(worst_draw, relative(a, b))
        expected = _percentiles(draws, (0.05, 0.95))
        for found, r_value in zip((task["bmdl"], task["bmdu"]), expected, strict=True):
            count += 1
            worst = max(worst, relative(found, r_value))
    rows.check(
        "each resample's averaged BMD, given CytePool's resample fits, relative",
        "R 4.4.3: each resample's AICc, MuMIn's Weights(), a scan and uniroot",
        worst_draw,
        1e-8,
        n_draws,
    )
    rows.identical(
        "resamples not reached within the doses, below the search or without a curve",
        "R 4.4.3",
        mismatches,
        n_draws,
    )
    rows.check(
        "bootstrap BMDL and BMDU of averaged curves: percentiles of R's draws, relative",
        "R 4.4.3 draws, percentiles by type 7",
        worst,
        1e-8,
        count,
    )


def percentile_payload() -> list[dict[str, Any]]:
    """Draws with infinities, whose percentiles R computes: 5, 6 and 50 of 100
    infinite, and 101 draws whose 95th percentile is a whole order statistic next to
    an infinite one."""
    rng = np.random.default_rng(20261254)
    items = []
    for n, infinite in ((100, 5), (100, 6), (100, 50), (101, 5), (101, 6), (40, 0)):
        draws = np.exp(rng.uniform(-3.0, 3.0, n))
        flags = np.zeros(n, dtype=bool)
        flags[rng.choice(n, infinite, replace=False)] = True
        items.append(
            {
                "draws": draws.tolist(),
                "infinite": flags.tolist(),
                "probs": [0.025, 0.05, 0.95, 0.975],
            }
        )
    return items


def compare_percentiles(
    rows: Rows, items: list[dict[str, Any]], reference: list[Any]
) -> None:
    from cytepool.stats.potency import _percentiles

    worst, mismatches = 0.0, 0
    for item, theirs in zip(items, reference, strict=True):
        draws = np.array(item["draws"])
        draws[np.array(item["infinite"])] = math.inf
        ours = _percentiles(draws, tuple(item["probs"]))
        for a, b in zip(ours, decoded(theirs), strict=True):
            if math.isinf(a) or math.isinf(b):
                mismatches += a != b
            else:
                worst = max(worst, relative(a, b))
    rows.check(
        "percentiles of draws with infinities, relative",
        "R 4.4.3 quantile(type = 7)",
        worst,
        EXACT,
        sum(len(item["probs"]) for item in items),
    )
    rows.identical(
        "infinite percentiles",
        "R 4.4.3 quantile(type = 7)",
        mismatches,
        sum(len(item["probs"]) for item in items),
    )


def averaging_payload(genes: list[tuple[Case, float]]) -> list[dict[str, Any]]:
    return [
        {
            "case": c,
            "change": change,
            "doses": case.fits.doses.tolist(),
            "mu": case.fits.means[0].tolist(),
            "S": (case.fits.covariance_scale[0] * case.fits.covariance[0])
            .ravel()
            .tolist(),
            "delta": abs(change),
            "direction": "increasing" if change > 0 else "decreasing",
            "n": 1000,
            "seed": BOOTSTRAP_SEED,
        }
        for c, (case, change) in enumerate(genes)
    ]


def compare_averaging(
    rows: Rows,
    genes: list[tuple[Case, float]],
    tasks: list[dict[str, Any]],
    reference: list[Any],
) -> None:
    from cytepool.stats.potency import target_doses

    def first(values: Any) -> str:
        found = decoded(values)
        return f"{found[0]:.3g}" if found.size else "none"

    for task, theirs in zip(tasks, reference, strict=True):
        case = genes[task["case"]][0]
        if "error" in theirs:
            rows.note(
                f"maFitMod and MCPMod, {case.name}",
                "DoseFinding 1.4-2",
                theirs["error"],
            )
            continue
        found = target_doses(
            case.fits,
            task["change"],
            model="average",
            n_resamples=1000,
            rng=BOOTSTRAP_SEED,
        )
        weights = ", ".join(
            f"{w:.2f}" for w in np.nan_to_num(case.fits.akaike_weight[0])
        )
        mcp = ", ".join(f"{w:.2f}" for w in np.atleast_1d(theirs["mcpmod_weights"]))
        selected = ", ".join(str(int(v)) for v in np.atleast_1d(theirs["selected"]))
        rows.note(
            f"averaged target dose, {case.name}, change {task['change']:.3f}",
            "DoseFinding 1.4-2 maFitMod (median curve of 1,000 draws) and MCPMod aveAIC",
            f"CytePool {found.target_dose[0, 0]:.3g} [{found.target_dose_lower[0, 0]:.3g}, "
            f"{found.target_dose_upper[0, 0]:.3g}], AICc weights {weights}; maFitMod "
            f"{first(theirs['ma_td'])}, models chosen {selected}; MCPMod aveAIC "
            f"{first(theirs['mcpmod_dose'])}, AIC weights {mcp}",
        )


# ---------------------------------------------------------------------------------------
# Fixtures and the benchmark
# ---------------------------------------------------------------------------------------


def case_record(case: Case, genes: list[int]) -> dict[str, Any]:
    """The data a test refits a case's genes from: the samples under constant
    variance, or the dose-group means, covariance and variances."""
    fits = case.fits
    record: dict[str, Any] = {
        "name": case.name,
        "model_set": fits.model_set,
        "variance": fits.variance,
        "genes": genes,
    }
    if case.samples is not None:
        doses, values = case.samples
        record["doses"] = doses.tolist()
        record["values"] = values[:, genes].T.tolist()
    else:
        record["plug_in"] = {
            "doses": fits.doses.tolist(),
            "n_samples": fits.n_samples.tolist(),
            "means": fits.means[genes].tolist(),
            "covariance": fits.covariance[genes].tolist(),
            "covariance_scale": fits.covariance_scale[genes].tolist(),
            "df": fits.df[genes].tolist(),
        }
    return record


def write(name: str, payload: dict[str, Any]) -> None:
    FIXTURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (FIXTURE_DIRECTORY / name).write_text(
        json.dumps(payload, separators=(",", ":")) + "\n"
    )
    print(f"wrote {name} to {FIXTURE_DIRECTORY}")


def fixtures(
    cases: list[Case],
    payloads: dict[str, Any],
    reference: dict[str, Any],
    bootstrap: list[dict[str, Any]],
    genes: list[tuple[Case, float]],
    resampled: list[Case],
) -> None:
    versions = reference["versions"]
    write(
        "weights.json",
        {
            "versions": versions,
            "weights": [
                {"aicc": item["aicc"], "infinite": item["infinite"], "mumin": theirs}
                for item, theirs in list(
                    zip(
                        payloads["averaged"]["weights"],
                        reference["weights"],
                        strict=True,
                    )
                )[:300]
            ],
            "aicc_lm": [
                {
                    "doses": item["doses"],
                    "values": item["values"],
                    "linear": theirs[0],
                    "quadratic": theirs[1],
                }
                for item, theirs in list(
                    zip(
                        payloads["averaged"]["aicc_lm"],
                        reference["aicc_lm"],
                        strict=True,
                    )
                )[:20]
            ],
        },
    )
    # Curves and BMDs of a few genes of each case, refitted by the tests.
    records = []
    for c, case in enumerate(cases):
        kept_genes = curve_genes(case.fits)[:12]
        bmds = {
            (item["gene"], item["bmr_kind"]): theirs
            for item, theirs in zip(
                payloads["averaged"]["bmds"], reference["bmds"], strict=True
            )
            if item["case"] == c and item["gene"] in kept_genes
        }
        curves = {
            item["gene"]: (item["at"], theirs)
            for item, theirs in zip(
                payloads["averaged"]["curves"], reference["curves"], strict=True
            )
            if item["case"] == c and item["gene"] in kept_genes
        }
        record = case_record(case, kept_genes)
        record["bmds"] = [
            [bmds[(g, kind)] for kind in ("absolute", "sd")] for g in kept_genes
        ]
        record["curves"] = [curves.get(g) for g in kept_genes]
        records.append(record)
    write("curves.json", {"versions": versions, "cases": records})
    fit_records = []
    for c, case in enumerate(cases):
        if case.fits.model_set != "dosefinding" or case.name.startswith("four_groups"):
            continue
        tasks = [
            (task, theirs)
            for task, theirs in zip(payloads["fits"], reference["fits"], strict=True)
            if task["case"] == c and task["gene"] < 6 and "error" not in theirs
        ]
        chosen = sorted({task["gene"] for task, _ in tasks})
        record = case_record(case, chosen)
        record["fits"] = [
            {
                "gene": chosen.index(task["gene"]),
                "model": case.fits.models[task["m"]],
                "objective": theirs["objective"],
                "coefficients": theirs["coefficients"],
            }
            for task, theirs in tasks
        ]
        fit_records.append(record)
    write(
        "dosefinding.json",
        {"versions": versions, "defbnds": reference["defbnds"], "cases": fit_records},
    )
    td_records = []
    for c, case in enumerate(cases):
        tasks = [
            (task, theirs)
            for task, theirs in zip(payloads["td"], reference["td"], strict=True)
            if task["case"] == c and task["gene"] < 10 and not isinstance(theirs, dict)
        ]
        if not tasks:
            continue
        chosen = sorted({task["gene"] for task, _ in tasks})
        record = case_record(case, chosen)
        record["changes"] = list(CHANGES)
        record["td"] = [
            {
                "gene": chosen.index(task["gene"]),
                "model": task["name"],
                "td": [None if math.isnan(v) else v for v in decoded(theirs)],
            }
            for task, theirs in tasks
        ]
        td_records.append(record)
    write("target_doses.json", {"versions": versions, "cases": td_records})
    first = genes[0][0]
    record = case_record(first, [0])
    record["bootstrap"] = [
        {
            "model": item["task"]["name"],
            "change": item["task"]["change"],
            "seed": BOOTSTRAP_SEED,
            "n": BOOTSTRAP_DRAWS,
            "draws": [
                round(float(v), 6) if math.isfinite(v) else -1.0
                for v in r_draws(item["draws"], first.fits)
            ],
        }
        for item in bootstrap
        if item["task"]["case"] == 0
        and item["task"]["name"] in ("emax", "sigmoid_emax")
    ]
    write("bootstrap.json", {"versions": versions, "case": record})
    resample_records = []
    for task, theirs in zip(payloads["resamples"], reference["resamples"], strict=True):
        record = case_record(resampled[task["case"]], [0])
        record |= {
            "row": task["row"],
            "seed": BOOTSTRAP_SEED,
            "n": RESAMPLE_DRAWS,
            "draws": theirs["draws"],
        }
        resample_records.append(record)
    write("resamples.json", {"versions": versions, "cases": resample_records})
    write(
        "percentiles.json",
        {
            "versions": versions,
            "items": [
                item | {"quantiles": theirs}
                for item, theirs in zip(
                    payloads["percentiles"], reference["percentiles"], strict=True
                )
            ],
        },
    )


def benchmark() -> None:
    """Bootstrap bounds of averaged curves, 1,000 resamples of 100 genes, of "epa"
    under constant variance and of "dosefinding" under weighted variance; averaged BMDs
    without bounds of 10,000 genes; the ordinary least squares fit of 20,000 genes x
    200 samples of linear_models.py's benchmark as the machine's baseline; 2 threads."""
    from cytepool.benchmark_responses import BenchmarkResponse
    from cytepool.design import Design
    from cytepool.dose_responses import dose_response
    from cytepool.simulated_dose_series import simulate_dose_series
    from cytepool.stats.dose_curves import fit_dose_curves
    from cytepool.stats.linear_models import fit_linear_model
    from cytepool.stats.potency import benchmark_doses

    bmr = BenchmarkResponse.absolute(math.log2(1.5))
    rng = np.random.default_rng(20261255)
    x = np.repeat(HALF_LOG, 3)
    n_genes = 10_000
    e = 10.0 ** rng.uniform(-2.0, 1.5, n_genes)
    b = rng.uniform(0.5, 4.0, n_genes)
    change = rng.choice([0.0, 0.0, 1.0, -1.0], n_genes)
    with np.errstate(divide="ignore"):
        share = np.where(x[:, None] > 0, (x[:, None] / e) ** b, 0.0)
    values = (
        6.0 + change * share / (1.0 + share) + rng.normal(0.0, 0.25, (x.size, n_genes))
    )
    epa = fit_dose_curves(x, values[:, :100], models="epa", n_threads=2)
    many = fit_dose_curves(x, values, models="epa", n_threads=2)
    cube, _ = simulate_dose_series(
        HALF_LOG, rng=20261256, replicates=3, cell_types=1, cells=300.0, n_genes=150
    )
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=axis(),
        models="dosefinding",
        variance="weighted",
        n_threads=2,
    )
    weighted = result.curve_fits(result.groups[0])
    y = rng.normal(size=(200, 20_000))
    design = np.column_stack([np.ones(200), rng.normal(size=(200, 3))])
    runs = {
        "epa, constant variance, 100 genes x 1,000 resamples": lambda: benchmark_doses(
            epa, bmr, model="average", n_resamples=1000, rng=1, n_threads=2
        ),
        "dosefinding, weighted variance, 100 genes x 1,000 resamples": lambda: (
            benchmark_doses(
                weighted,
                bmr,
                model="average",
                n_resamples=1000,
                rng=1,
                n_threads=2,
            )
            if weighted.means.shape[0] <= 100
            else benchmark_doses(
                _first_genes(weighted, 100),
                bmr,
                model="average",
                n_resamples=1000,
                rng=1,
                n_threads=2,
            )
        ),
        "averaged BMDs without bounds, epa, 10,000 genes": lambda: benchmark_doses(
            many, bmr, model="average", bounds=False, n_threads=2
        ),
        "fit_linear_model, 20,000 genes x 200 samples (baseline)": lambda: (
            fit_linear_model(y, design)
        ),
    }
    print("| run | seconds |")
    print("| --- | --- |")
    for name, run in runs.items():
        run()
        times = []
        for _ in range(1 if "resamples" in name else 3):
            start = time.perf_counter()
            run()
            times.append(time.perf_counter() - start)
        print(f"| {name}, 2 threads | {float(np.median(times)):.3f} |")


def _first_genes(fits: Any, n: int) -> Any:
    """The fits of the first n genes."""
    from dataclasses import fields, replace

    arrays = {
        item.name: getattr(fits, item.name)[:n]
        for item in fields(fits)
        if isinstance(getattr(fits, item.name), np.ndarray)
        and getattr(fits, item.name).ndim > 0
        and getattr(fits, item.name).shape[0] == fits.means.shape[0]
        and item.name not in ("doses", "n_samples")
    }
    return replace(fits, **arrays)


# ---------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write-fixtures", action="store_true", help="write fixtures")
    parser.add_argument("--benchmark", action="store_true", help="time the bootstrap")
    arguments = parser.parse_args()
    if arguments.benchmark:
        benchmark()
        return 0
    start = time.perf_counter()
    cases = ladder_cases() + four_group_cases() + normal_cases()
    weighted = next(
        case for case in cases if case.name == "ladder, many, dosefinding, weighted"
    )
    genes = [
        (gene_case(weighted, g), change) for g, change in bootstrap_genes(weighted)
    ]
    resampled, resample_tasks = resample_payload(cases)
    payloads = {
        "averaged": averaged_payload(cases),
        "fits": fit_payload(cases),
        "td": td_payload(cases),
        "bootstrap": bootstrap_payload(genes),
        "resamples": resample_tasks,
        "percentiles": percentile_payload(),
        "averaging": averaging_payload(genes),
    }
    print(f"CytePool ran in {time.perf_counter() - start:.0f} s")
    start = time.perf_counter()
    reference = run_r(
        payloads["averaged"]
        | {
            "fits": payloads["fits"],
            "td": payloads["td"],
            "bootstrap": payloads["bootstrap"],
            "resamples": payloads["resamples"],
            "percentiles": payloads["percentiles"],
            "averaging": payloads["averaging"],
        }
    )
    print(f"References ran in {time.perf_counter() - start:.0f} s")
    print(
        "Reference: " + ", ".join(f"{k} {v}" for k, v in reference["versions"].items())
    )
    rows = Rows()
    compare_averaged(rows, cases, payloads["averaged"], reference)
    compare_fits(rows, cases, payloads["fits"], reference["fits"])
    compare_td(rows, cases, payloads["td"], reference["td"])
    kept = compare_bootstrap(rows, genes, payloads["bootstrap"], reference["bootstrap"])
    compare_resamples(rows, payloads["resamples"], reference["resamples"])
    compare_percentiles(rows, payloads["percentiles"], reference["percentiles"])
    compare_averaging(rows, genes, payloads["averaging"], reference["averaging"])
    print()
    rows.print()
    if arguments.write_fixtures:
        if rows.failures:
            print("not writing fixtures: some checks failed")
        else:
            fixtures(cases, payloads, reference, kept, genes, resampled)
    print(f"{len(rows.rows)} checks, {rows.failures} failed")
    return 1 if rows.failures else 0


if __name__ == "__main__":
    sys.exit(main())
