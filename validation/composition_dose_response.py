"""Check composition_dose_response and cell_loss_flags against speckle, limma, edgeR,
pybmds and drc, and give their error rates on simulated series.

Cell numbers come from ``simulate_dose_series`` with fixed seeds (20261280 to
20261291), its cells only, or are drawn here. ``ladder``: the vehicle and 0.1, 0.3, 1,
3 and 10 ug/kg x 3, 6 cell types of 2,000, 600, 300, 300, 150 and 2 expected cells,
one falling (factors 1, 1, 0.9, 0.7, 0.5, 0.3), one rising (1, 1, 1.2, 1.6, 2.5, 4)
and the rarest with no cell in some samples. ``many``: the half-log ladder from 0.01
to 30 ug/kg x 3, 12 cell types, one of them hypervariable (its cells times exp(z), z
standard normal per sample), where robust moderation acts. ``sex``: the ladder x 4,
two females and two males per dose, under ``"~ sex"``. ``on_axis``: the ladder's cells with the vehicle on the axis at
an offset of 0.03 ug/kg. ``sparse``: 5 to 40 cells per sample, a cell type absent from
some samples, one absent from all, and a sample without cells. ``recovery``: the
ladder, 4,000 to 6,000 cells loaded per sample, 3 cell types, one lost from 3 ug/kg (1,
1, 1, 0.9, 0.5, 0.1). ``flags``: the vehicle and 0.03 to 10 ug/kg (7 groups) x 3, 3
cell types of 300 cells, one depleted from 1 ug/kg (1, 1, 1, 1, 0.7, 0.5, 0.3), 1,000
genes of which 20% respond, 10 seeds; and the same with no cell type changing, 300
genes.

References, each a separate program that sees the cell numbers, the doses and the
settings, and nothing that CytePool computed from them except where a row says
"given":

- speckle 1.6.0 (``SPECKLE_RSCRIPT``): ``getTransformedProps(transform = "logit")`` on
  one label per cell; its values divided by ln 2 against CytePool's composition values
  (exact, 1e-10).
- limma 3.62.1, splines and Hmisc 5.3-1 (``RSCRIPT``) on speckle's values in log2
  units, and on R's own log2((x + 1/2) / L) for recovery: the design samples with
  values, the dose groups that keep a sample and that ``nonEstimable`` does not name,
  R's knots and spline columns (``ns()``, ``rcspline.eval``) and the rows of A =
  (Z'NZ)^-1 Z'N as contrasts, ``lmFit``, ``contrasts.fit``, ``eBayes(robust = TRUE)``,
  ``topTable`` and ``classifyTestsF``: exact, and close (1e-6) for ``many``, whose
  robust prior limma solves to a tolerance, also with ``trend = TRUE``; samples, dose
  groups and degrees of freedom identical.
- edgeR 4.4.0 (``RSCRIPT``): ``glmQLFit`` of the recovery's counts with the cells
  loaded as library sizes, so log(L) as offsets, and ``glmQLFTest`` of the dose
  groups, beside CytePool's dose-group test (information).
- pybmds 25.2 (``BMDS_PYTHON``): the linear, polynomial 2, power and Hill models, and
  exponential 3 and 5 where every dose-group mean is above 0, under normal errors of
  constant variance, at an absolute deviation of log2(1.25), on each cell type's
  values of ``ladder`` and ``recovery`` as R computes them. CytePool's maximum not
  below pybmds's by more than 1e-8 of the residual sum of squares (a lower pybmds
  maximum is a deliberate difference); BMDs given pybmds's parameters close (1e-5,
  pybmds's search tolerance); bounds where the maxima agree within 5e-3, pybmds's
  root precision (information).
- scipy 1.18.1: the profile likelihood of the BMD of the power and Hill models,
  computed from the documented means within CytePool's bounds of the parameters (an
  exponent from 1 to 18, Hill's k up to 5 times the top dose), on a grid refined by
  L-BFGS-B, its bounds found by brentq, beside CytePool's BMDLs and BMDUs of the same
  cell types (information).
- drc 4.0-0 (``RSCRIPT``): ``drm(LL.4(), control = drmc(relTol = 1e-12))`` and
  ``ED(type = "absolute")`` at the curve's level at dose 0 moved by log2(1.25) in its
  direction: BMDs given drc's parameters exact (1e-10); those of CytePool's own fits
  beside drc's (information).
- The rule of ``cell_loss_flags`` coded in R on the tables CytePool exported:
  identical.

Information rows give, on simulated series: when no cell type changes, the share of
series in which the default gate calls a cell type at 5% FDR, which is then its FDR,
the share of cell types called and the calls on the rarest cell type, and the share of
series with a call once the rarest is left out; how often the BMDL of a 20% fall, by
the best model's profile and by averaged curves' bootstrap, lies at or below the true
BMD, for a Hill curve in dose and for steps along log dose, with a spread between
replicates as low as the hepatocytes' of the TCDD livers, as high as their other cell
types', or growing 5-fold along dose, as the central hepatocytes' grew, and how often
the best model is the straight line; how often a cell type whose own cells do not
change gets a BMD of a 25% rise beside that fall; and, on ``flags``, the share of gene
BMDs in the depleted cell type's loss range, and where no cell type changes, the loss
ranges and flags with and without the composition's gate.

Requirements:
    Python 3.13 with numpy, numba and scipy, run from the repository root.
    R 4.4 with speckle 1.6.0, limma and jsonlite (``SPECKLE_RSCRIPT``); R 4.4 with
    limma, edgeR, Hmisc, drc and jsonlite (``RSCRIPT``); pybmds 25.2 (``BMDS_PYTHON``,
    a Python with pybmds; default ``python``).

Usage:
    PYTHONPATH=. python validation/composition_dose_response.py
    PYTHONPATH=. python validation/composition_dose_response.py --write-fixtures
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FIXTURE_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "tests" / "data" / "composition_dose_response"
)
SEED = 20261280
EXACT = 1e-10
CLOSE = 1e-6
PYBMDS_BMD = 1e-5  # pybmds stops its search within about 5e-7 of the root
PYBMDS_BOUND = 5e-3  # pybmds's bounds missed the exact profile by up to 1.9e-3
LADDER = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]
HALF_LOG = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
FLAG_DOSES = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
TESTS = ("spline", "nonlinearity", "linear_trend", "dose_groups")
FALL = math.log2(1.25)  # a 1.25-fold change: a 20% fall or a 25% rise
FALLING = [1.0, 1.0, 0.9, 0.7, 0.5, 0.3]
RISING = [1.0, 1.0, 1.2, 1.6, 2.5, 4.0]
LADDER_CELLS = {
    "major": 2000.0,
    "falling": 600.0,
    "rising": 300.0,
    "steady": 300.0,
    "minor": 150.0,
    "rare": 2.0,
}
EPA = ("linear", "polynomial_2", "power", "hill", "exponential_3", "exponential_5")
EXPONENTIAL = ("exponential_3", "exponential_5")
PYBMDS_CLASSES = {
    "linear": "Linear",
    "polynomial_2": "Polynomial",
    "power": "Power",
    "hill": "Hill",
    "exponential_3": "ExponentialM3",
    "exponential_5": "ExponentialM5",
}
# The calibration series: the null of the gate, and the BMDLs of a dominant cell type
# that falls and of a cell type whose ratio rises as it does.
NULL_SERIES = 1000
COVERAGE_SERIES = 500
AVERAGED_SERIES = 150
REPLICATES = (2, 3, 4)
COVERAGE_CELLS = {"dominant": 2000.0, "middle": 600.0, "small": 300.0}
# The spread between replicates, on the log scale of the cells, at each dose of the
# ladder: constant, or growing 5-fold from the vehicle to the top dose.
# The SD of the dominant cell type's log2 ratio is about 1.8 times the spread: 0.18 at
# 0.1, as the hepatocytes' of the TCDD livers (0.12 to 0.24 at the low doses), and
# 0.54 at 0.3, as most of their other cell types' (0.34 to 0.81).
SPREADS = {
    "constant, low": [0.1] * len(LADDER),
    "constant, high": [0.3] * len(LADDER),
    "growing 5-fold from low": [
        0.1 * 5.0 ** (i / (len(LADDER) - 1)) for i in range(len(LADDER))
    ],
}
FLAG_SEEDS = 10
# The true curves of the dominant cell type's fall: a Hill curve in dose, log2 c(d) =
# -2 d / (1 + d), whose 20% fall lies at d = log2(1.25) / (2 - log2(1.25)); and steps
# along log dose, which fall 10% at 0.3 and 30% at 1 ug/kg.
HILL = "a Hill curve in dose, true BMD 0.192 ug/kg"
HILL_BMD = FALL / (2.0 - FALL)
TRUTHS = {
    HILL: [2.0 ** (-2.0 * d / (1.0 + d)) for d in LADDER],
    "steps along log dose, true BMD between 0.3 and 1 ug/kg": FALLING,
}

SPECKLE_R = r"""suppressPackageStartupMessages({
  library(speckle); library(limma); library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = TRUE)
out <- list(versions = list(R = as.character(getRversion()),
  speckle = as.character(packageVersion("speckle")),
  limma = as.character(packageVersion("limma"))), cases = list())
for (name in names(input$cases)) {
  case <- input$cases[[name]]
  counts <- case$counts  # samples x cell types
  n <- nrow(counts)
  # One label per cell, as speckle reads them.
  cl <- rep(rep(case$cell_types, each = n), times = as.vector(counts))
  s <- rep(rep(case$sample_id, times = ncol(counts)), times = as.vector(counts))
  props <- getTransformedProps(cl, s, transform = "logit")
  tp <- unclass(props$TransformedProps)
  out$cases[[name]] <- list(cell_types = rownames(tp), samples = colnames(tp),
                            values = matrix(as.numeric(tp), nrow = nrow(tp)))
}
write_json(out, args[[2]], digits = NA, matrix = "rowmajor", auto_unbox = TRUE)
"""

DOSE_R = r"""suppressPackageStartupMessages({
  library(limma); library(edgeR); library(splines); library(Hmisc); library(drc)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = TRUE)
out <- list(versions = as.list(c(R = as.character(getRversion()), sapply(
  c("limma", "edgeR", "Hmisc", "drc"), function(p) as.character(packageVersion(p))))))
position_of <- function(axis) function(d) {
  if (axis$vehicle == "own_group") {
    out <- rep(NA_real_, length(d)); t <- d > 0
    out[t] <- if (axis$scale == "log10") log10(d[t]) else d[t]
    out
  } else if (axis$scale == "log10") log10(d + axis$offset) else d
}
columns_of <- function(position, knots, form) function(d) {
  z <- position(d); on <- !is.na(z); k <- length(knots)
  width <- if (form == "line") 1 else k - 1
  m <- matrix(0, length(d), width)
  if (any(on)) {
    zz <- z[on]
    m[on, ] <- switch(form,
      line = zz - knots[1],
      ns = ns(zz, knots = knots[-c(1, k)], Boundary.knots = knots[c(1, k)]),
      rcs = if (k == 2) matrix(zz - knots[1]) else {
        r <- rcspline.eval(zz, knots = knots, inclx = TRUE); r[, 1] <- r[, 1] - knots[1]; r
      })
  }
  m
}
least_squares <- function(Z, n) {
  if (qr(Z)$rank < ncol(Z)) return(NULL)
  solve(crossprod(Z, Z * n), t(Z * n))
}
pvalue <- function(f, df1, df2) pf(f, df1, df2, lower.tail = FALSE)
# limma on each job's values: speckle's in log2 units, or R's own recovery.
for (name in names(input$jobs)) {
  job <- input$jobs[[name]]
  data <- as.data.frame(job$samples, stringsAsFactors = FALSE)
  if (!is.null(job$loaded)) {
    counts <- job$counts  # cell types x samples
    S <- log2(sweep(counts + 0.5, 2, job$loaded, "/"))
  } else {
    S <- job$values / log(2)  # speckle's logit, in log2 units
  }
  axis <- job$axis; own <- axis$vehicle == "own_group"
  position <- position_of(axis)
  at <- match(data$sample_id, job$value_samples)
  has <- !is.na(at)
  has[has] <- colSums(!is.na(S[, at[has], drop = FALSE])) > 0
  d <- data[has, , drop = FALSE]
  Y <- S[, at[has], drop = FALSE]
  x <- position(d$dose); xs <- x[!is.na(x)]
  knots <- c(min(xs), attr(ns(unique(xs), df = job$df), "knots"), max(xs))
  ns_at <- columns_of(position, knots, "ns"); rcs_at <- columns_of(position, knots, "rcs")
  line_at <- columns_of(position, knots[c(1, length(knots))], "line")
  levels <- sort(unique(data$dose))
  treated <- levels[levels > 0 & levels %in% d$dose]
  others <- model.matrix(as.formula(job$formula), d)
  ind <- matrix(sapply(treated, function(k) as.numeric(d$dose == k)), nrow = nrow(d))
  colnames(ind) <- paste0("dose", seq_along(treated))
  estimable <- sapply(seq_along(treated), function(j) {
    X <- cbind(others, ind[, -j, drop = FALSE], ind[, j, drop = FALSE])
    !(colnames(ind)[j] %in% nonEstimable(X))
  })
  compared <- c(0, treated[estimable]); n <- sapply(compared, function(k) sum(d$dose == k))
  X <- cbind(others, ind[, estimable, drop = FALSE])
  k <- length(compared) - 1
  pad <- function(rows) rbind(matrix(0, ncol(others), nrow(rows)), t(rows))
  tr <- function(dd) if (own) as.numeric(dd > 0) else NULL
  rows <- list()
  A <- least_squares(cbind(1, tr(compared), ns_at(compared)), n)
  if (!is.null(A)) rows$spline <- A[-1, -1, drop = FALSE]
  Ar <- least_squares(cbind(1, tr(compared), rcs_at(compared)), n)
  if (!is.null(Ar) && length(knots) > 2) rows$nonlinearity <- Ar[-seq_len(2 + own), -1, drop = FALSE]
  A1 <- least_squares(cbind(1, tr(compared), line_at(compared)), n)
  if (!is.null(A1)) rows$linear_trend <- A1[nrow(A1), -1, drop = FALSE]
  rows$dose_groups <- diag(k)
  rows$each_dose <- diag(k)
  L <- do.call(cbind, lapply(rows, pad))
  owner <- rep(names(rows), sapply(rows, nrow))
  fit <- lmFit(Y, X)
  eb <- eBayes(contrasts.fit(fit, L), trend = job$trend, robust = job$robust)
  df2 <- eb$df.residual + eb$df.prior
  res <- list(samples = d$sample_id, doses = compared, n = n, df_prior = eb$df.prior,
              df_residual = eb$df.residual, tests = list())
  for (test in setdiff(names(rows), "each_dose")) {
    cols <- which(owner == test)
    if (test == "linear_trend") {
      top <- topTable(eb, coef = cols, sort.by = "none", number = Inf)
      res$tests[[test]] <- list(estimate = top$logFC, t = top$t, p = top$P.Value,
        adj = top$adj.P.Val, B = top$B, average = top$AveExpr,
        se = eb$stdev.unscaled[, cols] * sqrt(eb$s2.post))
    } else {
      fs <- classifyTestsF(eb[, cols], fstat.only = TRUE)
      f <- as.numeric(fs); df1 <- attr(fs, "df1"); p <- pvalue(f, df1, df2)
      res$tests[[test]] <- list(F = f, df1 = df1, df2 = df2, p = p, adj = p.adjust(p, "BH"))
    }
  }
  cols <- which(owner == "each_dose")
  tops <- lapply(cols, function(j) topTable(eb, coef = j, sort.by = "none", number = Inf))
  column <- function(tables, key) do.call(cbind, lapply(tables, `[[`, key))
  res$each_dose <- list(estimate = column(tops, "logFC"), t = column(tops, "t"),
    p = column(tops, "P.Value"), adj = column(tops, "adj.P.Val"), B = column(tops, "B"),
    average = tops[[1]]$AveExpr, se = eb$stdev.unscaled[, cols, drop = FALSE] * sqrt(eb$s2.post))
  # The values each tool fits curves to: per cell type, at the samples used.
  res$values <- Y
  res$doses_of_samples <- d$dose
  out$jobs[[name]] <- res
}
# edgeR's quasi-likelihood F-test of the dose groups on the recovery's counts, with
# the cells loaded as library sizes.
for (name in names(input$edger)) {
  e <- input$edger[[name]]
  y <- DGEList(counts = e$counts, lib.size = e$loaded)
  X <- model.matrix(~ factor(e$dose))
  result <- tryCatch({
    fit <- glmQLFit(y, X)
    test <- glmQLFTest(fit, coef = 2:ncol(X))
    list(F = test$table$F, p = test$table$PValue)
  }, error = function(err) list(error = conditionMessage(err)))
  out$edger[[name]] <- result
}
# drc's LL.4 of each cell type's values, as limma read them above, and ED at the level
# at dose 0 moved by the change in the curve's direction.
for (name in input$drc) {
  doses <- out$jobs[[name]]$doses_of_samples; values <- out$jobs[[name]]$values
  rows <- list()
  for (i in seq_len(nrow(values))) {
    y <- values[i, ]
    fit <- tryCatch(drm(y ~ doses, fct = LL.4(), control = drmc(relTol = 1e-12,
      maxIt = 10000, errorm = FALSE, noMessage = TRUE)), error = function(e) conditionMessage(e))
    if (!inherits(fit, "drc")) {
      rows[[i]] <- list(failed = TRUE)
      next
    }
    cf <- unname(coef(fit)); b <- cf[1]; lower <- cf[2]; upper <- cf[3]
    level0 <- if (b > 0) upper else lower
    far <- if (b > 0) lower else upper
    target <- level0 + sign(far - level0) * input$change
    ed <- tryCatch(as.numeric(ED(fit, target, type = "absolute", display = FALSE)[1, 1]),
                   error = function(e) NA_real_)
    rows[[i]] <- list(failed = FALSE, coef = cf, loglik = as.numeric(logLik(fit)), ed = ed)
  }
  out$drc[[name]] <- rows
}
# The rule of cell_loss_flags, on the tables CytePool exported.
for (key in names(input$flags)) {
  f <- input$flags[[key]]
  bmd <- as.numeric(f$bmd)
  bmdl <- if (is.null(f$bmdl)) NA_real_ else as.numeric(f$bmdl)
  falls <- isTRUE(f$passes_gate) && identical(f$direction, "down") && is.finite(bmdl)
  loss <- if (falls) bmdl else NA_real_
  out$flags[[key]] <- list(loss = loss, in_range = !is.na(bmd) & !is.na(loss) & bmd >= loss)
}
write_json(out, args[[2]], digits = NA, matrix = "rowmajor", auto_unbox = TRUE,
           na = "string")
"""


# ---------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------


def plain(value: Any) -> Any:
    """Arrays as lists and NaN as None, which jsonlite reads as NA."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def numbers(value: Any) -> np.ndarray:
    """R's numbers as float64, with its NA, NaN and Inf, which it writes as text."""
    return np.array(_floats(value), dtype=np.float64)


def _floats(value: Any) -> Any:
    if isinstance(value, list):
        return [_floats(item) for item in value]
    if value is None or value in ("NA", "NaN"):
        return math.nan
    if isinstance(value, str):
        return float(value.replace("Inf", "inf"))
    return value


def axis(on_axis: bool = False) -> Any:
    from cytepool.dose_axes import DoseAxis

    if on_axis:
        return DoseAxis(
            "dose", unit="ug/kg", metric="administered", vehicle="on_axis", offset=0.03
        )
    return DoseAxis("dose", unit="ug/kg", metric="administered")


@dataclass
class Case:
    """Cell numbers of samples, the samples and the settings of their analysis."""

    name: str
    n_cells: np.ndarray  # samples x cell types, int64
    samples: dict[str, list]  # sample_id, dose and the design's other columns
    cell_types: list[str]
    formula: str = "~ 1"
    on_axis: bool = False
    loaded: np.ndarray | None = None  # cells loaded per sample, for recovery
    robust: bool = True
    df: int = 2

    def cube(self) -> Any:
        from cytepool.cube import Cube

        n_samples, n_types = self.n_cells.shape
        return Cube(
            {"counts": np.zeros((n_types, n_samples, 0), dtype=np.uint32)},
            samples={"sample_id": np.array(self.samples["sample_id"], dtype=object)},
            groups={"group_id": np.array(self.cell_types, dtype=object)},
            features={"feature_id": np.array([], dtype=object)},
            n_cells=self.n_cells,
        )

    def design(self) -> Any:
        from cytepool.design import Design

        columns: dict[str, Any] = {
            name: np.array(values, dtype=object if name != "dose" else np.float64)
            for name, values in self.samples.items()
        }
        if self.loaded is not None:
            columns["cells_loaded"] = self.loaded
        return Design(columns, self.formula)


def simulated_cells(
    doses: list[float],
    replicates: int,
    cells: dict[str, float],
    composition: dict[str, list[float]],
    seed: int,
) -> tuple[np.ndarray, dict[str, list]]:
    """The cell numbers and samples of a series of simulate_dose_series, its cells
    only."""
    from cytepool.simulated_dose_series import simulate_dose_series

    cube, _ = simulate_dose_series(
        doses,
        replicates=replicates,
        cell_types=list(cells),
        cells=list(cells.values()),
        n_genes=20,
        responsive=0.0,
        composition=composition,
        rng=seed,
    )
    assert cube.n_cells is not None
    samples = {
        "sample_id": cube.samples["sample_id"].tolist(),
        "dose": np.asarray(cube.samples["dose"], dtype=float).tolist(),
    }
    return np.array(cube.n_cells, dtype=np.int64), samples


def inputs() -> dict[str, Case]:
    found: dict[str, Case] = {}
    composition = {"falling": FALLING, "rising": RISING}
    cells, samples = simulated_cells(LADDER, 3, LADDER_CELLS, composition, SEED)
    # The rarest cell type has no cell in the vehicle's first sample at least.
    cells[0, -1] = 0
    names = list(LADDER_CELLS)
    found["ladder"] = Case("ladder", cells, samples, names)
    found["on_axis"] = Case("on_axis", cells, samples, names, on_axis=True)
    many_cells = {f"type_{k + 1:02d}": 1500.0 * 0.7**k for k in range(12)}
    many_composition = {
        "type_02": [1.0, 1.0, 1.0, 0.95, 0.9, 0.8, 0.6, 0.45, 0.3],
        "type_05": [1.0, 1.0, 1.0, 1.0, 1.1, 1.3, 1.7, 2.2, 3.0],
    }
    cells, samples = simulated_cells(
        HALF_LOG, 3, many_cells, many_composition, SEED + 1
    )
    # A hypervariable cell type, whose spread between samples the robust prior keeps
    # from lowering the prior df of the others.
    noise = np.random.default_rng(SEED + 10).standard_normal(len(cells))
    cells[:, 6] = np.round(cells[:, 6] * np.exp(noise)).astype(np.int64)
    found["many"] = Case("many", cells, samples, list(many_cells))
    cells, samples = simulated_cells(LADDER, 4, LADDER_CELLS, composition, SEED + 2)
    samples["sex"] = [
        "F" if s.endswith(("_r1", "_r2")) else "M" for s in samples["sample_id"]
    ]
    found["sex"] = Case("sex", cells, samples, names, formula="~ sex")
    sparse_cells = {"a": 12.0, "b": 8.0, "c": 4.0, "d": 3.0, "absent": 1.0}
    cells, samples = simulated_cells(LADDER, 3, sparse_cells, {}, SEED + 3)
    cells[:, -1] = 0  # a cell type absent from every sample
    cells[[2, 7, 11], 3] = 0  # a cell type absent from some samples
    cells[5, :] = 0  # a sample without cells
    found["sparse"] = Case("sparse", cells, samples, list(sparse_cells))
    recovery_cells = {"lost": 1500.0, "kept": 800.0, "other": 400.0}
    cells, samples = simulated_cells(
        LADDER, 3, recovery_cells, {"lost": [1, 1, 1, 0.9, 0.5, 0.1]}, SEED + 4
    )
    loaded = np.random.default_rng(SEED + 5).integers(4000, 6001, len(cells))
    found["recovery"] = Case(
        "recovery", cells, samples, list(recovery_cells), loaded=loaded.astype(float)
    )
    return found


# ---------------------------------------------------------------------------------------
# The references
# ---------------------------------------------------------------------------------------


def run_r(program: str, payload: dict[str, Any], variable: str) -> dict[str, Any]:
    """Run an R program on a JSON payload; the variable names its Rscript."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "program.R").write_text(program)
        (root / "input.json").write_text(json.dumps(plain(payload)))
        command = [
            os.environ.get(variable, "Rscript"),
            "--vanilla",
            str(root / "program.R"),
            str(root / "input.json"),
            str(root / "output.json"),
        ]
        subprocess.run(command, check=True)
        result: dict[str, Any] = json.loads((root / "output.json").read_text())
    return result


def speckle_input(cases: dict[str, Case]) -> dict[str, Any]:
    return {
        "cases": {
            name: {
                "counts": case.n_cells,
                "cell_types": case.cell_types,
                "sample_id": case.samples["sample_id"],
            }
            for name, case in cases.items()
            if case.loaded is None
        }
    }


def speckle_values(case: Case, speckle: dict[str, Any]) -> np.ndarray:
    """speckle's logit of a case, samples x cell types of the case, in its order; NaN
    for a sample or a cell type speckle does not have."""
    found = speckle["cases"][case.name]
    values = np.atleast_2d(numbers(found["values"]))
    rows = (
        [found["cell_types"]]
        if isinstance(found["cell_types"], str)
        else found["cell_types"]
    )
    columns = found["samples"]
    out = np.full(case.n_cells.shape, np.nan)
    for i, cell_type in enumerate(rows):
        for j, sample in enumerate(columns):
            out[
                case.samples["sample_id"].index(sample),
                case.cell_types.index(cell_type),
            ] = values[i, j]
    return out


def dose_input(
    cases: dict[str, Case],
    speckle: dict[str, Any],
    flags: dict[str, Any],
) -> dict[str, Any]:
    jobs = {}
    for name, case in cases.items():
        job: dict[str, Any] = {
            "samples": case.samples,
            "axis": {
                "vehicle": axis(case.on_axis).vehicle,
                "scale": "log10",
                "offset": axis(case.on_axis).offset,
            },
            "formula": case.formula,
            "df": case.df,
            "robust": case.robust,
            "trend": False,
            "value_samples": case.samples["sample_id"],
        }
        if case.loaded is None:
            values = speckle_values(case, speckle)
            # The cell types speckle sees, those with cells.
            kept = ~np.all(np.isnan(values), axis=0)
            job["values"] = values[:, kept].T
            job["names"] = [c for c, k in zip(case.cell_types, kept) if k]
        else:
            kept = case.n_cells.sum(axis=0) > 0
            job["counts"] = case.n_cells[:, kept].T
            job["loaded"] = case.loaded
            job["names"] = [c for c, k in zip(case.cell_types, kept) if k]
        jobs[name] = job
    # The 12 cell types again with a trend of the prior on the mean values.
    jobs["many_trend"] = {**jobs["many"], "trend": True}
    recovery = cases["recovery"]
    edger = {
        "recovery": {
            "counts": recovery.n_cells.T,
            "loaded": recovery.loaded,
            "dose": recovery.samples["dose"],
        }
    }
    return {
        "jobs": jobs,
        "edger": edger,
        "flags": flags,
        "drc": ["ladder", "recovery"],
        "change": FALL,
    }


def _pybmds_case(task: dict[str, Any]) -> dict[str, Any]:
    """pybmds's fits of one cell type's values with each model, normal errors of
    constant variance, at an absolute deviation."""
    import pybmds

    dataset = pybmds.ContinuousIndividualDataset(
        doses=task["doses"], responses=task["values"]
    )
    session = pybmds.Session(dataset=dataset)
    for model in task["models"]:
        settings = {
            "disttype": pybmds.ContinuousDistType.normal,
            "bmr_type": pybmds.ContinuousRiskType.AbsoluteDeviation,
            "bmr": task["value"],
        }
        if model == "polynomial_2":
            settings["degree"] = 2
        session.add_model(
            getattr(pybmds.Models, PYBMDS_CLASSES[model]), settings=settings
        )
    session.execute()
    rows = []
    for model, fitted in zip(task["models"], session.models, strict=True):
        result = fitted.results.model_dump()
        rows.append(
            {
                "model": model,
                "names": result["parameters"]["names"],
                "values": result["parameters"]["values"],
                "is_increasing": bool(fitted.settings.is_increasing),
                "log_likelihood": result["fit"]["loglikelihood"],
                "bmd": result["bmd"],
                "bmdl": result["bmdl"],
                "bmdu": result["bmdu"],
            }
        )
    return {"key": task["key"], "rows": rows}


def pybmds_main(directory: Path) -> None:
    """pybmds's fits of every cell type, written beside the tasks."""
    from importlib.metadata import version

    tasks = json.loads((directory / "pybmds_inputs.json").read_text())
    results = [_pybmds_case(task) for task in tasks]
    versions = {"pybmds": version("pybmds"), "python": sys.version.split()[0]}
    (directory / "pybmds.json").write_text(
        json.dumps({"versions": versions, "results": results})
    )


def run_pybmds(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """pybmds's fits, by this script run in pybmds's interpreter; pybmds prints NLopt's
    message that its wheel lacks the Luksan algorithms, which is counted."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory / "pybmds_inputs.json").write_text(json.dumps(tasks))
        completed = subprocess.run(
            [
                os.environ.get("BMDS_PYTHON", "python"),
                "-I",
                __file__,
                "--pybmds",
                str(directory),
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        if completed.stdout:
            print(
                f"pybmds printed {len(completed.stdout.splitlines()):,} lines, NLopt's "
                "'Luksan code disabled' "
                f"{completed.stdout.count('Luksan code disabled'):,} times"
            )
        result: dict[str, Any] = json.loads((directory / "pybmds.json").read_text())
    return result


def pybmds_tasks(reference: dict[str, Any], results: dict[str, Any]) -> list[dict]:
    """Each cell type of ladder and recovery, with the models both tools fit: the
    exponential ones only where every dose-group mean is above 0."""
    tasks = []
    for name in ("ladder", "recovery"):
        job = reference["jobs"][name]
        doses = numbers(job["doses_of_samples"])
        values = np.atleast_2d(numbers(job["values"]))
        names = results[name].provenance["scores"]["names"]
        for g, cell_type in enumerate(names):
            means = [values[g, doses == d].mean() for d in np.unique(doses)]
            models = [m for m in EPA if m not in EXPONENTIAL or min(means) > 0.0]
            tasks.append(
                {
                    "key": f"{name}/{cell_type}",
                    "series": name,
                    "row": g,
                    "models": models,
                    "value": FALL,
                    "doses": doses.tolist(),
                    "values": values[g].tolist(),
                }
            )
    return tasks


# ---------------------------------------------------------------------------------------
# CytePool
# ---------------------------------------------------------------------------------------


def ours(case: Case, **options: Any) -> Any:
    from cytepool.composition_dose_responses import composition_dose_response

    return composition_dose_response(
        case.cube(),
        case.design(),
        dose=axis(case.on_axis),
        cells_loaded=None if case.loaded is None else "cells_loaded",
        tests=TESTS,
        spline_df=case.df,
        robust=case.robust,
        **options,
    )


def flag_series(depleted: bool) -> list[dict[str, Any]]:
    """The flag series: each seed's composition, two or three cell types' genes with
    their BMDs and flags, the composition's call and fall of each, and the truth's
    BMDs. With ``depleted``, the first of 3 cell types is lost from 1 ug/kg, 1,000
    genes; otherwise no cell type changes, 300 genes."""
    from cytepool.benchmark_responses import BenchmarkResponse
    from cytepool.composition_dose_responses import (
        cell_loss_flags,
        composition_dose_response,
    )
    from cytepool.design import Design
    from cytepool.dose_responses import dose_response
    from cytepool.simulated_dose_series import simulate_dose_series

    fall = BenchmarkResponse.absolute(FALL)
    names = (
        ["depleted", "steady", "other"] if depleted else ["first", "second", "third"]
    )
    flagged = names[:2] if depleted else names
    found = []
    for seed in range(FLAG_SEEDS):
        cube, truth = simulate_dose_series(
            FLAG_DOSES,
            replicates=3,
            cell_types=names,
            cells=300.0,
            n_genes=1000 if depleted else 300,
            responsive=0.2,
            composition=(
                {"depleted": [1.0, 1.0, 1.0, 1.0, 0.7, 0.5, 0.3]} if depleted else {}
            ),
            rng=np.random.default_rng([SEED + (6 if depleted else 11), seed]),
        )
        design = Design(cube.samples, "~ 1")
        composition = composition_dose_response(
            cube, design, dose=axis(), models="epa", bmr=fall
        )
        genes = dose_response(
            cube,
            design,
            dose=axis(),
            models="epa",
            bmr=BenchmarkResponse.absolute(math.log2(1.5)),
            groups=flagged,
        )
        rows = composition.table(name="benchmark_doses")
        rows = rows.filter(rows["bmr"] == fall.label)
        for group in flagged:
            flags = cell_loss_flags(genes, group, abundance=composition)
            first = flags.filter(flags["bmr"] == flags["bmr"][0])
            true_bmd = truth.benchmark_doses(
                group, first["feature_id"].tolist(), log2_change=math.log2(1.5)
            )
            row = rows.filter(rows["cell_type"] == group)
            found.append(
                {
                    "key": f"{'flags' if depleted else 'null'}/{seed}/{group}",
                    "group": group,
                    "table": first,
                    "true_bmd": true_bmd,
                    "passes_gate": bool(row["passes_gate"][0]),
                    "direction": str(row["direction"][0]),
                    "bmdl": float(row["bmdl"][0]),
                }
            )
    return found


# ---------------------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------------------


def scaled(ours: Any, reference: Any) -> float:
    """The largest difference over max(|reference|, 1); infinite when the shapes or
    the NaNs differ."""
    a, b = np.asarray(ours, dtype=float), np.asarray(reference, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return math.inf
    present = ~np.isnan(b)
    if not present.any():
        return 0.0
    with np.errstate(invalid="ignore"):
        same = a[present] == b[present]  # infinities alike
        difference = np.where(same, 0.0, np.abs(a[present] - b[present]))
    return float(np.max(difference / np.maximum(np.abs(b[present]), 1.0)))


def p_scaled(ours: Any, reference: Any) -> float:
    """The largest difference of p-values over p max(1, |log p|); infinite when the
    shapes or the NaNs differ."""
    a, b = np.asarray(ours, dtype=float), np.asarray(reference, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return math.inf
    present = ~np.isnan(b)
    a, b = a[present], b[present]
    if not a.size:
        return 0.0
    both_zero = (a == 0.0) & (b == 0.0)
    scale = np.maximum(b, 1e-300) * np.maximum(
        1.0, np.abs(np.log(np.maximum(b, 1e-300)))
    )
    return float(np.max(np.where(both_zero, 0.0, np.abs(a - b) / scale)))


def relative(ours: float, reference: float) -> float:
    if math.isinf(ours) or math.isinf(reference):
        return 0.0 if ours == reference else math.inf
    return abs(ours - reference) / max(abs(reference), 1e-300)


@dataclass
class Checks:
    """The largest difference of each family of checks, its tolerance and reference,
    and the rows of information."""

    largest: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    tolerance: dict[str, float] = field(default_factory=dict)
    reference: dict[str, str] = field(default_factory=dict)
    mismatches: list[str] = field(default_factory=list)
    rows: list[tuple[str, ...]] = field(default_factory=list)

    def record(
        self, family: str, value: float, tolerance: float, reference: str
    ) -> None:
        # A NaN difference fails: max() would keep whichever value comes first.
        value = math.inf if math.isnan(value) else value
        self.largest[family] = max(self.largest.get(family, 0.0), value)
        self.counts[family] = self.counts.get(family, 0) + 1
        self.tolerance[family] = tolerance
        self.reference[family] = reference
        if value > tolerance:
            self.mismatches.append(f"{family}: {value:.3g}")

    def same(self, family: str, label: str, equal: bool, reference: str) -> None:
        self.record(family, 0.0 if equal else math.inf, 0.0, reference)
        if not equal:
            self.mismatches.append(f"{family}: {label}")

    def information(self, check: str, reference: str, value: str) -> None:
        self.rows.append((check, reference, value, "n/a", "information"))

    def deliberate(self, check: str, reference: str, value: str) -> None:
        self.rows.append((check, reference, value, "n/a", "deliberate difference"))

    def table(self) -> tuple[list[tuple[str, ...]], int]:
        rows, failures = [], 0
        for family, value in self.largest.items():
            tolerance = self.tolerance[family]
            passed = value <= tolerance
            failures += not passed
            if tolerance == 0.0:
                shown, bound = ("identical" if passed else "differ"), "identical"
            else:
                shown, bound = f"{value:.1e}", f"{tolerance:g}"
            rows.append(
                (
                    f"{family} ({self.counts[family]} comparisons)",
                    self.reference[family],
                    shown,
                    bound,
                    "pass" if passed else "FAIL",
                )
            )
        return rows + self.rows, failures


SPECKLE = 'speckle 1.6.0 getTransformedProps(transform = "logit") / ln 2'
LIMMA = "limma 3.62.1 lmFit, contrasts.fit, eBayes, topTable, classifyTestsF"


def compare_values(
    checks: Checks,
    cases: dict[str, Case],
    results: dict[str, Any],
    speckle: dict[str, Any],
) -> None:
    """CytePool's composition values, read back from the fit, against speckle's."""
    for name, case in cases.items():
        if case.loaded is not None:
            continue
        result = results[name]
        names = result.provenance["scores"]["names"]
        theirs = speckle_values(case, speckle) / math.log(2.0)
        columns = [case.cell_types.index(c) for c in names]
        mine = composition_values(case)
        checks.record(
            "composition values: speckle's logit in log2 units",
            scaled(mine, theirs[:, columns]),
            EXACT,
            SPECKLE,
        )
        left_out = [c for c in case.cell_types if c not in names]
        checks.same(
            "cell types and samples left out: those without cells, as speckle never "
            "sees them",
            name,
            all(np.all(np.isnan(theirs[:, case.cell_types.index(c)])) for c in left_out)
            and _samples_without_cells(result)
            == [
                s
                for s, row in zip(case.samples["sample_id"], case.n_cells)
                if row.sum() == 0
            ],
            "speckle 1.6.0",
        )


def composition_values(case: Case) -> np.ndarray:
    """The values composition_dose_response tests, samples x cell types tested, NaN
    for the samples it leaves out, from the helper it calls."""
    from cytepool.composition_dose_responses import _cell_type_values

    return np.asarray(_cell_type_values(case.cube(), case.design(), None).values)


def _samples_without_cells(result: Any) -> list[str]:
    samples = result.design_report.samples
    return [
        s
        for s, reason in zip(samples["sample_id"].tolist(), samples["reason"].tolist())
        if reason == "no cells in any cell type"
    ]


def compare_job(
    checks: Checks, name: str, case: Case, result: Any, theirs: dict[str, Any]
) -> None:
    """Every test of a case against limma's, in R on speckle's values or its own."""
    tolerance = CLOSE if name.startswith("many") else EXACT
    tags = {"many": "close, 12 cell types", "many_trend": "close, 12 cell types, trend"}
    tag = tags.get(name, "exact")
    reference = (
        "limma 3.62.1 on R's log2((x + 1/2) / L)"
        if case.loaded is not None
        else LIMMA + ", on speckle's values"
    )
    entry = result.provenance["groups"][0]
    checks.same(
        "the samples fitted, dose groups compared and their samples, and residual df",
        name,
        entry["fit"]["samples"] == list(theirs["samples"])
        and entry["doses"] == np.atleast_1d(numbers(theirs["doses"])).tolist()
        and entry["samples"] == np.atleast_1d(numbers(theirs["n"])).tolist()
        and float(result.summary["df_residual"][0])
        == float(np.atleast_1d(numbers(theirs["df_residual"]))[0]),
        "R: the design samples with values, nonEstimable",
    )
    prior = np.atleast_1d(numbers(theirs["df_prior"]))
    checks.record(
        f"prior degrees of freedom ({tag})",
        scaled(result.summary["df_prior"][0], np.median(prior)),
        tolerance,
        "limma eBayes",
    )
    for test in TESTS:
        values = theirs["tests"][test]
        table = result.table(name=test)
        if test == "linear_trend":
            family = f"linear trend: estimate, standard error, average, t, B ({tag})"
            for column, key in (
                ("estimate", "estimate"),
                ("standard_error", "se"),
                ("average", "average"),
                ("t", "t"),
                ("log_odds", "B"),
            ):
                checks.record(
                    family,
                    scaled(table[column], numbers(values[key])),
                    tolerance,
                    reference,
                )
            family = f"linear trend: p-values and adjusted p-values ({tag})"
        else:
            family = f"F-tests: F, df, p-values and adjusted p-values ({tag})"
            checks.record(
                family,
                scaled(table["f_statistic"], numbers(values["F"])),
                tolerance,
                reference,
            )
            checks.record(
                family,
                scaled(
                    table["df"],
                    np.broadcast_to(np.atleast_1d(numbers(values["df2"])), len(table)),
                ),
                tolerance,
                reference,
            )
            checks.same(
                "numerator degrees of freedom",
                f"{name}, {test}",
                entry["f_test_df1"][test] == int(values["df1"]),
                "classifyTestsF",
            )
        checks.record(
            family,
            p_scaled(table["p_value"], numbers(values["p"])),
            tolerance,
            reference,
        )
        checks.record(
            family,
            p_scaled(table["adjusted_p_value"], numbers(values["adj"])),
            tolerance,
            "p.adjust",
        )
    each = result.table(name="each_dose")
    k = len(np.atleast_1d(numbers(theirs["doses"]))) - 1

    def by_dose(column: str) -> np.ndarray:
        return np.asarray(each[column], dtype=float).reshape(k, -1).T

    family = f"each dose: estimate, standard error, t, p, adjusted p, B ({tag})"
    for column, key in (
        ("estimate", "estimate"),
        ("standard_error", "se"),
        ("t", "t"),
        ("log_odds", "B"),
    ):
        checks.record(
            family,
            scaled(by_dose(column), np.atleast_2d(numbers(theirs["each_dose"][key]))),
            tolerance,
            reference,
        )
    for column, key in (("p_value", "p"), ("adjusted_p_value", "adj")):
        checks.record(
            family,
            p_scaled(by_dose(column), np.atleast_2d(numbers(theirs["each_dose"][key]))),
            tolerance,
            reference,
        )


def compare_edger(checks: Checks, result: Any, reference: dict[str, Any]) -> None:
    found = reference["edger"]["recovery"]
    if "error" in found:
        checks.information(
            "Recovery's counts by edgeR's quasi-likelihood F-test of the dose groups",
            "edgeR 4.4.0 glmQLFit, glmQLFTest",
            f"edgeR stopped: {found['error']}",
        )
        return
    p_edger = np.atleast_1d(numbers(found["p"]))
    table = result.table(name="dose_groups")
    names = table["cell_type"].tolist()
    p_ours = np.asarray(table["p_value"], dtype=float)
    checks.information(
        "Recovery's counts by edgeR's quasi-likelihood F-test of the dose groups, "
        "beside limma's F-test of log2 recovery, p-value of each cell type",
        "edgeR 4.4.0 glmQLFit with log(L) offsets, glmQLFTest",
        "; ".join(
            f"{c}: edgeR {pe:.2g}, CytePool {po:.2g}"
            for c, pe, po in zip(names, p_edger, p_ours, strict=True)
        ),
    )


def our_parameters(model: str, row: dict[str, Any]) -> dict[str, float]:
    """pybmds's parameters in the letters and signs of CytePool's "epa" set:
    pybmds's exponential 3 has b >= 0 and its direction as a setting."""
    from cytepool.stats._dose_curve_models import model_of

    values = dict(zip(row["names"], row["values"], strict=True))
    out = {name: values[name] for name in model_of("epa", model).parameters}
    if model == "exponential_3":
        out["b"] = out["b"] if row["is_increasing"] else -out["b"]
    return out


def replace_gene(fits: Any, g: int, parameters: np.ndarray) -> Any:
    """The fits of one gene, with its parameters replaced."""
    import dataclasses

    keep = slice(g, g + 1)
    fields = {}
    for item in dataclasses.fields(fits):
        value = getattr(fits, item.name)
        if (
            isinstance(value, np.ndarray)
            and value.ndim >= 1
            and value.shape[0] == fits.means.shape[0]
            and item.name not in ("doses", "n_samples")
        ):
            fields[item.name] = value[keep]
    fields["parameters"] = parameters[keep]
    return dataclasses.replace(fits, **fields)


def pybmds_value(value: Any) -> float:
    """pybmds's number, NaN for its blank value -9999 or None."""
    if value is None or value == -9999.0:
        return math.nan
    return float(value)


def compare_pybmds(
    checks: Checks, results: dict[str, Any], reference: dict[str, Any]
) -> None:
    """CytePool's maxima against pybmds's, BMDs given pybmds's parameters, and bounds
    where the maxima agree."""
    from cytepool.benchmark_responses import BenchmarkResponse
    from cytepool.stats.potency import benchmark_doses

    bmr = BenchmarkResponse.absolute(FALL)
    lower, bmd_differences, bound_differences = 0, [], []
    for case in reference["results"]:
        name, cell_type = case["key"].split("/")
        fits = results[name].curve_fits()
        g = results[name].provenance["scores"]["names"].index(cell_type)
        n = int(np.sum(fits.n_samples))
        for row in case["rows"]:
            model = row["model"]
            m = fits.models.index(model)
            ll_ref = pybmds_value(row["log_likelihood"])
            ll_ours = float(fits.log_likelihood[g, m])
            if math.isfinite(ll_ref):
                checks.same(
                    "maxima of the curves: CytePool's not below pybmds's by more than "
                    "1e-8 of the residual sum of squares",
                    f"{case['key']} {model}: {ll_ours!r} against {ll_ref!r}",
                    ll_ours >= ll_ref - n / 2 * 1e-8,
                    "pybmds 25.2, normal, constant variance",
                )
                lower += ll_ref < ll_ours - n / 2 * 1e-8
            bmd_ref = pybmds_value(row["bmd"])
            if math.isfinite(ll_ref) and math.isfinite(bmd_ref) and bmd_ref > 0:
                values = np.array(fits.parameters)
                values[g, m, :] = np.nan
                for letter, value in our_parameters(model, row).items():
                    values[g, m, fits.parameter_names.index(letter)] = value
                given = benchmark_doses(
                    replace_gene(fits, g, values), bmr, model=model, bounds=False
                )
                bmd = float(given.bmd[0, 0])
                if math.isfinite(bmd) and bmd_ref <= 50 * float(np.max(fits.doses)):
                    bmd_differences.append(relative(bmd, bmd_ref))
            if math.isfinite(ll_ref) and abs(ll_ref - ll_ours) <= n / 2 * 1e-8:
                own = benchmark_doses(
                    replace_gene(fits, g, np.array(fits.parameters)), bmr, model=model
                )
                for bound in ("bmdl", "bmdu"):
                    mine = float(getattr(own, bound)[0, 0])
                    theirs = pybmds_value(row[bound])
                    if math.isfinite(mine) and math.isfinite(theirs) and mine > 0:
                        bound_differences.append(relative(mine, theirs))
                        if relative(mine, theirs) > PYBMDS_BOUND:
                            print(
                                f"bound differs: {case['key']} {model} {bound} CytePool "
                                f"{mine!r}, pybmds {theirs!r}, BMD {float(own.bmd[0, 0])!r}, "
                                f"pybmds BMD {pybmds_value(row['bmd'])!r}, LL {ll_ours!r} "
                                f"against {ll_ref!r}"
                            )
    checks.record(
        "BMDs at log2(1.25) given pybmds's parameters",
        max(bmd_differences, default=0.0),
        PYBMDS_BMD,
        "pybmds 25.2",
    )
    within = sum(d <= PYBMDS_BOUND for d in bound_differences)
    checks.information(
        "BMDLs and BMDUs where the maxima agree, against pybmds's",
        "pybmds 25.2",
        f"{within} of {len(bound_differences)} within {PYBMDS_BOUND:g}, pybmds's root "
        f"precision; the largest difference {max(bound_differences, default=0.0):.2g}; "
        "the straight line's closed form and scipy's profile of the power and Hill "
        "models, in their own rows, give each bound on its profile",
    )
    checks.deliberate(
        "pybmds's maximum below CytePool's",
        "pybmds 25.2",
        f"{lower} of the fits; pybmds's wheel lacks NLopt's Luksan algorithms",
    )
    print(
        f"pybmds: {len(bmd_differences)} BMDs given its parameters, "
        f"{len(bound_differences)} bounds where the maxima agree"
    )


def line_bounds(x: np.ndarray, y: np.ndarray, change: float) -> tuple[float, ...]:
    """The straight line's BMD at an absolute change, and its one-sided 95% profile
    bounds in closed form: with the variance profiled out, the deviance of a slope
    b1 is n log(1 + (b1 - b1_hat)^2 Sxx / RSS), which reaches the chi-square(1)
    quantile at 0.90, z(0.95)^2, at b1_hat +- delta."""
    threshold = statistics.NormalDist().inv_cdf(0.95) ** 2
    centred = x - x.mean()
    sxx = float(centred @ centred)
    slope = float(centred @ (y - y.mean())) / sxx
    rss = float(np.sum((y - y.mean() - slope * centred) ** 2))
    delta = math.sqrt(rss * math.expm1(threshold / x.size) / sxx)
    steepest = abs(slope) + delta
    flattest = abs(slope) - delta
    return (
        change / abs(slope),
        change / steepest,
        change / flattest if flattest > 0.0 else math.inf,
    )


def compare_line_bounds(
    checks: Checks, results: dict[str, Any], reference: dict[str, Any]
) -> None:
    """The straight line's BMDs and bounds against its profile in closed form, from
    R's values; bounds beyond the search, from a hundredth of the lowest dose to 50
    times the top dose, are 0 and infinity."""
    from cytepool.benchmark_responses import BenchmarkResponse
    from cytepool.stats.potency import benchmark_doses

    bmr = BenchmarkResponse.absolute(FALL)
    for name in ("ladder", "recovery"):
        job = reference["jobs"][name]
        x = numbers(job["doses_of_samples"])
        values = np.atleast_2d(numbers(job["values"]))
        line = benchmark_doses(results[name].curve_fits(), bmr, model="linear")
        low, high = float(np.min(x[x > 0])) / 100.0, 50.0 * float(np.max(x))
        for g in range(values.shape[0]):
            bmd, bmdl, bmdu = line_bounds(x, values[g], FALL)
            if not low <= bmd <= high:
                continue
            expected = [
                bmd,
                bmdl if bmdl >= low else 0.0,
                bmdu if bmdu <= high else math.inf,
            ]
            found = [
                float(line.bmd[0, g]),
                float(line.bmdl[0, g]),
                float(line.bmdu[0, g]),
            ]
            checks.record(
                "the straight line's BMD, BMDL and BMDU at log2(1.25)",
                max(relative(a, b) for a, b in zip(found, expected, strict=True)),
                EXACT,
                "its profile likelihood in closed form (numpy)",
            )


# The profile likelihood of the BMD of the power and Hill models, computed here with
# scipy and numpy from the documented means and CytePool's bounds of the parameters
# (an exponent from 1 to 18, Hill's k up to 5 times the top dose), independent of
# CytePool's search: for a BMD fixed at b in the direction s, the change s log2(1.25)
# at b fixes the curve's height, the level is the values' mean, and the remaining
# parameters are searched on a grid refined by L-BFGS-B.
EXPONENTS = (1.0, 18.0)
LOCATION_TIMES_TOP = 5.0


def _rss_grid(model: str, x: np.ndarray, y: np.ndarray, at: Any = None) -> Any:
    """The residual sums of squares of a model on its grid of nonlinear parameters,
    with the grid; free, or with ``at`` = (b, s) under the BMD's constraint."""
    top, lowest = float(np.max(x)), float(np.min(x[x > 0]))
    n = np.linspace(*EXPONENTS, 69 if model == "hill" else 1701)
    if model == "hill":
        k = np.exp(
            np.linspace(
                math.log(lowest / 100.0), math.log(LOCATION_TIMES_TOP * top), 120
            )
        )
        grid = np.array([(math.log(a), c) for a in k for c in n])
    else:
        grid = n[:, None]
    return grid, _rss(model, x, y, grid, at)


def _rss(
    model: str, x: np.ndarray, y: np.ndarray, grid: np.ndarray, at: Any
) -> np.ndarray:
    """The residual sum of squares at each row of ``grid``: (log k, n) for Hill, (n,)
    for power."""
    n = grid[:, -1:]
    if model == "hill":
        k = np.exp(grid[:, :1])
        shape = x**n / (k**n + x**n)
    else:
        shape = x**n
    if at is None:
        # The level and the height by least squares.
        centred = shape - shape.mean(axis=1, keepdims=True)
        yc = y - y.mean()
        sxx = np.sum(centred**2, axis=1)
        sxy = centred @ yc
        with np.errstate(divide="ignore", invalid="ignore"):
            explained = np.where(sxx > 0.0, sxy**2 / sxx, 0.0)
        return np.asarray(yc @ yc - explained)
    b, s = at
    if model == "hill":
        k = np.exp(grid[:, :1])
        height = s * FALL * (k**n + b**n) / b**n
    else:
        height = s * FALL / b**n
    residual = y - height * shape
    residual = residual - residual.mean(axis=1, keepdims=True)
    return np.asarray(np.sum(residual**2, axis=1))


def _least_rss(model: str, x: np.ndarray, y: np.ndarray, at: Any = None) -> float:
    """The least residual sum of squares over the model's nonlinear parameters."""
    from scipy.optimize import minimize

    grid, values = _rss_grid(model, x, y, at)
    best = float(np.min(values))
    top, lowest = float(np.max(x)), float(np.min(x[x > 0]))
    bounds = [EXPONENTS]
    if model == "hill":
        bounds = [
            (math.log(lowest / 100.0), math.log(LOCATION_TIMES_TOP * top)),
            EXPONENTS,
        ]
    for start in grid[np.argsort(values)[:10]]:
        found = minimize(
            lambda p: float(_rss(model, x, y, p[None, :], at)[0]),
            start,
            method="L-BFGS-B",
            bounds=bounds,
        )
        best = min(best, float(found.fun))
    return best


def profile_bound(
    model: str, x: np.ndarray, y: np.ndarray, bmd: float, s: float, given: float
) -> float:
    """scipy's profile bound on the side of ``given``, CytePool's bound: the root of
    deviance = chi-square(1) at 0.90 between the BMD and the end of the search, a
    hundredth of the lowest dose or 50 times the top dose, where the region reaches
    the end (0 or infinity)."""
    from scipy.optimize import brentq
    from scipy.stats import chi2

    threshold = float(chi2.ppf(0.90, 1))
    fitted = _least_rss(model, x, y)

    def excess(log_b: float) -> float:
        held = _least_rss(model, x, y, (math.exp(log_b), s))
        return x.size * math.log(held / fitted) - threshold

    lower = given < bmd
    end = float(np.min(x[x > 0])) / 100.0 if lower else 50.0 * float(np.max(x))
    # Brackets from the BMD, where the excess is below 0, to doses ever further past
    # CytePool's bound, up to the end of the search.
    near = math.log(bmd)
    for times in (0.8, 0.5, 0.1) if lower else (1.25, 2.0, 10.0):
        far = math.log(max(given * times, end) if lower else min(given * times, end))
        if excess(far) >= 0.0:
            return math.exp(brentq(excess, near, far, xtol=1e-12, rtol=1e-12))
        near = far
    if excess(math.log(end)) >= 0.0:
        return math.exp(brentq(excess, near, math.log(end), xtol=1e-12, rtol=1e-12))
    return 0.0 if lower else math.inf


def profile_rows(
    checks: Checks,
    results: dict[str, Any],
    reference: dict[str, Any],
    bmds: dict[str, Any],
) -> None:
    """CytePool's BMDLs and BMDUs of the power and Hill models, on each cell type's
    values of ``ladder`` and ``recovery``, against scipy's profile; pybmds's bound
    beside it where the two differ."""
    from cytepool.benchmark_responses import BenchmarkResponse
    from cytepool.stats.potency import benchmark_doses

    bmr = BenchmarkResponse.absolute(FALL)
    theirs = {
        (case["key"], row["model"]): row
        for case in bmds["results"]
        for row in case["rows"]
    }
    within, total, others = 0, 0, []
    for name in ("ladder", "recovery"):
        job = reference["jobs"][name]
        x = numbers(job["doses_of_samples"])
        values = np.atleast_2d(numbers(job["values"]))
        names = results[name].provenance["scores"]["names"]
        fits = results[name].curve_fits()
        for model in ("power", "hill"):
            own = benchmark_doses(fits, bmr, model=model)
            for g, cell_type in enumerate(names):
                bmd = float(own.bmd[0, g])
                if not math.isfinite(bmd):
                    continue
                s = 1.0 if own.direction[0, g] == "up" else -1.0
                for bound in ("bmdl", "bmdu"):
                    given = float(getattr(own, bound)[0, g])
                    if not (math.isfinite(given) and given > 0.0):
                        continue
                    root = profile_bound(model, x, values[g], bmd, s, given)
                    difference = relative(given, root)
                    total += 1
                    within += difference <= 1e-3
                    if difference > 1e-3:
                        row = theirs.get((f"{name}/{cell_type}", model))
                        other = (
                            ""
                            if row is None
                            else f", pybmds {pybmds_value(row[bound]):.4g}"
                        )
                        others.append(
                            f"{name}/{cell_type} {model} {bound.upper()}: CytePool "
                            f"{given:.4g}, scipy {root:.4g}{other}"
                        )
    checks.information(
        "BMDLs and BMDUs of the power and Hill models, against their profile computed "
        "with scipy from the documented means",
        "scipy 1.18.1, a grid refined by L-BFGS-B, brentq",
        f"{within} of {total} within 0.1% of scipy's"
        + ("; " + "; ".join(others) if others else ""),
    )


def drc_parameters(coef: list[float]) -> np.ndarray:
    """drc's LL.4 estimates (b, c, d, e) in CytePool's letters: b > 0 with d the level
    at dose 0, so (-b, d, c, e) when drc's b < 0."""
    b, c, d, e = coef
    return np.array([b, c, d, e]) if b > 0 else np.array([-b, d, c, e])


def compare_drc(
    checks: Checks, cases: dict[str, Case], reference: dict[str, Any]
) -> None:
    """BMDs given drc's LL.4 parameters against drc's ED, and those of CytePool's own
    fits beside drc's."""
    from cytepool.benchmark_responses import BenchmarkResponse
    from cytepool.stats.potency import benchmark_doses

    bmr = BenchmarkResponse.absolute(FALL)
    own_ratios: list[float] = []
    at_least = 0
    for name in ("ladder", "recovery"):
        fitted = ours(cases[name], models="ll4", bmr=bmr)
        fits = fitted.curve_fits()
        own = fitted.benchmark_doses()
        rows = reference["drc"][name]
        rows = [rows] if isinstance(rows, dict) else rows
        for g, row in enumerate(rows):
            if row["failed"]:
                continue
            ed = float(numbers(row["ed"]))
            values = np.array(fits.parameters)
            for letter, value in zip(
                "bcde", drc_parameters(numbers(row["coef"]).tolist()), strict=True
            ):
                values[g, 0, fits.parameter_names.index(letter)] = value
            given = benchmark_doses(
                replace_gene(fits, g, values), bmr, model="ll4", bounds=False
            )
            bmd = float(given.bmd[0, 0])
            if math.isfinite(ed):
                checks.record(
                    "LL.4 BMDs at log2(1.25) given drc's parameters",
                    relative(bmd, ed),
                    EXACT,
                    'drc 4.0-0 LL.4, ED(type = "absolute")',
                )
                mine = float(own.bmd[0, g])
                if math.isfinite(mine):
                    own_ratios.append(mine / ed)
                    n = int(np.sum(fits.n_samples))
                    loglik = float(numbers(row["loglik"]))
                    at_least += (
                        float(fits.log_likelihood[g, 0]) >= loglik - n / 2 * 1e-8
                    )
    checks.information(
        "LL.4 BMDs of CytePool's own fits over drc's",
        "drc 4.0-0 drm(LL.4(), drmc(relTol = 1e-12))",
        f"{len(own_ratios)} cell types, ratios {min(own_ratios):.4g} to "
        f"{max(own_ratios):.4g}; CytePool's maximum, within its bounds of the "
        f"parameters, at or above drc's in {at_least}"
        if own_ratios
        else "none",
    )


def compare_flags(
    checks: Checks, series: list[dict[str, Any]], reference: dict[str, Any]
) -> None:
    for item in series:
        theirs = reference["flags"][item["key"]]
        table = item["table"]
        loss = float(numbers(theirs["loss"]))
        in_range = np.atleast_1d(np.asarray(theirs["in_range"], dtype=bool))
        mine_loss = float(table["loss_bmdl"][0])
        # R prints the BMDL it received to 15 significant digits.
        same_loss = (math.isnan(loss) and math.isnan(mine_loss)) or math.isclose(
            loss, mine_loss, rel_tol=1e-14
        )
        mine_range = np.asarray(table["in_loss_range"], dtype=bool)
        checks.same(
            "cell_loss_flags: in_loss_range, and loss_bmdl to R's 15 digits",
            f"{item['key']}: loss_bmdl {mine_loss!r} against {loss!r}",
            same_loss and np.array_equal(mine_range, in_range),
            "the rule coded in R 4.4.3",
        )


def flag_rows(checks: Checks, series: list[dict[str, Any]]) -> None:
    """The share of gene BMDs in each cell type's loss range, how many of the flagged
    genes have a true 1.5-fold BMD below the dose where the depleted cell type's
    expected ratio first falls by 20%, and where the loss ranges start."""
    depleted_from = FLAG_DOSES[4]  # the first level whose expected ratio falls 20%
    for group in ("depleted", "steady"):
        mine = [item for item in series if item["group"] == group]
        flagged, total, early, starts = 0, 0, 0, []
        for item in mine:
            table = item["table"]
            bmd = np.asarray(table["bmd"], dtype=float)
            flag = np.asarray(table["in_loss_range"], dtype=bool)
            gated = np.asarray(table["passes_gate"], dtype=bool)
            flagged += int(np.count_nonzero(flag & gated))
            total += int(np.count_nonzero(np.isfinite(bmd) & gated))
            early += int(
                np.count_nonzero(flag & gated & (item["true_bmd"] < depleted_from))
            )
            loss = float(table["loss_bmdl"][0])
            if math.isfinite(loss):
                starts.append(loss)
        text = (
            f"{flagged:,} of {total:,} BMDs of genes that pass the gate flagged "
            f"({flagged / max(total, 1):.1%}); of those, {early:,} with a true 1.5-fold "
            f"BMD below {depleted_from:g} ug/kg"
        )
        if starts:
            text += (
                f"; a loss range in {len(starts)} of {len(mine)} seeds, from a BMDL of "
                f"{min(starts):.2g} to {max(starts):.2g} ug/kg (median "
                f"{np.median(starts):.2g}), where the expected ratio falls 30% at "
                f"{depleted_from:g}"
            )
        else:
            text += "; no loss range in any seed"
        checks.information(
            f"Flags in the {group} cell type, {len(mine)} seeds of 1,000 genes, 1.5-fold "
            "BMDs",
            "simulate_dose_series",
            text,
        )


def null_flag_rows(checks: Checks, series: list[dict[str, Any]]) -> None:
    """Where no cell type changes: the cell types with a loss range and the gene BMDs
    in it, by the rule of cell_loss_flags, and by the best model's fall alone, without
    the composition's gate."""
    ranged, falls, flagged, by_fall, total = 0, 0, 0, 0, 0
    for item in series:
        table = item["table"]
        bmd = np.asarray(table["bmd"], dtype=float)
        gated = np.asarray(table["passes_gate"], dtype=bool)
        total += int(np.count_nonzero(np.isfinite(bmd) & gated))
        ranged += math.isfinite(float(table["loss_bmdl"][0]))
        flagged += int(np.count_nonzero(np.asarray(table["in_loss_range"]) & gated))
        if item["direction"] == "down" and math.isfinite(item["bmdl"]):
            falls += 1
            with np.errstate(invalid="ignore"):
                by_fall += int(np.count_nonzero(gated & (bmd >= item["bmdl"])))
    checks.information(
        f"Flags where no cell type changes, {FLAG_SEEDS} seeds of 3 cell types and 300 "
        "genes, 1.5-fold BMDs",
        "simulate_dose_series",
        f"{ranged} of {len(series)} cell types with a loss range, {flagged:,} of "
        f"{total:,} BMDs of genes that pass the gate flagged "
        f"({flagged / max(total, 1):.1%}); by the best model's fall alone, without the "
        f"composition's gate, {falls} of {len(series)} cell types and {by_fall:,} BMDs "
        f"({by_fall / max(total, 1):.1%})",
    )


# ---------------------------------------------------------------------------------------
# Error rates on simulated series (information)
# ---------------------------------------------------------------------------------------


def drawn_cells(
    rng: np.random.Generator,
    replicates: int,
    cells: dict[str, float],
    factors: dict[str, list[float]],
    spread: list[float],
) -> Case:
    """Cell numbers of the ladder: Poisson counts around each cell type's expected
    cells times its factor, times exp(spread z), z standard normal per sample and cell
    type, so that the median follows the expected cells and the spread on the log
    scale is the dose's."""
    doses = np.repeat(LADDER, replicates)
    level = np.repeat(np.arange(len(LADDER)), replicates)
    names = list(cells)
    sd = np.asarray(spread)[level][:, None]
    expected = np.array(
        [
            [cells[c] * factors.get(c, [1.0] * len(LADDER))[i] for c in names]
            for i in level
        ]
    )
    noise = np.exp(sd * rng.standard_normal(expected.shape))
    counts = rng.poisson(expected * noise).astype(np.int64)
    samples = {
        "sample_id": [f"s{i:02d}" for i in range(len(doses))],
        "dose": doses.tolist(),
    }
    return Case("drawn", counts, samples, names)


def _share(values: list[float]) -> str:
    array = np.asarray(values, dtype=float)
    return f"{array.mean():.3f} ({array.std(ddof=1) / math.sqrt(array.size):.3f})"


def null_rows(checks: Checks, n_series: int) -> None:
    """The default gate when no cell type changes: the share of series with a call,
    which is the FDR then, with its Monte Carlo standard error, the share of cell
    types called and the rarest cell type's share of the calls; and the share of
    series with a call once the rarest cell type is left out of the same draws."""
    from cytepool.composition_dose_responses import composition_dose_response

    rare = list(LADDER_CELLS)[-1]
    kept = list(LADDER_CELLS)[:-1]
    any_parts, share_parts, without_parts = [], [], []
    for replicates in REPLICATES:
        rng = np.random.default_rng([SEED + 7, replicates])
        called, shares, rare_calls, calls, without = [], [], 0, 0, []
        for _ in range(n_series):
            case = drawn_cells(
                rng, replicates, LADDER_CELLS, {}, SPREADS["constant, high"]
            )
            result = composition_dose_response(case.cube(), case.design(), dose=axis())
            gate = result.table(name="gate")
            passes = np.asarray(gate["passes_gate"], dtype=bool)
            called.append(float(passes.any()))
            shares.append(float(passes.mean()))
            calls += int(np.count_nonzero(passes))
            rare_calls += int(np.count_nonzero(passes & (gate["cell_type"] == rare)))
            fewer = composition_dose_response(
                case.cube().select(groups=kept), case.design(), dose=axis()
            )
            without.append(float(fewer.table(name="gate")["passes_gate"].any()))
        any_parts.append(f"{replicates} replicates {_share(called)}")
        share_parts.append(
            f"{replicates} replicates {_share(shares)}, {rare_calls} of {calls} calls "
            f"on the rarest"
        )
        without_parts.append(f"{replicates} replicates {_share(without)}")
    checks.information(
        f"Null series, the ladder's 6 cell types and none changing, {n_series} series "
        "per design: share of series with a cell type called at 5% FDR by the default "
        "gate, the FDR when nothing changes (Monte Carlo standard error)",
        "the null",
        "; ".join(any_parts),
    )
    checks.information(
        "The same series: share of cell types called (Monte Carlo standard error), and "
        f"the calls on the rarest cell type, of {LADDER_CELLS[rare]:g} expected cells",
        "the null",
        "; ".join(share_parts),
    )
    checks.information(
        "The same series without the rarest cell type: share of series with a cell "
        "type called (Monte Carlo standard error)",
        "the null",
        "; ".join(without_parts),
    )


def _coverage(
    truth: str, spread: str, replicates: int, n_series: int, averaging: str | None
) -> dict[str, list[float]]:
    """For each series of a design: whether the dominant cell type's BMDL of a 20% fall
    lies at or below the true BMD, or for steps at or below each bracketing level, and
    whether the middle cell type, whose own cells do not change, gets a BMD of a 25%
    rise within the doses."""
    from cytepool.benchmark_responses import BenchmarkResponse
    from cytepool.composition_dose_responses import composition_dose_response

    bmr = BenchmarkResponse.absolute(FALL)
    rng = np.random.default_rng(
        [
            SEED + 8,
            replicates,
            list(SPREADS).index(spread),
            list(TRUTHS).index(truth),
            averaging is not None,
        ]
    )
    found: dict[str, list[float]] = {
        "low": [],
        "high": [],
        "rise": [],
        "right": [],
        "line": [],
    }
    options = {} if averaging is None else {"averaging": averaging, "rng": SEED + 9}
    for _ in range(n_series):
        case = drawn_cells(
            rng,
            replicates,
            COVERAGE_CELLS,
            {"dominant": TRUTHS[truth]},
            SPREADS[spread],
        )
        result = composition_dose_response(
            case.cube(), case.design(), dose=axis(), models="epa", bmr=bmr, **options
        )
        table = result.table(name="benchmark_doses")
        table = table.filter(table["bmr"] == bmr.label)
        row = table.filter(table["cell_type"] == "dominant")
        bmdl = float(row["bmdl"][0])
        right = row["direction"][0] == "down" and math.isfinite(bmdl)
        found["right"].append(float(right))
        low = HILL_BMD if truth == HILL else LADDER[2]
        found["low"].append(float(right and bmdl <= low))
        found["high"].append(float(right and bmdl <= LADDER[3]))
        found["line"].append(float(row["model"][0] == "linear"))
        middle = table.filter(table["cell_type"] == "middle")
        found["rise"].append(
            float(
                middle["direction"][0] == "up"
                and middle["bmd_status"][0] == "within the doses"
            )
        )
    return found


def coverage_rows(checks: Checks, n_series: int, n_averaged: int) -> None:
    """How often the BMDL of a 20% fall of the dominant cell type lies at or below the
    true BMD: for a Hill curve in dose, whose BMD is known, and for steps along log
    dose, whose BMD lies between the levels 0.3 and 1 ug/kg, so that a BMDL at or
    below 0.3 holds it and one above 1 misses it; the bootstrap BMDLs of averaged
    curves beside the best model's for the Hill curve. And how often a cell type whose
    own cells do not change gets a BMD of a 25% rise within the doses, as the dominant
    one falls."""
    runs = [
        (truth, spread, None, n_series) for truth in TRUTHS for spread in SPREADS
    ] + [(HILL, spread, "akaike", n_averaged) for spread in list(SPREADS)[:2]]
    for truth, spread, averaging, n in runs:
        held, beside = [], []
        for replicates in REPLICATES:
            found = _coverage(truth, spread, replicates, n, averaging)
            if truth == HILL:
                text = f"{_share(found['low'])} at or below the true BMD"
            else:
                text = (
                    f"{_share(found['low'])} at or below {LADDER[2]:g}, "
                    f"{_share(found['high'])} at or below {LADDER[3]:g}"
                )
            line = np.asarray(found["line"], dtype=bool)
            chosen = (
                ""
                if averaging is not None
                else f"; the straight line chosen in {line.mean():.0%}, holding it in "
                f"{int(np.count_nonzero(np.asarray(found['low'])[line]))} of "
                f"{int(np.count_nonzero(line))}"
            )
            held.append(
                f"{replicates} replicates: {text} ({np.mean(found['right']):.0%} with "
                f"a BMDL of a fall{chosen})"
            )
            beside.append(f"{replicates} replicates {_share(found['rise'])}")
        bounds = (
            "the best model's profile BMDLs"
            if averaging is None
            else "the averaged curves' bootstrap BMDLs, 1,000 resamples"
        )
        checks.information(
            f"{bounds} of a 20% fall of the dominant cell type (2,000 of 2,900 cells), "
            f"{truth}, spread between replicates {spread}, {n} series per design "
            "(Monte Carlo standard error)",
            "the expected ratio",
            "; ".join(held),
        )
        if averaging is None:
            checks.information(
                "A cell type of 600 cells whose own cells do not change, beside that "
                f"fall ({truth}, spread {spread}): share of series with a BMD of a 25% "
                "rise within the doses",
                "the expected cells",
                "; ".join(beside),
            )


# ---------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------


def write_fixtures(
    cases: dict[str, Case], speckle: dict[str, Any], reference: dict[str, Any]
) -> None:
    inputs_record = {
        name: {
            "n_cells": case.n_cells.tolist(),
            "cell_types": case.cell_types,
            "samples": case.samples,
            "formula": case.formula,
            "on_axis": case.on_axis,
            "loaded": None if case.loaded is None else case.loaded.tolist(),
        }
        for name, case in cases.items()
    }
    values = {
        name: plain(speckle_values(case, speckle))
        for name, case in cases.items()
        if case.loaded is None
    }
    jobs = {}
    for name in reference["jobs"]:
        job = json.loads(json.dumps(reference["jobs"][name]))
        for key in ("values", "doses_of_samples"):
            job.pop(key)
        jobs[name] = job
    records = {
        "speckle.json": {
            "inputs": inputs_record,
            "values": values,
            "versions": speckle["versions"],
        },
        "limma.json": {"jobs": jobs, "versions": reference["versions"]},
    }
    FIXTURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for file, record in records.items():
        (FIXTURE_DIRECTORY / file).write_text(
            json.dumps(record, separators=(",", ":")) + "\n"
        )
        print(f"wrote {file} to {FIXTURE_DIRECTORY}")


# ---------------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write-fixtures", action="store_true", help="write fixtures")
    parser.add_argument("--pybmds", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--null-series", type=int, default=NULL_SERIES, help="null series per design"
    )
    parser.add_argument(
        "--coverage-series",
        type=int,
        default=COVERAGE_SERIES,
        help="series per design of the BMDL rows",
    )
    parser.add_argument(
        "--averaged-series",
        type=int,
        default=AVERAGED_SERIES,
        help="series per design of the BMDL rows of averaged curves",
    )
    arguments = parser.parse_args()
    if arguments.pybmds is not None:
        pybmds_main(arguments.pybmds)
        return 0
    started = time.perf_counter()
    cases = inputs()
    speckle = run_r(SPECKLE_R, speckle_input(cases), "SPECKLE_RSCRIPT")
    from cytepool.benchmark_responses import BenchmarkResponse

    fall = BenchmarkResponse.absolute(FALL)
    results = {
        name: ours(
            case,
            **(
                {"models": "epa", "bmr": fall} if name in ("ladder", "recovery") else {}
            ),
        )
        for name, case in cases.items()
    }
    results["many_trend"] = ours(cases["many"], trend=True)
    series = flag_series(depleted=True)
    null_series = flag_series(depleted=False)
    flags = {
        item["key"]: {
            "bmd": np.asarray(item["table"]["bmd"], dtype=float),
            "passes_gate": item["passes_gate"],
            "direction": item["direction"],
            "bmdl": item["bmdl"],
        }
        for item in series + null_series
    }
    reference = run_r(DOSE_R, dose_input(cases, speckle, flags), "RSCRIPT")
    bmds = run_pybmds(pybmds_tasks(reference, results))
    print(
        f"references finished after {time.perf_counter() - started:.0f} s", flush=True
    )
    print(
        "Reference: "
        + ", ".join(f"{k} {v}" for k, v in speckle["versions"].items())
        + "; "
        + ", ".join(f"{k} {v}" for k, v in reference["versions"].items())
        + "; "
        + ", ".join(f"{k} {v}" for k, v in bmds["versions"].items())
    )
    checks = Checks()
    compare_values(checks, cases, results, speckle)
    for name, case in cases.items():
        compare_job(checks, name, case, results[name], reference["jobs"][name])
    compare_job(
        checks,
        "many_trend",
        cases["many"],
        results["many_trend"],
        reference["jobs"]["many_trend"],
    )
    compare_edger(checks, results["recovery"], reference)
    compare_pybmds(checks, results, bmds)
    compare_line_bounds(checks, results, reference)
    profile_rows(checks, results, reference, bmds)
    compare_drc(checks, cases, reference)
    compare_flags(checks, series + null_series, reference)
    flag_rows(checks, series)
    null_flag_rows(checks, null_series)
    print(
        f"comparisons finished after {time.perf_counter() - started:.0f} s", flush=True
    )
    null_rows(checks, arguments.null_series)
    coverage_rows(checks, arguments.coverage_series, arguments.averaged_series)
    rows, failures = checks.table()
    print("| check | reference | value | tolerance | result |")
    print("| --- | --- | --- | --- | --- |")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    for line in checks.mismatches:
        print(f"differs: {line}")
    if arguments.write_fixtures:
        if failures:
            print("not writing fixtures: some checks failed")
        else:
            write_fixtures(cases, speckle, reference)
    print(
        f"{len(rows)} checks, {failures} failed; {time.perf_counter() - started:.0f} s"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
