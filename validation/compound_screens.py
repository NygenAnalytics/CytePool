"""Check dose_response's compound screens (``by`` with ``shared_vehicle``) against
limma, R's lm.wfit and DoseFinding, the active compounds of compound_summary against
Simes and p.adjust in R, and the error rates of both on null screens.

Screens drawn by the count model of ``simulate_dose_series`` from fixed seeds
(20262201 onward), in the layout of the sci-Plex screen (Srivatsan et al. 2020) at a
small scale: ``screen``, two cell lines whose wells hold one line each, 12 culture
plates of 2 vehicle wells per line, 24 compounds at 0.01 to 10 uM x 2 wells, the two
wells of a compound and dose on two plates (a rep1 and a rep2 plate), plate effects
of SD 0.2 log2 per gene, 400 genes, 6 compounds with Hill responses in 40 genes each,
one compound that kills the cells of its top dose so that min_cells drops both wells,
and in the second line a plate whose vehicle wells are dropped, whose effect the
treated wells on it give; ``single_wells``, the layout of a few Tahoe-100M plates, each
drug's doses on plates of their own, single wells but for the replicated top dose, two
drugs of single wells only, which are descriptive.

R sees the counts, cells, sample table and settings, and nothing CytePool computed. It
keeps each line's wells of 10 cells or more and some counts, builds the dense model of
``model.matrix(~ plate)`` and an indicator of each compound's treated dose that keeps a
well, names the indicators that cannot be compared with the vehicle with limma's
``nonEstimable`` with each placed last, keeps the columns of R's ``qr()`` pivot, places
the knots on all wells' doses, and builds each compound's contrasts on its dose groups'
means weighted by their wells, the shared vehicle's included. edgeR's
``filterByExpr`` and ``calcNormFactors``, then ``voom(adaptive.span = TRUE)`` and each
gene's ``lm.wfit`` (limma-voom, with the exact standard errors and F-statistics that
CytePool's default computes) or ``cpm(log = TRUE, prior.count = 3)`` and ``lmFit``
(limma-trend); ``contrasts.fit``, ``eBayes``, ``topTable`` and ``classifyTestsF``;
``p.adjust`` within each compound and line; the gate of a screen, ``treat(fc = 1.5)``
of each dose on the exact standard errors, the smallest p-value of a gene's doses
times the doses and ``p.adjust`` within the compound; each compound's p-value that at
least two genes pass, Simes's combination of all but its smallest gate p-value, by
hand, and ``p.adjust`` across a line's compounds; and DoseFinding's
``optContr(w = n)`` and ``glht(parm())`` for the MCP step on three compounds. The swept
fit itself, given R's voom values and weights, is checked against each gene's
``lm.wfit`` on the dense design.

Calibration on simulated screens at sci-Plex's size, CytePool alone: 16 plates of 2
vehicle wells, 188 compounds x 4 doses x 2 wells, 300 genes, plate effects of SD 0.2
log2, under ``~ plate``, the genes filtered within plates
(``expression_filter={"sample_groups": "plate"}``) and the default gate of a screen, a
1.5-fold change. In 1,300 screens of no response, (a) the share of compounds whose
p-value of two genes is at most 5%, with its one-sided 95% bound over screens, since a
screen's compounds share a vehicle, and (b) the share of screens with an active
compound, which under the null is the false discovery rate of the active calls; in
400 screens in which 30 of the 188 compounds respond, (c) the share of active calls
that are null compounds, the power, and the share of false genes among the gate calls
of the compounds called active. Rows (a) to (c) are judged as the dose-response
chapter judges a default, a one-sided 95% bound at most 6%. Information: the same
null screens called active for one gene, by each compound's Simes p-value, which reads
the far tail of one gene's p-values; 300 null screens gated by the spline test, and
300 filtered by the design's filter; 120 null screens of 2,000 genes; the mixed
screens without the plate term (``~ 1``); 300 null screens in which a third of the
compounds have wells of extra spread (SD 0.3 log2 per well and gene), which the one
residual variance per gene that the compounds share does not hold; and the null
p-values of the spline test, pooled on a fixed grid: their Kolmogorov-Smirnov distance
from uniform at the grid's edges, the shares at or below 0.05 and 0.01, and the
shares at or below 1e-3 and 1e-4 against their nominal rates.

Tiers: exact (1e-10) for limma, lm.wfit, the gate's TREAT p-values and the p-values of
two genes; identical for wells, estimable groups, degrees of freedom, statuses, gate
calls and active calls;
calibrated for the MCP step's p-values, within the integer-df bracket of glht's and its
Monte Carlo error; the null rows as stated. Statistics are compared as their difference
over max(|reference|, 1), p-values as their difference over p max(1, |log p|).

Requirements:
    Python 3.13 with numpy and numba, run from the repository root.
    R 4.4 with limma, edgeR, Hmisc, DoseFinding, multcomp and jsonlite (``RSCRIPT``,
    ``/ref/r-dose/bin/Rscript`` on the reference harness), an Rscript executable that
    defaults to ``Rscript``.

Usage:
    PYTHONPATH=. python validation/compound_screens.py
    PYTHONPATH=. python validation/compound_screens.py --write-fixtures
    PYTHONPATH=. python validation/compound_screens.py --benchmark
"""

import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cytepool.cube import Cube
from cytepool.design import Design
from cytepool.differential_expression import limma_trend, limma_voom
from cytepool.dose_axes import DoseAxis
from cytepool.dose_responses import _dose_group_model, dose_response
from cytepool.simulated_dose_series import _pseudobulk_counts
from cytepool.stats._swept_least_squares import group_covariance, swept_fit
from cytepool.stats.linear_models import fit_linear_model

FIXTURE_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "tests" / "data" / "compound_screens"
)
EXACT = 1e-10
MIN_CELLS = 10
FDR = 0.05
SEED = 20262201
AXIS = DoseAxis("dose", unit="uM", metric="nominal")
DOSES = (0.01, 0.1, 1.0, 10.0)
TAHOE_DOSES = (0.05, 0.5, 5.0)
TESTS = ("spline", "nonlinearity", "linear_trend", "average_change", "dose_groups")
ONE_CONTRAST = ("linear_trend", "average_change")
VEHICLE = "vehicle"
# The default gate of a screen, a fold change that each dose's TREAT tests.
SCREEN_FOLD_CHANGE = 1.5
# The null study, at sci-Plex's size: screens, plates, compounds, genes.
NULL_SCREENS, MIXED_SCREENS, OTHER_SCREENS = 1300, 400, 300
NULL_PLATES, NULL_COMPOUNDS, NULL_GENES = 16, 188, 300
WIDE_GENES, WIDE_SCREENS = 2000, 120
RESPONDING, SPREAD = 30, 60
# The filter within plates, which runs on sci-Plex's A549 wells.
PLATE_FILTER = {"sample_groups": "plate"}
RULE_RATE, RULE_BOUND = 0.05, 0.06
# The edges at which each screen's null p-values are counted, finer below 0.01.
P_EDGES = np.unique(
    np.concatenate([[0.0], np.geomspace(1e-6, 1e-2, 101), np.linspace(1e-2, 1.0, 991)])
)
SPLINE_DF = 2
# The smallest p-value glht resolves: it computes one minus a probability.
GLHT_FLOOR = 1e-14

HELPERS = r"""
quiet <- function(expr) suppressWarnings(suppressMessages(expr))
position_of <- function(axis) function(d) {
  out <- rep(NA_real_, length(d)); t <- d > 0
  out[t] <- if (axis$scale == "log10") log10(d[t]) else d[t]
  out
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
least_squares <- function(Z, n) solve(crossprod(Z, Z * n), t(Z * n))
average_change_row <- function(position, compared) {
  u <- position(compared[-1]); g <- diff(u)
  matrix((c(g, 0) + c(0, g)) / 2 / (u[length(u)] - u[1]), nrow = 1)
}
# Each test's rows on the treated doses of one compound, from its doses and wells.
test_rows <- function(tests, compared, n, ns_at, rcs_at, line_at, position) {
  treated <- function(dd) as.numeric(dd > 0)
  rows <- list()
  A <- least_squares(cbind(1, treated(compared), ns_at(compared)), n)
  if ("spline" %in% tests) rows$spline <- A[-1, -1, drop = FALSE]
  if ("nonlinearity" %in% tests) {
    Ar <- least_squares(cbind(1, treated(compared), rcs_at(compared)), n)
    rows$nonlinearity <- Ar[-seq_len(3), -1, drop = FALSE]
  }
  if ("linear_trend" %in% tests) {
    A1 <- least_squares(cbind(1, treated(compared), line_at(compared)), n)
    rows$linear_trend <- A1[nrow(A1), -1, drop = FALSE]
  }
  if ("average_change" %in% tests) rows$average_change <- average_change_row(position, compared)
  if ("dose_groups" %in% tests) rows$dose_groups <- diag(length(compared) - 1)
  rows
}
# The dense model of a line's wells: the plates and an indicator of each compound's
# treated dose that keeps a well; which indicators are estimable when placed last.
screen_model <- function(d, plates, compounds) {
  P <- model.matrix(~ plate, transform(d, plate = factor(plate, levels = plates)))
  cells <- list(); X <- P
  for (s in compounds) for (dose in sort(unique(d$dose[d$compound == s & d$dose > 0]))) {
    cells[[length(cells) + 1]] <- list(compound = s, dose = dose)
    X <- cbind(X, as.numeric(d$compound == s & d$dose == dose))
    colnames(X)[ncol(X)] <- paste0("cell_", length(cells))
  }
  base <- ncol(P)
  estimable <- sapply(seq_along(cells), function(j) {
    col <- base + j
    Y <- cbind(X[, -col, drop = FALSE], X[, col, drop = FALSE])
    !(colnames(X)[col] %in% nonEstimable(Y))
  })
  q <- qr(X)
  list(X = X, cells = cells, base = base, estimable = estimable, rank = q$rank,
       kept = sort(q$pivot[seq_len(q$rank)]))
}
"""

LIMMA = r"""
suppressPackageStartupMessages({
  library(limma); library(edgeR); library(splines); library(Hmisc)
  library(DoseFinding); library(multcomp); library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = TRUE)
HELPERS
pvalue <- function(f, df1, df2) pf(f, df1, df2, lower.tail = FALSE)
pairs_of <- function(x) {
  if (!length(x)) return(NULL)
  if (is.matrix(x)) return(x)
  matrix(unlist(x), ncol = 2, byrow = TRUE)
}
models_of <- function(shapes, doses) {
  a <- list(doses = doses)
  if (length(shapes$emax)) a$emax <- shapes$emax
  if (length(shapes$sigmoid_emax)) a$sigEmax <- pairs_of(shapes$sigmoid_emax)
  if (length(shapes$exponential)) a$exponential <- shapes$exponential
  if (length(shapes$beta)) {
    a$betaMod <- pairs_of(shapes$beta); a$addArgs <- list(scal = shapes$beta_scale)
  }
  do.call(Mods, a)
}
out <- list(versions = as.list(c(R = as.character(getRversion()), sapply(
  c("limma", "edgeR", "Hmisc", "DoseFinding", "multcomp"),
  function(p) as.character(packageVersion(p))))))
for (name in names(input$jobs)) {
  job <- input$jobs[[name]]
  case <- input$cases[[job$case]]
  data <- as.data.frame(case$samples, stringsAsFactors = FALSE)
  axis <- case$axis
  position <- position_of(axis)
  x <- position(data$dose); xs <- x[!is.na(x)]
  knots <- c(min(xs), attr(ns(unique(xs), df = case$df), "knots"), max(xs))
  ns_at <- columns_of(position, knots, "ns"); rcs_at <- columns_of(position, knots, "rcs")
  line_at <- columns_of(position, knots[c(1, length(knots))], "line")
  plates <- sort(unique(data$plate))
  compounds <- sort(unique(data$compound[data$compound != case$vehicle]))
  voomed <- job$analysis == "voom"
  result <- list(knots = knots, compounds = compounds)
  for (ct in names(case$cell_types)) {
    y <- case$cell_types[[ct]]$counts; cells <- case$cell_types[[ct]]$n_cells
    used <- cells >= input$min_cells & colSums(y) > 0
    d <- data[used, , drop = FALSE]; yy <- y[, used, drop = FALSE]
    m <- screen_model(d, plates[plates %in% d$plate], compounds)
    X <- m$X[, m$kept, drop = FALSE]
    n_vehicle <- sum(d$compound == case$vehicle)
    # Each compound's status by the check's rules: refused without an estimable
    # dose group, descriptive without one of two wells or residual df, else
    # inferential.
    status <- sapply(compounds, function(s) {
      mine <- which(sapply(m$cells, `[[`, "compound") == s)
      ok <- mine[m$estimable[mine]]
      wells <- sapply(m$cells[ok], function(cl) sum(d$compound == s & d$dose == cl$dose))
      if (!length(ok) || n_vehicle == 0) "refused"
      else if (!any(wells >= 2) || nrow(X) == m$rank) "descriptive"
      else "inferential"
    })
    res <- list(samples = d$sample_id, rank = m$rank, df_residual = nrow(X) - m$rank,
                status = as.list(status),
                cells = lapply(seq_along(m$cells), function(j)
                  list(compound = m$cells[[j]]$compound, dose = m$cells[[j]]$dose,
                       estimable = m$estimable[j])),
                compounds = list())
    if (!any(status == "inferential")) { result$cell_types[[ct]] <- res; next }
    dge <- DGEList(yy); keep <- filterByExpr(dge, design = X)
    dge <- dge[keep, , keep.lib.sizes = FALSE]; dge <- calcNormFactors(dge)
    if (voomed) {
      v <- voom(dge, X, adaptive.span = TRUE); E <- v$E; W <- v$weights; fit <- lmFit(v, X)
    } else {
      E <- cpm(dge, log = TRUE, prior.count = 3); W <- NULL; fit <- lmFit(E, X)
    }
    res$genes <- which(keep)
    kept_index <- match(seq_len(ncol(m$X)), m$kept)
    # Every inferential compound's contrasts on the kept columns.
    L <- NULL; owner <- character(0); who <- character(0); series <- list()
    for (s in compounds[status == "inferential"]) {
      mine <- which(sapply(m$cells, `[[`, "compound") == s)
      ok <- mine[m$estimable[mine]]
      compared <- c(0, sapply(m$cells[ok], `[[`, "dose"))
      n <- c(n_vehicle, sapply(compared[-1], function(k) sum(d$compound == s & d$dose == k)))
      rows <- c(test_rows(case$tests, compared, n, ns_at, rcs_at, line_at, position),
                list(each_dose = diag(length(ok))))
      for (test in names(rows)) {
        P <- matrix(0, ncol(X), nrow(rows[[test]]))
        P[kept_index[m$base + ok], ] <- t(rows[[test]])
        L <- cbind(L, P); owner <- c(owner, rep(test, ncol(P))); who <- c(who, rep(s, ncol(P)))
      }
      series[[s]] <- list(compared = compared, n = n, cols = kept_index[m$base + ok])
    }
    # eBayes of each compound's contrasts: the posterior variances depend on the fit
    # alone, and one eBayes of every compound's contrasts at once crashes in its
    # F-test of them all.
    eb_of <- lapply(setNames(names(series), names(series)), function(s)
      eBayes(contrasts.fit(fit, L[, who == s, drop = FALSE]), trend = !voomed))
    eb <- eb_of[[1]]
    df2 <- eb$df.residual + eb$df.prior; s2 <- eb$s2.post
    exact_fits <- if (voomed) lapply(seq_len(nrow(E)), function(g) {
      f <- lm.wfit(X, E[g, ], W[g, ])
      list(beta = f$coefficients, V = chol2inv(qr.R(f$qr)), pivot = f$qr$pivot,
           sigma = sqrt(sum(f$weights * f$residuals^2) / f$df.residual))
    }) else NULL
    if (voomed) stopifnot(all(sapply(exact_fits, function(e) identical(e$pivot, seq_len(ncol(X))))))
    exact_f <- function(Lt, s2g) sapply(seq_along(exact_fits), function(g) {
      e <- exact_fits[[g]]; est <- crossprod(Lt, e$beta)
      drop(crossprod(est, solve(crossprod(Lt, e$V %*% Lt), est))) / ncol(Lt) / s2g[g]
    })
    exact_se <- function(Lt) do.call(rbind, lapply(seq_along(exact_fits), function(g) {
      e <- exact_fits[[g]]; sqrt(diag(crossprod(Lt, e$V %*% Lt)) * s2[g])
    }))
    exact_unscaled <- function(Lt) do.call(rbind, lapply(exact_fits, function(e)
      sqrt(diag(crossprod(Lt, e$V %*% Lt)))))
    one_test <- function(eb, cols, Lt, single) {
      if (single) {
        top <- topTable(eb, coef = cols, sort.by = "none", number = Inf)
        r <- list(logFC = top$logFC, t = top$t, p = top$P.Value, adj = top$adj.P.Val)
        if (voomed) {
          se <- drop(exact_se(Lt)); r$t <- top$logFC / se
          r$p <- 2 * pt(abs(r$t), eb$df.total, lower.tail = FALSE)
          r$adj <- p.adjust(r$p, "BH")
        }
      } else {
        fs <- classifyTestsF(eb[, cols], fstat.only = TRUE)
        df1 <- attr(fs, "df1"); fs <- as.numeric(fs)
        if (voomed) fs <- exact_f(Lt, s2)
        p <- pvalue(fs, df1, df2)
        r <- list(F = fs, df1 = df1, df2 = df2 + 0 * fs, p = p, adj = p.adjust(p, "BH"))
      }
      r
    }
    for (s in names(series)) {
      e <- list(compared = series[[s]]$compared, n = series[[s]]$n, tests = list())
      mine <- which(who == s); ebs <- eb_of[[s]]
      for (test in case$tests) {
        cols <- which(owner[mine] == test)
        e$tests[[test]] <- one_test(ebs, cols, L[, mine[cols], drop = FALSE],
                                    test %in% c("linear_trend", "average_change"))
      }
      cols <- which(owner[mine] == "each_dose")
      tops <- lapply(cols, function(j) topTable(ebs, coef = j, sort.by = "none", number = Inf))
      column <- function(tables, nm) do.call(cbind, lapply(tables, `[[`, nm))
      e$each_dose <- list(logFC = column(tops, "logFC"), t = column(tops, "t"),
                          p = column(tops, "P.Value"), adj = column(tops, "adj.P.Val"))
      if (voomed) {
        se <- exact_se(L[, mine[cols], drop = FALSE]); tt <- e$each_dose$logFC / se
        pe <- 2 * pt(abs(tt), eb$df.total, lower.tail = FALSE)
        e$each_dose$t <- tt; e$each_dose$p <- pe
        e$each_dose$adj <- matrix(apply(pe, 2, p.adjust, method = "BH"), nrow = nrow(pe))
      }
      # The gate of a screen: each dose's TREAT beyond the fold change, on the exact
      # standard errors under voom, the smallest p-value of a gene's doses times
      # the doses, and BH within the compound at the FDR. The compound's p-value
      # that at least two genes pass: Simes's of all but the smallest.
      Le <- L[, mine[cols], drop = FALSE]
      cf <- contrasts.fit(fit, Le)
      if (voomed) cf$stdev.unscaled <- exact_unscaled(Le)
      tr <- treat(cf, fc = input$fold_change, trend = !voomed)
      gp <- pmin(1, ncol(Le) * apply(tr$p.value, 1, min)); ga <- p.adjust(gp, "BH")
      o <- sort(gp[!is.na(gp)]); k <- length(o)
      two <- if (k >= 2) min((k - 1) * o[-1] / seq_len(k - 1)) else NA
      e$gate <- list(p = gp, calls = ga <= input$fdr, conjunction = two)
      res$compounds[[s]] <- e
    }
    two <- sapply(res$compounds, function(e) e$gate$conjunction)
    res$active <- list(compounds = names(two), adjusted = p.adjust(two, "BH"))
    if (voomed) {
      # The swept fit's reference, each gene's lm.wfit on the dense design.
      first <- names(series)[1]; cols <- series[[first]]$cols
      res$swept <- list(
        X = X, E = E, W = W, base = sum(m$kept <= m$base),
        beta = t(sapply(exact_fits, `[[`, "beta")),
        sigma = sapply(exact_fits, `[[`, "sigma"),
        df = nrow(X) - ncol(X),
        block = lapply(exact_fits[seq_len(min(20, length(exact_fits)))], function(e)
          e$V[cols, cols]),
        block_columns = cols)
      # The MCP step of the first three compounds: optContr's contrasts and the
      # t-statistics of glht on each gene's dose-group estimates and covariance; the
      # p-values of some genes at the integer df around each gene's own.
      res$mcp <- lapply(names(series)[seq_len(min(3, length(series)))], function(s) {
        compared <- series[[s]]$compared; cols <- series[[s]]$cols
        mods <- models_of(case$shapes, compared)
        C <- unclass(optContr(mods, w = series[[s]]$n)$contMat)[-1, , drop = FALSE]
        C <- sweep(C, 2, sqrt(colSums(C^2)), "/")
        t <- t(sapply(seq_along(exact_fits), function(g) {
          e <- exact_fits[[g]]
          gl <- glht(parm(e$beta[cols], e$V[cols, cols] * s2[g]), linfct = t(C))
          as.numeric(coef(gl) / sqrt(diag(vcov(gl))))
        }))
        bracket <- lapply(seq_len(min(5, length(exact_fits))), function(g) {
          e <- exact_fits[[g]]; dfg <- eb$df.total[g]
          sapply(c(floor(dfg), ceiling(dfg)), function(df) {
            set.seed(g)
            sm <- summary(glht(parm(e$beta[cols], e$V[cols, cols] * s2[g], df = df),
                               linfct = t(C)))
            c(min(sm$test$pvalues), attr(sm$test$pvalues, "error"))
          })
        })
        list(compound = s, contrasts = C, t = t, bracket = bracket)
      })
    }
    result$cell_types[[ct]] <- res
  }
  out$jobs[[name]] <- result
}
write_json(out, args[[2]], digits = NA, matrix = "rowmajor", auto_unbox = TRUE)
"""


@dataclass
class Case:
    name: str
    cube: Cube
    design: Design
    tests: tuple[str, ...]


@dataclass
class Checks:
    rows: list[tuple[str, ...]] = field(default_factory=list)
    failures: int = 0

    def add(
        self, check: str, reference: str, tier: str, value: float, bound: float
    ) -> None:
        ok = bool(value <= bound)
        self.failures += not ok
        self.rows.append(
            (
                check,
                reference,
                tier,
                f"{value:.2e}",
                f"{bound:.0e}",
                "pass" if ok else "FAIL",
            )
        )

    def same(self, check: str, reference: str, equal: bool, detail: str = "") -> None:
        self.failures += not equal
        self.rows.append(
            (
                check,
                reference,
                "identical",
                detail or ("yes" if equal else "no"),
                "",
                "pass" if equal else "FAIL",
            )
        )

    def information(self, check: str, reference: str, value: str) -> None:
        self.rows.append((check, reference, "information", value, "", ""))


def scaled(ours: Any, reference: Any) -> float:
    a = np.asarray(ours, dtype=np.float64).ravel()
    b = np.asarray(reference, dtype=np.float64).ravel()
    if a.shape != b.shape:
        return float("inf")
    both = np.isnan(a) & np.isnan(b)
    if np.any(np.isnan(a) != np.isnan(b)):
        return float("inf")
    a, b = a[~both], b[~both]
    if not a.size:
        return 0.0
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1.0)))


def p_scaled(ours: Any, reference: Any) -> float:
    a = np.asarray(ours, dtype=np.float64).ravel()
    b = np.asarray(reference, dtype=np.float64).ravel()
    if a.shape != b.shape or np.any(np.isnan(a) != np.isnan(b)):
        return float("inf")
    keep = ~np.isnan(a)
    a, b = a[keep], b[keep]
    if not a.size:
        return 0.0
    with np.errstate(divide="ignore"):
        scale = b * np.maximum(1.0, np.abs(np.log(np.maximum(b, 1e-300))))
    scale = np.where(b > 0, scale, 1.0)
    return float(np.max(np.abs(a - b) / scale))


# The screens.


def _generators(seed: int) -> dict[str, np.random.Generator]:
    root = np.random.SeedSequence(seed)
    cells, depth, counts, layout = root.spawn(4)
    return {
        "cells": np.random.default_rng(cells),
        "depth": np.random.default_rng(depth),
        "counts": np.random.default_rng(counts),
        "layout": np.random.default_rng(layout),
    }


def sciplex_layout(
    rng: np.random.Generator, n_plates: int, n_compounds: int, vehicle_wells: int = 2
) -> list[tuple[str, float, int]]:
    """The wells of one line: (compound, dose, plate). Each plate holds vehicle
    wells; each compound's dose has a rep1 well on the first half of the plates and a
    rep2 well on the second, two doses of a replicate sharing a plate, so that each
    compound sits on four plates and no dose group on one."""
    wells = []
    half = n_plates // 2
    for plate in range(n_plates):
        wells += [(VEHICLE, 0.0, plate)] * vehicle_wells
    for c in range(n_compounds):
        first = rng.integers(0, half, size=2)
        second = half + rng.integers(0, half, size=2)
        for k, dose in enumerate(DOSES):
            wells.append((f"C{c:02d}", dose, int(first[k // 2])))
            wells.append((f"C{c:02d}", dose, int(second[(k + 1) % 2])))
    return wells


def tahoe_layout(
    n_drugs: int, replicated: int | None = None
) -> list[tuple[str, float, int]]:
    """The wells of Tahoe-100M's layout: each dose of every drug on a plate of its
    own, a fourth plate repeating the top dose of the first ``replicated`` drugs
    (all by default), and two vehicle wells per plate."""
    wells: list[tuple[str, float, int]] = []
    for plate in range(4):
        wells += [(VEHICLE, 0.0, plate)] * 2
    for c in range(n_drugs):
        name = f"C{c:02d}"
        wells += [(name, dose, k) for k, dose in enumerate(TAHOE_DOSES)]
        if replicated is None or c < replicated:
            wells.append((name, TAHOE_DOSES[-1], 3))
    return wells


def hill(dose: np.ndarray, ec50: float, top: float, slope: float = 1.5) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.where(
            dose > 0, top / (1.0 + (ec50 / np.maximum(dose, 1e-300)) ** slope), 0.0
        )


def draw_line(
    draws: dict[str, np.random.Generator],
    wells: list[tuple[str, float, int]],
    n_genes: int,
    responders: dict[str, tuple[np.ndarray, float, float]],
    killer: str | None,
    plate_sd: float,
    base: np.ndarray,
    well_sd: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The counts and cells of one line's wells: plate effects, Hill responses of
    some compounds in some genes, a compound that kills the cells of its top doses,
    and wells of extra spread for some compounds."""
    rng = draws["layout"]
    plates = int(max(w[2] for w in wells)) + 1
    plate_effect = rng.normal(0.0, plate_sd, size=(plates, n_genes))
    dose = np.array([w[1] for w in wells])
    changes = plate_effect[[w[2] for w in wells]]
    for compound, (genes, ec50, top) in responders.items():
        rows = np.array([w[0] == compound for w in wells])
        changes[np.ix_(rows, genes)] += hill(dose[rows], ec50, top)[:, None]
    if well_sd:
        for compound, sd in well_sd.items():
            rows = np.flatnonzero([w[0] == compound for w in wells])
            changes[rows] += rng.normal(0.0, sd, size=(rows.size, n_genes))
    expected = np.full(len(wells), 100.0)
    if killer is not None:
        rows = np.array([w[0] == killer for w in wells])
        expected[rows] *= 1.0 / (1.0 + (dose[rows] / 0.5) ** 2)
    counts, cells = _pseudobulk_counts(draws, expected, base, changes, "the counts")
    return counts, cells


def screen_cube(
    lines: dict[str, list[tuple[str, float, int]]],
    drawn: dict[str, tuple[np.ndarray, np.ndarray]],
    n_genes: int,
) -> Cube:
    """A cube of every line's wells, each well holding cells of its own line."""
    names = list(lines)
    n = sum(len(w) for w in lines.values())
    counts = np.zeros((len(names), n, n_genes), dtype=np.int64)
    cells = np.zeros((n, len(names)), dtype=np.int64)
    samples: dict[str, list[Any]] = {
        "sample_id": [],
        "compound": [],
        "dose": [],
        "plate": [],
        "line": [],
    }
    start = 0
    for g, line in enumerate(names):
        wells = lines[line]
        stop = start + len(wells)
        counts[g, start:stop] = drawn[line][0]
        cells[start:stop, g] = drawn[line][1]
        samples["sample_id"] += [f"{line}_w{i:03d}" for i in range(len(wells))]
        samples["compound"] += [w[0] for w in wells]
        samples["dose"] += [w[1] for w in wells]
        samples["plate"] += [f"P{w[2]:02d}" for w in wells]
        samples["line"] += [line] * len(wells)
        start = stop
    return Cube(
        {"counts": counts},
        samples={**samples, "dose": np.array(samples["dose"])},
        groups={"group_id": names},
        features={"feature_id": [f"g{j:03d}" for j in range(n_genes)]},
        n_cells=cells,
    )


def screen_case() -> Case:
    """Two lines of 12 plates and 24 compounds; Hill responses of six compounds, a
    compound that kills its top dose's cells, and in line B a plate whose vehicle
    wells are dropped."""
    n_genes = 400
    draws = _generators(SEED)
    rng = draws["layout"]
    base = np.exp(rng.normal(-1.0, 1.5, size=n_genes))
    responders = {
        f"C{c:02d}": (rng.choice(n_genes, 40, replace=False), float(ec50), float(top))
        for c, ec50, top in zip(
            range(6),
            (0.03, 0.1, 0.3, 1.0, 3.0, 0.3),
            (1.5, -1.5, 1.2, -1.2, 2.0, 1.0),
            strict=True,
        )
    }
    lines, drawn = {}, {}
    for line in ("A", "B"):
        wells = sciplex_layout(rng, 12, 24)
        counts, cells = draw_line(draws, wells, n_genes, responders, "C23", 0.2, base)
        if line == "B":
            # The vehicle wells of plate 11 lost their cells, and so their counts.
            lost = [i for i, w in enumerate(wells) if w[0] == VEHICLE and w[2] == 11]
            cells[lost], counts[lost] = 0, 0
        lines[line], drawn[line] = wells, (counts, cells)
    cube = screen_cube(lines, drawn, n_genes)
    return Case("screen", cube, Design(cube.samples, "~ plate"), TESTS)


def single_wells_case() -> Case:
    """Tahoe's layout at a small scale: each dose on plates of its own, single wells
    but for the top dose's two plates, and two drugs of single wells only."""
    n_genes = 300
    draws = _generators(SEED + 1)
    rng = draws["layout"]
    base = np.exp(rng.normal(-1.0, 1.5, size=n_genes))
    # Two drugs of single wells only.
    wells = tahoe_layout(20, replicated=18)
    responders = {"C00": (rng.choice(n_genes, 30, replace=False), 0.5, 1.5)}
    counts, cells = draw_line(draws, wells, n_genes, responders, None, 0.2, base)
    cube = screen_cube({"T": wells}, {"T": (counts, cells)}, n_genes)
    return Case("single_wells", cube, Design(cube.samples, "~ plate"), TESTS)


def ours(case: Case, analysis: str, extra: dict[str, Any] | None = None) -> Any:
    return dose_response(
        case.cube,
        case.design,
        dose=AXIS,
        by="compound",
        shared_vehicle=VEHICLE,
        tests=list(case.tests) + (["mcp"] if analysis == "voom" else []),
        analysis=limma_voom if analysis == "voom" else limma_trend,
        spline_df=SPLINE_DF,
        min_cells=MIN_CELLS,
        rng=SEED,
        **(extra or {}),
    )


def r_case(case: Case, result: Any) -> dict[str, Any]:
    samples = case.cube.samples
    cell_types = {}
    for g, line in enumerate(case.cube.groups["group_id"].tolist()):
        cell_types[line] = {
            "counts": np.asarray(case.cube.layer("counts", g)).T.tolist(),
            "n_cells": np.asarray(case.cube.n_cells)[:, g].tolist(),
        }
    return {
        "samples": {
            name: np.asarray(samples[name]).tolist()
            for name in ("sample_id", "compound", "dose", "plate")
        },
        "axis": AXIS.to_dict(),
        "df": SPLINE_DF,
        "tests": list(case.tests),
        "vehicle": VEHICLE,
        "cell_types": cell_types,
        "shapes": result.candidates.to_dict() if result.candidates is not None else {},
    }


def run_r(payload: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "input.json").write_text(json.dumps(payload))
        (root / "program.R").write_text(LIMMA.replace("HELPERS", HELPERS))
        command = [
            os.environ.get("RSCRIPT", "Rscript"),
            "--vanilla",
            str(root / "program.R"),
            str(root / "input.json"),
            str(root / "output.json"),
        ]
        subprocess.run(command, check=True)
        found: dict[str, Any] = json.loads((root / "output.json").read_text())
        return found


def vector(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array.reshape(-1) if array.ndim else array.reshape(1)


# The comparisons.

LIMMA_REFERENCE = "limma voom, lm.wfit, eBayes"
TREND_REFERENCE = "limma lmFit, contrasts.fit, eBayes(trend), classifyTestsF"


def compare_check(
    checks: Checks, case: Case, result: Any, theirs: dict[str, Any]
) -> None:
    report = result.design_report
    for line, found in theirs["cell_types"].items():
        rows = report.samples.filter(group_id=line)
        used = rows["sample_id"][np.asarray(rows["used"], dtype=bool)].tolist()
        doses = report.doses.filter(group_id=line)
        ours_estimable = {
            (s, float(d)): bool(e)
            for s, d, n, e in zip(
                doses["series"].tolist(),
                doses["dose"].tolist(),
                doses["n_samples_used"].tolist(),
                doses["estimable"].tolist(),
                strict=True,
            )
            if d > 0 and n > 0
        }
        theirs_estimable = {
            (cell["compound"], float(cell["dose"])): bool(cell["estimable"])
            for cell in found["cells"]
        }
        summary = report.summary.filter(group_id=line)
        statuses = dict(
            zip(summary["series"].tolist(), summary["status"].tolist(), strict=True)
        )
        df = float(summary["df_residual"][0])
        checks.same(
            f"{case.name} {line}: wells used, estimable dose groups, df, statuses",
            "R qr(), limma nonEstimable",
            sorted(used) == sorted(vector_strings(found["samples"]))
            and ours_estimable == theirs_estimable
            and df == float(found["df_residual"])
            and statuses == found["status"],
            f"{len(used)} wells, {sum(theirs_estimable.values())} of {len(theirs_estimable)} estimable, df {df:g}",
        )


def vector_strings(values: Any) -> list[str]:
    return [values] if isinstance(values, str) else list(values)


def compare_tests(
    checks: Checks, case: Case, result: Any, theirs: dict[str, Any], analysis: str
) -> None:
    reference = LIMMA_REFERENCE if analysis == "voom" else TREND_REFERENCE
    worst = {"estimate": 0.0, "statistic": 0.0, "p": 0.0, "adjusted": 0.0}
    worst_gate = 0.0
    calls_same = True
    for line, found in theirs["cell_types"].items():
        for compound, entry in found.get("compounds", {}).items():
            for test in case.tests:
                table = result.table(line, test, series=compound)
                ref = entry["tests"][test]
                if test in ONE_CONTRAST:
                    worst["estimate"] = max(
                        worst["estimate"],
                        scaled(table["log2_fold_change"], ref["logFC"]),
                    )
                    worst["statistic"] = max(
                        worst["statistic"], scaled(table["t"], ref["t"])
                    )
                else:
                    worst["statistic"] = max(
                        worst["statistic"], scaled(table["f_statistic"], ref["F"])
                    )
                worst["p"] = max(worst["p"], p_scaled(table["p_value"], ref["p"]))
                worst["adjusted"] = max(
                    worst["adjusted"], p_scaled(table["adjusted_p_value"], ref["adj"])
                )
            each = result.table(line, "each_dose", series=compound)
            k = len(entry["compared"]) - 1
            ref = entry["each_dose"]
            for column, name in (("log2_fold_change", "logFC"), ("t", "t")):
                ours_values = np.asarray(each[column]).reshape(k, -1).T
                worst["statistic" if name == "t" else "estimate"] = max(
                    worst["statistic" if name == "t" else "estimate"],
                    scaled(ours_values, np.asarray(ref[name]).reshape(-1, k)),
                )
            worst["p"] = max(
                worst["p"],
                p_scaled(
                    np.asarray(each["p_value"]).reshape(k, -1).T,
                    np.asarray(ref["p"]).reshape(-1, k),
                ),
            )
            gate = result.table(line, "gate", series=compound)
            worst_gate = max(worst_gate, p_scaled(gate["p_value"], entry["gate"]["p"]))
            calls_same &= bool(
                np.array_equal(
                    np.asarray(gate["passes_gate"]),
                    np.asarray(entry["gate"]["calls"], dtype=bool),
                )
            )
    for name, value in worst.items():
        checks.add(
            f"{case.name}, {analysis}: each compound's tests, {name}",
            reference,
            "exact",
            value,
            EXACT,
        )
    gate_reference = f"{reference}, treat(fc = {SCREEN_FOLD_CHANGE:g})"
    checks.add(
        f"{case.name}, {analysis}: gate p-values, each dose beyond "
        f"{SCREEN_FOLD_CHANGE:g}-fold",
        gate_reference,
        "exact",
        worst_gate,
        EXACT,
    )
    checks.same(
        f"{case.name}, {analysis}: gate calls of every compound",
        gate_reference,
        calls_same,
    )


def compare_active(
    checks: Checks, case: Case, result: Any, theirs: dict[str, Any], analysis: str
) -> None:
    summary = result.compound_summary()
    worst_two, worst_adjusted, same = 0.0, 0.0, True
    for line, found in theirs["cell_types"].items():
        if "active" not in found:
            continue
        mine = summary.filter(group_id=line)
        rows = {s: i for i, s in enumerate(mine["series"].tolist())}
        names = vector_strings(found["active"]["compounds"])
        two = [found["compounds"][s]["gate"]["conjunction"] for s in names]
        ours_two = [mine["p_value"][rows[s]] for s in names]
        worst_two = max(worst_two, p_scaled(ours_two, two))
        adjusted = vector(found["active"]["adjusted"])
        worst_adjusted = max(
            worst_adjusted,
            p_scaled([mine["adjusted_p_value"][rows[s]] for s in names], adjusted),
        )
        same &= [bool(mine["active"][rows[s]]) for s in names] == list(adjusted <= FDR)
    reference = "Simes of all but the smallest by hand, p.adjust(BH) in R"
    checks.add(
        f"{case.name}, {analysis}: each compound's p-value of two genes",
        reference,
        "exact",
        worst_two,
        EXACT,
    )
    checks.add(
        f"{case.name}, {analysis}: adjusted across a line's compounds",
        reference,
        "exact",
        worst_adjusted,
        EXACT,
    )
    checks.same(f"{case.name}, {analysis}: active compounds", reference, same)


def compare_swept(checks: Checks, theirs: dict[str, Any]) -> None:
    """The swept fit on R's voom values and weights against each gene's lm.wfit."""
    worst = {"beta and theta": 0.0, "sigma": 0.0, "covariance block": 0.0}
    for found in theirs["cell_types"].values():
        if "swept" not in found:
            continue
        sw = found["swept"]
        x = np.asarray(sw["X"], dtype=np.float64)
        e, w = np.asarray(sw["E"]).T, np.asarray(sw["W"]).T
        base = int(sw["base"])
        others, indicators = x[:, :base], x[:, base:]
        groups = np.where(indicators.any(axis=1), np.argmax(indicators, axis=1), -1)
        fit = swept_fit(e, w, others, groups, indicators.shape[1])
        beta = np.asarray(sw["beta"])
        worst["beta and theta"] = max(
            scaled(fit.coefficients, beta[:, :base]),
            scaled(fit.group_effects, beta[:, base:]),
        )
        worst["sigma"] = scaled(fit.sigma, sw["sigma"])
        columns = np.asarray(sw["block_columns"], dtype=np.int64) - 1 - base
        covariance = group_covariance(fit, w, others, groups, columns)
        blocks = np.asarray(sw["block"])
        worst["covariance block"] = scaled(covariance[: blocks.shape[0]], blocks)
        if not np.all(fit.df_residual == float(sw["df"])):
            worst["sigma"] = float("inf")
    for name, value in worst.items():
        checks.add(
            f"swept fit: {name}", "lm.wfit with voom's weights", "exact", value, EXACT
        )


def compare_mcp(checks: Checks, result: Any, theirs: dict[str, Any]) -> None:
    worst_contrasts, worst_t, worst_ratio, worst_case = 0.0, 0.0, 0.0, ""
    checked = 0
    for line, found in theirs["cell_types"].items():
        for entry in found.get("mcp", []):
            compound = entry["compound"]
            record = next(
                e
                for e in result.provenance["groups"]
                if e["group_id"] == line and e["series"] == compound
            )
            weights = record["contrast_tests"]["mcp"]["contrasts"]
            ours_matrix = np.column_stack([weights[name] for name in weights])
            worst_contrasts = max(
                worst_contrasts, scaled(ours_matrix, np.asarray(entry["contrasts"]))
            )
            table = result.table(line, "mcp", series=compound)
            reference_t = np.asarray(entry["t"])
            chosen = np.asarray(table["contrast"]).tolist()
            names = list(weights)
            picked = reference_t[
                np.arange(len(chosen)), [names.index(c) for c in chosen]
            ]
            worst_t = max(worst_t, scaled(table["t"], picked))
            for g, bracket in enumerate(entry["bracket"]):
                # glht's p-values at the integer df below and above the gene's own,
                # with their errors; the gene's p-value lies between them, within
                # four times the two errors. glht computes a p-value as one minus a
                # probability, so that one below about 1e-15 reads as 0.
                p = float(table["p_value"][g])
                found = np.asarray(bracket)
                tolerance = GLHT_FLOOR + 4.0 * (
                    float(np.max(found[1])) + float(table["p_value_error"][g])
                )
                outside = max(0.0, min(found[0]) - p, p - max(found[0]))
                ratio = outside / tolerance
                if ratio > worst_ratio:
                    worst_ratio = ratio
                    worst_case = (
                        f"; worst {line} {compound} gene {g}: {p:.4g} against "
                        f"{min(found[0]):.4g} to {max(found[0]):.4g}"
                    )
                checked += 1
    checks.add(
        "MCP step: optimal contrasts",
        "DoseFinding optContr(w = n)",
        "exact",
        worst_contrasts,
        EXACT,
    )
    checks.add(
        "MCP step: each gene's largest t",
        "multcomp glht(parm())",
        "exact",
        worst_t,
        EXACT,
    )
    checks.add(
        f"MCP step: p-values outside glht's integer-df bracket, over 4 times the "
        f"errors ({checked} genes){worst_case if worst_ratio > 1 else ''}",
        "multcomp glht(parm(df))",
        "calibrated",
        worst_ratio,
        1.0,
    )


# The null study.

# Each kind of screen: its formula, its gate (None for a screen's default), the
# responding compounds, the compounds of extra spread, the expression filter and the
# genes; kinds of the same layout share their seeds.
KINDS: dict[str, tuple[str, dict[str, Any] | None, int, int, Any, int]] = {
    "null": ("~ plate", None, 0, 0, PLATE_FILTER, NULL_GENES),
    "null_spline_gate": ("~ plate", {"test": "spline"}, 0, 0, PLATE_FILTER, NULL_GENES),
    "null_design_filter": ("~ plate", None, 0, 0, True, NULL_GENES),
    "null_wide": ("~ plate", None, 0, 0, PLATE_FILTER, WIDE_GENES),
    "mixed": ("~ plate", None, RESPONDING, 0, PLATE_FILTER, NULL_GENES),
    "mixed_no_plate_term": ("~ 1", None, RESPONDING, 0, PLATE_FILTER, NULL_GENES),
    "spread": ("~ plate", None, 0, SPREAD, PLATE_FILTER, NULL_GENES),
}
STREAMS = {"null": 1, "mixed": 2, "spread": 3}


def one_gene_calls(p_values: list[float]) -> list[bool]:
    """The active calls of one gene per compound, by hand: each compound's Simes
    p-value, then Benjamini-Hochberg across the compounds at the FDR."""
    p = np.array(p_values, dtype=np.float64)
    calls = np.zeros(p.size, dtype=bool)
    present = np.flatnonzero(~np.isnan(p))
    if present.size:
        order = present[np.argsort(p[present])]
        k = np.arange(1, order.size + 1)
        passed = np.flatnonzero(p[order] <= FDR * k / order.size)
        if passed.size:
            calls[order[: passed[-1] + 1]] = True
    return calls.tolist()


def null_screen(seed: int, kind: str) -> dict[str, Any]:
    """One screen of the null study, run in this process: its compounds' active calls,
    as compound_summary gives them and of one gene each, and the counts of its null
    compounds' spline p-values on the grid ``P_EDGES``."""
    formula, gate, n_responding, n_spread, expression_filter, n_genes = KINDS[kind]
    draws = _generators(seed)
    rng = draws["layout"]
    base = np.exp(rng.normal(-1.0, 1.5, size=n_genes))
    wells = sciplex_layout(rng, NULL_PLATES, NULL_COMPOUNDS)
    responders = {
        f"C{c:02d}": (
            rng.choice(n_genes, 30, replace=False),
            float(10 ** rng.uniform(-1.5, 0.5)),
            float(rng.choice([-1.5, 1.5])),
        )
        for c in range(n_responding)
    }
    well_sd = {f"C{c:02d}": 0.3 for c in range(n_spread)}
    counts, cells = draw_line(
        draws, wells, n_genes, responders, None, 0.2, base, well_sd
    )
    cube = screen_cube({"L": wells}, {"L": (counts, cells)}, n_genes)
    result = dose_response(
        cube,
        Design(cube.samples, formula),
        dose=AXIS,
        by="compound",
        shared_vehicle=VEHICLE,
        tests="spline",
        gate=gate,
        expression_filter=expression_filter,
        min_cells=MIN_CELLS,
    )
    summary = result.compound_summary()
    series = summary["series"].tolist()
    p_counts = np.zeros(P_EDGES.size - 1, dtype=np.int64)
    simes = []
    false_genes, called_genes = 0, 0
    for row, compound in enumerate(series):
        if not summary["tested"][row]:
            simes.append(float("nan"))
            continue
        gate_table = result.table("L", "gate", series=compound)
        gate_p = np.sort(np.asarray(gate_table["p_value"], dtype=np.float64))
        gate_p = gate_p[~np.isnan(gate_p)]
        k = np.arange(1, gate_p.size + 1)
        simes.append(float(np.min(gate_p.size * gate_p / k)) if gate_p.size else np.nan)
        if compound not in responders:
            spline = result.table("L", "spline", series=compound)
            p_counts += np.histogram(
                np.asarray(spline["p_value"], dtype=np.float64), bins=P_EDGES
            )[0]
        if summary["active"][row]:
            calls = np.asarray(gate_table["passes_gate"], dtype=bool)
            ids = np.asarray(gate_table["feature_id"]).tolist()
            truth = (
                {f"g{j:03d}" for j in responders[compound][0]}
                if compound in responders
                else set()
            )
            called_genes += int(calls.sum())
            false_genes += int(
                sum(bool(c) and i not in truth for i, c in zip(ids, calls, strict=True))
            )
    passing = np.asarray(summary["n_genes_passing_gate"], dtype=np.float64)
    return {
        "compounds": series,
        "responding": sorted(responders),
        "spread": sorted(well_sd),
        "gene_through_gate": (np.nan_to_num(passing) > 0).tolist(),
        "two_genes_at_5": (
            np.nan_to_num(np.asarray(summary["p_value"]), nan=1.0) <= FDR
        ).tolist(),
        "active": [bool(v) for v in summary["active"]],
        "one_gene_active": one_gene_calls(simes),
        "p_counts": p_counts.tolist(),
        "false_genes": false_genes,
        "called_genes": called_genes,
    }


def run_null_chunk(kind: str, start: int, stop: int) -> list[dict[str, Any]]:
    stream = STREAMS[kind.split("_")[0]]
    return [null_screen(SEED + 100_000 * stream + i, kind) for i in range(start, stop)]


def null_study(kind: str, n_screens: int) -> list[dict[str, Any]]:
    """The screens of one kind, in parallel processes, each running this script."""
    workers = max(1, min(os.cpu_count() or 1, 16))
    bounds = np.linspace(0, n_screens, workers + 1).astype(int)
    one_thread = {
        "NUMBA_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    # OpenBLAS 0.3.34's dgemm crashes on AMD Zen 4 hosts with the AVX2 kernels that
    # OPENBLAS_CORETYPE=Haswell forces, on the products of voom's fit of a design of
    # sci-Plex's size; the null screens' counts do not need those kernels' digits.
    environment = {
        name: value for name, value in os.environ.items() if name != "OPENBLAS_CORETYPE"
    }
    with tempfile.TemporaryDirectory() as temporary:
        jobs = []
        for w in range(workers):
            target = Path(temporary) / f"{kind}_{w}.json"
            command = [
                sys.executable,
                __file__,
                "--null-chunk",
                kind,
                str(bounds[w]),
                str(bounds[w + 1]),
                str(target),
            ]
            jobs.append(
                (target, subprocess.Popen(command, env={**environment, **one_thread}))
            )
        found: list[dict[str, Any]] = []
        for target, job in jobs:
            if job.wait() != 0:
                raise RuntimeError(f"a worker of the {kind} screens failed")
            found += json.loads(target.read_text())
    return found


def bounded(values: np.ndarray) -> tuple[float, float]:
    """The mean of per-screen values and its one-sided 95% upper bound over
    screens, whose compounds share a vehicle; with no event in any screen, the
    one-sided 95% Wilson bound of none in n screens, which bounds the share of
    screens with an event and so every per-screen share."""
    mean, z, n = float(values.mean()), 1.6449, values.size
    if mean == 0.0:
        return 0.0, (z * z / n) / (1.0 + z * z / n)
    return mean, mean + z * float(values.std(ddof=1) / np.sqrt(n))


def per_screen(
    screens: list[dict[str, Any]], key: str, which: str = "null"
) -> np.ndarray:
    """Each screen's share of its null (or responding, or spread, or quiet)
    compounds whose ``key`` holds."""
    shares = []
    for s in screens:
        chosen = [
            value
            for compound, value in zip(s["compounds"], s[key], strict=True)
            if (compound in s["responding"]) == (which == "responding")
            and (which != "spread" or compound in s["spread"])
            and (which != "quiet" or compound not in s["spread"])
        ]
        shares.append(np.mean(chosen) if chosen else 0.0)
    return np.array(shares, dtype=np.float64)


def any_call(screens: list[dict[str, Any]], key: str) -> np.ndarray:
    """Whether each screen has a call of ``key``: under the null, the false discovery
    proportion of its calls."""
    return np.array([any(s[key]) for s in screens], dtype=np.float64)


def false_active_share(screens: list[dict[str, Any]]) -> np.ndarray:
    """Each screen's share of its active calls that are null compounds, 0 without
    calls: the false discovery proportion of active calls."""
    return np.array(
        [
            sum(
                a and c not in s["responding"]
                for c, a in zip(s["compounds"], s["active"], strict=True)
            )
            / max(1, sum(s["active"]))
            for s in screens
        ]
    )


def tail_text(screens: list[dict[str, Any]]) -> str:
    """The null spline p-values pooled over screens: the KS distance from uniform
    read at the grid's edges, the shares at or below 0.05 and 0.01, and the shares at
    or below 1e-3 and 1e-4 against their nominal rates."""
    counts = np.sum([s["p_counts"] for s in screens], axis=0)
    ecdf = np.cumsum(counts) / counts.sum()
    edges = P_EDGES[1:]
    ks = float(np.max(np.abs(ecdf - edges)))

    def share(level: float) -> float:
        return float(ecdf[np.argmin(np.abs(edges - level))])

    return (
        f"KS {ks:.4f}; {share(0.05):.2%} <= 0.05, {share(0.01):.2%} <= 0.01; "
        f"<= 1e-3 at {share(1e-3) / 1e-3:.1f} and <= 1e-4 at {share(1e-4) / 1e-4:.1f} "
        "times the nominal rate"
    )


def null_rows(checks: Checks) -> None:
    rule = f"calibrated: bound <= {RULE_BOUND:.0%}"
    size = f"{NULL_COMPOUNDS} compounds on {NULL_PLATES} plates"
    gate = f"{SCREEN_FOLD_CHANGE:g}-fold gate"
    screens = null_study("null", NULL_SCREENS)
    mean, bound = bounded(per_screen(screens, "two_genes_at_5"))
    checks.add(
        f"null screens, {size}, {gate}: null compounds whose p-value of two genes "
        f"is at most 5%, {mean:.2%} (bound {bound:.2%}, {len(screens):,} screens)",
        "the truth",
        rule,
        bound,
        RULE_BOUND,
    )
    mean, bound = bounded(any_call(screens, "active"))
    checks.add(
        f"null screens, {size}, {gate}: screens with an active compound, "
        f"{mean:.2%} (bound {bound:.2%})",
        "the truth",
        rule,
        bound,
        RULE_BOUND,
    )
    one_gene, one_bound = bounded(any_call(screens, "one_gene_active"))
    through = float(per_screen(screens, "gene_through_gate").mean())
    checks.information(
        f"null screens, {gate}: active for one gene, the Simes p-value",
        "the truth",
        f"{one_gene:.2%} of screens (bound {one_bound:.2%}); "
        f"{through:.2%} of compounds with a gene through the gate",
    )
    checks.information(
        "null screens: spline p-values of the compounds", "uniform", tail_text(screens)
    )
    for kind, label in (
        ("null_spline_gate", "spline gate"),
        ("null_design_filter", f"{gate}, the design's filter"),
        ("null_wide", f"{gate}, {WIDE_GENES:,} genes"),
    ):
        found = null_study(kind, WIDE_SCREENS if kind == "null_wide" else OTHER_SCREENS)
        two, two_bound = bounded(any_call(found, "active"))
        one, _ = bounded(any_call(found, "one_gene_active"))
        through = float(per_screen(found, "gene_through_gate").mean())
        value = (
            f"screens with an active compound: {two:.2%} for two genes (bound "
            f"{two_bound:.2%}), {one:.2%} for one; {through:.2%} of compounds with a "
            f"gene through the gate; {len(found):,} screens"
        )
        if kind == "null_design_filter":
            value += "; spline p-values " + tail_text(found).split("; ", 2)[2]
        checks.information(f"null screens, {label}", "the truth", value)
    mixed = null_study("mixed", MIXED_SCREENS)
    mean, bound = bounded(false_active_share(mixed))
    power = float(per_screen(mixed, "active", "responding").mean())
    responding = f"{RESPONDING} of {NULL_COMPOUNDS} compounds respond"
    checks.add(
        f"{responding}, {gate}: null compounds among active calls, {mean:.2%} "
        f"(bound {bound:.2%}); {power:.0%} of responding compounds active",
        "the truth",
        rule,
        bound,
        RULE_BOUND,
    )
    false_genes = sum(s["false_genes"] for s in mixed) / max(
        1, sum(s["called_genes"] for s in mixed)
    )
    checks.information(
        f"{responding}, {gate}: false genes among the active compounds' gate calls",
        "the truth",
        f"{false_genes:.2%}",
    )
    no_plates = null_study("mixed_no_plate_term", OTHER_SCREENS)
    checks.information(
        f"{responding}, plates left out of the model (~ 1)",
        "the truth",
        f"{float(per_screen(no_plates, 'active', 'responding').mean()):.0%} of "
        f"responding compounds active against {power:.0%} under ~ plate; null among "
        f"active calls {float(false_active_share(no_plates).mean()):.2%}",
    )
    spread = null_study("spread", OTHER_SCREENS)
    checks.information(
        f"a third of the compounds' wells spread more, {gate}: compounds with a gene "
        "through the gate",
        "the truth",
        f"spread {float(per_screen(spread, 'gene_through_gate', 'spread').mean()):.2%},"
        f" others {float(per_screen(spread, 'gene_through_gate', 'quiet').mean()):.2%};"
        f" screens with an active compound {float(any_call(spread, 'active').mean()):.2%}",
    )


# Fixtures.

# The compounds and genes the fixture keeps: two that respond, one that does not and
# the one that kills its top dose's cells.
FIXTURE_COMPOUNDS = ("C00", "C05", "C08", "C23")
FIXTURE_GENES = 60


def fixture_inputs(case: Case) -> dict[str, np.ndarray]:
    cube = case.cube
    arrays = {
        f"counts_{g}": np.asarray(cube.layer("counts", g), dtype=np.int32)
        for g in range(cube.n_groups)
    }
    arrays["n_cells"] = np.asarray(cube.n_cells, dtype=np.int32)
    arrays["groups"] = np.asarray(cube.groups["group_id"].tolist())
    arrays["features"] = np.asarray(cube.features["feature_id"].tolist())
    for name in ("sample_id", "compound", "plate"):
        arrays[name] = np.asarray(cube.samples[name].tolist())
    arrays["dose"] = np.asarray(cube.samples["dose"], dtype=np.float64)
    return arrays


def trimmed(values: Any) -> Any:
    """The first genes' values of a field of R's output: a vector, or a matrix of a
    row per gene."""
    array = np.asarray(values)
    return array[:FIXTURE_GENES].tolist()


def fixture_job(found: dict[str, Any], line: str) -> dict[str, Any]:
    """One line of a job of R's output: the check, every compound's p-value of two
    genes and the active calls, and the fixture's compounds' tests and gate of the
    first genes."""
    entry = found["cell_types"][line]
    compounds = {}
    for name in FIXTURE_COMPOUNDS:
        compound = entry["compounds"][name]
        compounds[name] = {
            "compared": compound["compared"],
            "tests": {
                test: {
                    key: trimmed(value) for key, value in values.items() if key != "df1"
                }
                | ({"df1": values["df1"]} if "df1" in values else {})
                for test, values in compound["tests"].items()
            },
            "each_dose": {
                key: trimmed(value) for key, value in compound["each_dose"].items()
            },
            "gate": {
                "p": trimmed(compound["gate"]["p"]),
                "calls": trimmed(compound["gate"]["calls"]),
            },
        }
    return {
        "knots": found["knots"],
        "genes": trimmed(entry["genes"]),
        "compounds": compounds,
        "conjunction": {
            name: c["gate"]["conjunction"] for name, c in entry["compounds"].items()
        },
        "active": entry["active"],
    }


def fixture_check(found: dict[str, Any]) -> dict[str, Any]:
    return {
        line: {
            key: entry[key]
            for key in ("samples", "rank", "df_residual", "status", "cells")
        }
        for line, entry in found["cell_types"].items()
    }


def write_fixtures(screen: Case, single: Case, theirs: dict[str, Any]) -> None:
    FIXTURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FIXTURE_DIRECTORY / "screen_inputs.npz", **fixture_inputs(screen)
    )
    np.savez_compressed(
        FIXTURE_DIRECTORY / "single_wells_inputs.npz", **fixture_inputs(single)
    )
    jobs = theirs["jobs"]
    mcp = jobs["screen_voom"]["cell_types"]["A"]["mcp"][0]
    reference = {
        "versions": theirs["versions"],
        "check": {
            "screen": fixture_check(jobs["screen_voom"]),
            "single_wells": fixture_check(jobs["single_voom"]),
        },
        "voom": fixture_job(jobs["screen_voom"], "A"),
        "trend": fixture_job(jobs["screen_trend"], "A"),
        "mcp": {
            "compound": mcp["compound"],
            "contrasts": mcp["contrasts"],
            "t": trimmed(mcp["t"]),
            "bracket": mcp["bracket"],
        },
    }
    (FIXTURE_DIRECTORY / "r_screen.json").write_text(json.dumps(reference))


# The benchmark.


def benchmark() -> None:
    """One line of sci-Plex's size, 1,536 wells on 16 plates and 188 compounds at 4
    doses, of 10,000 genes: the check and the tests with the default gate, timed in a
    second call after a first that compiles, with the peak memory of this process;
    the dense per-gene fit's time on 20 genes, which the swept fit replaces; and the
    weighted fit of 20,000 genes x 200 samples that linear_models.py --benchmark
    times, the baseline of the epic's targets."""
    rng = np.random.default_rng(1)
    n_samples = 200
    groups = np.repeat(np.arange(4), n_samples // 4)
    x = np.column_stack(
        [np.ones(n_samples)]
        + [(groups == g).astype(float) for g in (1, 2, 3)]
        + [rng.normal(50.0, 10.0, n_samples), rng.normal(0.0, 1.0, n_samples)]
    )
    y = rng.normal(6.0, 1.0, (n_samples, 20_000))
    weights = np.exp(rng.normal(0.0, 0.5, y.shape))
    fit_linear_model(y, x, weights=weights)
    start = time.perf_counter()
    fit_linear_model(y, x, weights=weights)
    baseline = time.perf_counter() - start
    print(
        f"Baseline: weighted fit_linear_model, 20,000 genes x 200 samples, {baseline:.3f} s"
    )
    draws = _generators(SEED + 9)
    rng = draws["layout"]
    n_genes = 10_000
    base = np.exp(rng.normal(-1.0, 1.5, size=n_genes))
    wells = sciplex_layout(rng, 16, 188)
    counts, cells = draw_line(draws, wells, n_genes, {}, None, 0.2, base)
    cube = screen_cube({"A549": wells}, {"A549": (counts, cells)}, n_genes)
    design = Design(cube.samples, "~ plate")

    def run_line() -> Any:
        return dose_response(
            cube,
            design,
            dose=AXIS,
            by="compound",
            shared_vehicle=VEHICLE,
            min_cells=MIN_CELLS,
        )

    start = time.perf_counter()
    run_line()  # compiles, unless numba's cache holds the routines
    first = time.perf_counter() - start
    # The first call's result is freed before the second call, so that the peak
    # memory is that of one call.
    gc.collect()
    start = time.perf_counter()
    result = run_line()
    elapsed = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    tested = int(np.count_nonzero(result.summary["tested"]))
    stages = result.provenance["run_time"]
    genes = int(result.summary["n_features_tested"][0])
    print(
        f"sci-Plex-sized line: {len(wells):,} wells, {tested} compounds tested, {genes:,} genes tested"
    )
    print(
        f"  dose_response: {elapsed:.1f} s, {elapsed / baseline:.0f} baselines "
        f"(design check {stages['design_check']:.1f} s; the first call, which "
        f"compiles unless numba's cache holds the routines, {first:.1f} s); "
        f"peak memory {peak:.2f} GB"
    )
    # The dense fit that the swept fit replaces: each gene's weighted fit of the
    # plates and every dose group, on 20 genes with weights like voom's.
    model = _dose_group_model(
        design, AXIS, np.unique(cube.samples["dose"]), "compound", VEHICLE
    )
    rng = np.random.default_rng(SEED)
    values = rng.normal(size=(model.matrix.shape[0], 20))
    weights = rng.uniform(0.5, 5.0, size=values.shape)
    start = time.perf_counter()
    fit_linear_model(values[:, :2], model.matrix, weights=weights[:, :2])  # compiles
    start = time.perf_counter()
    fit_linear_model(values, model.matrix, weights=weights)
    per_gene = (time.perf_counter() - start) / values.shape[1]
    p = model.matrix.shape[1]
    print(
        f"  dense per-gene fit of {p} columns: {per_gene:.2f} s per gene, "
        f"{per_gene * 12_000 / 60:.0f} min for 12,000 genes, whose covariances hold "
        f"{12_000 * p * p * 8 / 1e9:.0f} GB"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-fixtures", action="store_true", help="write fixtures")
    parser.add_argument(
        "--benchmark", action="store_true", help="time a sci-Plex-sized line"
    )
    parser.add_argument("--null-chunk", nargs=4, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.null_chunk:
        kind, start, stop, target = arguments.null_chunk
        Path(target).write_text(json.dumps(run_null_chunk(kind, int(start), int(stop))))
        return 0
    if arguments.benchmark:
        benchmark()
        return 0
    started = time.perf_counter()
    checks = Checks()
    screen, single = screen_case(), single_wells_case()
    results = {
        ("screen", "voom"): ours(screen, "voom"),
        ("screen", "trend"): ours(screen, "trend"),
        ("single_wells", "voom"): ours(single, "voom"),
    }
    payload = {
        "min_cells": MIN_CELLS,
        "fdr": FDR,
        "fold_change": SCREEN_FOLD_CHANGE,
        "cases": {
            "screen": r_case(screen, results[("screen", "voom")]),
            "single_wells": r_case(single, results[("single_wells", "voom")]),
        },
        "jobs": {
            "screen_voom": {"case": "screen", "analysis": "voom"},
            "screen_trend": {"case": "screen", "analysis": "trend"},
            "single_voom": {"case": "single_wells", "analysis": "voom"},
        },
    }
    theirs = run_r(payload)
    jobs = theirs["jobs"]
    compare_check(checks, screen, results[("screen", "voom")], jobs["screen_voom"])
    compare_check(
        checks, single, results[("single_wells", "voom")], jobs["single_voom"]
    )
    compare_tests(
        checks, screen, results[("screen", "voom")], jobs["screen_voom"], "voom"
    )
    compare_tests(
        checks, screen, results[("screen", "trend")], jobs["screen_trend"], "trend"
    )
    compare_tests(
        checks, single, results[("single_wells", "voom")], jobs["single_voom"], "voom"
    )
    compare_active(
        checks, screen, results[("screen", "voom")], jobs["screen_voom"], "voom"
    )
    compare_swept(checks, jobs["screen_voom"])
    compare_mcp(checks, results[("screen", "voom")], jobs["screen_voom"])
    null_rows(checks)
    if arguments.write_fixtures:
        write_fixtures(screen, single, theirs)
    print("R " + ", ".join(f"{k} {v}" for k, v in theirs["versions"].items()))
    widths = [
        max(
            len(row[i])
            for row in [("check", "reference", "tier", "value", "bound", "")]
            + checks.rows
        )
        for i in range(6)
    ]
    for row in [("check", "reference", "tier", "value", "bound", "")] + checks.rows:
        print(
            "  ".join(
                cell.ljust(width) for cell, width in zip(row, widths, strict=True)
            ).rstrip()
        )
    print(
        f"{len(checks.rows)} checks, {checks.failures} failed; {time.perf_counter() - started:.0f} s"
    )
    return 1 if checks.failures else 0


if __name__ == "__main__":
    sys.exit(main())
