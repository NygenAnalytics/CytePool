"""Check dose_response's series crossed with dose (``by``) against limma, R's lm and
variancePartition, the recipe for allele copies against limma and R's lm, and the
interaction tests under the null.

Series simulated by ``simulate_dose_series`` from fixed seeds (20261701 to 20261705, and
20261708 for series of unequal spread):
``crossed``, two genotypes, KO and WT, each a series of the vehicle and 4 doses from
0.1 to 30 ug/kg x 3 drawn on its own, 200 genes, in a cell type of every sample and
one whose samples of fewer than 10 cells are left out, two of WT at 30 ug/kg and one
of KO at 1 ug/kg, so that the series keep unequal replicates; ``crossed_animals``, 6
donors at each of the vehicle and 3 doses, with a donor effect of SD 0.3 that a
donor's samples share, labelled into two days so that each donor has samples on both,
under ``(1 | donor)``; and ``copies``, 0, 1 and 2 copies of an allele x 4, 200 genes,
on a linear axis with the vehicle on it and a spline of 2 columns, the chapter's
recipe for allele copies.

R sees the counts, cells, doses, series and settings, and nothing CytePool computed.
It keeps each cell type's samples of 10 cells or more and some counts, orders the
series with ``sort()``, and builds the model of an intercept, an indicator of each
series after the first and an indicator of each treated dose of a series, the cells
that keep a sample, with limma's ``nonEstimable`` naming the cells that cannot be
compared with their vehicle when placed last. It places the knots with its own rule on
all samples' doses (``attr(ns(unique(x), df), "knots")``), fits each series' spline
through its dose groups' means with its own columns, ``ns()`` for the spline, Hmisc's
``rcspline.eval`` for the non-linearity and the line ``x - min(x)`` for the linear
trend, each group weighted by its samples, A_s = (Z'N_sZ)^-1 Z'N_s, and the
interaction tests with the same columns weighted by each dose's samples pooled over
the series, C (theta_s - theta_1). edgeR's ``filterByExpr`` and
``calcNormFactors``, then ``voom(adaptive.span = TRUE)`` and ``lmFit`` (limma-voom) or
``cpm(log = TRUE, prior.count = 3)``, ``lmFit`` and ``eBayes(trend = TRUE)``
(limma-trend); ``contrasts.fit``, ``eBayes``, ``topTable(sort.by = "none")`` for
t-tests and ``classifyTestsF`` with ``pf`` for F-tests, ``p.adjust`` within each cell
type and series and across them. CytePool's exact default under voom's weights is
checked against each gene's ``lm.wfit`` with voom's weights and eBayes's posterior
variance, as ``validation/dose_response_tests.py`` checks it.

Anchors that do not restate the contrasts: limma's own fit of ``~ series *
factor(dose)``, with voom run again on that design, whose F of the interaction
columns is the dose-group interaction; R's ``lm`` of one series' samples alone, under
limma-trend's values, whose fitted spline is that series' curve; for allele copies,
limma's F of ``~ factor(copies)``, the genotypic test, the moderated t of
mu_1 - (mu_0 + mu_2) / 2 on that fit, whose square is the dominance test, and ``lm``'s
slope on the copies under limma-trend, the per-copy slope. variancePartition's
``dream`` with the same contrasts checks the route of ``dream_voom``.

Information: the spline-by-factor F of the limma User's Guide, section 9.6.2,
``~ series * ns(dose)`` on the samples, which differs from the test on the dose
groups' means by the spline's lack of fit, and where the series keep unequal
replicates by how each dose is weighted; the interaction tests on 200 series pairs
that share one non-flat truth, with unequal replicates; and each series' spline test
of flat genes when one series varies more than the other, with and without voom's
quality weights, against each series fitted alone.

Tiers: exact (1e-10) for limma and lm; close (1e-6) for dream, with 1e-5 for its
degrees of freedom and p-values, as ``validation/dream.py`` bounds them; identical
for samples, cells, degrees of freedom and gate calls. Statistics are compared as
their difference over max(|reference|, 1), p-values as their difference over
p max(1, |log p|).

Requirements:
    Python 3.13 with numpy and numba, run from the repository root.
    R 4.4 with limma, edgeR, Hmisc and jsonlite (``RSCRIPT``), and variancePartition,
    lme4, edgeR and jsonlite (``DREAM_RSCRIPT``); each variable names an Rscript
    executable and defaults to ``Rscript``.

Usage:
    PYTHONPATH=. python validation/crossed_dose_response.py
    PYTHONPATH=. python validation/crossed_dose_response.py --write-fixtures
    PYTHONPATH=. python validation/crossed_dose_response.py --benchmark
"""

import argparse
import json
import os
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
from cytepool.differential_expression import dream_voom, limma_trend, limma_voom
from cytepool.dose_axes import DoseAxis
from cytepool.dose_responses import dose_response
from cytepool.simulated_dose_series import simulate_dose_series

FIXTURE_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "tests" / "data" / "crossed_dose_response"
)
EXACT, CLOSE, DREAM_DF = 1e-10, 1e-6, 1e-5
MIN_CELLS = 10
CALLED = 0.05
TESTS = ("spline", "nonlinearity", "linear_trend", "average_change", "dose_groups")
ONE_CONTRAST = ("linear_trend", "average_change")
AXIS = DoseAxis("dose", unit="ug/kg", metric="administered")
COPIES = DoseAxis(
    "copies", unit="copy", metric="copies", scale="linear", vehicle="on_axis"
)
# The doses of the curves R checks, within each series' doses.
CURVE_DOSES = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
NULL_PAIRS = 200
SPREAD_DATASETS = 50
FIXTURE_GENES = 20  # the genes whose curves and doses the fixture keeps

HELPERS = r"""
quiet <- function(expr) suppressWarnings(suppressMessages(expr))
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
least_squares <- function(Z, n) solve(crossprod(Z, Z * n), t(Z * n))
average_change_row <- function(position, compared) {
  u <- position(compared[-1]); g <- diff(u)
  matrix((c(g, 0) + c(0, g)) / 2 / (u[length(u)] - u[1]), nrow = 1)
}
# Each test's rows on the treated doses of one series, from its doses and samples.
test_rows <- function(tests, compared, n, own, ns_at, rcs_at, line_at, position) {
  treated <- function(dd) if (own) as.numeric(dd > 0) else NULL
  rows <- list()
  A <- least_squares(cbind(1, treated(compared), ns_at(compared)), n)
  if ("spline" %in% tests) rows$spline <- A[-1, -1, drop = FALSE]
  if ("nonlinearity" %in% tests) {
    Ar <- least_squares(cbind(1, treated(compared), rcs_at(compared)), n)
    rows$nonlinearity <- Ar[-seq_len(2 + own), -1, drop = FALSE]
  }
  if ("linear_trend" %in% tests) {
    A1 <- least_squares(cbind(1, treated(compared), line_at(compared)), n)
    rows$linear_trend <- A1[nrow(A1), -1, drop = FALSE]
  }
  if ("average_change" %in% tests) rows$average_change <- average_change_row(position, compared)
  if ("dose_groups" %in% tests) rows$dose_groups <- diag(length(compared) - 1)
  list(rows = rows, A = A)
}
# The model of a cell type: an intercept, the series after the first, and the cells
# (a series and a treated dose) that keep a sample; which cells are estimable.
joint_model <- function(d, levels) {
  S <- length(levels)
  X <- matrix(1, nrow(d), 1, dimnames = list(NULL, "(Intercept)"))
  for (s in levels[-1]) X <- cbind(X, setNames(as.numeric(d$series == s), NULL))
  colnames(X) <- c("(Intercept)", if (S > 1) paste0("series_", levels[-1]))
  cells <- list()
  for (s in levels) for (dose in sort(unique(d$dose[d$series == s & d$dose > 0]))) {
    cells[[length(cells) + 1]] <- list(series = s, dose = dose)
    X <- cbind(X, as.numeric(d$series == s & d$dose == dose))
    colnames(X)[ncol(X)] <- paste0("cell_", s, "_", dose)
  }
  base <- 1 + S - 1
  estimable <- sapply(seq_along(cells), function(j) {
    col <- base + j
    Y <- cbind(X[, -col, drop = FALSE], X[, col, drop = FALSE])
    !(colnames(X)[col] %in% nonEstimable(Y))
  })
  list(X = X, cells = cells, base = base, estimable = estimable, rank = qr(X)$rank)
}
# Every contrast of a cell type on its model: each series' tests and doses, and the
# interaction tests with the rows of the samples pooled over them.
crossed_rows <- function(d, levels, m, case, own, ns_at, rcs_at, line_at, position) {
  series <- list(); L <- NULL; owner <- character(0); who <- character(0)
  for (s in levels) {
    mine <- which(sapply(m$cells, `[[`, "series") == s)
    ok <- mine[m$estimable[mine]]
    compared <- c(0, sapply(m$cells[ok], `[[`, "dose"))
    n <- sapply(compared, function(k) sum(d$series == s & d$dose == k))
    found <- test_rows(case$tests, compared, n, own, ns_at, rcs_at, line_at, position)
    rows <- c(found$rows, list(each_dose = diag(length(ok))))
    for (test in names(rows)) {
      P <- matrix(0, ncol(m$X), nrow(rows[[test]])); P[m$base + ok, ] <- t(rows[[test]])
      L <- cbind(L, P)
      owner <- c(owner, rep(test, ncol(P))); who <- c(who, rep(s, ncol(P)))
    }
    series[[s]] <- list(compared = compared, n = n, cols = m$base + ok, A = found$A)
  }
  first <- series[[levels[1]]]
  crossed <- length(levels) > 1
  same <- crossed && all(sapply(series, function(e) identical(e$compared, first$compared)))
  if (same) {
    pooled <- Reduce(`+`, lapply(series, `[[`, "n"))
    prow <- test_rows(case$tests, first$compared, pooled, own, ns_at, rcs_at, line_at, position)$rows
    for (test in names(prow)) for (s in levels[-1]) {
      P <- matrix(0, ncol(m$X), nrow(prow[[test]]))
      P[series[[s]]$cols, ] <- t(prow[[test]]); P[first$cols, ] <- -t(prow[[test]])
      L <- cbind(L, P)
      owner <- c(owner, rep(paste0(test, "_interaction"), ncol(P))); who <- c(who, rep("", ncol(P)))
    }
  }
  list(L = L, owner = owner, who = who, series = series, crossed = crossed, same = same)
}
"""

LIMMA = r"""
suppressPackageStartupMessages({
  library(limma); library(edgeR); library(splines); library(Hmisc); library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = TRUE)
HELPERS
pvalue <- function(f, df1, df2) pf(f, df1, df2, lower.tail = FALSE)
out <- list(versions = as.list(c(R = as.character(getRversion()), sapply(
  c("limma", "edgeR", "Hmisc"), function(p) as.character(packageVersion(p))))))
for (name in names(input$jobs)) {
  job <- input$jobs[[name]]
  case <- input$cases[[job$case]]
  data <- as.data.frame(case$samples, stringsAsFactors = FALSE)
  axis <- case$axis; own <- axis$vehicle == "own_group"
  position <- position_of(axis)
  x <- position(data$dose); xs <- x[!is.na(x)]
  knots <- c(min(xs), attr(ns(unique(xs), df = case$df), "knots"), max(xs))
  ns_at <- columns_of(position, knots, "ns"); rcs_at <- columns_of(position, knots, "rcs")
  line_at <- columns_of(position, knots[c(1, length(knots))], "line")
  levels <- sort(unique(data$series))
  voomed <- job$analysis == "voom"
  result <- list(knots = knots, levels = levels)
  for (ct in names(case$cell_types)) {
    y <- case$cell_types[[ct]]$counts; cells <- case$cell_types[[ct]]$n_cells
    used <- cells >= input$min_cells & colSums(y) > 0
    d <- data[used, , drop = FALSE]; yy <- y[, used, drop = FALSE]
    m <- joint_model(d, levels); X <- m$X
    dge <- DGEList(yy); keep <- filterByExpr(dge, design = X)
    dge <- dge[keep, , keep.lib.sizes = FALSE]; dge <- calcNormFactors(dge)
    if (voomed) {
      v <- voom(dge, X, adaptive.span = TRUE); E <- v$E; W <- v$weights; fit <- lmFit(v, X)
    } else {
      E <- cpm(dge, log = TRUE, prior.count = 3); W <- NULL; fit <- lmFit(E, X)
    }
    built <- crossed_rows(d, levels, m, case, own, ns_at, rcs_at, line_at, position)
    L <- built$L; owner <- built$owner; who <- built$who; series <- built$series
    crossed <- built$crossed; same <- built$same
    eb <- eBayes(contrasts.fit(fit, L), trend = !voomed)
    df2 <- eb$df.residual + eb$df.prior; s2 <- eb$s2.post
    exact_fits <- if (voomed) lapply(seq_len(nrow(E)), function(g) {
      f <- lm.wfit(X, E[g, ], W[g, ])
      list(beta = f$coefficients, V = chol2inv(qr.R(f$qr)), pivot = f$qr$pivot)
    }) else NULL
    if (voomed) stopifnot(all(sapply(exact_fits, function(e) identical(e$pivot, seq_len(ncol(X))))))
    exact_f <- function(Lt, s2g) sapply(seq_along(exact_fits), function(g) {
      e <- exact_fits[[g]]; est <- crossprod(Lt, e$beta)
      drop(crossprod(est, solve(crossprod(Lt, e$V %*% Lt), est))) / ncol(Lt) / s2g[g]
    })
    exact_se <- function(Lt) do.call(rbind, lapply(seq_along(exact_fits), function(g) {
      e <- exact_fits[[g]]; sqrt(diag(crossprod(Lt, e$V %*% Lt)) * s2[g])
    }))
    one_test <- function(cols, single) {
      if (single) {
        top <- topTable(eb, coef = cols, sort.by = "none", number = Inf)
        r <- list(logFC = top$logFC, t = top$t, p = top$P.Value, adj = top$adj.P.Val)
        if (voomed) {
          se <- drop(exact_se(L[, cols, drop = FALSE])); r$t <- top$logFC / se
          r$p <- 2 * pt(abs(r$t), eb$df.total, lower.tail = FALSE)
          r$adj <- p.adjust(r$p, "BH")
        }
      } else {
        fs <- classifyTestsF(eb[, cols], fstat.only = TRUE)
        df1 <- attr(fs, "df1"); fs <- as.numeric(fs)
        if (voomed) fs <- exact_f(L[, cols, drop = FALSE], s2)
        p <- pvalue(fs, df1, df2)
        r <- list(F = fs, df1 = df1, df2 = df2 + 0 * fs, p = p, adj = p.adjust(p, "BH"))
      }
      r
    }
    res <- list(samples = d$sample_id, genes = which(keep), rank = m$rank,
                df_residual = nrow(X) - m$rank,
                cells = lapply(seq_along(m$cells), function(j)
                  list(series = m$cells[[j]]$series, dose = m$cells[[j]]$dose,
                       estimable = m$estimable[j])),
                series = list(), interactions = list())
    for (s in levels) {
      e <- list(compared = series[[s]]$compared, n = series[[s]]$n, tests = list())
      for (test in case$tests) {
        cols <- which(owner == test & who == s)
        e$tests[[test]] <- one_test(cols, test %in% c("linear_trend", "average_change"))
      }
      cols <- which(owner == "each_dose" & who == s)
      tops <- lapply(cols, function(j) topTable(eb, coef = j, sort.by = "none", number = Inf))
      column <- function(tables, nm) do.call(cbind, lapply(tables, `[[`, nm))
      e$each_dose <- list(logFC = column(tops, "logFC"), t = column(tops, "t"),
                          p = column(tops, "P.Value"), adj = column(tops, "adj.P.Val"))
      if (voomed) {
        se <- exact_se(L[, cols, drop = FALSE]); tt <- e$each_dose$logFC / se
        pe <- 2 * pt(abs(tt), eb$df.total, lower.tail = FALSE)
        e$each_dose$t <- tt; e$each_dose$p <- pe
        e$each_dose$adj <- matrix(apply(pe, 2, p.adjust, method = "BH"), nrow = nrow(pe))
      }
      # The curve of the series at treated doses within its doses.
      if (crossed) {
      at <- case$curves[case$curves <= max(series[[s]]$compared)]
      at <- at[at >= min(series[[s]]$compared[-1])]
      treated <- function(dd) if (own) as.numeric(dd > 0) else NULL
      C <- (cbind(1, treated(at), ns_at(at)) %*% series[[s]]$A)[, -1, drop = FALSE]
      Lc <- matrix(0, ncol(X), length(at)); Lc[series[[s]]$cols, ] <- t(C)
      est <- t(crossprod(Lc, t(fit$coefficients)))
      if (voomed) {
        se <- exact_se(Lc); q <- qt(0.975, eb$df.total)
        e$curve <- list(at = at, estimate = est, lower = est - q * se, upper = est + q * se)
      } else {
        ebc <- eBayes(contrasts.fit(fit, Lc), trend = TRUE)
        tops <- lapply(seq_len(ncol(Lc)), function(j)
          topTable(ebc, coef = j, sort.by = "none", number = Inf, confint = TRUE))
        e$curve <- list(at = at, estimate = column(tops, "logFC"),
                        lower = column(tops, "CI.L"), upper = column(tops, "CI.R"))
        # The anchor: lm of the series' samples alone, its fitted spline less the
        # vehicle's mean.
        mine <- d$series == s
        Z <- cbind(1, treated(d$dose[mine]), ns_at(d$dose[mine]))
        beta <- qr.solve(Z, t(E[, mine, drop = FALSE]))
        e$lm_curve <- t(cbind(0, treated(at), ns_at(at)) %*% beta)
      }
      }
      res$series[[s]] <- e
    }
    if (same) {
      for (test in case$tests) {
        nm <- paste0(test, "_interaction"); cols <- which(owner == nm)
        single <- test %in% c("linear_trend", "average_change") && length(cols) == 1
        res$interactions[[nm]] <- one_test(cols, single)
      }
      # The anchor of the dose-group interaction: limma's own fit of
      # ~ series * factor(dose), voom run again on that design.
      d$fs <- factor(d$series, levels = levels); d$fd <- factor(d$dose)
      X2 <- model.matrix(~ fs * fd, d)
      inter <- grep(":", colnames(X2))
      if (voomed) {
        v2 <- voom(dge, X2, adaptive.span = TRUE); fit2 <- lmFit(v2, X2)
        e2 <- eBayes(fit2)
        V <- lapply(seq_len(nrow(v2$E)), function(g) {
          f <- lm.wfit(X2, v2$E[g, ], v2$weights[g, ])
          list(beta = f$coefficients, V = chol2inv(qr.R(f$qr)))
        })
        f2 <- sapply(seq_along(V), function(g) {
          b <- V[[g]]$beta[inter]; S <- V[[g]]$V[inter, inter]
          drop(crossprod(b, solve(S, b))) / length(inter) / e2$s2.post[g]
        })
      } else {
        e2 <- eBayes(lmFit(E, X2), trend = TRUE)
        f2 <- topTable(e2, coef = inter, sort.by = "none", number = Inf)$F
      }
      res$anchor <- list(F = f2, p = pvalue(f2, length(inter), e2$df.residual + e2$df.prior))
    }
    if (case$name == "copies") {
        # Allele copies: the genotypic F of ~ factor(copies) and the t of the
        # dominance deviation mu_1 - (mu_0 + mu_2) / 2 on that fit.
        d$fc <- factor(d$dose)
        X3 <- model.matrix(~ fc, d)
        if (voomed) {
          v3 <- voom(dge, X3, adaptive.span = TRUE); e3 <- eBayes(lmFit(v3, X3))
          V3 <- lapply(seq_len(nrow(v3$E)), function(g) {
            f <- lm.wfit(X3, v3$E[g, ], v3$weights[g, ])
            list(beta = f$coefficients, V = chol2inv(qr.R(f$qr)))
          })
          geno <- sapply(seq_along(V3), function(g) {
            b <- V3[[g]]$beta[2:3]; S <- V3[[g]]$V[2:3, 2:3]
            drop(crossprod(b, solve(S, b))) / 2 / e3$s2.post[g]
          })
          dom <- sapply(seq_along(V3), function(g) {
            l <- c(0, 1, -0.5)
            sum(l * V3[[g]]$beta)^2 / drop(crossprod(l, V3[[g]]$V %*% l)) / e3$s2.post[g]
          })
        } else {
          e3 <- eBayes(lmFit(E, X3), trend = TRUE)
          geno <- topTable(e3, coef = 2:3, sort.by = "none", number = Inf)$F
          dc <- eBayes(contrasts.fit(lmFit(E, X3), cbind(c(0, 1, -0.5))), trend = TRUE)
          dom <- topTable(dc, coef = 1, sort.by = "none", number = Inf)$t^2
          res$slope_lm <- qr.solve(cbind(1, d$dose), t(E))[2, ]
        }
        res$copies <- list(genotypic = geno, dominance = dom)
    }
    result$cell_types[[ct]] <- res
  }
  out$jobs[[name]] <- result
}
write_json(out, args[[2]], digits = NA, matrix = "rowmajor", auto_unbox = TRUE)
"""

DREAM = r"""
suppressPackageStartupMessages({
  library(variancePartition); library(lme4); library(edgeR); library(splines)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = TRUE)
HELPERS
tight_bobyqa <- function(par, fn, lower, upper, control) {
  res <- minqa::bobyqa(par, fn, lower = lower, upper = upper,
    control = list(rhobeg = 0.2, rhoend = 1e-10, maxfun = 1e5))
  list(par = res$par, fval = res$fval, conv = 0, message = res$msg)
}
tight <- lmerControl(optimizer = "tight_bobyqa", calc.derivs = FALSE, check.conv.singular = "ignore")
out <- list(versions = as.list(c(R = as.character(getRversion()), sapply(
  c("variancePartition", "limma", "edgeR", "lme4"),
  function(p) as.character(packageVersion(p))))))
case <- input$cases$crossed_animals
data <- as.data.frame(case$samples, stringsAsFactors = FALSE)
levels <- sort(unique(data$series))
result <- list()
for (ct in names(case$cell_types)) {
  y <- case$cell_types[[ct]]$counts; cells <- case$cell_types[[ct]]$n_cells
  used <- cells >= input$min_cells & colSums(y) > 0
  d <- data[used, , drop = FALSE]; yy <- y[, used, drop = FALSE]
  m <- joint_model(d, levels); X <- m$X
  names <- make.names(colnames(X)[-1]); colnames(X)[-1] <- names
  dd <- cbind(d, as.data.frame(X[, -1, drop = FALSE])); dd$donor <- factor(dd$donor)
  dge <- DGEList(yy); keep <- filterByExpr(dge, design = X)
  dge <- dge[keep, , keep.lib.sizes = FALSE]; dge <- calcNormFactors(dge)
  form <- as.formula(paste("~", paste(names, collapse = " + "), "+ (1 | donor)"))
  v <- quiet(voomWithDreamWeights(dge, form, dd, span = 0.5, control = tight))
  # The contrasts, which the program ROWS built in r-dose, where Hmisc is.
  built <- input$rows[[ct]]
  stopifnot(identical(built$columns, colnames(m$X)))
  L <- matrix(built$L, nrow = ncol(X)); owner <- built$owner; who <- built$who
  rownames(L) <- c("(Intercept)", names); colnames(L) <- paste0("L", seq_len(ncol(L)))
  fit <- quiet(dream(v, form, dd, L = L, control = tight))
  e <- eBayes(fit)
  one <- function(cols) {
    top <- topTable(e, coef = cols, number = Inf, sort.by = "none")
    if (length(cols) == 1) list(logFC = top$logFC, t = top$t, p = top$P.Value, df = e$df.total[, cols])
    else list(F = top$F, p = top$P.Value, df1 = length(cols))
  }
  res <- list(samples = d$sample_id, genes = which(keep), series = list(), interactions = list())
  for (s in levels) {
    t <- list()
    for (test in case$tests) t[[test]] <- one(colnames(L)[owner == test & who == s])
    res$series[[s]] <- t
  }
  for (test in case$tests) {
    nm <- paste0(test, "_interaction")
    res$interactions[[nm]] <- one(colnames(L)[owner == nm])
  }
  result$cell_types[[ct]] <- res
}
out$dream <- result
write_json(out, args[[2]], digits = NA, matrix = "rowmajor", auto_unbox = TRUE)
"""

# The contrasts of crossed_animals, built in r-dose, which has Hmisc, for dream in
# r-dream, which does not.
ROWS = r"""
suppressPackageStartupMessages({ library(limma); library(splines); library(Hmisc); library(jsonlite) })
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = TRUE)
HELPERS
case <- input$cases$crossed_animals
data <- as.data.frame(case$samples, stringsAsFactors = FALSE)
axis <- case$axis; own <- axis$vehicle == "own_group"
position <- position_of(axis); x <- position(data$dose); xs <- x[!is.na(x)]
knots <- c(min(xs), attr(ns(unique(xs), df = case$df), "knots"), max(xs))
ns_at <- columns_of(position, knots, "ns"); rcs_at <- columns_of(position, knots, "rcs")
line_at <- columns_of(position, knots[c(1, length(knots))], "line")
levels <- sort(unique(data$series))
out <- list()
for (ct in names(case$cell_types)) {
  y <- case$cell_types[[ct]]$counts; cells <- case$cell_types[[ct]]$n_cells
  used <- cells >= input$min_cells & colSums(y) > 0
  d <- data[used, , drop = FALSE]
  m <- joint_model(d, levels)
  built <- crossed_rows(d, levels, m, case, own, ns_at, rcs_at, line_at, position)
  out[[ct]] <- list(L = as.vector(built$L), owner = built$owner, who = built$who,
                    columns = colnames(m$X))
}
write_json(out, args[[2]], digits = NA, auto_unbox = TRUE)
"""

# The spline-by-factor F of the limma User's Guide, on the samples, for information.
SAMPLES = r"""
suppressPackageStartupMessages({ library(limma); library(edgeR); library(splines); library(jsonlite) })
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = TRUE)
HELPERS
case <- input$cases$crossed
data <- as.data.frame(case$samples, stringsAsFactors = FALSE)
position <- position_of(case$axis); x <- position(data$dose); xs <- x[!is.na(x)]
knots <- c(min(xs), attr(ns(unique(xs), df = case$df), "knots"), max(xs))
ns_at <- columns_of(position, knots, "ns")
levels <- sort(unique(data$series))
out <- list()
for (ct in names(case$cell_types)) {
  y <- case$cell_types[[ct]]$counts; cells <- case$cell_types[[ct]]$n_cells
  used <- cells >= input$min_cells & colSums(y) > 0
  d <- data[used, , drop = FALSE]
  d$fs <- factor(d$series, levels = levels); d$tr <- as.numeric(d$dose > 0)
  S <- ns_at(d$dose); colnames(S) <- paste0("s", seq_len(ncol(S)))
  d <- cbind(d, S)
  X <- model.matrix(as.formula(paste("~ fs * (tr +", paste(colnames(S), collapse = " + "), ")")), d)
  dge <- DGEList(y[, used]); keep <- filterByExpr(dge, design = X)
  dge <- dge[keep, , keep.lib.sizes = FALSE]; dge <- calcNormFactors(dge)
  E <- cpm(dge, log = TRUE, prior.count = 3)
  e <- eBayes(lmFit(E, X), trend = TRUE)
  inter <- grep(":", colnames(X))
  top <- topTable(e, coef = inter, sort.by = "none", number = Inf)
  out[[ct]] <- list(genes = which(keep), F = top$F, p = top$P.Value)
}
write_json(out, args[[2]], digits = NA, auto_unbox = TRUE)
"""


@dataclass
class Case:
    """A simulated series, its design and how CytePool runs it."""

    name: str
    cube: Cube
    design: Design
    axis: DoseAxis
    by: str
    tests: tuple[str, ...]
    df: int


@dataclass
class Checks:
    """The largest difference of each family of checks, and the cases it covers."""

    largest: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    tolerances: dict[str, float] = field(default_factory=dict)
    references: dict[str, str] = field(default_factory=dict)
    mismatches: list[str] = field(default_factory=list)

    def record(
        self, family: str, value: float, tolerance: float, reference: str
    ) -> None:
        # A NaN difference fails: max() would keep whichever value comes first.
        value = np.inf if np.isnan(value) else value
        self.largest[family] = max(self.largest.get(family, 0.0), value)
        self.counts[family] = self.counts.get(family, 0) + 1
        self.tolerances[family] = tolerance
        self.references[family] = reference

    def same(self, family: str, label: str, equal: bool, reference: str) -> None:
        self.record(family, 0.0 if equal else np.inf, 0.0, reference)
        if not equal:
            self.mismatches.append(f"{family}: {label}")


def scaled(ours: Any, reference: Any) -> float:
    """The largest difference over max(|reference|, 1); infinite when the shapes or
    the NaNs differ."""
    a, b = np.asarray(ours, dtype=float), np.asarray(reference, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return np.inf
    if not a.size:
        return 0.0
    present = ~np.isnan(b)
    return float(np.max(np.abs(a - b)[present] / np.maximum(np.abs(b[present]), 1.0)))


def p_scaled(ours: Any, reference: Any) -> float:
    """The largest difference of p-values over p max(1, |log p|); infinite when the
    shapes or the NaNs differ."""
    a, b = np.asarray(ours, dtype=float), np.asarray(reference, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return np.inf
    present = ~np.isnan(b)
    a, b = a[present], b[present]
    if not a.size:
        return 0.0
    both_zero = (a == 0.0) & (b == 0.0)
    with np.errstate(divide="ignore"):
        scale = np.maximum(b, 1e-300) * np.maximum(
            1.0, np.abs(np.log(np.maximum(b, 1e-300)))
        )
    difference = np.where(both_zero, 0.0, np.abs(a - b) / scale)
    return float(np.max(difference))


def vector(values: Any) -> np.ndarray:
    return np.atleast_1d(np.asarray(values, dtype=float))


# The series.


def stacked(parts: list[tuple[Cube, str]], by: str, cells: Any = None) -> Cube:
    """Series simulated apart, stacked into one cube, each sample labelled with its
    series and named after it."""
    first = parts[0][0]
    samples: dict[str, list[Any]] = {"sample_id": [], "dose": [], by: []}
    for cube, label in parts:
        samples["sample_id"] += [f"{label}_{s}" for s in cube.samples["sample_id"]]
        samples["dose"] += cube.samples["dose"].tolist()
        samples[by] += [label] * len(cube.samples)
    counts = np.concatenate([cube.layer("counts") for cube, _ in parts], axis=1)
    n_cells = (
        np.concatenate([cube.n_cells for cube, _ in parts], axis=0)
        if cells is None
        else cells
    )
    return Cube(
        {"counts": counts},
        samples=samples,
        groups={"group_id": first.groups["group_id"].tolist()},
        features={"feature_id": first.features["feature_id"].tolist()},
        n_cells=n_cells,
    )


def crossed_case() -> Case:
    doses = [0.0, 0.1, 1.0, 10.0, 30.0]
    parts = [
        simulate_dose_series(
            doses,
            replicates=3,
            cell_types=["full", "unequal"],
            cells=100.0,
            n_genes=200,
            rng=seed,
        )[0]
        for seed in (20261701, 20261702)
    ]
    cells = np.concatenate([part.n_cells for part in parts], axis=0)
    # WT is first in the stack: its two first samples at 30 ug/kg, and KO's first at
    # 1 ug/kg, fall below 10 cells in the second cell type.
    cells[[12, 13], 1] = 5
    cells[15 + 6, 1] = 5
    cube = stacked([(parts[0], "WT"), (parts[1], "KO")], "genotype", cells)
    return Case(
        "crossed", cube, Design(cube.samples, "~ 1"), AXIS, "genotype", TESTS, 2
    )


def animals_case() -> Case:
    """6 donors at each of the vehicle and 3 doses, with a donor effect they share,
    labelled into two days: at even doses, donors 1 to 3 on day 1 and 4 to 6 on day
    2, and the other way at odd doses, so that each donor has samples on both."""
    cube, _ = simulate_dose_series(
        [0.0, 0.1, 1.0, 10.0],
        replicates=6,
        cell_types=["liver"],
        cells=100.0,
        n_genes=200,
        donor_sd=0.3,
        rng=20261703,
    )
    groups = [int(g[1:]) for g in cube.samples["dose_group"].tolist()]
    donors = [int(d.split("_")[1]) for d in cube.samples["donor"].tolist()]
    day = [
        "day 1" if (donor <= 3) == (group % 2 == 0) else "day 2"
        for group, donor in zip(groups, donors, strict=True)
    ]
    samples = cube.samples.with_columns({"day": day})
    design = Design(samples, "~ 1", random="(1 | donor)")
    return Case("crossed_animals", cube, design, AXIS, "day", TESTS, 2)


def copies_case() -> Case:
    cube, _ = simulate_dose_series(
        [0.0, 1.0, 2.0],
        replicates=4,
        cell_types=["microglia"],
        cells=100.0,
        n_genes=200,
        unit="copy",
        metric="copies",
        rng=20261704,
    )
    samples = cube.samples.with_columns(
        {"copies": cube.samples["dose"], "series": ["all"] * len(cube.samples)}
    )
    design = Design(samples, "~ 1")
    return Case(
        "copies",
        cube,
        design,
        COPIES,
        "",
        ("spline", "nonlinearity", "linear_trend"),
        2,
    )


def ours(case: Case, analysis: str) -> Any:
    if case.name == "copies":
        return dose_response(
            case.cube,
            case.design,
            dose=case.axis,
            spline_df=case.df,
            analysis=limma_voom if analysis == "voom" else limma_trend,
        )
    run, options = {
        "voom": (limma_voom, {}),
        "trend": (limma_trend, {}),
        "dream": (dream_voom, {"span": 0.5}),
    }[analysis]
    return dose_response(
        case.cube,
        case.design,
        dose=case.axis,
        by=case.by,
        tests=list(case.tests),
        spline_df=case.df,
        analysis=run,
        **options,
    )


def r_case(case: Case) -> dict[str, Any]:
    samples = case.design.samples
    doses = samples[case.axis.column].tolist()
    series = samples[case.by].tolist() if case.by else ["all"] * len(doses)
    payload = {
        "name": case.name,
        "axis": {
            "scale": case.axis.scale,
            "vehicle": case.axis.vehicle,
            "offset": case.axis.offset,
        },
        "samples": {
            "sample_id": samples["sample_id"].tolist(),
            "dose": doses,
            "series": series,
        },
        "cell_types": {
            group: {
                "counts": np.asarray(case.cube.layer("counts", g)).T.tolist(),
                "n_cells": case.cube.n_cells[:, g].tolist(),
            }
            for g, group in enumerate(case.cube.groups["group_id"].tolist())
        },
        "tests": list(case.tests),
        "df": case.df,
        "curves": CURVE_DOSES if case.axis.vehicle == "own_group" else [0, 0.5, 1, 2],
    }
    if "donor" in samples:
        payload["samples"]["donor"] = samples["donor"].tolist()
    return payload


def run_r(program: str, payload: dict[str, Any], variable: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "input.json").write_text(json.dumps(payload))
        (root / "program.R").write_text(program.replace("HELPERS", HELPERS))
        command = [
            os.environ.get(variable, "Rscript"),
            "--vanilla",
            str(root / "program.R"),
            str(root / "input.json"),
            str(root / "output.json"),
        ]
        subprocess.run(command, check=True)
        found: dict[str, Any] = json.loads((root / "output.json").read_text())
        return found


# Comparisons.

LIMMA_REFERENCE = "limma contrasts.fit, eBayes, topTable, classifyTestsF"
EXACT_REFERENCE = "lm.wfit with voom's weights, eBayes"


def compare_limma(
    case: Case, analysis: str, result: Any, theirs: dict[str, Any], checks: Checks
) -> None:
    """Compare a limma-voom or limma-trend run of series crossed with dose with R."""
    label = f"{case.name}, limma-{analysis}"
    reference = EXACT_REFERENCE if analysis == "voom" else LIMMA_REFERENCE
    features = case.cube.features["feature_id"]
    for ct, found in theirs["cell_types"].items():
        report = result.design_report
        cells = report.doses.filter(report.doses["group_id"] == ct)
        checks.same(
            "the check: cells, estimable cells and residual df",
            f"{label}, {ct}",
            [e["estimable"] for e in found["cells"]]
            == np.asarray(cells["estimable"])[cells["dose"] > 0].tolist()
            and float(found["df_residual"])
            == float(
                report.summary["df_residual"][report.summary["group_id"] == ct][0]
            ),
            "limma nonEstimable, R qr()",
        )
        genes = features[vector(found["genes"]).astype(int) - 1].tolist()
        for label_s, theirs_s in found["series"].items():
            entry = next(
                e
                for e in result.provenance["groups"]
                if e["group_id"] == ct and e["series"] == label_s
            )
            checks.same(
                "samples, dose groups and genes",
                f"{label}, {ct}, {label_s}",
                entry["doses"] == vector(theirs_s["compared"]).tolist()
                and entry["samples"] == vector(theirs_s["n"]).tolist()
                and entry["fit"]["samples"] == list(found["samples"])
                and result.table(ct, "gate", series=label_s)["feature_id"].tolist()
                == genes,
                "R",
            )
            for test in case.tests:
                compare_test(
                    f"{label}, each series' tests",
                    result.table(ct, test, series=label_s),
                    theirs_s["tests"][test],
                    test in ONE_CONTRAST,
                    checks,
                    reference,
                )
            each = result.table(ct, "each_dose", series=label_s)
            k = len(entry["doses"]) - 1
            for column, key in (
                ("log2_fold_change", "logFC"),
                ("t", "t"),
            ):
                ours_values = np.asarray(each[column]).reshape(k, -1).T
                checks.record(
                    f"{label}, each dose: estimate and t",
                    scaled(ours_values, np.asarray(theirs_s["each_dose"][key])),
                    EXACT,
                    reference,
                )
            for column, key in (("p_value", "p"), ("adjusted_p_value", "adj")):
                ours_values = np.asarray(each[column]).reshape(k, -1).T
                checks.record(
                    f"{label}, each dose: p-values",
                    p_scaled(ours_values, np.asarray(theirs_s["each_dose"][key])),
                    EXACT,
                    reference,
                )
            # The gate: the spline test at 5% FDR, Benjamini-Hochberg within.
            gate = result.table(ct, "gate", series=label_s)
            called = vector(theirs_s["tests"]["spline"]["adj"]) <= CALLED
            checks.same(
                "gate calls of each series",
                f"{label}, {ct}, {label_s}",
                np.array_equal(np.asarray(gate["passes_gate"]), called),
                "BH of R's spline p-values",
            )
            compare_curve(case, analysis, result, ct, label_s, theirs_s, checks, label)
        for name, theirs_i in found["interactions"].items():
            table = result.table(ct, name)
            compare_test(
                f"{label}, interaction tests",
                table,
                theirs_i,
                "f_statistic" not in table,
                checks,
                reference,
            )
        if "anchor" in found:
            table = result.table(ct, "dose_groups_interaction")
            checks.record(
                f"{label}, dose-group interaction against ~ series * factor(dose)",
                scaled(table["f_statistic"], found["anchor"]["F"]),
                EXACT,
                "limma lmFit of ~ series * factor(dose), voom run again"
                if analysis == "voom"
                else "limma lmFit of ~ series * factor(dose), topTable F",
            )
            checks.record(
                f"{label}, dose-group interaction against ~ series * factor(dose), "
                "p-values",
                p_scaled(table["p_value"], found["anchor"]["p"]),
                EXACT,
                "pf",
            )
        compare_across(case, result, theirs, checks, label, reference)


def compare_test(
    family: str,
    table: Any,
    theirs: dict[str, Any],
    single: bool,
    checks: Checks,
    reference: str,
) -> None:
    """A test's statistic, p-value and adjusted p-value, and a t-test's estimate."""
    if single:
        checks.record(
            f"{family}: estimates and t",
            max(
                scaled(table["log2_fold_change"], theirs["logFC"]),
                scaled(table["t"], theirs["t"]),
            ),
            EXACT,
            reference,
        )
    else:
        checks.record(
            f"{family}: F and df",
            max(
                scaled(table["f_statistic"], theirs["F"]),
                scaled(table["df"], theirs["df2"]),
            ),
            EXACT,
            reference,
        )
    checks.record(
        f"{family}: p-values",
        max(
            p_scaled(table["p_value"], theirs["p"]),
            p_scaled(table["adjusted_p_value"], theirs["adj"]),
        ),
        EXACT,
        reference,
    )


def compare_curve(
    case: Case,
    analysis: str,
    result: Any,
    ct: str,
    label_s: str,
    theirs: dict[str, Any],
    checks: Checks,
    label: str,
) -> None:
    """A series' spline and band against topTable(confint = TRUE) or the exact
    formula, and under limma-trend against lm on the series' samples alone."""
    at = vector(theirs["curve"]["at"])
    curve = result.curve(ct, at=at, series=label_s)
    n = at.size

    def by_gene(column: str) -> np.ndarray:
        return np.asarray(curve[column]).reshape(-1, n)

    checks.record(
        f"{label}, each series' curve and band",
        max(
            scaled(
                by_gene("log2_fold_change"), np.asarray(theirs["curve"]["estimate"])
            ),
            scaled(by_gene("ci_lower"), np.asarray(theirs["curve"]["lower"])),
            scaled(by_gene("ci_upper"), np.asarray(theirs["curve"]["upper"])),
        ),
        EXACT,
        EXACT_REFERENCE if analysis == "voom" else "topTable(confint = TRUE)",
    )
    if "lm_curve" in theirs:
        checks.record(
            f"{label}, each series' curve against lm of its samples alone",
            scaled(by_gene("log2_fold_change"), np.asarray(theirs["lm_curve"])),
            EXACT,
            "R lm on the series' samples",
        )


def compare_across(
    case: Case,
    result: Any,
    theirs: dict[str, Any],
    checks: Checks,
    label: str,
    reference: str,
) -> None:
    """adjusted_p_value_across_groups: Benjamini-Hochberg over every cell type and
    series of a test, and over the cell types of an interaction test."""
    from cytepool.stats.multiple_testing import adjust_p_values

    for test in case.tests:
        stacked_p, ours_across = [], []
        for ct, found in theirs["cell_types"].items():
            for label_s, theirs_s in found["series"].items():
                stacked_p.append(vector(theirs_s["tests"][test]["p"]))
                ours_across.append(
                    vector(
                        result.table(ct, test, series=label_s)[
                            "adjusted_p_value_across_groups"
                        ]
                    )
                )
        checks.record(
            f"{label}, adjusted across cell types and series",
            p_scaled(
                np.concatenate(ours_across),
                np.asarray(adjust_p_values(np.concatenate(stacked_p), "bh")),
            ),
            EXACT,
            "R p-values, p.adjust over the stack",
        )
        name = test + "_interaction"
        stacked_i = [
            vector(found["interactions"][name]["p"])
            for found in theirs["cell_types"].values()
            if name in found["interactions"]
        ]
        if stacked_i:
            ours_i = np.concatenate(
                [
                    vector(result.table(ct, name)["adjusted_p_value_across_groups"])
                    for ct, found in theirs["cell_types"].items()
                    if name in found["interactions"]
                ]
            )
            checks.record(
                f"{label}, adjusted across cell types and series",
                p_scaled(
                    ours_i, np.asarray(adjust_p_values(np.concatenate(stacked_i), "bh"))
                ),
                EXACT,
                "R p-values, p.adjust over the stack",
            )


def compare_copies(
    case: Case, analysis: str, result: Any, theirs: dict[str, Any], checks: Checks
) -> None:
    """The recipe for allele copies against limma with R's own columns, and its
    tests against anchors that restate none of them."""
    label = f"copies, limma-{analysis}"
    reference = EXACT_REFERENCE if analysis == "voom" else LIMMA_REFERENCE
    (ct,) = theirs["cell_types"]
    found = theirs["cell_types"][ct]
    theirs_s = found["series"]["all"]
    for test in case.tests:
        compare_test(
            f"{label}, spline, dominance and per-copy slope",
            result.table(ct, test),
            theirs_s["tests"][test],
            test in ONE_CONTRAST,
            checks,
            reference,
        )
    checks.record(
        f"{label}, genotypic test against ~ factor(copies)",
        scaled(result.table(ct, "spline")["f_statistic"], found["copies"]["genotypic"]),
        EXACT,
        "limma F of ~ factor(copies)",
    )
    checks.record(
        f"{label}, dominance test against mu_1 - (mu_0 + mu_2) / 2",
        scaled(
            result.table(ct, "nonlinearity")["f_statistic"],
            found["copies"]["dominance"],
        ),
        EXACT,
        "limma t of the dominance deviation, squared",
    )
    if "slope_lm" in found:
        checks.record(
            f"{label}, per-copy slope against lm on the copies",
            scaled(
                result.table(ct, "linear_trend")["log2_fold_change"], found["slope_lm"]
            ),
            EXACT,
            "R lm of log2(CPM) on the copies",
        )


def compare_dream(
    case: Case, result: Any, theirs: dict[str, Any], checks: Checks
) -> None:
    """Each series' tests and the interaction tests under dream_voom
    against variancePartition with the same contrasts."""
    reference = "variancePartition dream, topTable"
    for ct, found in theirs["cell_types"].items():
        for label_s, tests in found["series"].items():
            for test in case.tests:
                compare_dream_test(
                    result.table(ct, test, series=label_s),
                    tests[test],
                    checks,
                    reference,
                )
        for name, theirs_i in found["interactions"].items():
            compare_dream_test(result.table(ct, name), theirs_i, checks, reference)


def compare_dream_test(
    table: Any, theirs: dict[str, Any], checks: Checks, reference: str
) -> None:
    if "f_statistic" in table and "t" in theirs:
        # An F-test of one contrast: F is the square of topTable's t, on the same df.
        checks.record(
            "crossed_animals, dream: F-statistics",
            scaled(table["f_statistic"], vector(theirs["t"]) ** 2),
            CLOSE,
            reference,
        )
        checks.record(
            "crossed_animals, dream: df and p-values of t-tests and one-contrast "
            "F-tests",
            max(
                scaled(table["df"], theirs["df"]),
                p_scaled(table["p_value"], theirs["p"]),
            ),
            DREAM_DF,
            reference,
        )
        return
    if "F" in theirs:
        # dream reads every gene's p-value of an F-test of several contrasts on the
        # first gene's df, where CytePool gives each gene its own: F is compared.
        checks.record(
            "crossed_animals, dream: F-statistics",
            scaled(table["f_statistic"], theirs["F"]),
            CLOSE,
            reference,
        )
        return
    checks.record(
        "crossed_animals, dream: estimates and t",
        max(
            scaled(table["log2_fold_change"], theirs["logFC"]),
            scaled(table["t"], theirs["t"]),
        ),
        CLOSE,
        reference,
    )
    checks.record(
        "crossed_animals, dream: df and p-values of t-tests and one-contrast F-tests",
        max(scaled(table["df"], theirs["df"]), p_scaled(table["p_value"], theirs["p"])),
        DREAM_DF,
        reference,
    )


# Information.


def samples_information(result: Any, theirs: dict[str, Any]) -> tuple[str, ...]:
    """The spline-by-factor F on the samples beside the spline interaction on the
    dose groups' means, under limma-trend."""
    agree, total, correlations = 0, 0, []
    features = result.cube.features["feature_id"]
    for ct, found in theirs.items():
        table = result.table(ct, "spline_interaction")
        # R's filter of the samples' design keeps other genes: compare those both keep.
        genes = features[vector(found["genes"]).astype(int) - 1].tolist()
        row_of = {gene: row for row, gene in enumerate(genes)}
        ours_ids = table["feature_id"].tolist()
        both = [gene for gene in ours_ids if gene in row_of]
        ours_p = np.asarray(table["p_value"])[[ours_ids.index(g) for g in both]]
        their_p = vector(found["p"])[[row_of[g] for g in both]]
        agree += int(np.sum((ours_p <= CALLED) == (their_p <= CALLED)))
        total += ours_p.size
        correlations.append(
            float(np.corrcoef(np.log10(ours_p), np.log10(their_p))[0, 1])
        )
    return (
        "crossed, limma-trend: spline interaction on the dose groups' means against "
        "the spline-by-factor F on the samples (~ series * ns(dose)), the genes both "
        f"filters keep; same call at p <= 0.05 for {agree} of {total} genes",
        "limma User's Guide 9.6.2",
        f"correlation of log10 p {min(correlations):.3f} to {max(correlations):.3f}",
        "n/a",
        "info",
    )


def null_information() -> list[tuple[str, ...]]:
    """The interaction tests on series pairs that share one truth,
    with unequal replicates: the share of p-values at most 0.05 and 0.01, and the
    largest distance of their distribution from the uniform's."""
    doses = [0.0, 0.1, 1.0, 10.0, 30.0]
    names = (
        "spline_interaction",
        "linear_trend_interaction",
        "dose_groups_interaction",
    )
    found: dict[str, list[np.ndarray]] = {name: [] for name in names}
    seeds = np.random.SeedSequence(20261705).generate_state(NULL_PAIRS)
    for seed in seeds.tolist():
        cube, _ = simulate_dose_series(
            doses, replicates=6, cell_types=1, cells=100.0, n_genes=300, rng=seed
        )
        replicate = [int(s.split("_r")[1]) for s in cube.samples["sample_id"]]
        series = ["a" if r <= 3 else "b" for r in replicate]
        keep = np.array(
            [
                not (s == "b" and r == 6 and dose in (1.0, 30.0))
                for s, r, dose in zip(
                    series, replicate, cube.samples["dose"].tolist(), strict=True
                )
            ]
        )
        samples = cube.samples.with_columns({"series": series}).filter(keep)
        result = dose_response(
            cube,
            Design(samples, "~ 1"),
            dose=AXIS,
            by="series",
            tests=["spline", "linear_trend", "dose_groups"],
        )
        for name in names:
            found[name].append(np.asarray(result.table(None, name)["p_value"]))
    rows = []
    for name in names:
        p = np.sort(np.concatenate(found[name]))
        uniform = np.arange(1, p.size + 1) / p.size
        distance = float(np.max(np.abs(p - uniform)))
        rows.append(
            (
                f"{name} under the null, {NULL_PAIRS} series pairs x 300 genes that "
                "share one truth, 3 and 2 to 3 replicates: share of p <= 0.05 and "
                "<= 0.01; largest distance from the uniform distribution",
                "the simulated truth",
                f"{np.mean(p <= 0.05):.4f}, {np.mean(p <= 0.01):.4f}; {distance:.4f}",
                "n/a",
                "info",
            )
        )
    return rows


def spread_information() -> list[tuple[str, ...]]:
    """Each series' spline test of flat genes when series b varies more than series
    a, against each series fitted alone, and the spline interaction test of every
    gene, which is null: replicates 1 to 3 of a simulation of biological SD 0.25 are
    series a, and replicates 4 to 6 of the same simulation with a larger SD, the same
    curves and gene levels, series b."""
    doses = [0.0, 0.1, 1.0, 10.0, 30.0]
    rows = []
    for sd in (0.4, 0.6):
        joint: dict[str, dict[str, list[np.ndarray]]] = {
            way: {"a": [], "b": []} for way in ("plain", "quality", "alone")
        }
        interactions: list[np.ndarray] = []
        seeds = np.random.SeedSequence(20261708).generate_state(SPREAD_DATASETS)
        for seed in seeds.tolist():
            draws = [
                simulate_dose_series(
                    doses,
                    replicates=6,
                    cell_types=1,
                    cells=100.0,
                    n_genes=400,
                    biological_sd=spread,
                    rng=seed,
                )
                for spread in (0.25, sd)
            ]
            (low, truth), (high, _) = draws
            replicate = np.array(
                [int(s.split("_r")[1]) for s in low.samples["sample_id"]]
            )
            later = replicate > 3
            counts = np.array(low.layer("counts"))
            counts[:, later] = np.asarray(high.layer("counts"))[:, later]
            cells = np.array(low.n_cells)
            cells[later] = np.asarray(high.n_cells)[later]
            samples = low.samples.with_columns(
                {"series": np.where(later, "b", "a").tolist()}
            )
            cube = Cube(
                {"counts": counts},
                samples=samples,
                groups={"group_id": low.groups["group_id"].tolist()},
                features={"feature_id": low.features["feature_id"].tolist()},
                n_cells=cells,
            )
            genes = truth.table("cell_type_1")
            flat = set(
                np.asarray(genes["feature_id"])[np.asarray(genes["shape"]) == "flat"]
            )
            for way, options in (("plain", {}), ("quality", {"quality_weights": True})):
                result = dose_response(
                    cube,
                    Design(samples, "~ 1"),
                    dose=AXIS,
                    by="series",
                    tests=["spline"],
                    **options,
                )
                for label in ("a", "b"):
                    table = result.table(None, "spline", series=label)
                    keep = np.isin(table["feature_id"], list(flat))
                    joint[way][label].append(np.asarray(table["p_value"])[keep])
                if way == "plain":
                    interactions.append(
                        np.asarray(result.table(None, "spline_interaction")["p_value"])
                    )
            for label in ("a", "b"):
                alone = dose_response(
                    cube,
                    Design(samples.filter(samples["series"] == label), "~ 1"),
                    dose=AXIS,
                    tests=["spline"],
                )
                table = alone.table(None, "spline")
                keep = np.isin(table["feature_id"], list(flat))
                joint["alone"][label].append(np.asarray(table["p_value"])[keep])

        def share(way: str, label: str) -> str:
            return f"{np.mean(np.concatenate(joint[way][label]) <= 0.05):.4f}"

        rows.append(
            (
                f"each series' spline test of flat genes, series b's biological SD "
                f"{sd / 0.25:.1f} times a's, {SPREAD_DATASETS} datasets x 400 genes, "
                "3 replicates per dose: share of p <= 0.05 in a and b, in one fit; "
                "with quality_weights=True; each series alone; and of "
                "spline_interaction, every gene",
                "the simulated truth",
                f"{share('plain', 'a')}, {share('plain', 'b')}; "
                f"{share('quality', 'a')}, {share('quality', 'b')}; "
                f"{share('alone', 'a')}, {share('alone', 'b')}; "
                f"{np.mean(np.concatenate(interactions) <= 0.05):.4f}",
                "n/a",
                "info",
            )
        )
    return rows


# Output.


def table_rows(checks: Checks) -> tuple[list[tuple[str, ...]], int]:
    rows, failures = [], 0
    for family, value in checks.largest.items():
        tolerance = checks.tolerances[family]
        passed = value <= tolerance
        failures += not passed
        identical = tolerance == 0.0
        shown = "0 mismatches" if identical and passed else f"{value:.1e}"
        rows.append(
            (
                f"{family} ({checks.counts[family]} comparisons)",
                checks.references[family],
                shown,
                "identical" if identical else f"{tolerance:g}",
                "pass" if passed else "FAIL",
            )
        )
    for line in checks.mismatches:
        print(f"differs: {line}")
    return rows, failures


def trimmed(job: dict[str, Any]) -> dict[str, Any]:
    """A job's results with the curves and each dose of the first genes only, which
    keep the fixture small."""
    found = json.loads(json.dumps(job))
    for values in found["cell_types"].values():
        for series in values["series"].values():
            for key in ("curve", "each_dose"):
                for name, rows in series.get(key, {}).items():
                    if name != "at":
                        series[key][name] = rows[:FIXTURE_GENES]
            if "lm_curve" in series:
                series["lm_curve"] = series["lm_curve"][:FIXTURE_GENES]
    return found


def write_fixtures(
    cases: dict[str, Case], limma: dict[str, Any], dream: dict[str, Any]
) -> None:
    FIXTURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, case in cases.items():
        payload = {
            "case": r_case(case),
            "features": case.cube.features["feature_id"].tolist(),
            "by": case.by,
            "design": {
                "random": [str(effect) for effect in case.design.random],
                "samples": {
                    column: case.design.samples[column].tolist()
                    for column in case.design.samples.columns
                },
            },
        }
        if name == "crossed_animals":
            payload["reference"] = dream["dream"]
            payload["versions"] = dream["versions"]
        else:
            payload["reference"] = {
                analysis: trimmed(limma["jobs"][f"{name}_{analysis}"])
                for analysis in ("voom", "trend")
            }
            payload["versions"] = limma["versions"]
        path = FIXTURE_DIRECTORY / f"{name}.json"
        path.write_text(json.dumps(payload))
        print(f"wrote {path.relative_to(FIXTURE_DIRECTORY.parents[2])}")


def benchmark() -> None:
    """The joint fit of two series against limma_voom of the same cube with a dose
    group of each series and dose, 10,000 genes x 2 series x 9 dose groups x 3, 4
    cell types, as PR 7's target compares dose_response with limma_voom."""
    doses = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    parts = [
        simulate_dose_series(
            doses, replicates=3, cell_types=4, cells=300.0, n_genes=10_000, rng=seed
        )[0]
        for seed in (20261706, 20261707)
    ]
    cube = stacked([(parts[0], "WT"), (parts[1], "KO")], "genotype")
    samples = cube.samples.with_columns(
        {
            "cell": [
                f"{g}_{d:g}"
                for g, d in zip(
                    cube.samples["genotype"].tolist(),
                    cube.samples["dose"].tolist(),
                    strict=True,
                )
            ]
        }
    )
    cells_design = Design(samples, "~ cell")
    columns = list(cells_design.columns[1:])

    def baseline() -> Any:
        return limma_voom(
            cube, cells_design, contrasts=columns, f_tests={"cells": columns}
        )

    def crossed() -> Any:
        return dose_response(cube, Design(samples, "~ 1"), dose=AXIS, by="genotype")

    timings = {}
    for name, run in (("baseline", baseline), ("crossed", crossed)):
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
        "| limma_voom of a dose group per series and dose, an F-test, 4 cell types | "
        f"{timings['baseline']:.2f} |"
    )
    print(
        "| dose_response with by, two series and their differences, 4 cell types | "
        f"{timings['crossed']:.2f} |"
    )
    print(f"ratio {timings['crossed'] / timings['baseline']:.2f} (target 1.5)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write-fixtures", action="store_true", help="write fixtures")
    parser.add_argument("--benchmark", action="store_true", help="time the joint fit")
    arguments = parser.parse_args()
    if arguments.benchmark:
        benchmark()
        return 0
    cases = {
        "crossed": crossed_case(),
        "crossed_animals": animals_case(),
        "copies": copies_case(),
    }
    payload = {
        "min_cells": MIN_CELLS,
        "cases": {name: r_case(case) for name, case in cases.items()},
        "jobs": {
            f"{name}_{analysis}": {"case": name, "analysis": analysis}
            for name in ("crossed", "copies")
            for analysis in ("voom", "trend")
        },
    }
    limma = run_r(LIMMA, payload, "RSCRIPT")
    rows = run_r(ROWS, payload, "RSCRIPT")
    dream = run_r(DREAM, payload | {"rows": rows}, "DREAM_RSCRIPT")
    on_samples = run_r(SAMPLES, payload, "RSCRIPT")
    versions = limma["versions"] | dream["versions"]
    print(
        "Reference: "
        + ", ".join(f"{name} {version}" for name, version in versions.items())
    )
    checks = Checks()
    runs = {}
    for name in ("crossed", "copies"):
        for analysis in ("voom", "trend"):
            result = ours(cases[name], analysis)
            runs[f"{name}_{analysis}"] = result
            theirs = limma["jobs"][f"{name}_{analysis}"]
            checks.same(
                "the order of the series",
                f"{name}, {analysis}",
                name == "copies"
                or list(dict.fromkeys(result.summary["series"].tolist()))
                == list(np.atleast_1d(theirs["levels"])),
                "R sort()",
            )
            if name == "copies":
                compare_copies(cases[name], analysis, result, theirs, checks)
            else:
                compare_limma(cases[name], analysis, result, theirs, checks)
    compare_dream(
        cases["crossed_animals"],
        ours(cases["crossed_animals"], "dream"),
        dream["dream"],
        checks,
    )
    rows, failures = table_rows(checks)
    rows.append(samples_information(runs["crossed_trend"], on_samples))
    rows += null_information()
    rows += spread_information()
    print("| check | reference | value | tolerance | result |")
    print("| --- | --- | --- | --- | --- |")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    if arguments.write_fixtures:
        if failures:
            print("not writing fixtures: some checks failed")
        else:
            write_fixtures(cases, limma, dream)
    print(f"{len(rows)} checks, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
