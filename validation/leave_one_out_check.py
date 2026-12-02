"""Check leave_one_out_check against limma run without each sample, the public
functions run on each series without the sample, and ETAP's minimums and the summary
coded in R; and set the spread of its runs beside that of repeated series.

Series simulated by ``simulate_dose_series`` from fixed seeds:

- ``fixture`` (seed 20262303): the vehicle and 0.1, 1 and 10 ug/kg x 3, one cell type
  of 150 genes of which 30% respond, 300 cells per profile, analysed with the
  dose-group gate, ``models="epa"`` and a BMR of 1.349 SD. R reads its counts without
  each sample and keeps the samples of 10 cells or more and some counts, then runs
  edgeR's ``filterByExpr`` and ``calcNormFactors``, ``voom`` with an adaptive span and
  ``lmFit`` on the dose groups, and the F-test of the doses against the vehicle,
  exact under voom's weights (each gene's ``lm.wfit``), with Benjamini-Hochberg at 5%.
- ``nine doses`` (seed 20262301): the vehicle and 8 half-log doses from 0.01 to
  30 ug/kg x 3, two cell types of 600 genes of which 30% respond, 300 cells per
  profile, with 150 gene sets: 30 of 20 responsive genes of neighbouring true BMDs
  and 10 flat genes, and 120 of 10 to 60 genes at random. Analysed on the gate's path
  (``models="epa"``, 1.349 SD) in both cell types, and under ``rules="etap_2024"`` in
  the first, with every replicate and with the replicates of the TCDD guide's livers
  (3, 2, 2, 3, 3, 3, 2, 3, 3), whose runs leave a dose with one sample.
- ``repeats`` (seed 20262302): one truth, 36 replicates per dose at the nine doses,
  one cell type of 1,000 genes of which 30% respond, 300 cells per profile, split into
  12 independent repeats of 3 per dose, each analysed on the gate's path with the six
  rules and the series' gene sets; the check runs on 6 of them.

Each run of the check is compared with :func:`~cytepool.dose_response` and
:func:`~cytepool.points_of_departure` called by this script on a design of the
sample table without the sample, with the analysis's arguments. R 4.4.3 codes ETAP's
minimums from US EPA (2024), a dose level of fewer than 2 passing samples left out
and a cell type of fewer than 3 passing vehicle samples, or of fewer than 3 dose
groups, not modelled, and the check's summary from the runs' values: the share of
finite values, and the lowest and highest value that is not missing, minus infinity
included, with every sample whose run gave it. The repeats give information rows:
for each rule, the spread of log10 values over the 12 repeats beside the spread and
range of the leave-one-out values, and what bootstrap draws of the replicates and
subsets of 2 of 3 per dose give on one repeat; and the spread of ETAP's values over 6
seeds of its permutations, its Monte Carlo error alone.

Tiers: exact (1e-10) for limma's p-values, compared as their difference over
p max(1, |log p|); identical for genes, calls, values, statuses, reasons, doses and
the summary. Information rows have no tolerance.

Requirements:
    Python 3.13 with numpy and numba, run from the repository root.
    R 4.4 with limma, edgeR and jsonlite (``RSCRIPT``, by default ``Rscript``).

Usage:
    PYTHONPATH=. python validation/leave_one_out_check.py
    PYTHONPATH=. python validation/leave_one_out_check.py --write-fixtures
    PYTHONPATH=. python validation/leave_one_out_check.py --benchmark
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cytepool.benchmark_responses import BenchmarkResponse
from cytepool.cube import Cube
from cytepool.design import Design
from cytepool.dose_axes import DoseAxis
from cytepool.dose_responses import dose_response
from cytepool.leave_one_out_checks import LeaveOneOutCheck, leave_one_out_check
from cytepool.simulated_dose_series import simulate_dose_series
from cytepool.stats.linear_models import fit_linear_model
from cytepool.table import Table
from cytepool.transcriptomic_points_of_departure import (
    PointsOfDeparture,
    points_of_departure,
)

FIXTURE_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "tests" / "data" / "leave_one_out_check"
)
EXACT = 1e-10
SEEDS = {"nine doses": 20262301, "repeats": 20262302, "fixture": 20262303}
NINE_DOSES = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
TCDD_REPLICATES = [3, 2, 2, 3, 3, 3, 2, 3, 3]
AXIS = DoseAxis("dose", unit="ug/kg", metric="administered")
BMR = BenchmarkResponse.sd(1.349)
GATE_PATH = {"models": "epa", "bmr": BMR}
RULES = (
    "ntp_2018",
    "etap_2024",
    "5th_percentile",
    "25th_gene",
    "first_mode",
    "lowest_consistent_response_dose",
)
MIN_CELLS = 10
FDR = 0.05
N_REPEATS = 12
CHECKED_REPEATS = 6
DRAWS = 10
MONTE_CARLO_SEEDS = 6

R_PROGRAM = r"""
suppressPackageStartupMessages({library(limma); library(edgeR); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = TRUE)
out <- list(versions = as.list(c(R = as.character(getRversion()), sapply(
  c("limma", "edgeR"), function(p) as.character(packageVersion(p))))))

# The gate of a cell type on its samples but one: the samples of enough cells and
# some counts, filterByExpr and calcNormFactors on them, voom with an adaptive span,
# lmFit on an intercept and an indicator of each treated dose, and the F-test of the
# doses against the vehicle, exact under voom's weights, with BH at the FDR.
limma_gate <- function(job, left_out) {
  keep_samples <- which(job$n_cells >= input$min_cells & colSums(job$counts) > 0 &
                        job$sample_id != left_out)
  dose <- job$dose[keep_samples]; y <- job$counts[, keep_samples, drop = FALSE]
  treated <- sort(unique(dose[dose > 0]))
  X <- cbind(1, sapply(treated, function(k) as.numeric(dose == k)))
  dge <- DGEList(y); keep <- filterByExpr(dge, design = X)
  dge <- dge[keep, , keep.lib.sizes = FALSE]; dge <- calcNormFactors(dge)
  v <- voom(dge, X, adaptive.span = TRUE)
  k <- length(treated); L <- rbind(rep(0, k), diag(k))
  eb <- eBayes(contrasts.fit(lmFit(v, X), L))
  s2 <- eb$s2.post; df2 <- eb$df.residual + eb$df.prior
  f <- sapply(seq_len(nrow(v$E)), function(g) {
    w <- lm.wfit(X, v$E[g, ], v$weights[g, ])
    V <- chol2inv(qr.R(w$qr)); est <- crossprod(L, w$coefficients)
    drop(crossprod(est, solve(crossprod(L, V %*% L), est))) / k / s2[g]
  })
  p <- pf(f, k, df2, lower.tail = FALSE)
  list(left_out = left_out, genes = which(keep), p_values = p,
       calls = p.adjust(p, "BH") <= input$fdr)
}
out$limma <- lapply(input$limma$left_out, function(s) limma_gate(input$limma, s))

# ETAP's minimums in each run: the samples of the cell type but the one left out; a
# dose level of fewer than 2 of them left out; not modelled with fewer than 3 vehicle
# samples, or fewer than 3 dose groups left.
etap_run <- function(job, left_out) {
  kept <- job$used & job$sample_id != left_out
  counts <- table(job$dose[kept])
  levels <- as.numeric(names(counts))[counts >= 2]
  vehicle <- sum(job$dose[kept] == 0)
  modelled <- vehicle >= 3 && length(levels) >= 3
  list(left_out = left_out, modelled = modelled,
       n_dose_groups = if (modelled) length(levels) else NA,
       lowest_dose = if (modelled) min(levels[levels > 0]) else NA,
       top_dose = if (modelled) max(levels) else NA)
}
out$etap <- lapply(input$etap, function(job)
  lapply(job$left_out, function(s) etap_run(job, s)))

# The summary of a rule's runs: the share of finite values, and the lowest and the
# highest value that is not missing, -Inf included, with every sample whose run gave
# it, in the runs' order.
summary_of <- function(job) {
  v <- as.numeric(job$values); v[job$below] <- -Inf
  held <- !is.na(v)
  end <- function(f) {
    if (!any(held)) return(list(value = NA, samples = ""))
    value <- f(v[held])
    list(value = if (is.infinite(value)) "-Inf" else value,
         samples = paste(job$samples[which(held & v == value)], collapse = "; "))
  }
  list(share = mean(is.finite(v)), lowest = end(min), highest = end(max))
}
out$summaries <- lapply(input$summaries, summary_of)
write_json(out, args[[2]], digits = I(17), auto_unbox = TRUE, na = "null")
"""


# The series.


@dataclass(frozen=True)
class Series:
    """A simulated series, its truth and its gene sets."""

    name: str
    cube: Cube
    truth: Any
    sets: dict[str, list[str]]


def planted_sets(cube: Cube, truth: Any, group: str, seed: int) -> dict[str, list[str]]:
    """30 sets of 20 responsive genes of neighbouring true BMDs and 10 flat genes, and
    120 sets of 10 to 60 genes at random."""
    rng = np.random.default_rng([seed, 1])
    ids = cube.features["feature_id"].tolist()
    bmd = np.asarray(truth.table(group)["bmd_expression_sd"], dtype=np.float64)
    responsive = np.flatnonzero(np.isfinite(bmd))
    flat = np.flatnonzero(~np.isfinite(bmd))
    ordered = responsive[np.argsort(bmd[responsive], kind="stable")]
    sets: dict[str, list[str]] = {}
    for i in range(30):
        chunk = ordered[np.arange(i, i + 20) % ordered.size]
        members = [*chunk.tolist(), *rng.choice(flat, 10, replace=False).tolist()]
        sets[f"planted_{i:02d}"] = sorted(ids[j] for j in members)
    for i in range(120):
        members = rng.choice(len(ids), int(rng.integers(10, 61)), replace=False)
        sets[f"random_{i:03d}"] = sorted(ids[j] for j in members)
    return sets


def nine_doses() -> Series:
    seed = SEEDS["nine doses"]
    cube, truth = simulate_dose_series(
        NINE_DOSES,
        replicates=3,
        cell_types=["hepatocyte", "kupffer"],
        cells=300.0,
        n_genes=600,
        responsive=0.3,
        rng=seed,
    )
    return Series(
        "nine doses", cube, truth, planted_sets(cube, truth, "hepatocyte", seed)
    )


def fixture_series() -> Series:
    seed = SEEDS["fixture"]
    cube, truth = simulate_dose_series(
        [0.0, 0.1, 1.0, 10.0],
        replicates=3,
        cell_types=1,
        cells=300.0,
        n_genes=150,
        responsive=0.3,
        rng=seed,
    )
    return Series("fixture", cube, truth, {})


def tcdd_replicates(samples: Table) -> Table:
    """The sample table with the replicates of the TCDD guide's livers at each dose."""
    keep = []
    for i, sample in enumerate(samples["sample_id"].tolist()):
        dose_index, replicate = sample[1:].split("_r")
        if int(replicate) <= TCDD_REPLICATES[int(dose_index)]:
            keep.append(i)
    return samples.take(keep)


@dataclass
class Case:
    """One analysis of a series and its check."""

    label: str
    series: Series
    samples: Table
    options: dict[str, Any]
    groups: list[str]
    points: PointsOfDeparture
    check: LeaveOneOutCheck
    seconds: float


def analysed(
    series: Series,
    samples: Table,
    options: dict[str, Any],
    groups: list[str] | None = None,
    seed: int | None = None,
) -> PointsOfDeparture:
    result = dose_response(
        series.cube,
        Design(samples, "~ 1"),
        dose=AXIS,
        groups=groups,
        rng=SEEDS[series.name] if seed is None else seed,
        **options,
    )
    return points_of_departure(
        result,
        gene_sets=series.sets or None,
        rules=list(RULES) if series.sets else list(RULES[2:]),
        n_random_collections=0,
    )


def case(
    label: str,
    series: Series,
    samples: Table,
    options: dict[str, Any],
    groups: list[str] | None = None,
) -> Case:
    points = analysed(series, samples, options, groups)
    start = time.perf_counter()
    check = leave_one_out_check(points)
    seconds = time.perf_counter() - start
    held = list(dict.fromkeys(check.summary["group_id"].tolist()))
    return Case(label, series, samples, options, held, points, check, seconds)


# R.


def run_r(payload: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "input.json").write_text(json.dumps(payload))
        (root / "program.R").write_text(R_PROGRAM)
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


def limma_job(series: Series, check: LeaveOneOutCheck) -> dict[str, Any]:
    """The fixture's counts, cells and doses in the cube's order, and the samples its
    check left out."""
    cube = series.cube
    return {
        "sample_id": cube.samples["sample_id"].tolist(),
        "dose": np.asarray(cube.samples["dose"], dtype=np.float64).tolist(),
        "counts": cube.layer("counts", 0).T.astype(int).tolist(),
        "n_cells": np.asarray(cube.n_cells)[:, 0].astype(int).tolist(),
        "left_out": check.table("cell_type_1")["sample_id"].tolist(),
    }


def etap_job(found: Case, group: str) -> dict[str, Any]:
    """A cell type's samples, which of them it used and their doses, for R."""
    assert found.points.result is not None
    report = found.points.result.design_report.samples
    rows = np.flatnonzero(report["group_id"] == group)
    return {
        "sample_id": [str(report["sample_id"][i]) for i in rows],
        "dose": [float(report["dose"][i]) for i in rows],
        "used": [bool(report["used"][i]) for i in rows],
        "left_out": found.check.table(group)["sample_id"].tolist(),
    }


def summary_jobs(cases: list[Case]) -> dict[str, dict[str, Any]]:
    """Each rule's runs of each cell type: the values, with -inf given apart, since
    JSON holds no infinity, and the samples left out; keyed by their order, since R
    reads a list of objects as a data frame."""
    jobs: list[dict[str, Any]] = []
    for found in cases:
        for group in found.groups:
            table = found.check.table(group)
            for rule in RULES:
                name = f"point_of_departure_{rule}"
                if name not in table.columns:
                    continue
                values = np.asarray(table[name], dtype=np.float64)
                jobs.append(
                    {
                        "values": [
                            None if math.isinf(v) or math.isnan(v) else v
                            for v in values.tolist()
                        ],
                        "below": (values == -np.inf).tolist(),
                        "samples": table["sample_id"].tolist(),
                    }
                )
    return {f"{i:04d}": job for i, job in enumerate(jobs)}


# The comparisons.


@dataclass
class Rows:
    """The rows of the printed table, and how many failed."""

    rows: list[tuple[str, ...]] = field(default_factory=list)
    failed: int = 0

    def bounded(self, check: str, reference: str, value: float, bound: float) -> None:
        passed = bool(value <= bound)
        self.failed += not passed
        self.rows.append(
            (
                check,
                reference,
                f"{value:.1e}",
                f"{bound:g}",
                "pass" if passed else "FAIL",
            )
        )

    def identical(
        self, check: str, reference: str, mismatches: int, total: int
    ) -> None:
        passed = mismatches == 0
        self.failed += not passed
        self.rows.append(
            (
                check,
                reference,
                f"{mismatches:,} mismatches of {total:,}",
                "identical",
                "pass" if passed else "FAIL",
            )
        )

    def information(self, check: str, reference: str, value: str) -> None:
        self.rows.append((check, reference, value, "n/a", "info"))


def p_scaled(ours: Any, reference: Any) -> float:
    """The largest difference of p-values over p max(1, |log p|)."""
    a, b = np.asarray(ours, dtype=float), np.asarray(reference, dtype=float)
    if a.shape != b.shape:
        return np.inf
    tiny = np.maximum(b, 1e-300)
    scale = tiny * np.maximum(1.0, np.abs(np.log(tiny)))
    return float(np.max(np.abs(a - b) / scale)) if a.size else 0.0


def same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


def compared(summary: Table, row: int) -> float:
    """A rule's value as the check's runs give it: -inf for ETAP's no value of a set
    whose median BMD lies more than 3-fold below the lowest dose."""
    if summary["status"][row] == "no value" and summary["gene_set"][row]:
        return -math.inf
    return float(summary["point_of_departure"][row])


def compare_limma(
    series: Series, found: Case, theirs: list[dict[str, Any]], rows: Rows
) -> None:
    """Each run's gate, called directly on the series without the sample, against
    limma's; and the genes each run of the check passes against limma's calls."""
    table = found.check.table("cell_type_1")
    features = series.cube.features["feature_id"].tolist()
    genes = calls = 0
    worst = 0.0
    counted = 0
    for row, run in enumerate(theirs):
        sample = run["left_out"]
        again = dose_response(
            series.cube,
            Design(without(found.samples, sample), "~ 1"),
            dose=AXIS,
            gate={"test": "dose_groups"},
            rng=SEEDS["fixture"],
        )
        gate = again.table("cell_type_1", "gate")
        expected = [features[i - 1] for i in np.atleast_1d(run["genes"])]
        genes += gate["feature_id"].tolist() != expected
        calls += np.asarray(gate["passes_gate"], dtype=bool).tolist() != list(
            np.atleast_1d(run["calls"])
        )
        worst = max(worst, p_scaled(gate["p_value"], np.atleast_1d(run["p_values"])))
        counted += table["n_genes_passing_gate"][row] != float(
            np.sum(np.atleast_1d(run["calls"]))
        )
    n = len(theirs)
    rows.identical(
        f"fixture (seed {SEEDS['fixture']}): each run's genes tested and calls, the "
        f"dose-group gate called on the series without the sample ({n} runs)",
        "limma voom and lmFit without the sample, BH",
        genes + calls,
        2 * n,
    )
    rows.bounded(
        f"fixture: each run's gate p-values ({n} runs)",
        "lm.wfit with voom's weights, eBayes, pf",
        worst,
        EXACT,
    )
    rows.identical(
        f"fixture: the number of genes each run of the check passes through the gate "
        f"({n} runs)",
        "limma's calls without the sample",
        int(counted),
        n,
    )


def without(samples: Table, sample: str) -> Table:
    ids = samples["sample_id"].tolist()
    return samples.take([i for i, s in enumerate(ids) if s != sample])


def compare_runs(found: Case, rows: Rows) -> None:
    """Each run against dose_response and points_of_departure on the series without
    its sample, with the analysis's arguments: the genes its gate passes, the genes
    that entered, the curves' dose groups, lowest and top dose, the run's reason, and
    each rule's value and reason."""
    series = found.series
    table_of = {group: found.check.table(group) for group in found.groups}
    samples = sorted(
        {s for table in table_of.values() for s in table["sample_id"].tolist()},
        key=found.samples["sample_id"].tolist().index,
    )
    mismatches = total = 0
    for sample in samples:
        again = analysed(
            series, without(found.samples, sample), found.options, found.groups
        )
        summary = again.summary
        result = again.result
        assert result is not None
        for group in found.groups:
            table = table_of[group]
            if sample not in table["sample_id"].tolist():
                continue
            row = table["sample_id"].tolist().index(sample)
            mine = np.flatnonzero(summary["group_id"] == group)
            gate = result.tables.get((group, "gate"))
            passing = math.nan if gate is None else float(np.sum(gate["passes_gate"]))
            first = int(mine[0])
            # A run's reason: why its rules read no genes, or why none entered them.
            entered = float(summary["n_genes_entered"][first])
            whole = summary["status"][first] == "not analysed" or entered == 0.0
            reason = str(summary["reason"][first]) if whole else ""
            (entry,) = [e for e in again.provenance["groups"] if e["group_id"] == group]
            doses = entry["doses"]
            checks = [
                same(float(table["n_genes_passing_gate"][row]), passing),
                same(float(table["n_genes_entered"][row]), entered),
                same(
                    float(table["n_dose_groups"][row]),
                    float(len(doses)) if doses else math.nan,
                ),
                same(
                    float(table["lowest_dose"][row]),
                    float(summary["lowest_dose"][first]),
                ),
                same(float(table["top_dose"][row]), float(summary["top_dose"][first])),
                table["reason"][row] == reason,
            ]
            for i in mine.tolist():
                rule = str(summary["rule"][i])
                checks += [
                    same(
                        float(table[f"point_of_departure_{rule}"][row]),
                        compared(summary, i),
                    ),
                    table[f"reason_{rule}"][row] == summary["reason"][i],
                ]
            mismatches += checks.count(False)
            total += len(checks)
    runs = sum(len(t) for t in table_of.values())
    rows.identical(
        f"{found.label}: each run's genes through the gate, genes entered, curves' "
        f"dose groups, lowest and top dose, reason, and value and reason of each rule "
        f"({runs} runs)",
        "dose_response and points_of_departure on the series without the sample",
        mismatches,
        total,
    )


def compare_etap(found: Case, theirs: list[list[dict[str, Any]]], rows: Rows) -> None:
    """Which runs ETAP does not model, and the dose groups, lowest and top dose of the
    others."""
    mismatches = total = 0
    for group, runs in zip(found.groups, theirs, strict=True):
        table = found.check.table(group)
        for row, run in enumerate(runs):
            assert run["left_out"] == table["sample_id"][row]
            modelled = not str(table["reason"][row]).startswith("not modelled")
            checks = [modelled == run["modelled"]]
            if run["modelled"]:
                checks += [
                    table["n_dose_groups"][row] == run["n_dose_groups"],
                    table["lowest_dose"][row] == run["lowest_dose"],
                    table["top_dose"][row] == run["top_dose"],
                ]
            mismatches += checks.count(False)
            total += len(checks)
    not_modelled = sum(not run["modelled"] for runs in theirs for run in runs)
    fewer = sum(
        bool(run["modelled"]) and run["n_dose_groups"] < len(NINE_DOSES)
        for runs in theirs
        for run in runs
    )
    moved = sum(
        bool(run["modelled"]) and run["lowest_dose"] != NINE_DOSES[1]
        for runs in theirs
        for run in runs
    )
    rows.identical(
        f"{found.label}: runs not modelled ({not_modelled}), and each other run's "
        f"dose groups, lowest and top dose ({fewer} with a dose group fewer, {moved} "
        "with another lowest dose)",
        "ETAP's minimums coded in R (US EPA 2024)",
        mismatches,
        total,
    )


def compare_summaries(
    cases: list[Case], theirs: dict[str, dict[str, Any]], rows: Rows
) -> None:
    """The check's summary against R's summary of the same runs."""
    mismatches = total = 0
    jobs = iter(theirs[key] for key in sorted(theirs))
    for found in cases:
        summary = found.check.summary
        for group in found.groups:
            table = found.check.table(group)
            for rule in RULES:
                if f"point_of_departure_{rule}" not in table.columns:
                    continue
                r = next(jobs)
                row = int(
                    np.flatnonzero(
                        (summary["group_id"] == group) & (summary["rule"] == rule)
                    )[0]
                )
                checks = [
                    summary["share_of_runs_with_a_point_of_departure"][row]
                    == r["share"]
                ]
                for end in ("lowest", "highest"):
                    value = r[end]["value"]
                    value = (
                        -math.inf
                        if value == "-Inf"
                        else math.nan
                        if value is None
                        else value
                    )
                    checks += [
                        same(float(summary[f"{end}_point_of_departure"][row]), value),
                        summary[f"samples_left_out_at_{end}"][row] == r[end]["samples"],
                    ]
                mismatches += checks.count(False)
                total += len(checks)
    rows.identical(
        "every check above: each rule's share of runs with a value, lowest and highest "
        "value and the samples of both ends",
        "the summary coded in R from the runs' values",
        mismatches,
        total,
    )


# The repeats.


def log10(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log10(array)


def sd(values: Any) -> float:
    """The sample SD, NaN for fewer than 2 values."""
    array = np.asarray(values, dtype=np.float64)
    return float(np.std(array, ddof=1)) if array.size > 1 else math.nan


def repeat_rows(rows: Rows) -> None:
    """The leave-one-out values of 6 repeats beside the spread of 12, and bootstrap
    draws and subsets of one repeat, as information."""
    seed = SEEDS["repeats"]
    cube, truth = simulate_dose_series(
        NINE_DOSES,
        replicates=36,
        cell_types=1,
        cells=300.0,
        n_genes=1000,
        responsive=0.3,
        rng=seed,
    )
    series = Series(
        "repeats", cube, truth, planted_sets(cube, truth, "cell_type_1", seed)
    )
    samples = cube.samples
    replicate = np.array([int(s.split("_r")[1]) for s in samples["sample_id"].tolist()])
    repeat_of = (replicate - 1) // 3
    repeats = [samples.take(np.flatnonzero(repeat_of == k)) for k in range(N_REPEATS)]
    points = [analysed(series, repeat, GATE_PATH) for repeat in repeats]
    values = np.array(
        [[compared(p.summary, i) for i in range(len(RULES))] for p in points]
    )
    gates = []
    for p in points:
        assert p.result is not None
        gates.append(int(np.sum(p.result.table("cell_type_1", "gate")["passes_gate"])))
    checks = []
    start = time.perf_counter()
    for k in range(CHECKED_REPEATS):
        checks.append(leave_one_out_check(points[k]))
    seconds = time.perf_counter() - start
    n = len(repeats[0])
    for i, rule in enumerate(RULES):
        logged = log10(values[:, i])
        finite = logged[np.isfinite(logged)]
        spread = sd(finite)
        width = float(np.ptp(finite))
        middle = float(np.median(finite))
        sds, widths, holds, next_holds = [], [], 0, 0
        for k, check in enumerate(checks):
            runs = log10(check.table()[f"point_of_departure_{rule}"])
            runs = runs[np.isfinite(runs)]
            if runs.size < 2:
                continue
            sds.append(sd(runs))
            widths.append(float(np.ptp(runs)))
            holds += runs.min() <= middle <= runs.max()
            following = logged[k + 1]
            next_holds += (
                bool(np.isfinite(following)) and runs.min() <= following <= runs.max()
            )
        ratios = np.array(sds) / spread
        jackknife = (n - 1) / math.sqrt(n) * np.array(sds) / spread
        rows.information(
            f"repeats (seed {seed}), {rule}: log10 values over {finite.size} of "
            f"{N_REPEATS} repeats; leave-one-out values of {len(sds)} repeats",
            "the repeats",
            f"repeats SD {spread:.3f}, range {width:.2f}; leave-one-out SD median "
            f"{np.median(sds):.3f} ({ratios.min():.2f} to {ratios.max():.2f} of the "
            f"repeats'), range median {np.median(widths):.2f} ({min(widths) / width:.2f} "
            f"to {max(widths) / width:.2f} of the repeats'); holds the repeats' median "
            f"in {holds} of {len(sds)}, "
            f"the next repeat's value in {next_holds}; jackknife SE {jackknife.min():.1f} "
            f"to {jackknife.max():.1f} times the repeats' SD",
        )
    entered = [float(p.summary["n_genes_entered"][0]) for p in points]
    rows.information(
        f"repeats: genes through the gate and entered, {N_REPEATS} repeats",
        "the repeats",
        f"gate {min(gates)} to {max(gates)} (mean {np.mean(gates):.0f}), entered "
        f"{min(entered):.0f} to {max(entered):.0f}; the {CHECKED_REPEATS} checks took "
        f"{seconds:.0f} s",
    )
    passing = np.concatenate(
        [
            np.asarray(check.table()["n_genes_passing_gate"]) - gates[k]
            for k, check in enumerate(checks)
        ]
    )
    rows.information(
        f"repeats: genes through the gate in the leave-one-out runs of {CHECKED_REPEATS} "
        "repeats, against their repeat's",
        "the repeats",
        f"{passing.min():+.0f} to {passing.max():+.0f} genes (median "
        f"{np.median(passing):+.0f}) against the repeat's {min(gates[:CHECKED_REPEATS])} "
        f"to {max(gates[:CHECKED_REPEATS])}",
    )
    resampled_rows(series, repeats[0], points[0], rows)


def resampled_rows(
    series: Series, repeat: Table, points: PointsOfDeparture, rows: Rows
) -> None:
    """Bootstrap draws of the replicates of each dose, as duplicated profiles under
    new ids, and subsets of 2 of 3 per dose, of one repeat: the genes through the gate
    and entered, and each rule's median against the repeat's value."""
    generator = np.random.default_rng([SEEDS["repeats"], 2])
    cube = series.cube
    doses = np.asarray(repeat["dose"], dtype=np.float64)
    position = {s: i for i, s in enumerate(cube.samples["sample_id"].tolist())}
    rows_of = np.array([position[s] for s in repeat["sample_id"].tolist()])
    counts = np.asarray(cube.layer("counts"))
    cells = np.asarray(cube.n_cells)
    assert points.result is not None
    own = int(np.sum(points.result.table("cell_type_1", "gate")["passes_gate"]))
    truth_values = log10([compared(points.summary, i) for i in range(len(RULES))])
    found: dict[str, list[tuple[int, float, np.ndarray]]] = {
        "bootstrap": [],
        "subset": [],
    }
    for _ in range(DRAWS):
        picked = np.concatenate(
            [
                generator.choice(rows_of[doses == d], size=3, replace=True)
                for d in NINE_DOSES
            ]
        )
        ids = [f"b{j:02d}" for j in range(picked.size)]
        drawn = Cube(
            {"counts": counts[:, picked, :]},
            samples={
                "sample_id": ids,
                "dose": np.asarray(cube.samples["dose"])[picked],
            },
            groups=cube.groups,
            features=cube.features,
            n_cells=cells[picked],
        )
        boot = analysed(
            Series("repeats", drawn, series.truth, series.sets),
            drawn.samples,
            GATE_PATH,
        )
        found["bootstrap"].append(summary_of(boot))
        kept = np.concatenate(
            [
                np.sort(generator.choice(np.flatnonzero(doses == d), 2, replace=False))
                for d in NINE_DOSES
            ]
        )
        found["subset"].append(
            summary_of(analysed(series, repeat.take(kept), GATE_PATH))
        )
    for kind, draws in found.items():
        gates = np.array([gate for gate, _, _ in draws])
        entered = np.array([genes for _, genes, _ in draws])
        logged = np.array([log10(values) for _, _, values in draws])
        shifts = []
        for i, rule in enumerate(RULES):
            column = logged[:, i]
            column = column[np.isfinite(column)]
            shift = (
                float(np.median(column) - truth_values[i]) if column.size else math.nan
            )
            shifts.append(
                f"{rule} {'no value' if math.isnan(shift) else f'{shift:+.2f}'}"
            )
        rows.information(
            f"repeats, one repeat: {DRAWS} "
            + (
                "bootstrap draws of each dose's replicates"
                if kind == "bootstrap"
                else "subsets of 2 of 3 per dose"
            ),
            "the repeat",
            f"gate {gates.min()} to {gates.max()} (mean {gates.mean():.0f}, {gates.mean() / own:.2f} "
            f"times the repeat's {own}); entered {entered.min():.0f} to {entered.max():.0f}; "
            "median log10 value minus the repeat's: " + ", ".join(shifts),
        )


def summary_of(points: PointsOfDeparture) -> tuple[int, float, np.ndarray]:
    assert points.result is not None
    gate = int(np.sum(points.result.table("cell_type_1", "gate")["passes_gate"]))
    values = np.array([compared(points.summary, i) for i in range(len(RULES))])
    return gate, float(points.summary["n_genes_entered"][0]), values


def monte_carlo_rows(found: Case, rows: Rows) -> None:
    """ETAP's values of the full series at 6 seeds of Williams' permutations, beside
    the spread of the leave-one-out values of the same cell type."""
    seeds = [SEEDS["nine doses"] + k for k in range(MONTE_CARLO_SEEDS)]
    values, entered = [], []
    for seed in seeds:
        points = analysed(
            found.series, found.samples, found.options, found.groups, seed
        )
        values.append([compared(points.summary, i) for i in range(len(RULES))])
        entered.append(f"{points.summary['n_genes_entered'][0]:.0f}")
    logged = log10(values)
    table = found.check.table(found.groups[0])
    parts = []
    for i, rule in enumerate(RULES):
        column = logged[:, i][np.isfinite(logged[:, i])]
        runs = log10(table[f"point_of_departure_{rule}"])
        runs = runs[np.isfinite(runs)]
        seed_sd, run_sd = sd(column), sd(runs)
        width = float(np.ptp(column)) if column.size else math.nan
        parts.append(f"{rule} {seed_sd:.3f} (range {width:.2f}) against {run_sd:.3f}")
    rows.information(
        f"{found.label}: SD of log10 values over {MONTE_CARLO_SEEDS} seeds of the "
        "permutations, against the SD of the leave-one-out values",
        "the series at other seeds",
        f"genes entered {', '.join(entered)}; " + "; ".join(parts),
    )


# The fixture.


def write_fixtures(series: Series, limma: dict[str, Any]) -> None:
    """The fixture series and R's gate of each run without a sample."""
    cube = series.cube
    record = {
        "versions": limma["versions"],
        "samples": {
            "sample_id": cube.samples["sample_id"].tolist(),
            "dose": np.asarray(cube.samples["dose"], dtype=float).tolist(),
        },
        "groups": cube.groups["group_id"].tolist(),
        "features": cube.features["feature_id"].tolist(),
        "counts": [
            cube.layer("counts", g).astype(int).tolist() for g in range(cube.n_groups)
        ],
        "n_cells": np.asarray(cube.n_cells).astype(int).tolist(),
        "runs": [
            {
                "left_out": run["left_out"],
                "genes": np.atleast_1d(run["genes"]).tolist(),
                "p_values": np.atleast_1d(run["p_values"]).tolist(),
                "calls": np.atleast_1d(run["calls"]).tolist(),
            }
            for run in limma["limma"]
        ],
    }
    FIXTURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    path = FIXTURE_DIRECTORY / "limma.json"
    path.write_text(json.dumps(record, separators=(",", ":")) + "\n")
    print(f"wrote {path.name} to {FIXTURE_DIRECTORY}")


# The benchmark.


def benchmark() -> None:
    """The check of one cell type of 2,000 genes at 9 doses x 3 on the gate's path,
    beside dose_response and points_of_departure of it, against the weighted fit of
    20,000 genes x 200 samples that linear_models.py --benchmark times."""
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
    cube, truth = simulate_dose_series(
        NINE_DOSES,
        replicates=3,
        cell_types=1,
        cells=300.0,
        n_genes=2000,
        responsive=0.3,
        rng=20262304,
    )
    series = Series(
        "benchmark", cube, truth, planted_sets(cube, truth, "cell_type_1", 20262304)
    )
    analysed(series, cube.samples, GATE_PATH, seed=1)  # compiles
    start = time.perf_counter()
    points = analysed(series, cube.samples, GATE_PATH, seed=1)
    analysis = time.perf_counter() - start
    start = time.perf_counter()
    check = leave_one_out_check(points)
    seconds = time.perf_counter() - start
    runs = len(check.table())
    print(
        f"Baseline: weighted fit_linear_model, 20,000 genes x 200 samples, {baseline:.3f} s"
    )
    print("| step | seconds | baselines |")
    print("| --- | --- | --- |")
    print(
        f"| dose_response and points_of_departure, 2,000 genes x 27 profiles | {analysis:.1f} | {analysis / baseline:.0f} |"
    )
    print(
        f"| leave_one_out_check, {runs} runs and the run with every sample | {seconds:.1f} | {seconds / baseline:.0f} |"
    )


# Main.


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write-fixtures", action="store_true", help="write fixtures")
    parser.add_argument("--benchmark", action="store_true", help="time the check")
    arguments = parser.parse_args()
    if arguments.benchmark:
        benchmark()
        return 0
    fixture = fixture_series()
    limma_case = case(
        "fixture",
        fixture,
        fixture.cube.samples,
        {"gate": {"test": "dose_groups"}, **GATE_PATH},
    )
    nine = nine_doses()
    gate_case = case(
        f"nine doses (seed {SEEDS['nine doses']}), gate",
        nine,
        nine.cube.samples,
        GATE_PATH,
    )
    etap = {"rules": "etap_2024"}
    etap_case = case("nine doses, ETAP", nine, nine.cube.samples, etap, ["hepatocyte"])
    tcdd_case = case(
        "nine doses with the TCDD guide's replicates, ETAP",
        nine,
        tcdd_replicates(nine.cube.samples),
        etap,
        ["hepatocyte"],
    )
    checked = [gate_case, etap_case, tcdd_case]
    payload = {
        "min_cells": MIN_CELLS,
        "fdr": FDR,
        "limma": limma_job(fixture, limma_case.check),
        "etap": {
            "every replicate": etap_job(etap_case, "hepatocyte"),
            "tcdd replicates": etap_job(tcdd_case, "hepatocyte"),
        },
        "summaries": summary_jobs([limma_case, *checked]),
    }
    theirs = run_r(payload)
    print(
        "Reference: "
        + ", ".join(f"{name} {version}" for name, version in theirs["versions"].items())
    )
    rows = Rows()
    compare_limma(fixture, limma_case, theirs["limma"], rows)
    for found in checked:
        compare_runs(found, rows)
    compare_etap(etap_case, [theirs["etap"]["every replicate"]], rows)
    compare_etap(tcdd_case, [theirs["etap"]["tcdd replicates"]], rows)
    compare_summaries([limma_case, *checked], theirs["summaries"], rows)
    monte_carlo_rows(etap_case, rows)
    for found in [limma_case, *checked]:
        runs = sum(len(found.check.table(g)) for g in found.groups)
        rows.information(
            f"{found.label}: the check's time",
            "none",
            f"{found.seconds:.1f} s for {runs} runs and {len(found.groups)} with every sample",
        )
    repeat_rows(rows)
    print("| check | reference | value | tolerance | result |")
    print("| --- | --- | --- | --- | --- |")
    for row in rows.rows:
        print("| " + " | ".join(row) + " |")
    if arguments.write_fixtures:
        if rows.failed:
            print("not writing fixtures: some checks failed")
        else:
            write_fixtures(fixture, theirs)
    print(f"{len(rows.rows)} checks, {rows.failed} failed")
    return 1 if rows.failed else 0


if __name__ == "__main__":
    sys.exit(main())
