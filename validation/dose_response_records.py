"""Check the dose-response records, their files and R-ODAF's rules against the items of
OECD's module 4.3, R's coding of Verheijen et al. (2022), Health Canada's relevance
function, the result's tables, R's and pandas' readers, and reruns.

Data: dose series simulated by ``simulate_dose_series`` from seed 20261601, the
vehicle and 8 half-log doses x 3, 300 genes (30% responsive), in cell types of 500,
100, 12 and 5 cells per profile, the last refused, and a fifth cell type with the
counts of the first that keeps one sample at each treated dose, so that it supports
only description; three donors crossed with dose (seed 20261602); 60 gene sets of 8
genes, 20 of neighbouring responsive genes and 40 at random. Runs: (A) the gate with
the spline, dose-group and Williams-type tests, ``models="epa"``, ``bmr`` 1.349 SD and
ETAP's flags, then ``points_of_departure`` with the gene sets, the study rule and a run
without the top dose; (B) ``rules="etap_2024"`` and (C) ``rules="ntp_2018"``, each with
points of departure; (D) ``dream_voom`` with the donors' random intercepts, without
curves; (E) cell types whose ids hold a tab, a double quote and the word TRUE.

Checks, each ``identical`` unless stated:

- The items of every record (number and title) against the numbers and titles of OECD
  (2023) module 4.3 and items 4.1.4.2 and 4.1.5.3, extracted from the framework's PDF
  (``tests/data/dose_response_records/oecd_2023_items.json``); NA exactly where the
  run did not run the step.
- R-ODAF's rules in each tested cell type of A and B: DESeq2's ratio size factors
  (``estimateSizeFactors``, exact, relative difference at most 1e-10), relevance per
  dose group, spikes per dose group, the quartile rule per dose and the first rule
  each selected gene fails, against the rules of Verheijen et al. (2022, Sec. 4.2)
  coded in R for this check on DESeq2's normalized counts and edgeR's CPM; relevance
  per comparison against ``apply_relevance_filter`` of Health Canada's R-ODAF
  (``R.ODAF.utils/R/get_DESeq_results.R`` at commit 8a56ccd, MIT, its SHA-256
  checked); and the record's rows (statuses, failing genes) against R's verdicts.
  Health Canada removes a gene only when both groups spike, at ``>=``, and sets the
  FDR to 0.05; the record follows the paper (a spike in either group, ``>``, 0.01).
- The values of each record against the inputs: the samples kept per dose and their
  cells, from the cube; the genes tested and selected, from the gate's table; the
  benchmark-dose statuses, counted from the table's rows; the rule sets' counts and
  each point of departure, from their tables; and for the cell type that supports
  only description, the record's bounds and variance and its BMDs' missing bounds.
- The files: each table written read back by Python's csv module, by R's
  ``read.delim`` and by pandas' ``read_csv``, with the column types the manifest
  gives, as the reference page maps them, against the result's tables; the manifest
  against the files (SHA-256, rows, columns); each record file against ``record()``;
  and ``dose_response`` run again from each record file's ``rerun`` alone and the cube
  that its fingerprint names, every table compared.
- Information: the run time of each stage.

Requirements:
    Python 3.13 with numpy, numba and pandas, run from the repository root so that
    ``cytepool`` imports from the working tree, and access to
    raw.githubusercontent.com. R 4.4 or newer with DESeq2, edgeR and jsonlite; set
    RSCRIPT to the Rscript executable when it is not on PATH.

Usage:
    PYTHONPATH=. python validation/dose_response_records.py
    PYTHONPATH=. python validation/dose_response_records.py --write-fixtures
"""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from cytepool import (
    BenchmarkResponse,
    CandidateShapes,
    Cube,
    Design,
    DoseAxis,
    GeneSets,
    Table,
    dose_response,
    dream_voom,
    limma_trend,
    limma_voom,
    points_of_departure,
    simulate_dose_series,
    write_dose_response_records,
)
from cytepool.normalization import (
    cpm,
    first_failed_rule,
    median_ratio_size_factors,
    relevant,
    separated,
    spiked,
)

FIXTURE_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "tests" / "data" / "dose_response_records"
)
SEED = 20261601
DOSES = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
CELLS = {"cells_500": 500.0, "cells_100": 100.0, "cells_12": 12.0, "cells_5": 5.0}
# A cell type with the counts of cells_500 that keeps one sample at each treated dose.
DESCRIPTIVE = "one_sample_per_dose"
GENES = 300
AXIS = DoseAxis("dose", unit="ug/kg", metric="administered")
ANALYSES = {
    "limma_voom": limma_voom,
    "limma_trend": limma_trend,
    "dream_voom": dream_voom,
}
HEALTH_CANADA = (
    "https://raw.githubusercontent.com/R-ODAF/R-ODAF_Health_Canada/"
    "8a56ccd480dbf42df5a8d26a8d2d3fbc07be2a2b/R.ODAF.utils/R/get_DESeq_results.R"
)
HEALTH_CANADA_SHA256 = (
    "e265920e0540e7736f17c16def15c2b35adee2328539a6536077cb98f844b1c5"
)
RULES = {0: "meets", 1: "relevance", 2: "spurious spike", 3: "third quartile"}
NO_TESTS = {"4.3.4.1", "4.3.4.2", "4.3.4.3", "4.3.4.4"}
FIXTURE_CELL_TYPE = "cells_100"

R_PROGRAM = r"""
suppressPackageStartupMessages({
  library(DESeq2); library(edgeR); library(jsonlite)
})
arguments <- commandArgs(trailingOnly = TRUE)
directory <- arguments[[1]]
# Health Canada's file defines three functions and runs nothing when sourced.
source(arguments[[2]])
input <- fromJSON(file.path(directory, "input.json"), simplifyVector = TRUE,
                  simplifyDataFrame = FALSE)
# Verheijen et al. 2022, Sec. 4.2, coded for this check.
spike_threshold <- function(n) 1.4 * n^(-0.66)
relevant_in <- function(values) sum(values >= 1) >= 0.75 * length(values)
spiked_in <- function(values) {
  total <- sum(values)
  total > 0 && max(values) / total > spike_threshold(length(values))
}
apart <- function(vehicle, dose) {
  median(dose) > quantile(vehicle, 0.75, type = 7, names = FALSE) ||
    median(vehicle) > quantile(dose, 0.75, type = 7, names = FALSE)
}
check <- function(case) {
  rows <- case$counts
  if (!is.matrix(rows)) rows <- do.call(rbind, rows)
  counts <- t(rows)
  storage.mode(counts) <- "integer"
  ids <- unlist(case$sample_ids)
  colnames(counts) <- ids
  rownames(counts) <- paste0("feature_", seq_len(nrow(counts)))
  group <- as.integer(unlist(case$groups))
  n_groups <- max(group) + 1L
  samples <- data.frame(group = factor(paste0("dose_group_", group)),
                        original_names = ids, row.names = ids,
                        stringsAsFactors = FALSE)
  dds <- DESeqDataSetFromMatrix(counts, samples, design = ~ group)
  dds <- tryCatch(estimateSizeFactors(dds), error = function(e) NULL)
  defined <- !is.null(dds)
  normalized <- if (defined) counts(dds, normalized = TRUE) else NULL
  # CPM of DESeq2's normalized counts, as Health Canada forms it.
  cpm_values <- edgeR::cpm(if (defined) normalized else counts)
  relevance <- t(sapply(seq_len(n_groups) - 1L, function(k)
    apply(cpm_values[, group == k, drop = FALSE], 1, relevant_in)))
  health_canada <- t(sapply(seq_len(n_groups - 1L), function(k) {
    keep <- group %in% c(0L, k)
    subset <- samples[keep, , drop = FALSE]
    subset$group <- as.character(subset$group)
    apply_relevance_filter(cpm_values[, keep, drop = FALSE], subset,
                           table(subset$group), MinCount = 1, design = "group")
  }))
  result <- list(relevant = relevance, health_canada = health_canada,
                 size_factors_defined = defined)
  if (defined) {
    spikes <- t(sapply(seq_len(n_groups) - 1L, function(k)
      apply(normalized[, group == k, drop = FALSE], 1, spiked_in)))
    separation <- t(sapply(seq_len(n_groups - 1L), function(k)
      sapply(seq_len(nrow(normalized)), function(j)
        apart(normalized[j, group == 0L], normalized[j, group == k]))))
    selected <- as.integer(unlist(case$selected)) + 1L
    result$first_failed_rule <- sapply(selected, function(j) {
      relevant_at <- relevance[1, j] | relevance[-1, j]
      clean_at <- relevant_at & !(spikes[1, j] | spikes[-1, j])
      if (any(clean_at & separation[, j])) return(0L)
      if (!any(relevant_at)) return(1L)
      if (!any(clean_at)) return(2L)
      3L
    })
    result$size_factors <- unname(sizeFactors(dds))
    result$spiked <- spikes
    result$separated <- separation
  }
  result
}
# The written tables, read with the column types of the manifest.
read_back <- function(file) {
  classes <- c(text = "character", number = "numeric", integer = "integer",
               logical = "logical")[unlist(file$types)]
  data <- read.delim(file$path, quote = "\"", na.strings = "NA",
                     colClasses = unname(classes), check.names = FALSE,
                     encoding = "UTF-8")
  lapply(data, function(column) {
    if (is.numeric(column)) {
      ifelse(is.na(column), "NA", ifelse(is.infinite(column),
             ifelse(column > 0, "Inf", "-Inf"), sprintf("%.17g", column)))
    } else if (is.logical(column)) {
      ifelse(is.na(column), "NA", ifelse(column, "TRUE", "FALSE"))
    } else {
      as.list(column)
    }
  })
}
versions <- paste0("R ", R.version$major, ".", R.version$minor, ", DESeq2 ",
                   packageVersion("DESeq2"), ", edgeR ", packageVersion("edgeR"))
writeLines(toJSON(list(cases = lapply(input$cases, check),
                       tables = lapply(input$tables, read_back),
                       versions = versions),
                  auto_unbox = TRUE, digits = NA, matrix = "rowmajor", null = "null",
                  na = "null"),
           file.path(directory, "r.json"))
"""


class Rows:
    """The table of checks."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, ...]] = []

    def identical(self, check: str, reference: str, value: str, same: bool) -> None:
        self.rows.append(
            (check, reference, value, "identical", "pass" if same else "FAIL")
        )

    def exact(self, check: str, reference: str, difference: float) -> None:
        passed = difference <= 1e-10
        self.rows.append(
            (
                check,
                reference,
                f"{difference:.1e}",
                "1e-10",
                "pass" if passed else "FAIL",
            )
        )

    def information(self, check: str, reference: str, value: str) -> None:
        self.rows.append((check, reference, value, "n/a", "info"))

    @property
    def failed(self) -> int:
        return sum(row[-1] == "FAIL" for row in self.rows)


# ---- Inputs and runs ------------------------------------------------------------------


def series() -> tuple[Cube, Cube, GeneSets]:
    """The series, the series with donors, and the gene sets."""
    simulated, truth = simulate_dose_series(
        DOSES,
        replicates=3,
        cell_types=list(CELLS),
        cells=list(CELLS.values()),
        n_genes=GENES,
        responsive=0.3,
        rng=SEED,
    )
    # The fifth cell type: below min_cells (10) in 2 of the 3 samples of each treated
    # dose, so that no treated dose has a replicate.
    counts = np.asarray(simulated.layer("counts"))
    n_cells = np.asarray(simulated.n_cells)
    doses = np.asarray(simulated.samples["dose"])
    sparse = np.where((doses > 0) & (np.arange(doses.size) % 3 > 0), 5, n_cells[:, 0])
    cube = Cube(
        {"counts": np.concatenate([counts, counts[:1]])},
        samples=simulated.samples,
        groups={"group_id": [*CELLS, DESCRIPTIVE]},
        features=simulated.features,
        n_cells=np.column_stack([n_cells, sparse]),
    )
    donors, _ = simulate_dose_series(
        DOSES,
        replicates=3,
        cell_types=["cells_500"],
        cells=[500.0],
        n_genes=GENES,
        donor_sd=0.3,
        rng=SEED + 1,
    )
    donors = donors.with_columns(
        samples={"donor": [f"donor_{i % 3 + 1}" for i in range(donors.n_samples)]}
    )
    generator = np.random.default_rng(SEED + 2)
    ids = cube.features["feature_id"].tolist()
    table = truth.table("cells_500")
    bmds = table["bmd_fold_change"]
    responsive = [
        i for i, shape in enumerate(table["shape"].tolist()) if shape != "flat"
    ]
    order = sorted(responsive, key=lambda i: float(bmds[i]))
    sets = {
        f"neighbours_{k + 1}": [ids[i] for i in order[k * 3 : k * 3 + 8]]
        for k in range(20)
    }
    sets |= {
        f"random_{k + 1}": [ids[i] for i in generator.choice(GENES, 8, replace=False)]
        for k in range(40)
    }
    return cube, donors, GeneSets(sets)


def runs(cube: Cube, donors: Cube, sets: GeneSets) -> dict[str, dict[str, Any]]:
    """The runs, each with the extras its records take."""
    design = Design(cube.samples, "~ 1")
    gate = dose_response(
        cube,
        design,
        dose=AXIS,
        tests=["spline", "dose_groups", "williams"],
        models="epa",
        bmr=BenchmarkResponse.sd(1.349),
        flags="etap_2024",
        rng=SEED,
    )
    found = {
        "A": {
            "result": gate,
            "points_of_departure": points_of_departure(
                gate,
                gene_sets=sets,
                study_rule="lowest",
                without_top_dose=True,
                n_random_collections=100,
                rng=SEED,
            ),
        }
    }
    for name, rules in (("B", "etap_2024"), ("C", "ntp_2018")):
        result = dose_response(cube, design, dose=AXIS, rules=rules, rng=SEED)
        found[name] = {
            "result": result,
            "points_of_departure": points_of_departure(
                result, gene_sets=sets, n_random_collections=100, rng=SEED
            ),
        }
    found["D"] = {
        "result": dose_response(
            donors,
            Design(donors.samples, "~ 1", random=["(1 | donor)"]),
            dose=AXIS,
            analysis=dream_voom,
        )
    }
    odd = Cube(
        {"counts": cube.layer("counts")},
        samples=cube.samples,
        groups={
            "group_id": ['B "naive"\tcells', "TRUE", "cells_12", "cells_5", DESCRIPTIVE]
        },
        features=cube.features,
        n_cells=cube.n_cells,
    )
    found["E"] = {"result": dose_response(odd, Design(odd.samples, "~ 1"), dose=AXIS)}
    return found


def extras(run: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in run.items() if k != "result"}


# ---- Items --------------------------------------------------------------------------


def compare_items(found: dict[str, dict[str, Any]], rows: Rows) -> None:
    extracted = json.loads((FIXTURE_DIRECTORY / "oecd_2023_items.json").read_text())
    expected = [(item["number"], item["title"]) for item in extracted["items"]]
    curve_items = {number for number, _ in expected if number.startswith("4.3.5.")}
    set_items = {number for number, _ in expected if number.startswith("4.3.6.")}
    for name, run in found.items():
        result = run["result"]
        records = [result.record(group, **extras(run)) for group in result.groups]
        items = [record["oecd_2023"]["items"] for record in records]
        same = all(
            sorted((n, i["item"]) for n, i in found_items.items()) == sorted(expected)
            for found_items in items
        )
        rows.identical(
            f"{name}: items and titles of {len(records)} records",
            "OECD 2023, pp. 108 to 124",
            f"{len(expected)} items",
            same,
        )
        wrong = []
        for group, record in zip(result.groups, records, strict=True):
            entry = next(
                e for e in result.provenance["groups"] if e["group_id"] == group
            )
            curves = _has_curves(result, entry)
            expected_na = {"4.3.5.4"} if curves else set(curve_items)
            if not entry["tested"]:
                expected_na |= NO_TESTS
            if "points_of_departure" not in run:
                expected_na |= set_items
            na = {
                n
                for n, item in record["oecd_2023"]["items"].items()
                if item["report"] == "NA"
            }
            if na != expected_na:
                wrong.append(group)
        rows.identical(
            f"{name}: NA where a step did not run",
            "the run's steps",
            f"{len(records) - len(wrong)} of {len(records)} records",
            not wrong,
        )


def _has_curves(result: Any, entry: dict[str, Any]) -> bool:
    """Whether a cell type has curves: under a rule set, of the genes that pass its
    prefilter."""
    if result.settings["rules"] is not None:
        return bool(entry["rule_set"]["n_genes_passing_prefilter"])
    curves = entry["curves"]
    return curves is not None and curves["n_genes"] > 0


# ---- R-ODAF -------------------------------------------------------------------------


def r_odaf_cases(found: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The tested cell types of A and B, each with its samples' counts of every
    feature, their dose groups, and the genes tested and selected."""
    cases = []
    for name in ("A", "B"):
        result = found[name]["result"]
        cube = result.cube
        rules = result.settings["rules"] is not None
        for group in result.groups:
            entry = next(
                e for e in result.provenance["groups"] if e["group_id"] == group
            )
            if not entry["tested"]:
                continue
            samples = result.design_report.samples.filter(group_id=group)
            samples = samples.filter(np.asarray(samples["used"], dtype=bool))
            left_out = (
                set(entry["rule_set"]["dose_levels_left_out"]) if rules else set()
            )
            keep = [
                i for i, d in enumerate(samples["dose"].tolist()) if d not in left_out
            ]
            samples = samples.take(keep)
            index = {s: i for i, s in enumerate(cube.samples["sample_id"].tolist())}
            positions = [index[s] for s in samples["sample_id"].tolist()]
            counts = np.asarray(cube.layer("counts", group))[positions]
            levels = sorted(set(samples["dose"].tolist()))
            table = result.table(group, "rule_set" if rules else "gate")
            chosen = np.asarray(table["passes_prefilter" if rules else "passes_gate"])
            features = {
                f: i for i, f in enumerate(cube.features["feature_id"].tolist())
            }
            tested = [features[f] for f in table["feature_id"].tolist()]
            case = {
                "name": f"{name}, {group}",
                "run": name,
                "group": group,
                "counts": counts.astype(np.int64).tolist(),
                "sample_ids": samples["sample_id"].tolist(),
                "groups": [levels.index(d) for d in samples["dose"].tolist()],
                # R reads every gene tested; the record checks those chosen.
                "selected": tested,
                "chosen": [tested[i] for i in np.flatnonzero(chosen)],
            }
            cases.append(case)
            if name == "A" and group == FIXTURE_CELL_TYPE:
                # Every feature, so that each rule fails some genes: the tests' case.
                every = list(range(counts.shape[1]))
                cases.append(
                    case
                    | {
                        "name": f"A, {group}, every feature",
                        "selected": every,
                        "chosen": [],
                    }
                )
    return cases


def compare_r_odaf(
    found: dict[str, dict[str, Any]],
    cases: list[dict[str, Any]],
    theirs: list[dict[str, Any]],
    rows: Rows,
) -> None:
    for case, r in zip(cases, theirs, strict=True):
        name = case["name"]
        counts = np.array(case["counts"], dtype=float)
        groups = np.array(case["groups"], dtype=np.intp)
        n = int(groups.max()) + 1
        tested = np.array(case["selected"], dtype=np.intp)
        chosen = np.array(case["chosen"], dtype=np.intp)
        relevance = relevant(cpm(counts), groups, n)
        theirs_relevance = np.array(r["relevant"], dtype=bool).reshape(relevance.shape)
        differ = int(
            np.count_nonzero(relevance[:, tested] != theirs_relevance[:, tested])
        )
        rows.identical(
            f"{name}: relevance per dose group",
            "R from Verheijen 2022",
            f"{differ} of {relevance[:, tested].size} differ",
            differ == 0,
        )
        per_comparison = relevance[0] | relevance[1:]
        hc = np.array(r["health_canada"], dtype=bool).reshape(per_comparison.shape)
        differ = int(np.count_nonzero(per_comparison[:, tested] != hc[:, tested]))
        rows.identical(
            f"{name}: relevance per comparison",
            "Health Canada's apply_relevance_filter",
            f"{differ} of {hc[:, tested].size} differ",
            differ == 0,
        )
        factors = median_ratio_size_factors(counts)
        theirs_factors = np.array(r["size_factors"], dtype=float)
        rows.exact(
            f"{name}: size factors",
            "DESeq2 estimateSizeFactors",
            float(np.max(np.abs(factors / theirs_factors - 1))),
        )
        normalized = counts / factors[:, None]
        spikes = spiked(normalized, groups, n)
        separation = separated(normalized, groups, n)
        for what, ours, key in (
            ("spikes per dose group", spikes, "spiked"),
            ("quartile rule per dose", separation, "separated"),
        ):
            theirs_values = np.array(r[key], dtype=bool).reshape(ours.shape)
            differ = int(np.count_nonzero(ours[:, tested] != theirs_values[:, tested]))
            rows.identical(
                f"{name}: {what}",
                "R from Verheijen 2022",
                f"{differ} of {ours[:, tested].size} differ",
                differ == 0,
            )
        codes = first_failed_rule(
            relevance[:, tested], spikes[:, tested], separation[:, tested]
        )
        theirs_codes = np.array(r["first_failed_rule"], dtype=np.intp).reshape(-1)
        counted = {RULES[c]: int(np.count_nonzero(theirs_codes == c)) for c in RULES}
        rows.identical(
            f"{name}: first rule each gene fails",
            "R from Verheijen 2022",
            ", ".join(f"{k} {v}" for k, v in counted.items()),
            np.array_equal(codes, theirs_codes),
        )
        if not chosen.size and case["name"].endswith("every feature"):
            continue
        # The record's rows, from R's verdicts on the genes the run chose.
        result = found[case["run"]]["result"]
        record = result.record(case["group"])
        statement = {row["rule"]: row for row in record["r_odaf"]["rules"]}
        ids = np.array(result.cube.features["feature_id"].tolist(), dtype=object)
        at = {feature: i for i, feature in enumerate(tested.tolist())}
        chosen_codes = theirs_codes[[at[c] for c in chosen.tolist()]]
        same = True
        for code in (1, 2, 3):
            failing = ids[chosen][chosen_codes == code].tolist()
            row = statement[RULES[code]]
            same &= row["selected_failing"] == failing
            same &= row["status"] == ("met" if not failing else "not met")
        fails_tested = ~(theirs_relevance[0] | theirs_relevance[1:]).any(axis=0)[tested]
        same &= statement["relevance"]["n_tested_failing"] == int(fails_tested.sum())
        rows.identical(
            f"{name}: the record's rows of the three rules",
            "R's verdicts",
            f"{len(chosen)} genes selected",
            same,
        )


# ---- Values -------------------------------------------------------------------------


def compare_values(cube: Cube, found: dict[str, dict[str, Any]], rows: Rows) -> None:
    n_cells = np.asarray(cube.n_cells)
    doses = np.asarray(cube.samples["dose"])
    columns = cube.groups["group_id"].tolist()
    for name in ("A", "B", "C"):
        run = found[name]
        result = run["result"]
        wrong = []
        for position, group in enumerate(result.groups):
            record = result.record(group, **extras(run))
            cells = n_cells[:, columns.index(group)]
            kept = cells >= 10  # min_cells, and every profile has counts here
            levels = record["oecd_2023"]["items"]["4.3.3.1"]["report"]["levels"]
            if [(lv["dose"], lv["n_samples"]) for lv in levels] != [
                (d, int(np.count_nonzero(kept & (doses == d)))) for d in DOSES
            ]:
                wrong.append(f"{group} doses")
            for entry in record["pseudobulk"]["dose_groups"]:
                mine = cells[kept & (doses == entry["dose"])]
                if entry["n_cells"] != {
                    "min": mine.min(),
                    "median": float(np.median(mine)),
                    "max": mine.max(),
                }:
                    wrong.append(f"{group} cells")
            summary = record["results"]["summary"]
            if entry_tested(result, group):
                table = result.table(group, "rule_set" if name != "A" else "gate")
                if summary["n_features_tested"] != len(result.table(group, "gate")):
                    wrong.append(f"{group} genes tested")
                if name == "A" and summary["n_genes_passing_gate"] != int(
                    np.sum(table["passes_gate"])
                ):
                    wrong.append(f"{group} genes selected")
                if name != "A" and summary["n_genes_accepted"] != int(
                    np.sum(table["accepted"])
                ):
                    wrong.append(f"{group} accepted")
            if "bmd_statuses" in record["results"]:
                table = result.table(group, "benchmark_doses")
                counted: dict[str, dict[str, int]] = {}
                for bmr, status in zip(
                    table["bmr"].tolist(), table["bmd_status"].tolist(), strict=True
                ):
                    counted.setdefault(bmr, {}).setdefault(status, 0)
                    counted[bmr][status] += 1
                if record["results"]["bmd_statuses"] != counted:
                    wrong.append(f"{group} BMD statuses")
            pods = run["points_of_departure"].summary.filter(group_id=group)
            values = [
                row["point_of_departure"]
                for row in record["results"]["points_of_departure"]
            ]
            theirs = [
                None if math.isnan(v) else v
                for v in pods["point_of_departure"].tolist()
            ]
            if values != theirs:
                wrong.append(f"{group} points of departure")
            del position
        rows.identical(
            f"{name}: samples and cells per dose, genes, BMD statuses, rule-set counts, points of departure",
            "the cube and the result's tables",
            "; ".join(wrong) or f"{len(result.groups)} cell types",
            not wrong,
        )
    # The cell type that supports only description: its curves under constant
    # variance and its BMDs without bounds, as the design check's status says.
    result = found["A"]["result"]
    record = result.record(DESCRIPTIVE, **extras(found["A"]))
    items = record["oecd_2023"]["items"]
    table = result.table(DESCRIPTIVE, "benchmark_doses")
    same = (
        record["status"] == "descriptive"
        and not record["tested"]
        and items["4.3.5.8"]["report"]
        == "none: the cell type supports only description"
        and items["4.3.5.10"]["report"].startswith("constant: ")
        and bool(np.all(np.isnan(np.asarray(table["bmdl"], dtype=float))))
        and bool(np.all(np.isnan(np.asarray(table["bmdu"], dtype=float))))
        and "passes_gate" not in table.columns
    )
    rows.identical(
        f"A, {DESCRIPTIVE}: bounds, variance and gate of a cell type that supports only description",
        "the design check's status",
        f"{len(table)} BMDs",
        same,
    )


def entry_tested(result: Any, group: str) -> bool:
    return bool(
        next(e for e in result.provenance["groups"] if e["group_id"] == group)["tested"]
    )


# ---- Files --------------------------------------------------------------------------


def write_all(found: dict[str, dict[str, Any]], directory: Path) -> dict[str, Path]:
    targets = {}
    for name, run in found.items():
        targets[name] = directory / name
        write_dose_response_records(run["result"], targets[name], **extras(run))
    return targets


def parsed(text: str, kind: str) -> Any:
    """A field of a written table as the value it stands for."""
    if text == "NA":
        return None
    if kind == "number":
        return float(text.replace("Inf", "inf"))
    if kind == "integer":
        return int(text)
    if kind == "logical":
        return text == "TRUE"
    return text


def compare_files(
    found: dict[str, dict[str, Any]], targets: dict[str, Path], rows: Rows
) -> list[dict[str, Any]]:
    """The manifest, the csv reading and the record files; return the tables for R."""
    for_r = []
    for name, target in targets.items():
        run = found[name]
        manifest = json.loads((target / "manifest.json").read_text("utf-8"))
        files = sorted(
            str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()
        )
        listed = [entry["file"] for entry in manifest["files"]]
        same = sorted([*listed, "manifest.json"]) == files
        tables = 0
        for entry in manifest["files"]:
            data = (target / entry["file"]).read_bytes()
            same &= entry["sha256"] == hashlib.sha256(data).hexdigest()
            if entry["file"].endswith(".tsv"):
                with (target / entry["file"]).open(
                    newline="", encoding="utf-8"
                ) as handle:
                    content = list(csv.reader(handle, delimiter="\t"))
                same &= len(content) - 1 == entry["n_rows"]
                same &= content[0] == [c["name"] for c in entry["columns"]]
                tables += 1
                for_r.append(
                    {
                        "run": name,
                        "file": entry["file"],
                        "path": str(target / entry["file"]),
                        "types": [c["type"] for c in entry["columns"]],
                        "rows": content,
                    }
                )
        rows.identical(
            f"{name}: manifest",
            "hashlib and the files",
            f"{len(listed)} files, {tables} tables",
            same,
        )
        result = run["result"]
        same = True
        for entry in manifest["files"]:
            if entry["file"].startswith("cell_types/"):
                stored = json.loads((target / entry["file"]).read_text("utf-8"))
                same &= stored == result.record(entry["group_id"], **extras(run))
        rows.identical(
            f"{name}: record files", "record()", f"{len(result.groups)} records", same
        )
    return for_r


def expected_tables(
    found: dict[str, dict[str, Any]], name: str, file: str
) -> list[list[Any]] | None:
    """The values a table written for run ``name`` holds, from the result; None for
    a file this check does not rebuild."""
    run = found[name]
    result = run["result"]
    kinds = {
        "gate.tsv": "gate",
        "benchmark_doses.tsv": "benchmark_doses",
        "rule_set.tsv": "rule_set",
    }
    if file == "samples.tsv":
        return _values_of(result.design_report.samples)
    if file in kinds:
        stacked = []
        for group in result.groups:
            try:
                table = result.table(group, kinds[file])
            except (KeyError, TypeError):
                continue
            stacked.append((group, table))
        names = list(dict.fromkeys(n for _, t in stacked for n in t.columns))
        values = []
        for group, table in stacked:
            columns = {
                n: (table[n].tolist() if n in table else [None] * len(table))
                for n in names
            }
            for i in range(len(table)):
                values.append([group, *[_plain(columns[n][i]) for n in names]])
        return values
    if file == "points_of_departure.tsv":
        return _values_of(run["points_of_departure"].summary)
    return None


def _values_of(table: Table) -> list[list[Any]]:
    columns = [table[name].tolist() for name in table.columns]
    return [[_plain(column[i]) for column in columns] for i in range(len(table))]


def _plain(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def compare_readers(
    found: dict[str, dict[str, Any]],
    tables: list[dict[str, Any]],
    theirs: list[Any],
    rows: Rows,
) -> None:
    import pandas

    for table, r in zip(tables, theirs, strict=True):
        types = table["types"]
        header, body = table["rows"][0], table["rows"][1:]
        ours = [
            [parsed(field, kind) for field, kind in zip(row, types, strict=True)]
            for row in body
        ]
        expected = expected_tables(found, table["run"], table["file"])
        label = f"{table['run']}: {table['file']}"
        if expected is not None:
            rows.identical(
                f"{label} read by the csv module",
                "the result's table",
                f"{len(body)} rows",
                ours == expected,
            )
        r_values = (
            [
                [
                    parsed(str(r[name][i]) if r[name][i] is not None else "NA", kind)
                    if kind != "text"
                    else r[name][i]
                    for name, kind in zip(header, types, strict=True)
                ]
                for i in range(len(body))
            ]
            if body
            else []
        )
        # The types of the reference page, which hold missing values.
        pandas_types = {
            "text": "str",
            "number": "float64",
            "integer": "Int64",
            "logical": "boolean",
        }
        frame = pandas.read_csv(
            table["path"],
            sep="\t",
            keep_default_na=False,
            na_values=["NA"],
            dtype={
                name: pandas_types[kind]
                for name, kind in zip(header, types, strict=True)
            },
        )
        pandas_values = [
            [
                _pandas_value(frame[name].iloc[i], kind)
                for name, kind in zip(header, types, strict=True)
            ]
            for i in range(len(frame))
        ]
        rows.identical(
            f"{label} read by R and pandas",
            "the csv module's reading",
            f"{len(body)} rows",
            r_values == ours and pandas_values == ours,
        )


def _pandas_value(value: Any, kind: str) -> Any:
    import pandas

    if pandas.isna(value):
        return None
    if kind == "number":
        return float(value)
    if kind == "integer":
        return int(value)
    if kind == "logical":
        return bool(value)
    return str(value)


def compare_reruns(
    found: dict[str, dict[str, Any]],
    targets: dict[str, Path],
    sets: GeneSets,
    rows: Rows,
) -> None:
    """Each run again from one of its record files and the cube: every table of
    dose_response and, with points of departure, theirs from the gene sets."""
    for name, target in targets.items():
        result = found[name]["result"]
        group = next(g for g in result.groups if entry_tested(result, g))
        manifest = json.loads((target / "manifest.json").read_text("utf-8"))
        file = next(e["file"] for e in manifest["files"] if e["group_id"] == group)
        record = json.loads((target / file).read_text("utf-8"))
        cube = result.cube
        again = rerun(record, cube)
        same = cube.fingerprint() == record["rerun"]["cube"]
        same &= all(
            again.tables[key].equals(table) for key, table in result.tables.items()
        )
        for other in result.groups:
            for kind in ("curves", "benchmark_doses", "rule_set"):
                try:
                    table = result.table(other, kind)
                except (KeyError, TypeError):
                    continue
                same &= again.table(other, kind).equals(table)
        what = f"{len(result.tables)} tables"
        given = found[name].get("points_of_departure")
        if given is not None:
            arguments = record["rerun"]["points_of_departure"]["arguments"]
            points = points_of_departure(again, gene_sets=sets, **arguments)
            same &= points.summary.equals(given.summary)
            for other in result.groups:
                for kind in ("genes", "gene_sets"):
                    try:
                        table = given.table(other, kind)
                    except KeyError:
                        continue
                    same &= points.table(other, kind).equals(table)
            what += " and the points of departure"
        rows.identical(
            f"{name}: a rerun from {file}",
            "dose_response and points_of_departure",
            what,
            same,
        )


def rerun(record: dict[str, Any], cube: Cube) -> Any:
    """dose_response run again from a record's rerun alone, and the cube."""
    found = record["rerun"]
    arguments = dict(found["arguments"])
    arguments["dose"] = DoseAxis(**arguments["dose"])
    arguments["analysis"] = ANALYSES[arguments["analysis"]]
    if arguments["candidates"] is not None:
        arguments["candidates"] = CandidateShapes(**arguments["candidates"])
    if arguments["bmr"] is not None:
        arguments["bmr"] = [BenchmarkResponse(**bmr) for bmr in arguments["bmr"]]
    design = found["design"]
    return dose_response(
        cube,
        Design(
            Table(design["samples"]),
            design["formula"],
            random=design["random"],
            levels=design["levels"],
        ),
        **arguments,
    )


# ---- R --------------------------------------------------------------------------


def run_r(cases: list[dict[str, Any]], tables: list[dict[str, Any]]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        with urllib.request.urlopen(HEALTH_CANADA, timeout=60) as response:
            source = response.read()
        digest = hashlib.sha256(source).hexdigest()
        if digest != HEALTH_CANADA_SHA256:
            sys.exit(
                f"{HEALTH_CANADA} has SHA-256 {digest}, not {HEALTH_CANADA_SHA256}"
            )
        (directory / "get_DESeq_results.R").write_bytes(source)
        payload = {
            "cases": [
                {k: case[k] for k in ("counts", "sample_ids", "groups", "selected")}
                for case in cases
            ],
            "tables": [{"path": t["path"], "types": t["types"]} for t in tables],
        }
        (directory / "input.json").write_text(json.dumps(payload))
        (directory / "check.R").write_text(R_PROGRAM)
        subprocess.run(
            [
                os.environ.get("RSCRIPT", "Rscript"),
                "--vanilla",
                str(directory / "check.R"),
                str(directory),
                str(directory / "get_DESeq_results.R"),
            ],
            check=True,
        )
        found: dict[str, Any] = json.loads((directory / "r.json").read_text())
    return found


def write_fixtures(cases: list[dict[str, Any]], theirs: list[dict[str, Any]]) -> None:
    case, r = next(
        (c, t)
        for c, t in zip(cases, theirs, strict=True)
        if c["name"] == f"A, {FIXTURE_CELL_TYPE}, every feature"
    )
    fixture = {
        "source": "validation/dose_response_records.py: the samples of cell type "
        f"{FIXTURE_CELL_TYPE} of run A, every feature",
        "counts": case["counts"],
        "groups": case["groups"],
        "selected": case["selected"],
        "relevant": r["relevant"],
        "health_canada": r["health_canada"],
        "size_factors": r["size_factors"],
        "spiked": r["spiked"],
        "separated": r["separated"],
        "first_failed_rule": r["first_failed_rule"],
    }
    path = FIXTURE_DIRECTORY / "r_odaf.json"
    path.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    print(f"wrote {path.relative_to(FIXTURE_DIRECTORY.parents[2])}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write-fixtures", action="store_true", help="write fixtures")
    arguments = parser.parse_args()
    cube, donors, sets = series()
    found = runs(cube, donors, sets)
    rows = Rows()
    compare_items(found, rows)
    compare_values(cube, found, rows)
    cases = r_odaf_cases(found)
    with tempfile.TemporaryDirectory() as temporary:
        targets = write_all(found, Path(temporary))
        tables = compare_files(found, targets, rows)
        theirs = run_r(cases, tables)
        print(f"Reference: {theirs['versions']}; Health Canada's R-ODAF at 8a56ccd")
        compare_r_odaf(found, cases, theirs["cases"], rows)
        compare_readers(found, tables, theirs["tables"], rows)
        compare_reruns(found, targets, sets, rows)
    for name in ("A", "B"):
        result = found[name]["result"]
        for group in result.groups:
            entry = next(
                e for e in result.provenance["groups"] if e["group_id"] == group
            )
            stages = ", ".join(f"{k} {v:.2f} s" for k, v in entry["run_time"].items())
            rows.information(
                f"{name}: run time of {group}", "none", stages or "no stage"
            )
    print("| check | reference | value | tolerance | result |")
    print("| --- | --- | --- | --- | --- |")
    for row in rows.rows:
        print("| " + " | ".join(row) + " |")
    if arguments.write_fixtures:
        if rows.failed:
            print("not writing fixtures: some checks failed")
        else:
            write_fixtures(cases, theirs["cases"])
    print(f"{len(rows.rows)} checks, {rows.failed} failed")
    return 1 if rows.failed else 0


if __name__ == "__main__":
    sys.exit(main())
