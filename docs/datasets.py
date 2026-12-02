"""The datasets of the documentation, prepared once and kept outside the repository.

Several pages read the same data: a simulated single-cell study (its cells, and the
cube pooled from them), a simulated bulk RNA-seq experiment, six simulated cohorts of
one disease, a simulated dose series, the published interferon-beta stimulation of
Kang et al. (2018), the MSigDB Hallmark gene set of the interferon-alpha response, the
published livers of mice dosed with TCDD of Nault et al. (2022, 2023), the A549 wells of
the sci-Plex screen of Srivatsan et al. (2020), and the Gene Ontology's biological
processes of mouse genes. This script makes them
deterministically into a cache outside the repository and records, for each, where it
comes from, its licence, how to cite it, the SHA-256 of every file it downloads, and
what it must contain: the fingerprint of every cube it writes and the digest of every
other file. Pages open the cubes with ``read_cube``.

Usage, from the repository root::

    uv run --group docs python docs/datasets.py list
    uv run --group docs python docs/datasets.py prepare [ids]
    uv run --group docs python docs/datasets.py verify [ids]

``prepare`` makes the datasets missing from the cache, downloading what they need,
and checks each against the registry; ``verify`` makes nothing and recomputes every
fingerprint and digest from the files, so it also notices a cache that changed or a
generator whose random streams changed (numpy does not promise the same streams in
every release). Without ids, every dataset.

The cache is ``CYTEPOOL_DOCS_DATA``, else ``cytepool-docs`` under ``XDG_CACHE_HOME``
or ``~/.cache``. The GEO files of Kang et al. (2018) are those that
``validation/interferon_stimulated_pbmcs.py`` downloads, with the same checksums and
in the same directory (``GSE96583_DATA``, else ``cytepool-validation/GSE96583`` under
the same cache root), so a machine downloads them once; those of Nault et al. are
``validation/tcdd_liver_dose_response.py``'s, in ``GSE184506_DATA``, else
``cytepool-validation/GSE184506``. Pooling the 131,613 nuclei of ``nault2022_liver``
holds their counts in memory, 4.5 GB at the peak. ``srivatsan2020_a549`` downloads 3.2
GB and reads a count matrix of 3.1 GB compressed, so prepare it in a container rather
than on a workstation: its build took 2.7 minutes on 4 cores, and its cube is 33 MB.
"""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from cytepool.cube import Cube, from_bulk, from_cells
from cytepool.simulated_dose_series import _pseudobulk_counts, simulate_dose_series
from cytepool.io import read_cube, write_cube

REPOSITORY = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Download:
    """A file to download, with its size in bytes and its SHA-256."""

    url: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Dataset:
    """A dataset: where it comes from, its terms, and what preparing it writes.

    ``files`` gives each file written into the cache with its expected content: the
    fingerprint of a cube file (``Cube.fingerprint()``), or the ``sha256:`` digest of
    the arrays of an ``.npz`` file or of the text of a ``.json`` file (``digest``).
    """

    id: str
    title: str
    description: str
    source: str
    licence: str
    citation: str | None  # a key of docs/source/references.bib
    files: dict[str, str]
    build: Callable[[Path, Path], None] = field(repr=False)
    downloads: dict[str, Download] = field(default_factory=dict)


# Simulations.

SIMULATION_LICENCE = (
    "Simulated by this script, which is part of CytePool and distributed under the "
    "BSD 3-Clause license"
)
CELL_TYPES = (
    "B cells",
    "CD4 T cells",
    "CD8 T cells",
    "NK cells",
    "Monocytes",
    "Dendritic cells",
)
# The share of a donor's cells in each type before stimulation; dendritic cells are
# rare enough that some samples have fewer than ten.
CELL_TYPE_SHARES = (0.12, 0.34, 0.15, 0.10, 0.27, 0.02)
# Stimulation multiplies the odds of monocytes, against the other types, by e^0.7.
MONOCYTE_LOG_ODDS_CHANGE = 0.7


def simulated_pbmc(downloads: Path, output: Path) -> None:
    """A study of 12 donors, each sampled before and after a stimulation.

    About 20,000 cells of six cell types over 2,000 genes. Each cell type has its
    own expression profile with marker genes; each donor shifts every gene a little
    in all its cells; the stimulation changes 100 genes of each cell type (a
    different set for each), raises the 40 genes of a response program in every
    cell type, and raises the share of monocytes. Cells vary in depth (log-normal
    around 3,000 counts) and around their type's profile (gamma-Poisson counts,
    dispersion 0.2). Writes the cube of all five layers and the cells, with the
    true effects.
    """
    rng = np.random.default_rng(20261026)
    n_genes, n_donors = 2_000, 12
    genes = np.array([f"gene_{g:04d}" for g in range(1, n_genes + 1)])
    donors = [f"D{d:02d}" for d in range(1, n_donors + 1)]
    sexes = ["female", "male"] * (n_donors // 2)
    n_types = len(CELL_TYPES)

    base = rng.normal(0.0, 1.6, n_genes)
    profiles = base + rng.normal(0.0, 0.6, (n_types, n_genes))
    markers = np.zeros((n_types, n_genes), dtype=bool)
    for t in range(n_types):
        chosen = rng.choice(np.flatnonzero(~markers.any(axis=0)), 20, replace=False)
        markers[t, chosen] = True
        profiles[t, chosen] += rng.uniform(2.0, 4.0, 20)
    response = rng.choice(np.flatnonzero(~markers.any(axis=0)), 40, replace=False)
    log2_fc = np.zeros((n_types, n_genes))
    for t in range(n_types):
        free = np.setdiff1d(np.arange(n_genes), response)
        changed = rng.choice(free, 100, replace=False)
        log2_fc[t, changed] = rng.choice([-1.0, 1.0], 100) * rng.uniform(0.7, 2.0, 100)
        log2_fc[t, response] = rng.uniform(1.0, 2.5, response.size)
    donor_shift = rng.normal(0.0, 0.25, (n_donors, n_genes))
    donor_composition = rng.normal(0.0, 0.25, (n_donors, n_types))
    composition_change = np.zeros(n_types)
    composition_change[CELL_TYPES.index("Monocytes")] = MONOCYTE_LOG_ODDS_CHANGE

    blocks, cell_samples, cell_types = [], [], []
    for d, donor in enumerate(donors):
        for condition in ("ctrl", "stim"):
            stim = condition == "stim"
            log_odds = (
                np.log(CELL_TYPE_SHARES)
                + donor_composition[d]
                + stim * composition_change
            )
            shares = np.exp(log_odds) / np.exp(log_odds).sum()
            counts_per_type = rng.multinomial(rng.poisson(800), shares)
            for t, n_cells in enumerate(counts_per_type):
                log2_mean = profiles[t] + donor_shift[d] + stim * log2_fc[t]
                proportion = 2.0**log2_mean / np.sum(2.0**log2_mean)
                depth = rng.lognormal(np.log(3_000.0), 0.4, (n_cells, 1))
                rate = rng.gamma(5.0, 0.2, (n_cells, n_genes)) * depth * proportion
                blocks.append(_csr(rng.poisson(rate)))
                cell_samples += [f"{donor}_{condition}"] * n_cells
                cell_types += [CELL_TYPES[t]] * n_cells
    cells = _stack(blocks, n_genes)
    sample_table = {
        "sample_id": [f"{d}_{c}" for d in donors for c in ("ctrl", "stim")],
        "donor": [d for d in donors for _ in range(2)],
        "condition": ["ctrl", "stim"] * n_donors,
        "sex": [s for s in sexes for _ in range(2)],
    }
    features = {"feature_id": genes, "symbol": genes}
    cube = from_cells(
        SimpleNamespace(**cells),
        sample_labels=cell_samples,
        group_labels=cell_types,
        samples=sample_table,
        groups={"group_id": list(CELL_TYPES)},
        features=features,
        source={
            "dataset": "simulated_pbmc",
            "generator": "docs/datasets.py, numpy.random.default_rng(20261026)",
            "cells": "every simulated cell",
            "samples": "donor_condition",
            "groups": "cell type",
        },
    )
    write_cube(cube, output / "simulated_pbmc.cube.zarr", overwrite=True)
    np.savez_compressed(
        output / "simulated_pbmc_cells.npz",
        data=cells["data"],
        indices=cells["indices"],
        indptr=cells["indptr"],
        shape=np.array(cells["shape"]),
        cell_sample=np.array(cell_samples),
        cell_type=np.array(cell_types),
        feature_id=genes,
        cell_types=np.array(CELL_TYPES),
        true_log2_fold_change=log2_fc,
        response_genes=genes[np.sort(response)],
        marker_genes=np.array([genes[markers[t]] for t in range(n_types)]),
        true_composition_change=composition_change,
    )


def simulated_bulk(downloads: Path, output: Path) -> None:
    """A bulk RNA-seq experiment: three treatments, four replicates in two batches.

    10,000 genes with log-normal abundances and negative binomial counts whose
    dispersions scatter around 0.05; library sizes from 15 to 25 million reads.
    Drug A changes 500 genes and drug B 300, 150 of them shared, by 0.5 to 2 on the
    log2 scale; the batches shift every gene a little. One sample, drug_b_3, is
    noisier than the others, with four times the dispersion, as a degraded sample
    would be. Writes the cube and the true effects.
    """
    rng = np.random.default_rng(20261027)
    n_genes = 10_000
    genes = np.array([f"gene_{g:05d}" for g in range(1, n_genes + 1)])
    conditions = ["control", "drug_a", "drug_b"]
    samples = [(c, r) for c in conditions for r in range(1, 5)]
    abundance = rng.lognormal(0.0, 2.0, n_genes)
    abundance /= abundance.sum()
    dispersion = 0.05 * rng.lognormal(0.0, 0.5, n_genes)
    drug_a = rng.choice(n_genes, 500, replace=False)
    shared = rng.choice(drug_a, 150, replace=False)
    only_b = rng.choice(np.setdiff1d(np.arange(n_genes), drug_a), 150, replace=False)
    log2_fc = {"drug_a": np.zeros(n_genes), "drug_b": np.zeros(n_genes)}
    log2_fc["drug_a"][drug_a] = rng.choice([-1.0, 1.0], 500) * rng.uniform(
        0.5, 2.0, 500
    )
    drug_b = np.concatenate([shared, only_b])
    log2_fc["drug_b"][drug_b] = rng.choice([-1.0, 1.0], 300) * rng.uniform(
        0.5, 2.0, 300
    )
    batch_shift = rng.normal(0.0, 0.15, (2, n_genes))
    outlier = "drug_b_3"
    counts = np.empty((len(samples), n_genes), dtype=np.int64)
    for i, (condition, replicate) in enumerate(samples):
        batch = (replicate - 1) // 2
        log2_effect = log2_fc.get(condition, np.zeros(n_genes)) + batch_shift[batch]
        mean = rng.uniform(15e6, 25e6) * abundance * 2.0**log2_effect
        phi = dispersion * (4.0 if f"{condition}_{replicate}" == outlier else 1.0)
        counts[i] = rng.poisson(rng.gamma(1.0 / phi, mean * phi))
    sample_table = {
        "sample_id": [f"{c}_{r}" for c, r in samples],
        "condition": [c for c, _ in samples],
        "batch": [f"batch{(r - 1) // 2 + 1}" for _, r in samples],
    }
    cube = from_bulk(
        counts,
        samples=sample_table,
        features={"feature_id": genes, "symbol": genes},
        source={
            "dataset": "simulated_bulk",
            "generator": "docs/datasets.py, numpy.random.default_rng(20261027)",
        },
    )
    write_cube(cube, output / "simulated_bulk.cube.zarr", overwrite=True)
    np.savez_compressed(
        output / "simulated_bulk_truth.npz",
        feature_id=genes,
        true_log2_fold_change_drug_a=log2_fc["drug_a"],
        true_log2_fold_change_drug_b=log2_fc["drug_b"],
        outlying_sample=np.array(outlier),
    )


# A dose series of four cell types from known curves: the vehicle and eight doses from
# 0.01 to 30 ug/kg in half-log steps, with hepatocytes and stellate cells halved and
# macrophages doubled at the top dose, and cholangiocytes too rare to replicate a dose.
DOSE_SERIES_DOSES = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
DOSE_SERIES_CELL_TYPES = ("Hepatocyte", "Macrophage", "Stellate", "Cholangiocyte")


def simulated_dose_series(downloads: Path, output: Path) -> None:
    """A dose series drawn by ``simulate_dose_series`` from known curves, 3 replicates
    of the vehicle and eight doses, four cell types of 800, 150, 40 and 8 cells per
    profile and 2,000 genes, of which 20%, 15%, 5% and 10% respond. Writes the cube
    and the truth as the arguments of ``DoseTruth`` in JSON, to 6 significant
    digits, which ``DoseTruth(**json.loads(text))`` rebuilds."""
    cube, truth = simulate_dose_series(
        list(DOSE_SERIES_DOSES),
        replicates=3,
        cell_types=list(DOSE_SERIES_CELL_TYPES),
        cells=[800.0, 150.0, 40.0, 8.0],
        n_genes=2_000,
        responsive=[0.2, 0.15, 0.05, 0.1],
        composition={
            "Hepatocyte": [1.0] * 8 + [0.5],
            "Macrophage": [1.0] * 8 + [2.0],
            "Stellate": [1.0] * 8 + [0.5],
        },
        rng=20261226,
    )
    write_cube(cube, output / "simulated_dose_series.cube.zarr", overwrite=True)
    # The floats are written to 6 significant digits: numpy computes powers,
    # exponentials and logarithms with different last bits on CPUs with and without
    # AVX-512, so at full precision the file's hash would depend on the CPU.
    arguments = {
        "doses": list(truth.doses),
        "tables": {
            cell_type: {
                name: _six_significant_digits(np.asarray(values).tolist())
                for name, values in truth.table(cell_type).to_dict().items()
            }
            for cell_type in truth.cell_types
        },
        "unit": truth.unit,
        "metric": truth.metric,
    }
    # Python's json writes the parameters a shape does not use as NaN, and reads them
    # back.
    (output / "simulated_dose_series_truth.json").write_text(json.dumps(arguments))


# Two genotypes of one dose series: wild types drawn from known curves, and knockouts
# of the same genes, in which a share of the responsive genes lose their response and
# a share keep half of it. Genotypes are written +/+ and -/-, which sort the wild
# types first.
GENOTYPE_DOSES = (0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
GENOTYPE_CELL_TYPES = ("Hepatocyte", "Kupffer cell")
GENOTYPE_CELLS = (400.0, 80.0)
LOST, HALVED = 0.3, 0.2
BIOLOGICAL_SD = 0.25


def simulated_genotype_dose_series(downloads: Path, output: Path) -> None:
    """Wild-type (+/+) and knockout (-/-) mice, each a dose series of the vehicle and
    six doses from 0.03 to 10 ug/kg x 3, hepatocytes and Kupffer cells of 400 and 80
    cells per profile, and 1,500 genes. The wild types are drawn by
    ``simulate_dose_series`` from known curves, 20% of genes responsive; the knockouts
    carry the same genes, with the same expression and spread, and the wild types'
    responses, except that 30% of the responsive genes lose their response and 20%
    keep half, by the same count model (``_pseudobulk_counts``). Writes the cube,
    whose samples hold ``genotype``, and each cell type's truth with the factor of
    each gene's response in the knockouts, as JSON to 6 significant digits."""
    wild, truth = simulate_dose_series(
        list(GENOTYPE_DOSES),
        replicates=3,
        cell_types=list(GENOTYPE_CELL_TYPES),
        cells=list(GENOTYPE_CELLS),
        n_genes=1_500,
        responsive=0.2,
        biological_sd=BIOLOGICAL_SD,
        rng=20261227,
    )
    doses = np.asarray(wild.samples["dose"])
    dose_of = np.searchsorted(np.array(GENOTYPE_DOSES), doses)
    counts, cells, tables = [], [], {}
    streams = np.random.SeedSequence(20261228).spawn(len(GENOTYPE_CELL_TYPES))
    for k, (cell_type, stream) in enumerate(zip(GENOTYPE_CELL_TYPES, streams)):
        table = truth.table(cell_type)
        names = ("factors", "samples", "cells", "depth", "counts")
        draws = dict(zip(names, map(np.random.default_rng, stream.spawn(len(names)))))
        responsive = np.asarray(table["shape"]) != "flat"
        chance = draws["factors"].random(len(table))
        factor = np.ones(len(table))
        factor[responsive & (chance < LOST)] = 0.0
        factor[responsive & (chance >= LOST) & (chance < LOST + HALVED)] = 0.5
        changes = truth.curve(cell_type, at=list(GENOTYPE_DOSES)) * factor[:, None]
        sd_factor = np.asarray(table["expression_sd"]) / BIOLOGICAL_SD
        effects = BIOLOGICAL_SD * draws["samples"].standard_normal(
            (doses.size, len(table))
        )
        knockout, knockout_cells = _pseudobulk_counts(
            draws,
            np.full(doses.size, GENOTYPE_CELLS[k]),
            np.asarray(table["counts_per_cell"]),
            changes[:, dose_of].T + sd_factor * effects,
            "the cells",
        )
        counts.append(np.concatenate([wild.layer("counts", k), knockout]))
        cells.append(np.concatenate([wild.n_cells[:, k], knockout_cells]))
        tables[cell_type] = {
            name: _six_significant_digits(np.asarray(values).tolist())
            for name, values in table.to_dict().items()
        } | {"knockout_factor": factor.tolist()}
    ids = wild.samples["sample_id"].tolist()
    cube = Cube(
        {"counts": np.stack(counts).astype(np.int32)},
        samples={
            "sample_id": [f"wt_{i}" for i in ids] + [f"ko_{i}" for i in ids],
            "genotype": ["+/+"] * len(ids) + ["-/-"] * len(ids),
            "dose": np.concatenate([doses, doses]),
        },
        groups={"group_id": list(GENOTYPE_CELL_TYPES)},
        features={"feature_id": wild.features["feature_id"].tolist()},
        n_cells=np.stack(cells, axis=1).astype(np.int32),
    )
    write_cube(
        cube, output / "simulated_genotype_dose_series.cube.zarr", overwrite=True
    )
    arguments = {"doses": list(GENOTYPE_DOSES), "tables": tables, "unit": "ug/kg"}
    (output / "simulated_genotype_dose_series_truth.json").write_text(
        json.dumps(arguments)
    )


def _six_significant_digits(values: list[Any]) -> list[Any]:
    """Floats rounded to 6 significant digits, NaN kept; other values as they are."""
    return [
        float(f"{value:.6g}") if isinstance(value, float) else value for value in values
    ]


# Six case-control cohorts of one disease: name, cases, controls, cells per sample
# relative to the others, counts per cell, and the standard deviation of a gene's log2
# expression between donors.
COHORTS = (
    ("cohort_1", 30, 30, 1.0, 3_000, 0.50),
    ("cohort_2", 16, 16, 0.8, 2_500, 0.50),
    ("cohort_3", 12, 12, 1.2, 2_000, 0.55),
    ("cohort_4", 8, 8, 0.7, 3_500, 0.50),
    ("cohort_5", 6, 6, 0.5, 1_500, 0.65),
    ("cohort_6", 10, 10, 1.0, 2_500, 0.55),
)
# The cell types by their Cell Ontology ids, with their mean cells per sample: B cell,
# CD4-positive alpha-beta T cell, natural killer cell, CD14-positive monocyte.
COHORT_CELL_TYPES = (
    ("CL:0000236", 60),
    ("CL:0000624", 250),
    ("CL:0000623", 50),
    ("CL:0001054", 180),
)
# Each cohort's own names of the cell types. cohort_4 annotated its CD4 T cells as
# naive (CL:0000895) and memory (CL:0000897) cells, and cohort_6 has no NK cells.
COHORT_GROUP_NAMES = {
    "cohort_1": ("B cells", "CD4 T cells", "NK cells", "CD14 monocytes"),
    "cohort_2": ("B", "CD4", "NK", "CD14 Mono"),
    "cohort_3": ("B cell", "CD4+ T cell", "NK cell", "CD14+ monocyte"),
    "cohort_4": ("B", ("CD4 naive", "CD4 memory"), "NK", "Mono CD14"),
    "cohort_5": ("Bcell", "T_CD4", "NK", "Mono_CD14"),
    "cohort_6": ("B cells", "CD4+ T cells", None, "CD14+ monocytes"),
}
CD4_SUBSETS = ("CL:0000895", "CL:0000897")
# The genes of each cell type that the disease changes in every cohort alike, that it
# changes in every cohort by amounts that vary between cohorts, and that each cohort
# alone changes, per cohort.
COHORT_CHANGES = {
    "CL:0000236": (10, 0, 0),
    "CL:0000624": (30, 10, 5),
    "CL:0000623": (0, 0, 0),
    "CL:0001054": (80, 20, 10),
}


def simulated_cohorts(downloads: Path, output: Path) -> None:
    """Six case-control cohorts of one disease, each a cube as its source exported it.

    12 to 60 donors per cohort, one sample each, with the pseudobulk counts of four
    cell types over 2,000 genes. Each cell type has its own profile; each cohort
    shifts every gene a little; a gene's log2 expression varies between donors by a
    standard deviation of 0.5 to 0.65, more in the small cohort_5. The disease
    changes some genes in every cohort, by 0.3 to 0.9 on the log2 scale alike in
    every cohort or by 0.3 to 0.8 with a standard deviation of 0.4 between cohorts,
    each case by an activity of its own (gamma-distributed, mean 1); in every cohort
    it also changes a few genes of its own by 0.8 to 1.5, in every case alike, as a
    confounder of that cohort would.
    The cohorts differ as cohorts from different sources do: donors are numbered
    D01, D02, ... in each; cohort_3's annotation lacks 200 genes and cohort_5 wrote
    zeros for 150 genes it did not measure, marked in its feature column
    ``measured``; the cell types carry Cell Ontology ids and names of each cohort's
    own. Writes a cube per cohort and the true log2 fold changes.
    """
    rng = np.random.default_rng(20261028)
    n_genes = 2_000
    genes = np.array([f"gene_{g:04d}" for g in range(1, n_genes + 1)])
    n_cohorts, n_types = len(COHORTS), len(COHORT_CELL_TYPES)
    profiles = rng.normal(0.0, 1.6, n_genes) + rng.normal(0.0, 0.6, (n_types, n_genes))
    log2_fc = np.zeros((n_cohorts, n_types, n_genes))
    own_change = np.zeros((n_cohorts, n_types, n_genes), dtype=bool)
    for t, (ontology_id, _) in enumerate(COHORT_CELL_TYPES):
        alike, varying, single = COHORT_CHANGES[ontology_id]
        chosen = rng.permutation(n_genes)[: alike + varying + n_cohorts * single]
        signs = rng.choice([-1.0, 1.0], chosen.size)
        shared = chosen[:alike]
        log2_fc[:, t, shared] = signs[:alike] * rng.uniform(0.3, 0.9, alike)
        log2_fc[:, t, shared] += rng.normal(0.0, 0.1, (n_cohorts, alike))
        apart = chosen[alike : alike + varying]
        log2_fc[:, t, apart] = signs[alike : alike + varying] * rng.uniform(
            0.3, 0.8, varying
        ) + rng.normal(0.0, 0.4, (n_cohorts, varying))
        for c in range(n_cohorts):
            start = alike + varying + c * single
            own = chosen[start : start + single]
            log2_fc[c, t, own] = signs[start : start + single] * rng.uniform(
                0.8, 1.5, single
            )
            own_change[c, t, own] = True
    order = rng.permutation(n_genes)
    absent = {"cohort_3": np.sort(order[:200]), "cohort_5": np.sort(order[200:350])}
    cohort_shift = rng.normal(0.0, 0.3, (n_cohorts, n_genes))
    for c, (name, cases, controls, cell_scale, depth, spread) in enumerate(COHORTS):
        n = cases + controls
        condition = rng.permutation(np.array(["control"] * controls + ["case"] * cases))
        activity = np.where(condition == "case", rng.gamma(2.0, 0.5, n), 0.0)
        group_ids, ontology_ids, parts = [], [], []
        for t, ((ontology_id, mean_cells), names) in enumerate(
            zip(COHORT_CELL_TYPES, COHORT_GROUP_NAMES[name], strict=True)
        ):
            if names is None:
                continue
            subsets = isinstance(names, tuple)
            for k, group in enumerate(names if subsets else (names,)):
                profile = profiles[t]
                if subsets:
                    profile = profile + rng.normal(0.0, 0.3, n_genes)
                group_ids.append(group)
                ontology_ids.append(CD4_SUBSETS[k] if subsets else ontology_id)
                parts.append(
                    (t, profile, mean_cells * ((0.45, 0.55)[k] if subsets else 1))
                )
        counts = np.zeros((len(group_ids), n, n_genes), dtype=np.int64)
        n_cells = np.zeros((n, len(group_ids)), dtype=np.int64)
        for g, (t, profile, mean_cells) in enumerate(parts):
            for j in range(n):
                effect = np.where(
                    own_change[c, t],
                    (condition[j] == "case") * log2_fc[c, t],
                    activity[j] * log2_fc[c, t],
                )
                log2_mean = (
                    profile
                    + cohort_shift[c]
                    + effect
                    + rng.normal(0.0, spread, n_genes)
                )
                proportion = 2.0**log2_mean / np.sum(2.0**log2_mean)
                n_cells[j, g] = rng.poisson(mean_cells * cell_scale)
                library = n_cells[j, g] * rng.lognormal(np.log(depth), 0.2)
                counts[g, j] = rng.poisson(library * proportion)
        features: dict[str, Any] = {"feature_id": genes}
        if name == "cohort_3":
            kept = np.setdiff1d(np.arange(n_genes), absent[name])
            counts, features = counts[:, :, kept], {"feature_id": genes[kept]}
        elif name == "cohort_5":
            measured = ~np.isin(np.arange(n_genes), absent[name])
            counts[:, :, ~measured] = 0
            features = {"feature_id": genes, "measured": measured}
        cube = Cube(
            {"counts": counts.astype(np.uint32)},
            samples={
                "sample_id": [f"D{j + 1:02d}" for j in range(n)],
                "condition": condition,
            },
            groups={"group_id": group_ids, "cell_ontology_id": ontology_ids},
            features=features,
            n_cells=n_cells,
            provenance={
                "source": {
                    "dataset": "simulated_cohorts",
                    "cohort": name,
                    "generator": "docs/datasets.py, numpy.random.default_rng(20261028)",
                }
            },
        )
        write_cube(cube, output / f"simulated_{name}.cube.zarr", overwrite=True)
    np.savez_compressed(
        output / "simulated_cohorts_truth.npz",
        feature_id=genes,
        studies=np.array([name for name, *_ in COHORTS]),
        cell_ontology_ids=np.array(
            [ontology_id for ontology_id, _ in COHORT_CELL_TYPES]
        ),
        true_log2_fold_change=log2_fc,
    )


# Kang et al. (2018): GEO series GSE96583, batch 2.

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/"
GEO_FILES = {  # the files and checksums of validation/interferon_stimulated_pbmcs.py
    "GSE96583_RAW.tar": (
        76_195_840,
        "e5d41a3248a813f99d68fd5c9eb9773de7f46a83680a67f4a02d683b8955fe80",
    ),
    "GSE96583_batch2.genes.tsv.gz": (
        277_054,
        "93aa4e9b530ef9d6411ca129b416324c5cc1cc5a01a1fa6ed4f4a845480ed3ca",
    ),
    "GSE96583_batch2.total.tsne.df.tsv.gz": (
        756_342,
        "1d57e72e92ca8695250e88cc0f1c3fa8c0be1175d974f8b427c58f1274dc6c09",
    ),
}
# Per condition: the counts (genes x cells) in the archive, its barcodes, and the
# numbers of cells and of stored counts.
GEO_MATRICES = {
    "ctrl": ("GSM2560248_2.1.mtx.gz", "GSM2560248_barcodes.tsv.gz", 14_619, 8_732_747),
    "stim": ("GSM2560249_2.2.mtx.gz", "GSM2560249_barcodes.tsv.gz", 14_446, 8_838_098),
}
GEO_GENES = 35_635
GEO_CELL_TYPES = {
    "CD4 T cells": 10_389,
    "CD14+ Monocytes": 5_385,
    "B cells": 2_573,
    "CD8 T cells": 2_042,
    "NK cells": 1_993,
    "FCGR3A+ Monocytes": 1_599,
    "Dendritic cells": 432,
    "Megakaryocytes": 260,
}


def kang2018(downloads: Path, output: Path) -> None:
    """Interferon-beta stimulated PBMCs of 8 lupus patients (Kang et al. 2018).

    Each donor's cells were split into a culture stimulated with interferon-beta
    for 6 hours and an untreated one; the cells of all donors were pooled and
    sequenced together, and assigned to donors by their genotypes. The cube pools
    the 24,673 singlets that have a cell type in the authors' cell table into 16
    samples (8 donors x 2 conditions) x 8 cell types x 35,635 genes, keyed by
    Ensembl id with symbols, with the counts and the number of detecting cells.
    Every cell is matched to the table by condition and barcode, never by position.
    """
    with gzip.open(downloads / "GSE96583_batch2.genes.tsv.gz", "rt") as text:
        genes = [line.rstrip("\n").split("\t") for line in text]
    _require(
        len(genes) == GEO_GENES and {len(gene) for gene in genes} == {2},
        f"the genes file lists {GEO_GENES:,} genes, each an Ensembl id and a symbol",
    )
    with gzip.open(downloads / "GSE96583_batch2.total.tsne.df.tsv.gz", "rt") as text:
        header, *lines = text.read().splitlines()
    table = {name: rest for name, *rest in (line.split("\t") for line in lines)}
    _require(
        header.split("\t")[2:] == ["ind", "stim", "cluster", "cell", "multiplets"]
        and len(table) == len(lines),
        "the cell table has one row per barcode with ind, stim, cell and multiplets",
    )
    blocks, matched = [], Counter()
    labels: dict[str, list[str]] = {"sample": [], "group": []}
    with tarfile.open(downloads / "GSE96583_RAW.tar") as archive:
        barcodes = {}
        for condition, (_, member, n_cells, _) in GEO_MATRICES.items():
            with archive.extractfile(member) as raw:  # type: ignore[union-attr]
                barcodes[condition] = gzip.decompress(raw.read()).decode().split()
            _require(
                len(set(barcodes[condition])) == n_cells,
                f"{member} has {n_cells:,} barcodes",
            )
        shared = set(barcodes["ctrl"]) & set(barcodes["stim"])
        for condition, (member, _, n_cells, stored) in GEO_MATRICES.items():
            with archive.extractfile(member) as raw:  # type: ignore[union-attr]
                shape, entries = _matrix_market(raw)
            _require(
                shape == (GEO_GENES, n_cells) and len(entries) == stored,
                f"{member} holds {GEO_GENES:,} genes x {n_cells:,} cells",
            )
            # The cell table adds a 1 to a stimulated barcode that is also a control
            # one.
            names = [
                f"{barcode}1" if condition == "stim" and barcode in shared else barcode
                for barcode in barcodes[condition]
            ]
            matched.update(names)
            rows = [table.get(name) for name in names]
            _require(
                all(row is not None and row[3] == condition for row in rows),
                f"every {condition} barcode names a {condition} cell of the table",
            )
            keep = np.array(
                [row[6] == "singlet" and row[5] != "NA" for row in rows]  # type: ignore[index]
            )
            cells = _cells_from_entries(entries, n_cells, GEO_GENES)
            blocks.append(_take_rows(cells, np.flatnonzero(keep)))
            for position in np.flatnonzero(keep):
                row = rows[position]
                labels["sample"].append(f"{row[2]}_{condition}")  # type: ignore[index]
                labels["group"].append(row[5])  # type: ignore[index]
    _require(
        set(matched) == set(table) and set(matched.values()) == {1},
        "every cell of the table matches one barcode, and every barcode one cell",
    )
    _require(
        Counter(labels["group"]) == GEO_CELL_TYPES, f"the singlets are {GEO_CELL_TYPES}"
    )
    donors = sorted({sample.split("_")[0] for sample in labels["sample"]})
    cube = from_cells(
        SimpleNamespace(**_stack(blocks, GEO_GENES)),
        sample_labels=labels["sample"],
        group_labels=labels["group"],
        samples={
            "sample_id": [f"{d}_{c}" for d in donors for c in ("ctrl", "stim")],
            "donor": [d for d in donors for _ in range(2)],
            "condition": ["ctrl", "stim"] * len(donors),
        },
        features={"feature_id": [g[0] for g in genes], "symbol": [g[1] for g in genes]},
        layers=["counts", "detected"],
        source={
            "dataset": "GEO series GSE96583, batch 2 (Kang et al. 2018)",
            "doi": "10.1038/nbt.4042",
            "files": {
                name: f"sha256:{checksum}" for name, (_, checksum) in GEO_FILES.items()
            },
            "cells": "the singlets of GSE96583_batch2.total.tsne.df.tsv.gz that have a "
            "cell type (multiplets == 'singlet' and cell != 'NA')",
            "samples": "the table's ind (donor) and stim (condition), as donor_condition",
            "groups": "the table's cell column",
            "prepared_by": "docs/datasets.py",
        },
    )
    write_cube(cube, output / "kang2018.cube.zarr", overwrite=True)


# MSigDB's Hallmark gene set HALLMARK_INTERFERON_ALPHA_RESPONSE (M5911, v2026.2.Hs), as
# validation/interferon_stimulated_pbmcs.py lists it; two members have earlier symbols
# in the annotation of GSE96583.
INTERFERON_ALPHA_RESPONSE = (
    "ADAR B2M BATF2 BST2 C1S CASP1 CASP8 CCRL2 CD47 CD74 CMPK2 CMTR1 CNP CSF1 CXCL10 "
    "CXCL11 DDX60 DHX58 EIF2AK2 ELF1 EPSTI1 GBP2 GBP4 GMPR HELZ2 HERC6 HLA-C IFI27 "
    "IFI30 IFI35 IFI44 IFI44L IFIH1 IFIT2 IFIT3 IFITM1 IFITM2 IFITM3 IL15 IL4R IL7 "
    "IRF1 IRF2 IRF7 IRF9 ISG15 ISG20 LAMP3 LAP3 LGALS3BP LPAR6 LY6E MOV10 MVB12A MX1 "
    "NCOA7 NMI NUB1 OAS1 OASL OGFR PARP12 PARP14 PARP9 PLSCR1 PNPT1 PROCR PSMA3 PSMB8 "
    "PSMB9 PSME1 PSME2 RIPK2 RNF31 RSAD2 RTP4 SAMD9 SAMD9L SELL SLC25A28 SP110 STAT2 "
    "TAP1 TDRD7 TENT5A TMEM140 TRAFD1 TRIM14 TRIM21 TRIM25 TRIM26 TRIM5 TXNIP UBA7 "
    "UBE2L6 USP18 WARS1"
).split()
EARLIER_SYMBOLS = {"TENT5A": "FAM46A", "WARS1": "WARS"}


def hallmark_interferon_alpha(downloads: Path, output: Path) -> None:
    """The 97 genes of MSigDB's Hallmark interferon-alpha response set."""
    record = {
        "name": "HALLMARK_INTERFERON_ALPHA_RESPONSE",
        "systematic_name": "M5911",
        "release": "MSigDB v2026.2.Hs",
        "source": "https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/"
        "HALLMARK_INTERFERON_ALPHA_RESPONSE",
        "genes": INTERFERON_ALPHA_RESPONSE,
        "earlier_symbols": EARLIER_SYMBOLS,
    }
    path = output / "hallmark_interferon_alpha_response.json"
    path.write_text(json.dumps(record, indent=1) + "\n")


# Nault et al. (2022, 2023): GEO series GSE184506, the livers of mice dosed with TCDD.

NAULT_GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE184nnn/GSE184506/suppl/"
NAULT_FILES = {  # the files and checksums of validation/tcdd_liver_dose_response.py
    "GSE184506_RAW.tar": (
        961_239_040,
        "cb5c312a53708641f8012f9d2680e2cabda675bb837dff33cd0140ddf9a0c0f0",
    ),
    "GSE184506_metadata.txt.gz": (
        14_115_580,
        "88eadf104c0f0d0cbf8b69b93bc07712927fd5e1d85e4367c2c954112427e3b5",
    ),
}
# Each liver's GEO sample and dose of TCDD in ug/kg, from GEO's series matrix of
# 2026-11-30.
NAULT_LIVERS = {
    "L28": ("GSM5590429", 0.0),
    "L29": ("GSM5590430", 0.0),
    "L30": ("GSM5590431", 0.0),
    "L32": ("GSM5590432", 0.01),
    "L33": ("GSM5590433", 0.01),
    "L35": ("GSM5590434", 0.03),
    "L36": ("GSM5590435", 0.03),
    "L37": ("GSM5590436", 0.1),
    "L38": ("GSM5590437", 0.1),
    "L39": ("GSM5590438", 0.1),
    "L40": ("GSM5590439", 0.3),
    "L41": ("GSM5590440", 0.3),
    "L42": ("GSM5590441", 0.3),
    "L43": ("GSM5590442", 1.0),
    "L44": ("GSM5590443", 1.0),
    "L45": ("GSM5590444", 1.0),
    "L46": ("GSM5590445", 3.0),
    "L48": ("GSM5590446", 3.0),
    "L49": ("GSM5590447", 10.0),
    "L50": ("GSM5590448", 10.0),
    "L51": ("GSM5590449", 10.0),
    "L52": ("GSM5590450", 30.0),
    "L53": ("GSM5590451", 30.0),
    "L54": ("GSM5590452", 30.0),
}
# The nuclei of each cell type that passed the authors' quality control.
NAULT_CELL_TYPES = {
    "Portal Hepatocytes": 57_284,
    "Central Hepatocytes": 21_067,
    "Macrophage": 17_306,
    "Endothelial Cells": 15_822,
    "Stellate Cells": 7_430,
    "B Cells": 4_345,
    "T Cells": 4_328,
    "Cholangiocytes": 1_471,
    "Neutrophils": 1_035,
    "Plasmacytoid Dendritic Cells": 854,
    "Portal Fibroblasts": 671,
}
NAULT_GENES = 31_053
# The columns of the metadata that the cube reads.
NAULT_COLUMNS = (
    "NAME",
    "orig.ident",
    "nCount_RNA",
    "nFeature_RNA",
    "Dose",
    "Library_batch",
    "Sequencing_batch",
    "celltype",
    "celltype.ontology",
    "sex",
)
# The most counts and genes by which a nucleus's total count and genes detected in
# GEO's matrices exceed the metadata's nCount_RNA and nFeature_RNA: the metadata's
# totals leave out a few counts of 44% of the nuclei, at most 49 counts and 22 genes.
NAULT_EXTRA_COUNTS, NAULT_EXTRA_GENES = 50, 25


def nault2022_liver(downloads: Path, output: Path) -> None:
    """Liver nuclei of 24 male mice dosed with TCDD (Nault et al. 2022, 2023).

    C57BL/6 mice were gavaged with sesame oil or TCDD at 0.01 to 30 ug/kg every 4
    days for 28 days, 2 or 3 per dose. The cube pools the 131,613 nuclei that passed
    the authors' quality control, labelled with the authors' 11 cell types, into 24
    samples (one per mouse) x 11 cell types x 31,053 genes, keyed by Ensembl id with
    symbols, with the counts and the number of detecting nuclei. Every nucleus is
    joined to the metadata by its liver and barcode, never by position.
    """
    cube = _nault_cube(
        downloads / "GSE184506_RAW.tar",
        downloads / "GSE184506_metadata.txt.gz",
        NAULT_LIVERS,
        NAULT_CELL_TYPES,
    )
    _require(cube.n_features == NAULT_GENES, f"the tar lists {NAULT_GENES:,} genes")
    write_cube(cube, output / "nault2022_liver.cube.zarr", overwrite=True)


def _nault_cube(
    tar: Path,
    metadata: Path,
    livers: dict[str, tuple[str, float]],
    cell_types: dict[str, int],
) -> Cube:
    """The cube of the nuclei that the metadata lists, from the matrices of the tar
    of every liver in ``livers``, whose nuclei per cell type are ``cell_types``."""
    nuclei = _nault_metadata(metadata)
    with tarfile.open(tar) as archive:
        members = {member.name for member in archive.getmembers()}
        _require(
            members
            == {
                f"{accession}_{liver}_{part}"
                for liver, (accession, _) in livers.items()
                for part in _TENX_FILES
            },
            f"the tar holds the barcodes, features and matrix of each of the "
            f"{len(livers)} livers, named by GEO sample and liver, and nothing else",
        )
        features, barcodes = None, {}
        for liver, (accession, _) in livers.items():
            prefix = f"{accession}_{liver}_"
            listed = _member_text(archive, prefix + "features.tsv.gz").splitlines()
            if features is None:
                features = listed
            _require(listed == features, f"{liver} lists the other livers' features")
            barcodes[liver] = _member_text(archive, prefix + "barcodes.tsv.gz").split()
            _require(
                len(set(barcodes[liver])) == len(barcodes[liver]),
                f"the barcodes of {liver} are distinct",
            )
        assert features is not None
        rows = [line.split("\t") for line in features]
        _require(
            {len(row) for row in rows} == {3}
            and len({row[0] for row in rows}) == len(rows),
            "the features file lists a distinct Ensembl id, a symbol and a type per gene",
        )
        joined = _join_nuclei(barcodes, nuclei, livers)
        blocks, sample_labels, group_labels = [], [], []
        for liver, (positions, matched) in joined.items():
            accession = livers[liver][0]
            member = archive.extractfile(f"{accession}_{liver}_matrix.mtx.gz")
            assert member is not None
            with member:
                shape, entries = _matrix_market(member)
            _require(
                shape == (len(rows), len(barcodes[liver])),
                f"the matrix of {liver} holds {len(rows):,} genes x its barcodes",
            )
            cells = _cells_from_entries(entries, shape[1], shape[0])
            del entries
            block = _take_rows(cells, positions)
            del cells
            totals = np.bincount(
                np.repeat(np.arange(positions.size), np.diff(block["indptr"])),
                weights=block["data"],
                minlength=positions.size,
            )
            detected = np.diff(block["indptr"])
            recorded_totals = np.array(
                [float(nuclei["nCount_RNA"][r]) for r in matched]
            )
            recorded_genes = np.array(
                [float(nuclei["nFeature_RNA"][r]) for r in matched]
            )
            _require(
                bool(np.all(block["data"] > 0)),
                f"the matrix of {liver} stores positive counts only",
            )
            extra_counts = totals - recorded_totals
            extra_genes = detected - recorded_genes
            _require(
                bool(np.all((extra_counts >= 0) & (extra_counts <= NAULT_EXTRA_COUNTS)))
                and bool(
                    np.all((extra_genes >= 0) & (extra_genes <= NAULT_EXTRA_GENES))
                ),
                f"every nucleus of {liver} has at least the counts and genes the metadata "
                f"records (nCount_RNA, nFeature_RNA), and at most {NAULT_EXTRA_COUNTS} "
                f"counts and {NAULT_EXTRA_GENES} genes more",
            )
            blocks.append({**block, **_as_int32(block)})
            sample_labels += [liver] * positions.size
            group_labels += [nuclei["celltype"][r] for r in matched]
    _require(
        Counter(group_labels) == cell_types,
        f"the nuclei per cell type are {cell_types}",
    )
    ontology = {}
    for label, term in zip(
        nuclei["celltype"], nuclei["celltype.ontology"], strict=True
    ):
        ontology.setdefault(label, set()).add(term)
    _require(
        all(len(terms) == 1 for terms in ontology.values()),
        "each cell type has one Cell Ontology id",
    )
    first = {liver: int(matched[0]) for liver, (_, matched) in joined.items()}
    return from_cells(
        SimpleNamespace(**_stack(blocks, len(rows))),
        sample_labels=sample_labels,
        group_labels=group_labels,
        samples={
            "sample_id": list(livers),
            "dose": [dose for _, dose in livers.values()],
            "sex": [nuclei["sex"][first[liver]].lower() for liver in livers],
            "library_batch": [
                nuclei["Library_batch"][first[liver]] for liver in livers
            ],
            "sequencing_batch": [
                nuclei["Sequencing_batch"][first[liver]] for liver in livers
            ],
            "geo_accession": [accession for accession, _ in livers.values()],
        },
        groups={
            "group_id": list(cell_types),
            "cell_ontology_id": [next(iter(ontology[c])) for c in cell_types],
        },
        features={"feature_id": [r[0] for r in rows], "symbol": [r[1] for r in rows]},
        layers=["counts", "detected"],
        source={
            "dataset": "GEO series GSE184506 (Nault et al. 2022, 2023)",
            "doi": "10.1093/toxsci/kfac109",
            "files": {
                name: f"sha256:{checksum}"
                for name, (_, checksum) in NAULT_FILES.items()
            },
            "cells": "the nuclei of GSE184506_metadata.txt.gz, which passed the "
            "authors' quality control, each joined to its liver's barcode",
            "samples": "the mice, by liver id (orig.ident)",
            "groups": "the metadata's celltype column",
            "prepared_by": "docs/datasets.py",
        },
    )


# Srivatsan et al. (2020): GEO sample GSM4150378 of series GSE139944, the sci-Plex
# screen of 188 compounds in three cell lines.
SRIVATSAN_GEO = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4150nnn/GSM4150378/suppl/"
SRIVATSAN_PREFIX = "GSM4150378_sciPlex3_"
SRIVATSAN_FILES = {  # sizes and checksums of GEO's files, read 2026-12-02
    "A549_MCF7_K562_screen_UMI.count.matrix.gz": (
        3_096_224_606,
        "7d632716aa6ed0fc1780996003d0abc440ff78340609bceaaa4c8ade9345d00a",
    ),
    "A549_MCF7_K562_screen_cell.annotations.txt.gz": (
        2_770_264,
        "5db11591747a49f07ceb90a070971d60816591911f1022171adba7d8d032f379",
    ),
    "A549_MCF7_K562_screen_gene.annotations.txt.gz": (
        806_168,
        "fbe43028cfb75dc5ebf383cbbbb100da6b51e7be8e2e74f6354f7c59b9fda7c2",
    ),
    "pData.txt.gz": (
        84_673_357,
        "860ba5c21846e2cfe97c39c805895982ef9db4b108cdf8b841a4a91be65024c2",
    ),
    "A549_MCF7_K562_hashTable_metadata.txt.gz": (
        64_715,
        "98a65191d343d149c5742cf6e7b734d403e853d165da800fa2daea41b978a2ff",
    ),
}
# The wells of A549 at 24 hours: 16 culture plates of 96 wells, two vehicle wells on
# each, and 188 compounds at 4 doses in a rep1 and a rep2 well.
SRIVATSAN_WELLS, SRIVATSAN_COMPOUNDS = 1_536, 188
# The bytes of the count matrix read at a time.
SRIVATSAN_CHUNK = 1 << 28


def srivatsan2020_a549(downloads: Path, output: Path) -> None:
    """The A549 wells of the sci-Plex screen at 24 hours (Srivatsan et al. 2020).

    A549 cells were treated with 188 compounds at 10 nM to 10 uM, 2 wells each, and
    the vehicle in 2 wells of each of 16 culture plates, and each nucleus's well read
    from its hash oligo. The cube pools the nuclei that the authors assigned to a well
    of A549 at 24 hours (their ``pData``) into the well's profile: 1,536 samples x the
    genes with a count there, with the cells of each well. Each nucleus is joined to its
    well by its barcode, never by position.
    """
    cube = _srivatsan_cube(downloads)
    write_cube(cube, output / "srivatsan2020_a549.cube.zarr", overwrite=True)


def _srivatsan_cube(downloads: Path) -> Cube:
    """The cube of the A549 wells at 24 hours, from GEO's files in ``downloads``."""
    files = {name: downloads / (SRIVATSAN_PREFIX + name) for name in SRIVATSAN_FILES}
    wells = _srivatsan_wells(files["A549_MCF7_K562_hashTable_metadata.txt.gz"])
    well_of = {combo: w for w, combo in enumerate(wells["sample_id"])}
    cells, pathways = _srivatsan_cells(files["pData.txt.gz"], well_of)
    with gzip.open(files["A549_MCF7_K562_screen_cell.annotations.txt.gz"], "rt") as f:
        barcodes = [line.split("\t")[0] for line in f]
    _require(
        len(set(barcodes)) == len(barcodes), "the matrix's cell barcodes are distinct"
    )
    # The well of each column of the count matrix, -1 for nuclei of other wells.
    column_well = np.array([cells.get(code, -1) for code in barcodes], dtype=np.int64)
    _require(
        int(np.count_nonzero(column_well >= 0)) == len(cells),
        "every nucleus assigned to an A549 well at 24 hours is in the count matrix",
    )
    with gzip.open(files["A549_MCF7_K562_screen_gene.annotations.txt.gz"], "rt") as f:
        header = f.readline().split()
        _require(
            header == ["id", "gene_short_name"], "the gene table lists ids and symbols"
        )
        genes = [line.split() for line in f]
    counts = np.zeros((SRIVATSAN_WELLS, len(genes)), dtype=np.int64)
    entries = 0
    with gzip.open(files["A549_MCF7_K562_screen_UMI.count.matrix.gz"], "rb") as f:
        rest = b""
        while chunk := f.read(SRIVATSAN_CHUNK):
            # The matrix's lines are "gene cell count", counted from 1; a chunk ends
            # at its last whole line.
            chunk = rest + chunk
            end = chunk.rfind(b"\n") + 1
            rest = chunk[end:]
            block = np.fromstring(chunk[:end], dtype=np.int64, sep=" ").reshape(-1, 3)
            entries += block.shape[0]
            well = column_well[block[:, 1] - 1]
            mine = well >= 0
            np.add.at(counts, (well[mine], block[mine, 0] - 1), block[mine, 2])
        _require(not rest.strip(), "the count matrix ends with a whole line")
    _require(entries > 0, "the count matrix holds entries")
    n_cells = np.bincount(list(cells.values()), minlength=SRIVATSAN_WELLS)
    kept = np.flatnonzero(counts.sum(axis=0) > 0)
    _require(
        bool(np.all(counts[n_cells == 0] == 0)), "a well without nuclei has no counts"
    )
    samples = dict(wells)
    samples["pathway"] = [pathways.get(c, "vehicle") for c in wells["catalog_number"]]
    return Cube(
        {"counts": counts[:, kept][np.newaxis].astype(np.int32)},
        samples=samples,
        groups={"group_id": ["A549"]},
        features={
            "feature_id": [genes[j][0] for j in kept],
            "symbol": [genes[j][1] for j in kept],
        },
        n_cells=n_cells[:, np.newaxis],
        provenance={
            "source": {
                "dataset": "GEO sample GSM4150378 of series GSE139944 (Srivatsan et "
                "al. 2020)",
                "doi": "10.1126/science.aax6234",
                "files": {
                    SRIVATSAN_PREFIX + name: f"sha256:{checksum}"
                    for name, (_, checksum) in SRIVATSAN_FILES.items()
                },
                "cells": "the nuclei that pData assigns to a well of A549 at 24 "
                "hours, each joined to its well by its barcode",
                "samples": "the wells of the hash table, by Combo",
                "prepared_by": "docs/datasets.py",
            }
        },
    )


def _srivatsan_wells(path: Path) -> dict[str, list[Any]]:
    """The A549 wells at 24 hours of the hash table, with each well's compound, its
    catalog number, dose in uM, culture plate and replicate."""
    with gzip.open(path, "rt") as f:
        rows = [line.rstrip("\n").split("\t") for line in f]
    header, rows = rows[0], [dict(zip(rows[0], row, strict=True)) for row in rows[1:]]
    _require("Combo" in header, "the hash table names each well by Combo")
    mine = [r for r in rows if r["cell_type"] == "A549" and r["time_point"] == "24"]
    _require(
        len(mine) == SRIVATSAN_WELLS,
        f"A549 at 24 hours holds {SRIVATSAN_WELLS:,} wells",
    )
    vehicle = [r["vehicle"] == "TRUE" for r in mine]
    compounds = {
        r["catalog_number"] for r, v in zip(mine, vehicle, strict=True) if not v
    }
    _require(len(compounds) == SRIVATSAN_COMPOUNDS, f"{SRIVATSAN_COMPOUNDS} compounds")
    return {
        "sample_id": [r["Combo"] for r in mine],
        "compound": [
            "vehicle" if v else r["name"] for r, v in zip(mine, vehicle, strict=True)
        ],
        "catalog_number": [r["catalog_number"] for r in mine],
        # The table gives doses in nM; the vehicle's is 0.
        "dose": [float(r["dose"]) / 1000.0 for r in mine],
        "plate": [r["plate_oligo"] for r in mine],
        "replicate": [r["replicate"] for r in mine],
    }


def _srivatsan_cells(
    path: Path, well_of: dict[str, int]
) -> tuple[dict[str, int], dict[str, str]]:
    """Each nucleus of pData assigned to one of ``well_of``'s wells, by barcode, and
    each compound's pathway (pData's ``pathway_level_2``) by catalog number."""
    import csv

    cells: dict[str, int] = {}
    pathways: dict[str, str] = {}
    with gzip.open(path, "rt") as f:
        reader = csv.reader(f, delimiter=" ", quotechar='"')
        header = next(reader)
        # R's write.table gives each row its name first, which the header leaves out.
        column = {name: k + 1 for k, name in enumerate(header)}
        for row in reader:
            well = well_of.get(row[column["Combo"]])
            if well is None or row[column["cell_type"]] != "A549":
                continue
            _require(row[0] not in cells, "pData lists each nucleus once")
            cells[row[0]] = well
            if row[column["vehicle"]] != "TRUE":
                pathways[row[column["catalog_number"]]] = row[column["pathway_level_2"]]
    return cells, pathways


# The files of a 10x Genomics matrix in GEO's tar, after the sample's prefix.
_TENX_FILES = ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz")


def _member_text(archive: tarfile.TarFile, name: str) -> str:
    """The text of a gzipped file of a tar."""
    member = archive.extractfile(name)
    _require(member is not None, f"{name} is a file of the tar")
    assert member is not None
    with member:
        return gzip.decompress(member.read()).decode()


def _nault_metadata(path: Path) -> dict[str, list[str]]:
    """The columns of NAULT_COLUMNS of the metadata file, a Single Cell Portal table
    whose second line gives the columns' types."""
    with gzip.open(path, "rt") as text:
        header = text.readline().rstrip("\n").split("\t")
        kinds = text.readline().rstrip("\n").split("\t")
        _require(
            kinds[0] == "TYPE" and len(kinds) == len(header),
            "the metadata's second line gives the type of each column",
        )
        _require(
            set(NAULT_COLUMNS) <= set(header),
            f"the metadata has the columns {', '.join(NAULT_COLUMNS)}",
        )
        positions = [header.index(column) for column in NAULT_COLUMNS]
        columns: dict[str, list[str]] = {column: [] for column in NAULT_COLUMNS}
        for line in text:
            fields = line.rstrip("\n").split("\t")
            _require(len(fields) == len(header), "each nucleus has a field per column")
            for column, position in zip(NAULT_COLUMNS, positions, strict=True):
                columns[column].append(fields[position])
    return columns


def _join_nuclei(
    barcodes: dict[str, list[str]],
    nuclei: dict[str, list[str]],
    livers: dict[str, tuple[str, float]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """For each liver, the positions of its barcodes that the metadata names and the
    metadata row of each. A nucleus's name is its barcode without "-1", then "_" and
    the index that the metadata gives its liver (orig.ident) in every name, which is
    not the number of GEO's sample title: liver L32's nuclei end in "_4", its title
    is "Sample 5_L32". Nothing is joined by position."""
    index_of: dict[str, set[str]] = {}
    for name, liver in zip(nuclei["NAME"], nuclei["orig.ident"], strict=True):
        index_of.setdefault(f"L{liver}", set()).add(name.rsplit("_", 1)[-1])
    _require(
        set(index_of) == set(livers) == set(barcodes),
        f"the metadata and the tar hold the livers {', '.join(livers)}",
    )
    indices = [next(iter(found)) for found in index_of.values()]
    _require(
        all(len(found) == 1 for found in index_of.values())
        and len(set(indices)) == len(indices),
        "the names of each liver's nuclei end in one index, each liver's its own",
    )
    row_of = {name: row for row, name in enumerate(nuclei["NAME"])}
    _require(len(row_of) == len(nuclei["NAME"]), "the nuclei have distinct names")
    joined, matched = {}, 0
    for liver, (_, dose) in livers.items():
        index = next(iter(index_of[liver]))
        found = [row_of.get(f"{b.removesuffix('-1')}_{index}") for b in barcodes[liver]]
        positions = np.array([p for p, row in enumerate(found) if row is not None])
        rows = np.array([row for row in found if row is not None])
        _require(rows.size > 0, f"some nuclei of {liver} are in the metadata")
        for column in ("Dose", "Library_batch", "Sequencing_batch", "sex"):
            _require(
                len({nuclei[column][r] for r in rows}) == 1,
                f"the nuclei of {liver} share one {column}",
            )
        recorded = float(nuclei["Dose"][rows[0]])
        _require(
            recorded == dose,
            f"the metadata gives {liver} the dose of GEO's records, {dose:g} ug/kg, "
            f"not {recorded:g}",
        )
        joined[liver] = (positions, rows)
        matched += rows.size
    _require(
        matched == len(row_of),
        "every nucleus of the metadata matches a barcode of its liver",
    )
    return joined


def _as_int32(block: dict[str, Any]) -> dict[str, np.ndarray]:
    """The counts and gene indices of a CSR block as int32, which halves their
    memory; every count of GSE184506 is far below 2**31."""
    _require(bool(np.all(block["data"] < 2**31)), "every count is below 2**31")
    return {
        "data": block["data"].astype(np.int32),
        "indices": block["indices"].astype(np.int32),
    }


# The Gene Ontology, release 2026-08-05: biological processes of mouse genes.

GO_RELEASE = "https://release.geneontology.org/2026-08-05/"
GO_FILES = {
    "MOUSE-mod.gaf.gz": (
        GO_RELEASE + "annotations/gaf/MOUSE-mod.gaf.gz",
        10_579_993,
        "6cbefce3a2efd9862f102a2732e923fde525c8fa59a3e5ce22e8178c3ebb0093",
    ),
    "go-basic.obo": (
        GO_RELEASE + "ontology/go-basic.obo",
        32_227_785,
        "b08d45b268b8c24ccb2513dbbbc7d4df9f6521c099b413f79eb31e06e0fa3bcc",
    ),
}


def go_biological_process_mouse(downloads: Path, output: Path) -> None:
    """The biological processes of the Gene Ontology for mouse genes, as GMT.

    One set per term, named by its GO id with the term's name as its description,
    of the mouse symbols that MGI annotates to it directly: annotations of aspect P,
    without a NOT qualifier, of gene products other than protein complexes, as
    ``validation/points_of_departure.py`` reads rat genes. An annotation to an id that
    the ontology does not list as a term stops the build.
    """
    names = _go_term_names(downloads / "go-basic.obo")
    sets = _go_biological_processes(downloads / "MOUSE-mod.gaf.gz", names)
    lines = [
        "\t".join([term, names[term], *sorted(genes)])
        for term, genes in sorted(sets.items())
    ]
    (output / "go_biological_process_mouse.gmt").write_text("\n".join(lines) + "\n")


def _go_term_names(path: Path) -> dict[str, str]:
    """The name of each term of an OBO file, by its GO id."""
    names: dict[str, str] = {}
    term: str | None = None
    in_term = False
    for line in path.read_text().splitlines():
        if line.startswith("["):
            in_term, term = line == "[Term]", None
            continue
        if not in_term or ": " not in line:
            continue
        key, value = line.split(": ", 1)
        if key == "id":
            term = value
        elif key == "name" and term is not None:
            names[term] = value
    _require(bool(names), f"{path.name} lists terms with names")
    return names


def _go_biological_processes(path: Path, names: dict[str, str]) -> dict[str, set[str]]:
    """Each biological process's genes in a GAF file: rows of aspect P whose
    qualifier holds no NOT and whose gene product is not a protein complex; an id
    that ``names`` does not list as a term stops the build."""
    sets: dict[str, set[str]] = {}
    with gzip.open(path, "rt") as text:
        for line in text:
            if line.startswith("!"):
                continue
            fields = line.rstrip("\n").split("\t")
            _require(
                len(fields) >= 15, f"each row of {path.name} has 15 columns or more"
            )
            if (
                fields[8] != "P"
                or "NOT" in fields[3].split("|")
                or fields[11] == "protein_complex"
            ):
                continue
            _require(
                fields[4] in names,
                f"{path.name} annotates genes to {fields[4]}, which the ontology does "
                "not list as a term",
            )
            sets.setdefault(fields[4], set()).add(fields[2])
    _require(bool(sets), f"{path.name} annotates genes to biological processes")
    return sets


GEO_TERMS = (
    "NCBI places no restrictions on the use or distribution of the GEO data; some "
    "submitters may claim patent, copyright or other rights in the data they "
    "submitted (https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html)"
)
GO_TERMS = (
    'Creative Commons Attribution 4.0 Unported: "Gene Ontology Consortium data and '
    "data products are licensed under the Creative Commons Attribution 4.0 Unported "
    'License" (https://geneontology.org/docs/go-citation-policy/)'
)
MSIGDB_TERMS = (
    "Creative Commons Attribution 4.0 International (MSigDB v2022.1 and above); the "
    "contents of the set are protected by copyright (c) 2004-2026 Broad Institute, "
    "Inc., Massachusetts Institute of Technology, and Regents of the University of "
    "California (https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp)"
)

DATASETS = {
    dataset.id: dataset
    for dataset in (
        Dataset(
            id="simulated_pbmc",
            title="Simulated PBMC study",
            description="12 donors x 2 conditions x 6 cell types, about 20,000 cells "
            "and 2,000 genes, with planted effects",
            source="simulated by simulated_pbmc() in this script, numpy's PCG64 "
            "generator with seed 20261026",
            licence=SIMULATION_LICENCE,
            citation=None,
            files={
                "simulated_pbmc.cube.zarr": "sha256:"
                "554a2b5b4188308ea900cf907fa87f42d12e0458e6d5dc11525e862f3ad8a726",
                "simulated_pbmc_cells.npz": "sha256:"
                "0d4c9154b87dbf8e9796232c2afec4a8340368fd0f5d386df4dd780c4e478129",
            },
            build=simulated_pbmc,
        ),
        Dataset(
            id="simulated_bulk",
            title="Simulated bulk RNA-seq experiment",
            description="3 treatments x 4 replicates in 2 batches, 10,000 genes, "
            "one outlying sample",
            source="simulated by simulated_bulk() in this script, numpy's PCG64 "
            "generator with seed 20261027",
            licence=SIMULATION_LICENCE,
            citation=None,
            files={
                "simulated_bulk.cube.zarr": "sha256:"
                "ac41de9421f1171ef9273f8d3104a6ff2e5b7fe34a503d29ad63e11da4770cd2",
                "simulated_bulk_truth.npz": "sha256:"
                "a8a0275532e3cafb02401846176a7ddfa037579aceb804c5f9c007700f022977",
            },
            build=simulated_bulk,
        ),
        Dataset(
            id="simulated_cohorts",
            title="Simulated case-control cohorts",
            description="6 cohorts of one disease, 12 to 60 donors each, 4 cell types "
            "and 2,000 genes, with changes of every cohort and of one cohort only",
            source="simulated by simulated_cohorts() in this script, numpy's PCG64 "
            "generator with seed 20261028",
            licence=SIMULATION_LICENCE,
            citation=None,
            files={
                "simulated_cohort_1.cube.zarr": "sha256:"
                "e97a0a97353376a5ac3a5c1e34f7e5f6fad6b0ac07c09b738b808fba6ccedb9e",
                "simulated_cohort_2.cube.zarr": "sha256:"
                "f5644603a625381e2eb95ad6e62d8f52780c59b6679d58a10d43f5295965ce96",
                "simulated_cohort_3.cube.zarr": "sha256:"
                "281cc4e81aecec198fd3c357271f95c4041ea33fbed711222acb6ad0846709ed",
                "simulated_cohort_4.cube.zarr": "sha256:"
                "a03544c081ee531297c9ff7aef0b6e073e626a932364ff33fb4b0746ffea0632",
                "simulated_cohort_5.cube.zarr": "sha256:"
                "7eb6775b5b70f8d8f691308aaca864792ddecd76c0e17921f275880897ad124b",
                "simulated_cohort_6.cube.zarr": "sha256:"
                "3fb7291bb67093b8883e2dfe177f2e88efe4c014d8b77b16dd6d7615decdb733",
                "simulated_cohorts_truth.npz": "sha256:"
                "6599ea11dddb183f630183846f7ece9991003a4cc77875e4e7822317f66346ec",
            },
            build=simulated_cohorts,
        ),
        Dataset(
            id="simulated_dose_series",
            title="Simulated dose series",
            description="the vehicle and 8 doses x 3 replicates x 4 cell types, 2,000 "
            "genes, drawn from known dose-response curves",
            source="simulated by simulated_dose_series() in this script, with "
            "cytepool.simulate_dose_series and numpy's PCG64 generator with seed "
            "20261226",
            licence=SIMULATION_LICENCE,
            citation=None,
            files={
                "simulated_dose_series.cube.zarr": "sha256:"
                "2442bbd7ef86c5d604d78cd21be10f334d2b4349fec4b811778c3c51e0d2eace",
                "simulated_dose_series_truth.json": "sha256:"
                "4361a82b8322667bb8cdab21bd8322c0d7a2455300686e5daf353a3052b06935",
            },
            build=simulated_dose_series,
        ),
        Dataset(
            id="simulated_genotype_dose_series",
            title="Simulated dose series in two genotypes",
            description="wild-type and knockout mice, the vehicle and 6 doses x 3 "
            "replicates x 2 cell types, 1,500 genes, the knockouts losing or halving "
            "some of the wild types' known responses",
            source="simulated by simulated_genotype_dose_series() in this script, with "
            "cytepool.simulate_dose_series and numpy's PCG64 generator with seeds "
            "20261227 and 20261228",
            licence=SIMULATION_LICENCE,
            citation=None,
            files={
                "simulated_genotype_dose_series.cube.zarr": "sha256:"
                "558543ca9422fb4473d88714e8869f412f1d1cc2cb1eb4fa6de067d7642faec3",
                "simulated_genotype_dose_series_truth.json": "sha256:"
                "417922ad39f0df9d801eaea335e9b27d25615a8b4a878499b0bc9f95557a5fcc",
            },
            build=simulated_genotype_dose_series,
        ),
        Dataset(
            id="kang2018",
            title="Interferon-beta stimulated PBMCs (Kang et al. 2018)",
            description="16 samples (8 donors x 2 conditions) x 8 cell types x 35,635 "
            "genes, from 24,673 cells; a download of 77 MB",
            source="GEO series GSE96583 (batch 2), "
            "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583",
            licence=GEO_TERMS,
            citation="kang2018",
            files={
                "kang2018.cube.zarr": "sha256:"
                "a30af3dabe17f21a6c75f41b64a279a1423640b9aa919022cf67897f9cc77a51",
            },
            build=kang2018,
            downloads={
                name: Download(GEO + name, size, checksum)
                for name, (size, checksum) in GEO_FILES.items()
            },
        ),
        Dataset(
            id="hallmark_interferon_alpha",
            title="Hallmark interferon-alpha response genes (MSigDB)",
            description="the 97 gene symbols of HALLMARK_INTERFERON_ALPHA_RESPONSE",
            source="MSigDB v2026.2.Hs, https://www.gsea-msigdb.org/gsea/msigdb/human/"
            "geneset/HALLMARK_INTERFERON_ALPHA_RESPONSE",
            licence=MSIGDB_TERMS,
            citation="liberzon2015",
            files={
                "hallmark_interferon_alpha_response.json": "sha256:"
                "c5ef439a3f9b6e7faef95eb6b9f7c82ed1a48ede2af78629c85be3b873a8f1c8",
            },
            build=hallmark_interferon_alpha,
        ),
        Dataset(
            id="nault2022_liver",
            title="Liver nuclei of TCDD-dosed mice (Nault et al. 2022, 2023)",
            description="24 male mice (the vehicle and 8 doses of TCDD from 0.01 to "
            "30 ug/kg, 2 or 3 mice each) x 11 cell types x 31,053 genes, from 131,613 "
            "nuclei; a download of 975 MB",
            source="GEO series GSE184506, "
            "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE184506",
            licence=GEO_TERMS,
            citation="nault2023",
            files={
                "nault2022_liver.cube.zarr": "sha256:"
                "06656af2703a554a433910957deec67c1bc930c85d7a51d0a416c30b7fd42167",
            },
            build=nault2022_liver,
            downloads={
                name: Download(NAULT_GEO + name, size, checksum)
                for name, (size, checksum) in NAULT_FILES.items()
            },
        ),
        Dataset(
            id="srivatsan2020_a549",
            title="A549 wells of the sci-Plex screen (Srivatsan et al. 2020)",
            description="1,536 wells of A549 cells at 24 hours, 188 compounds at 4 "
            "doses from 0.01 to 10 uM in 2 wells each and 2 vehicle wells on each of "
            "16 culture plates, x 57,097 genes, pooled from the nuclei of each well; "
            "a download of 3.2 GB",
            source="GEO sample GSM4150378 of series GSE139944, "
            "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378",
            licence=GEO_TERMS,
            citation="srivatsan2020",
            files={
                "srivatsan2020_a549.cube.zarr": "sha256:"
                "a3ca03857ea337798f4f96f0409e5dd7a6b6246c1ed2930e22edd7c8eecbe675",
            },
            build=srivatsan2020_a549,
            downloads={
                SRIVATSAN_PREFIX + name: Download(
                    SRIVATSAN_GEO + SRIVATSAN_PREFIX + name, size, checksum
                )
                for name, (size, checksum) in SRIVATSAN_FILES.items()
            },
        ),
        Dataset(
            id="go_biological_process_mouse",
            title="Gene Ontology biological processes of mouse genes",
            description="each biological process of the Gene Ontology with the mouse "
            "genes annotated to it directly, as GMT, release 2026-08-05",
            source="the Gene Ontology's release of 2026-08-05: MGI's annotations "
            "(MOUSE-mod.gaf.gz) and the ontology (go-basic.obo), "
            "https://release.geneontology.org/2026-08-05/",
            licence=GO_TERMS,
            citation="geneontology2026",
            files={
                "go_biological_process_mouse.gmt": "sha256:"
                "b8b32fd6a1fd29f7422cea8bf1cd8af74bbf5e96902d85f51c1e7a0a3aa6b3a0",
            },
            build=go_biological_process_mouse,
            downloads={
                name: Download(url, size, checksum)
                for name, (url, size, checksum) in GO_FILES.items()
            },
        ),
    )
}


# The cache.


def cache_root() -> Path:
    """The user cache directory: ``XDG_CACHE_HOME``, else ``~/.cache``."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")


def data_directory() -> Path:
    """The directory the datasets are written to, outside the repository."""
    configured = os.environ.get("CYTEPOOL_DOCS_DATA")
    directory = (
        Path(configured).expanduser() if configured else cache_root() / "cytepool-docs"
    )
    return _outside_repository(directory)


def download_directory(dataset: Dataset) -> Path:
    """Where the downloads of a dataset are kept: for the files of GEO series
    GSE96583 and GSE184506, the directory of the validation script that reads them,
    so that a machine downloads them once."""
    shared = {"kang2018": "GSE96583", "nault2022_liver": "GSE184506"}
    if dataset.id in shared:
        series = shared[dataset.id]
        configured = os.environ.get(f"{series}_DATA")
        directory = (
            Path(configured).expanduser()
            if configured
            else cache_root() / "cytepool-validation" / series
        )
    else:
        directory = data_directory() / "downloads" / dataset.id
    return _outside_repository(directory)


def _outside_repository(directory: Path) -> Path:
    if directory.resolve().is_relative_to(REPOSITORY):
        raise SystemExit(
            f"{directory} is inside the repository; keep the data outside it"
        )
    return directory


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(dataset: Dataset) -> Path:
    """Download the files a dataset needs that are missing, keeping a download only
    when its SHA-256 is right, and check those already there."""
    directory = download_directory(dataset)
    if not dataset.downloads:
        return directory
    directory.mkdir(parents=True, exist_ok=True)
    for name, download in dataset.downloads.items():
        path = directory / name
        if path.exists():
            found = sha256(path)
            _require(
                found == download.sha256,
                f"{path} has SHA-256 {found}, not {download.sha256}; delete it to "
                "download it again",
            )
            continue
        print(f"downloading {download.url} ({download.size:,} bytes)", flush=True)
        partial = path.with_name(path.name + ".part")
        # The Gene Ontology's server refuses urllib's own client name.
        request = urllib.request.Request(
            download.url, headers={"User-Agent": "cytepool-docs"}
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            with partial.open("wb") as file:
                shutil.copyfileobj(response, file, 1 << 20)
        found = sha256(partial)
        if found != download.sha256:
            partial.unlink()
        _require(
            found == download.sha256, f"the download of {name} has SHA-256 {found}"
        )
        partial.replace(path)
    return directory


def digest(path: Path) -> str:
    """The content digest of a file the registry records.

    A cube file's fingerprint, recomputed from its values
    (``Cube.verify_fingerprint()``). An ``.npz`` file's arrays, in the order of their
    names, each as its name, dtype, shape and bytes, which do not depend on the
    archive's timestamps. Other files' bytes.
    """
    if path.name.endswith(".cube.zarr"):
        return read_cube(path).verify_fingerprint()
    hasher = hashlib.sha256()
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            for name in sorted(arrays.files):
                array = np.ascontiguousarray(arrays[name])
                header = json.dumps([name, array.dtype.str, list(array.shape)])
                hasher.update(len(header).to_bytes(8, "little") + header.encode())
                hasher.update(array.tobytes())
    else:
        hasher.update(path.read_bytes())
    return "sha256:" + hasher.hexdigest()


def check(dataset: Dataset, directory: Path) -> list[str]:
    """The files of a dataset that are missing or differ from the registry."""
    problems = []
    for name, expected in dataset.files.items():
        path = directory / name
        if not path.exists():
            problems.append(
                f"{name} is missing; run: python docs/datasets.py prepare {dataset.id}"
            )
            continue
        found = digest(path)
        if found != expected:
            problems.append(f"{name} has {found}, the registry expects {expected}")
    return problems


def prepare(dataset: Dataset, directory: Path) -> list[str]:
    """Make a dataset unless the cache holds it already, and check it."""
    if all((directory / name).exists() for name in dataset.files):
        return check(dataset, directory)
    downloads = fetch(dataset)
    directory.mkdir(parents=True, exist_ok=True)
    dataset.build(downloads, directory)
    return check(dataset, directory)


def path(dataset_id: str, file: str | None = None) -> Path:
    """The path of a prepared file of a dataset (its first file by default)."""
    dataset = DATASETS[dataset_id]
    return data_directory() / (file or next(iter(dataset.files)))


# Reading counts without scipy.


def _require(condition: bool, fact: str) -> None:
    if not condition:
        raise SystemExit(f"The data do not match what this script expects: {fact}")


def _matrix_market(raw: Any) -> tuple[tuple[int, int], np.ndarray]:
    """The shape and the (row, column, value) entries, counted from 1, of a gzipped
    Matrix Market file in coordinate format whose values are whole numbers (GEO's
    files declare them ``real``)."""
    with gzip.open(raw, "rt") as stream:
        banner = stream.readline().split()
        _require(
            banner[:3] == ["%%MatrixMarket", "matrix", "coordinate"]
            and banner[3:] in (["integer", "general"], ["real", "general"]),
            "the counts are in Matrix Market coordinate format",
        )
        line = stream.readline()
        while line.startswith("%"):
            line = stream.readline()
        n_rows, n_columns, _ = map(int, line.split())
        entries = np.loadtxt(stream, dtype=np.float64, ndmin=2)
    _require(
        bool(np.all(entries >= 0) and np.all(entries == np.floor(entries))),
        "the counts and their positions are whole numbers",
    )
    return (n_rows, n_columns), entries.astype(np.int64)


def _cells_from_entries(
    entries: np.ndarray, n_cells: int, n_genes: int
) -> dict[str, Any]:
    """Cells x genes CSR arrays from genes x cells coordinates counted from 1."""
    genes, cells, values = entries[:, 0] - 1, entries[:, 1] - 1, entries[:, 2]
    order = np.lexsort((genes, cells))
    indptr = np.zeros(n_cells + 1, dtype=np.int64)
    np.cumsum(np.bincount(cells, minlength=n_cells), out=indptr[1:])
    return {
        "data": values[order],
        "indices": genes[order],
        "indptr": indptr,
        "shape": (n_cells, n_genes),
    }


def _take_rows(cells: dict[str, Any], rows: np.ndarray) -> dict[str, Any]:
    starts, ends = cells["indptr"][rows], cells["indptr"][rows + 1]
    positions = np.concatenate(
        [np.arange(start, end) for start, end in zip(starts, ends, strict=True)]
    )
    indptr = np.zeros(rows.size + 1, dtype=np.int64)
    np.cumsum(ends - starts, out=indptr[1:])
    return {
        "data": cells["data"][positions],
        "indices": cells["indices"][positions],
        "indptr": indptr,
        "shape": (rows.size, cells["shape"][1]),
    }


def _csr(dense: np.ndarray) -> dict[str, Any]:
    rows, columns = np.nonzero(dense)
    indptr = np.zeros(dense.shape[0] + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=dense.shape[0]), out=indptr[1:])
    return {
        "data": dense[rows, columns].astype(np.int64),
        "indices": columns.astype(np.int64),
        "indptr": indptr,
        "shape": dense.shape,
    }


def _stack(blocks: list[dict[str, Any]], n_columns: int) -> dict[str, Any]:
    """CSR arrays of the rows of several CSR blocks, one after another."""
    offsets = np.cumsum([0] + [block["indptr"][-1] for block in blocks])
    indptr = np.concatenate(
        [[0]]
        + [
            block["indptr"][1:] + offset
            for block, offset in zip(blocks, offsets, strict=False)
        ]
    )
    return {
        "data": np.concatenate([block["data"] for block in blocks]),
        "indices": np.concatenate([block["indices"] for block in blocks]),
        "indptr": indptr.astype(np.int64),
        "shape": (int(sum(block["shape"][0] for block in blocks)), n_columns),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["list", "prepare", "verify"])
    parser.add_argument("ids", nargs="*", help="datasets (default: all)")
    arguments = parser.parse_args()
    unknown = sorted(set(arguments.ids) - set(DATASETS))
    if unknown:
        raise SystemExit(f"unknown datasets {unknown}; choose from {sorted(DATASETS)}")
    chosen = [DATASETS[i] for i in arguments.ids or DATASETS]
    directory = data_directory()
    if arguments.command == "list":
        for dataset in chosen:
            ready = all((directory / name).exists() for name in dataset.files)
            print(
                f"{dataset.id}: {dataset.title} ({'prepared' if ready else 'not prepared'})"
            )
            print(f"  {dataset.description}")
            print(f"  source: {dataset.source}")
            print(f"  licence: {dataset.licence}")
            if dataset.citation:
                print(f"  cite: [@{dataset.citation}] in docs/source/references.bib")
            for name, download in dataset.downloads.items():
                print(
                    f"  download: {name}, {download.size:,} bytes, sha256 {download.sha256}"
                )
            for name, expected in dataset.files.items():
                print(f"  file: {directory / name} {expected}")
        return
    failures = []
    for dataset in chosen:
        if arguments.command == "prepare":
            problems = prepare(dataset, directory)
        else:
            problems = check(dataset, directory)
        print(f"{dataset.id}: {'; '.join(problems) if problems else 'as registered'}")
        failures += problems
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
