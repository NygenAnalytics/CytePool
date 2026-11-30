"""Dose response per cell type in the livers of mice dosed with TCDD (Nault et al. 2022,
2023), against scipy, limma, speckle, pybmds and DRomics, with checks of points of
departure on public data.

Data, downloaded into a directory outside the repository, each file checked by its
SHA-256, and read as data without extracting the archives:

- GEO series GSE184506: liver nuclei of 24 male C57BL/6 mice gavaged with sesame oil
  or TCDD at 0.01 to 30 ug/kg every 4 days for 28 days, 2 or 3 per dose (Nault R et
  al. 2022, Nucleic Acids Research 50, e48; Nault R et al. 2023, Toxicological
  Sciences 191, 135-148): CellRanger's matrices of each liver and the 131,613 nuclei
  that passed the authors' quality control, with their cell types. A nucleus's name
  is its barcode without "-1", "_" and the index that every name of its liver
  carries (liver L32's names end in "_4", its title is "Sample 5_L32"), so each
  nucleus is joined to its liver's barcode, never by position. The script stops if a
  fact it relies on fails (FILES, LIVERS, CELL_TYPES, N_GENES, EXTRA_COUNTS,
  EXTRA_GENES, the join), or if the pooled cube's fingerprint is not CUBE_FINGERPRINT,
  that of the cube nault2022_liver which docs/datasets.py prepares for the guide.
- GEO series GSE203302: bulk RNA-seq of the livers of 40 male mice of the same
  regimen, the vehicle and 7 doses from 0.03 to 30 ug/kg x 5, STAR's counts per gene
  (Orlowska K et al. 2022, Journal of Biological Chemistry 298, 102301). 19 of its
  livers are livers of GSE184506, by liver id and dose; Nault et al. 2023 compared
  the two series as data of the same liver samples.
- GEO series GSE335985: nuclei of cortical organoids of two iPSC lines exposed to 0,
  25, 50 and 100 uM acetaminophen for 5 days, one library per line and dose (Trovo L
  et al. 2026, Molecular Psychiatry), in which the paper found no change in cell type
  composition or gene expression.
- The Gene Ontology, release 2026-08-05: MGI's and UniProt's annotations of mouse and
  human genes. A set is a biological process's genes annotated directly, without a
  NOT qualifier and without protein complexes, as points_of_departure.py reads rat
  genes.

Checks, with the reference each runs as a separate program on the same inputs:

- from_cells pools the nuclei per mouse and cell type: counts and detecting nuclei
  against sums that scipy computes (identical).
- dose_response with its defaults, in each of the 11 cell types: samples, dose
  groups, genes and degrees of freedom (identical), and the spline, non-linearity,
  linear-trend and dose-group F or t, p-values and adjusted p-values within and
  across cell types (exact, 1e-10), against limma 3.62.1 and edgeR 4.4.0 run as
  dose_response_tests.py runs them: R's knots and spline columns, voom, and each
  gene's lm.wfit with voom's weights for the exact default.
- propeller on log10(dose + 0.003), the hepatocytes of both zones merged: the slope's
  t, p and FDR against speckle 1.6.0's getTransformedProps with limma's
  eBayes(robust = TRUE) (close, 1e-6); macrophages rising and hepatocytes falling at
  5% FDR, the directions Nault et al. 2023 report (pass); the other cell types and
  the offsets 0.001 and 0.01 (information).
- Cyp1a1, Cyp1a2 and Tiparp, among the genes that Nault et al. 2023 found changed in
  every cell type, pass the default gate in central and portal hepatocytes and rise
  at 30 ug/kg (pass); Ahrr, Fabp12 and Gk, named only as AhR targets, and the other
  cell types (information).
- ETAP's minimums of the design, from check_dose_design(rules="etap_2024",
  sex="sex"), and each cell type's record from dose_response(rules="etap_2024"):
  the minimums met and unmet, the levels each cell type excludes, the departures and
  the stated conditions, against the same minimums derived here from GEO's doses and
  the nuclei (identical).
- The maximum of each "epa" model under constant variance, on 30 genes of the central
  hepatocytes, against pybmds 25.2 run rising and falling, the larger kept: CytePool's
  may not lie below by more than 1e-8 relative; a lower pybmds maximum, or a higher
  one beyond CytePool's bounds, prints as a deliberate difference.
- DRomics 2.6.3's itemselect, quadratic and linear trend, on log2(CPM + 1) of the
  same profiles, beside the default gate (information).
- Points of departure of each cell type under rules="ntp_2018" and "etap_2024" with
  the mouse sets, the six rules, beside the doses at which this regimen gives
  lesions, as Nault et al. 2023 cite them (information).
- All cell types pooled per mouse against the bulk livers of GSE203302 under each
  rule set: the shared livers and their doses (identical); the points of departure of
  both series on the vehicle and the 7 doses both hold, and on the 19 shared livers;
  and the Pearson correlation of each gene's log2 fold change at 30 ug/kg on the
  shared livers, from dose_response's table of each dose, as Nault et al. 2023
  compared the series (information).
- GSE335985, the organoids' nuclei pooled per library, ~ line, the default gate,
  weighted "epa" curves and BMDs at 1.349 SD, with the human sets: no gene-set point
  of departure under NTP's or ETAP's gene-set rule (pass); and rules="ntp_2018" on
  ~ 1, as BMDExpress takes no covariates (information).

A pass row whose fact fails on these data fails the script. With --write-fixtures,
the script writes the counts of the 6 AhR genes and 300 genes tested in the central
hepatocytes in all cell types and mice, the nuclei of every mouse and cell type, and
limma's and speckle's results on exactly that subset (R runs again on it).

Requirements:
    Python 3.13 with numpy, numba and scipy, run from the repository root, and access
    to ftp.ncbi.nlm.nih.gov and release.geneontology.org for the first run (1.5 GB).
    R 4.4 with limma, edgeR, splines, Hmisc, DRomics and jsonlite (RSCRIPT), R with
    speckle and limma (SPECKLE_RSCRIPT), and a Python with pybmds 25.2
    (BMDS_PYTHON); each defaults to Rscript or python on the PATH. The data directory
    is --data, else GSE184506_DATA, else cytepool-validation/GSE184506 under
    XDG_CACHE_HOME or ~/.cache; it must be outside the repository. Memory: about
    10 GB at the peak, while the nuclei are read and pooled.

Usage:
    PYTHONPATH=. python validation/tcdd_liver_dose_response.py
    PYTHONPATH=. python validation/tcdd_liver_dose_response.py --write-fixtures
"""

import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numba
import numpy as np
import scipy
import scipy.io
import scipy.sparse

from cytepool import __version__ as cytepool_version
from cytepool.benchmark_responses import BenchmarkResponse
from cytepool.composition import propeller
from cytepool.cube import Cube, from_bulk, from_cells
from cytepool.design import Design
from cytepool.dose_axes import DoseAxis
from cytepool.dose_designs import check_dose_design
from cytepool.dose_responses import DoseResponseResult, dose_response
from cytepool.gene_sets import GeneSets
from cytepool.transcriptomic_points_of_departure import points_of_departure

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/"
GO_RELEASE = "https://release.geneontology.org/2026-08-05/annotations/gaf/"
FILES = {  # URL: bytes and SHA-256, as downloaded on 2026-11-30
    GEO + "GSE184nnn/GSE184506/suppl/GSE184506_RAW.tar": (
        961_239_040,
        "cb5c312a53708641f8012f9d2680e2cabda675bb837dff33cd0140ddf9a0c0f0",
    ),
    GEO + "GSE184nnn/GSE184506/suppl/GSE184506_metadata.txt.gz": (
        14_115_580,
        "88eadf104c0f0d0cbf8b69b93bc07712927fd5e1d85e4367c2c954112427e3b5",
    ),
    GEO + "GSE203nnn/GSE203302/suppl/GSE203302_RAW.tar": (
        12_165_120,
        "5bdb4bd5ee409b31fae48083f5e3dcdb0a2893975886d28221e9947c11b48e6c",
    ),
    GEO + "GSE335nnn/GSE335985/suppl/GSE335985_RAW.tar": (
        459_141_120,
        "17ca10aaab3ba72f6c851f90824ca62ac429cf8cbd686af698d8601650dc9ff6",
    ),
    GO_RELEASE + "MOUSE-mod.gaf.gz": (
        10_579_993,
        "6cbefce3a2efd9862f102a2732e923fde525c8fa59a3e5ce22e8178c3ebb0093",
    ),
    GO_RELEASE + "HUMAN-uniprot.gaf.gz": (
        12_109_254,
        "a0afba19dfb1f8fa996bc1bdcd61fd0c9bd4cf0d2bf2509d09ac86993c0e70a2",
    ),
}
# GSE184506: each liver's GEO sample and dose of TCDD in ug/kg, from GEO's series
# matrix of 2026-11-30.
LIVERS = {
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
CELL_TYPES = {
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
N_GENES = 31_053
COLUMNS = (  # the metadata's columns that the cube reads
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
# The most counts and genes by which a nucleus's totals in GEO's matrices exceed the
# metadata's nCount_RNA and nFeature_RNA, which leave out a few counts of 44% of the
# nuclei, at most 49 counts and 22 genes.
EXTRA_COUNTS, EXTRA_GENES = 50, 25
TENX_FILES = ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz")
HEPATOCYTES = ("Portal Hepatocytes", "Central Hepatocytes")
# Nault et al. 2023 found "only 84 DEGs shared across all cell types", which "largely
# consisted of known AhR target genes including Cyp1a1 (7.8-fold; central
# hepatocytes)", Cyp1a2 (8.6-fold) and Tiparp (5.8-fold); and, without a cell type,
# a cluster of "known AHR induced genes including Cyp1a1, Ahrr, Tiparp, Fabp12, and
# Gk".
AHR_SHARED = ("Cyp1a1", "Cyp1a2", "Tiparp")
AHR_NAMED = ("Ahrr", "Fabp12", "Gk")
# Nault et al. 2023 chose the doses to give, under this regimen, "lipid accumulation
# (>=0.3 ug/kg), inflammation (>=3 ug/kg), and fibrosis (30 ug/kg)".
LESION_DOSES = {"lipid accumulation": 0.3, "inflammation": 3.0, "fibrosis": 30.0}
# The vehicle's offset on log10 dose for the composition trend: about a third of the
# lowest dose, with two others beside it.
OFFSET, OFFSETS = 0.003, (0.001, 0.01)
FDR, EXACT, CLOSE, LIKELIHOOD = 0.05, 1e-10, 1e-6, 1e-8
MIN_CELLS = 10
SEED = 20261130  # the genes drawn for pybmds and the fixture, and the permutations
# The fingerprint of the cube that docs/datasets.py registers as nault2022_liver, which
# the guide reads: the cube behind these rows must be the same.
CUBE_FINGERPRINT = (
    "sha256:06656af2703a554a433910957deec67c1bc930c85d7a51d0a416c30b7fd42167"
)
TESTS = ("spline", "nonlinearity", "linear_trend", "dose_groups")
CURVE_GENES = 30  # central hepatocyte genes compared with pybmds
FIXTURE_GENES = 300
FIXTURE = Path(__file__).resolve().parents[1] / "tests/data/tcdd_liver_dose_response"
AXIS = DoseAxis("dose", unit="ug/kg", metric="administered")


def require(condition: bool, fact: str) -> None:
    """Stop with a message when a fact about the data does not hold."""
    if not condition:
        sys.exit(f"the data do not match what this script expects: {fact}")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(directory: Path) -> None:
    """Download the files missing from directory, keeping a download only if its
    SHA-256 is right, and check the SHA-256 of the files already there."""
    directory.mkdir(parents=True, exist_ok=True)
    for url, (size, checksum) in FILES.items():
        path = directory / url.rsplit("/", 1)[1]
        if path.exists():
            found = sha256(path)
            require(found == checksum, f"{path} has SHA-256 {found}, not {checksum}")
            continue
        partial = directory / f"{path.name}.part"
        # GO's server refuses urllib's own client name. A transfer that ends early
        # gives another digest, so a download is tried three times.
        request = urllib.request.Request(
            url, headers={"User-Agent": "cytepool-validation"}
        )
        for _ in range(3):
            print(f"downloading {url} ({size:,} bytes) to {directory}", flush=True)
            with urllib.request.urlopen(request, timeout=600) as response:
                with partial.open("wb") as file:
                    shutil.copyfileobj(response, file, 1 << 22)
            found = sha256(partial)
            if found == checksum:
                break
            partial.unlink()
        require(found == checksum, f"three downloads of {url} have SHA-256 {found}")
        partial.replace(path)


def member_text(archive: tarfile.TarFile, name: str) -> str:
    member = archive.extractfile(name)
    require(member is not None, f"{name} is a file of the tar")
    assert member is not None
    with member:
        return gzip.decompress(member.read()).decode()


def read_tenx(
    archive: tarfile.TarFile, prefix: str, n_genes: int
) -> tuple[list[list[str]], list[str], scipy.sparse.csr_array]:
    """The features, barcodes and counts (barcodes x genes) of a 10x Genomics matrix
    in a tar, whose three gzipped files' names start with prefix, holding n_genes
    genes."""
    features = [
        line.split("\t")
        for line in member_text(archive, prefix + "features.tsv.gz").splitlines()
    ]
    barcodes = member_text(archive, prefix + "barcodes.tsv.gz").split()
    member = archive.extractfile(prefix + "matrix.mtx.gz")
    assert member is not None
    with member, gzip.open(member) as stream:
        counts = scipy.sparse.csr_array(scipy.io.mmread(stream, spmatrix=False).T)
    require(
        len(features) == n_genes and counts.shape == (len(barcodes), n_genes),
        f"{prefix}'s matrix holds its barcodes x {n_genes:,} genes",
    )
    return features, barcodes, counts


# ---- GSE184506 ---------------------------------------------------------------------


@dataclass(frozen=True)
class Nuclei:
    """The nuclei of GSE184506: counts (nuclei x genes), each nucleus's liver and
    cell type, the genes (Ensembl id, symbol), each liver's batches and sex, and each
    cell type's Cell Ontology id."""

    counts: scipy.sparse.csr_array
    livers: list[str]
    cell_types: list[str]
    genes: list[tuple[str, str]]
    batches: dict[str, tuple[str, str, str]]
    ontology: dict[str, str]
    equal_totals: int


def read_metadata(path: Path) -> dict[str, list[str]]:
    """The columns of COLUMNS of the metadata, a Single Cell Portal table whose second
    line gives each column's type."""
    with gzip.open(path, "rt") as text:
        header = text.readline().rstrip("\n").split("\t")
        kinds = text.readline().rstrip("\n").split("\t")
        require(kinds[0] == "TYPE", "the metadata's second line gives the types")
        require(set(COLUMNS) <= set(header), f"the metadata has the columns {COLUMNS}")
        where = [header.index(column) for column in COLUMNS]
        rows = [line.rstrip("\n").split("\t") for line in text]
    require({len(row) for row in rows} == {len(header)}, "a field per column")
    return {column: [row[w] for row in rows] for column, w in zip(COLUMNS, where)}


def read_nuclei(directory: Path) -> Nuclei:
    """The nuclei of the metadata, each joined to its liver's barcode by the index
    that its name carries, with the facts of the module docstring checked."""
    table = read_metadata(directory / "GSE184506_metadata.txt.gz")
    index_of: dict[str, set[str]] = {}
    for name, liver in zip(table["NAME"], table["orig.ident"], strict=True):
        index_of.setdefault(f"L{liver}", set()).add(name.rsplit("_", 1)[-1])
    indices = [next(iter(found)) for found in index_of.values()]
    require(
        set(index_of) == set(LIVERS)
        and all(len(found) == 1 for found in index_of.values())
        and len(set(indices)) == len(indices),
        "the names of each liver's nuclei end in one index, each liver's its own",
    )
    row_of = {name: row for row, name in enumerate(table["NAME"])}
    require(len(row_of) == len(table["NAME"]), "the nuclei have distinct names")
    blocks, livers, cell_types, batches, equal = [], [], [], {}, 0
    genes = None
    with tarfile.open(directory / "GSE184506_RAW.tar") as archive:
        expected = {
            f"{a}_{liver}_{f}" for liver, (a, _) in LIVERS.items() for f in TENX_FILES
        }
        require(
            set(archive.getnames()) == expected, "the tar holds each liver's 3 files"
        )
        for liver, (accession, dose) in LIVERS.items():
            features, barcodes, counts = read_tenx(
                archive, f"{accession}_{liver}_", N_GENES
            )
            if genes is None:
                genes = [(f[0], f[1]) for f in features]
                require(
                    len({g for g, _ in genes}) == N_GENES
                    and {len(f) for f in features} == {3},
                    f"the features are {N_GENES:,} distinct Ensembl ids with symbols",
                )
            require(
                [(f[0], f[1]) for f in features] == genes,
                f"{liver} lists the same features",
            )
            kept, rows = join_liver(
                table, row_of, liver, next(iter(index_of[liver])), barcodes, dose
            )
            counts = counts[kept]
            totals, detected = counts.sum(axis=1), np.diff(counts.indptr)
            recorded = np.array(
                [
                    [float(table[c][r]) for c in ("nCount_RNA", "nFeature_RNA")]
                    for r in rows
                ]
            )
            extra = np.column_stack([totals, detected]) - recorded
            require(
                bool(np.all((extra >= 0) & (extra <= [EXTRA_COUNTS, EXTRA_GENES]))),
                f"{liver}'s nuclei have the counts and genes the metadata records, or at "
                f"most {EXTRA_COUNTS} counts and {EXTRA_GENES} genes more",
            )
            equal += int(np.sum(np.all(extra == 0, axis=1)))
            blocks.append(counts)
            livers += [liver] * len(rows)
            cell_types += [table["celltype"][r] for r in rows]
            batches[liver] = tuple(
                table[c][rows[0]] for c in ("Library_batch", "Sequencing_batch", "sex")
            )
    require(
        len(livers) == len(row_of), "every nucleus of the metadata matches a barcode"
    )
    require(
        Counter(cell_types) == CELL_TYPES, f"the nuclei per cell type are {CELL_TYPES}"
    )
    ontology: dict[str, set[str]] = {}
    for label, term in zip(table["celltype"], table["celltype.ontology"], strict=True):
        ontology.setdefault(label, set()).add(term)
    require(
        all(len(t) == 1 for t in ontology.values()), "one Cell Ontology id per type"
    )
    assert genes is not None
    return Nuclei(
        scipy.sparse.vstack(blocks, format="csr"),
        livers,
        cell_types,
        genes,
        batches,
        {label: next(iter(terms)) for label, terms in ontology.items()},
        equal,
    )


def join_liver(
    table: dict[str, list[str]],
    row_of: dict[str, int],
    liver: str,
    index: str,
    barcodes: list[str],
    dose: float,
) -> tuple[list[int], list[int]]:
    """The positions of a liver's barcodes that the metadata names, by the barcode
    without "-1" and the liver's index, and the metadata row of each; the liver's
    nuclei must share one dose, GEO's, and one batch of each kind and one sex."""
    require(len(set(barcodes)) == len(barcodes), f"{liver}'s barcodes are distinct")
    found = [row_of.get(f"{b.removesuffix('-1')}_{index}") for b in barcodes]
    kept = [p for p, row in enumerate(found) if row is not None]
    rows = [row for row in found if row is not None]
    require(bool(rows), f"some nuclei of {liver} are in the metadata")
    for column in ("Dose", "Library_batch", "Sequencing_batch", "sex"):
        require(
            len({table[column][r] for r in rows}) == 1,
            f"{liver}'s nuclei share one {column}",
        )
    require(float(table["Dose"][rows[0]]) == dose, f"{liver} has GEO's dose, {dose:g}")
    return kept, rows


def make_cube(nuclei: Nuclei) -> Cube:
    """The cube of the nuclei, as docs/datasets.py makes nault2022_liver: one sample
    per mouse, the authors' cell types, counts and detecting nuclei."""
    return from_cells(
        nuclei.counts,
        sample_labels=nuclei.livers,
        group_labels=nuclei.cell_types,
        samples={
            "sample_id": list(LIVERS),
            "dose": [dose for _, dose in LIVERS.values()],
            "sex": [nuclei.batches[liver][2].lower() for liver in LIVERS],
            "library_batch": [nuclei.batches[liver][0] for liver in LIVERS],
            "sequencing_batch": [nuclei.batches[liver][1] for liver in LIVERS],
            "geo_accession": [accession for accession, _ in LIVERS.values()],
        },
        groups={
            "group_id": list(CELL_TYPES),
            "cell_ontology_id": [nuclei.ontology[c] for c in CELL_TYPES],
        },
        features={
            "feature_id": [g for g, _ in nuclei.genes],
            "symbol": [s for _, s in nuclei.genes],
        },
        layers=["counts", "detected"],
    )


def pooling_differences(cube: Cube, nuclei: Nuclei) -> tuple[int, int]:
    """The counts and detecting nuclei of the cube that differ from sums over its
    nuclei, which a scipy product with an indicator of mouse and cell type gives."""
    sample = {s: i for i, s in enumerate(cube.samples["sample_id"].tolist())}
    group = {g: i for i, g in enumerate(cube.groups["group_id"].tolist())}
    rows = [
        group[g] * cube.n_samples + sample[s]
        for s, g in zip(nuclei.livers, nuclei.cell_types, strict=True)
    ]
    shape = (cube.n_groups * cube.n_samples, len(rows))
    indicator = scipy.sparse.csr_array(
        (np.ones(len(rows)), (rows, np.arange(len(rows)))), shape
    )
    found = []
    for layer, cells in (
        ("counts", nuclei.counts),
        ("detected", (nuclei.counts > 0).astype(np.float64)),
    ):
        sums = (indicator @ cells).toarray().reshape(cube.n_groups, cube.n_samples, -1)
        found.append(int(np.count_nonzero(sums != cube.layer(layer))))
    return found[0], found[1]


# ---- R ------------------------------------------------------------------------------

# dose_response_tests.py's program, cut down to voom, the default tests and each gene's
# lm.wfit for the exact default: R places the knots by its own rule on the samples'
# positions, takes each cell type's samples of MIN_CELLS cells or more, its dose
# groups that keep a sample and that nonEstimable does not name, and fits the spline,
# Hmisc's restricted cubic columns and the line to the dose groups' means.
LIMMA = r"""
suppressPackageStartupMessages({
  library(limma); library(edgeR); library(splines); library(Hmisc); library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = TRUE)
position <- function(d) {
  out <- rep(NA_real_, length(d)); t <- d > 0
  out[t] <- log10(d[t])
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
      rcs = {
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
out <- list(versions = as.list(c(R = as.character(getRversion()), sapply(
  c("limma", "edgeR", "Hmisc"), function(p) as.character(packageVersion(p))))))
for (case in names(input$cases)) {
  job <- input$cases[[case]]
  dose <- job$doses
  x <- position(dose); xs <- x[!is.na(x)]
  knots <- c(min(xs), attr(ns(unique(xs), df = job$df), "knots"), max(xs))
  ns_at <- columns_of(position, knots, "ns"); rcs_at <- columns_of(position, knots, "rcs")
  line_at <- columns_of(position, knots[c(1, length(knots))], "line")
  levels <- sort(unique(dose))
  result <- list(knots = knots, cell_types = list())
  for (ct in names(job$cell_types)) {
    y <- job$cell_types[[ct]]$counts; cells <- job$cell_types[[ct]]$n_cells
    used <- cells >= input$min_cells & colSums(y) > 0
    d <- dose[used]; yy <- y[, used, drop = FALSE]
    treated <- levels[levels > 0 & levels %in% d]
    ind <- matrix(sapply(treated, function(k) as.numeric(d == k)), nrow = length(d))
    colnames(ind) <- paste0("dose", seq_along(treated))
    estimable <- sapply(seq_along(treated), function(j) {
      X <- cbind(1, ind[, -j, drop = FALSE], ind[, j, drop = FALSE])
      !(colnames(ind)[j] %in% nonEstimable(X))
    })
    compared <- c(0, treated[estimable]); n <- sapply(compared, function(k) sum(d == k))
    X <- cbind(1, ind[, estimable, drop = FALSE])
    k <- length(compared) - 1
    pad <- function(rows) rbind(matrix(0, 1, nrow(rows)), t(rows))
    dge <- DGEList(yy); keep <- filterByExpr(dge, design = X)
    dge <- calcNormFactors(dge[keep, , keep.lib.sizes = FALSE])
    v <- voom(dge, X, adaptive.span = TRUE); E <- v$E; W <- v$weights; fit <- lmFit(v, X)
    rows <- list()
    tr <- function(dd) as.numeric(dd > 0)
    A <- least_squares(cbind(1, tr(compared), ns_at(compared)), n)
    if (!is.null(A)) rows$spline <- A[-1, -1, drop = FALSE]
    Ar <- least_squares(cbind(1, tr(compared), rcs_at(compared)), n)
    if (!is.null(Ar) && length(knots) > 2) rows$nonlinearity <- Ar[-(1:3), -1, drop = FALSE]
    A1 <- least_squares(cbind(1, tr(compared), line_at(compared)), n)
    if (!is.null(A1)) rows$linear_trend <- A1[nrow(A1), -1, drop = FALSE]
    rows$dose_groups <- diag(k)
    L <- do.call(cbind, lapply(rows, pad))
    owner <- rep(names(rows), sapply(rows, nrow))
    eb <- eBayes(contrasts.fit(fit, L))
    df2 <- eb$df.residual + eb$df.prior; s2 <- eb$s2.post
    fits <- lapply(seq_len(nrow(E)), function(g) {
      f <- lm.wfit(X, E[g, ], W[g, ])
      stopifnot(identical(f$qr$pivot, seq_len(ncol(X))))
      list(beta = f$coefficients, V = chol2inv(qr.R(f$qr)))
    })
    exact_f <- function(Lt) sapply(seq_along(fits), function(g) {
      e <- fits[[g]]; est <- crossprod(Lt, e$beta)
      drop(crossprod(est, solve(crossprod(Lt, e$V %*% Lt), est))) / ncol(Lt) / s2[g]
    })
    exact_se <- function(Lt) sapply(seq_along(fits), function(g) {
      e <- fits[[g]]; sqrt(drop(crossprod(Lt, e$V %*% Lt)) * s2[g])
    })
    res <- list(samples = which(used), doses = compared, n = n, genes = which(keep),
                df_residual = fit$df.residual[1], df_prior = eb$df.prior, tests = list())
    for (test in names(rows)) {
      cols <- which(owner == test)
      if (test == "linear_trend") {
        estimate <- drop(eb$coefficients[, cols]); se <- exact_se(L[, cols, drop = FALSE])
        t <- estimate / se; p <- 2 * pt(abs(t), eb$df.total, lower.tail = FALSE)
        res$tests[[test]] <- list(estimate = estimate, se = se, t = t, p = p,
                                  adj = p.adjust(p, "BH"))
      } else {
        f <- exact_f(L[, cols, drop = FALSE]); p <- pvalue(f, length(cols), df2)
        res$tests[[test]] <- list(F = f, df1 = length(cols), df2 = df2, p = p,
                                  adj = p.adjust(p, "BH"))
      }
    }
    result$cell_types[[ct]] <- res
  }
  # Benjamini-Hochberg across the cell types that ran each test.
  for (test in c("spline", "nonlinearity", "linear_trend", "dose_groups")) {
    have <- Filter(function(ct) !is.null(result$cell_types[[ct]]$tests[[test]]),
                   names(result$cell_types))
    if (!length(have)) next
    stacked <- unlist(lapply(have, function(ct) result$cell_types[[ct]]$tests[[test]]$p))
    adjusted <- p.adjust(stacked, "BH"); start <- 0
    for (ct in have) {
      m <- length(result$cell_types[[ct]]$tests[[test]]$p)
      result$cell_types[[ct]]$tests[[test]]$p_across <- adjusted[start + seq_len(m)]
      start <- start + m
    }
  }
  out$cases[[case]] <- result
}
write_json(out, args[[2]], digits = NA, matrix = "rowmajor", auto_unbox = TRUE)
"""

# speckle's transformed proportions, with limma's fit of the slope of a covariate
# and robust moderation, as propeller.ttest fits a design.
SPECKLE = r"""
suppressPackageStartupMessages({library(speckle); library(limma); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = TRUE)
out <- list(versions = as.list(c(R = as.character(getRversion()), sapply(
  c("speckle", "limma"), function(p) as.character(packageVersion(p))))))
counts <- input$n_cells  # samples x groups
groups <- input$groups; samples <- input$samples
cl <- rep(rep(groups, each = length(samples)), times = as.vector(counts))
s <- rep(rep(samples, times = length(groups)), times = as.vector(counts))
props <- getTransformedProps(cl, s, transform = "logit")
for (name in names(input$covariates)) {
  covariate <- input$covariates[[name]][match(colnames(props$Counts), samples)]
  X <- model.matrix(~ covariate)
  fit <- contrasts.fit(lmFit(props$TransformedProps, X), c(0, 1))
  eb <- eBayes(fit, robust = TRUE)
  out$fits[[name]] <- list(groups = rownames(eb$t), t = eb$t[, 1], p = eb$p.value[, 1],
                           fdr = p.adjust(eb$p.value[, 1], "BH"))
}
write_json(out, args[[2]], digits = NA, auto_unbox = TRUE)
"""

# DRomics' selection on its limma path: log2(CPM + 1) of each cell type's profiles of
# MIN_CELLS cells or more, as dose_response_tests.py runs it.
DROMICS = r"""
suppressPackageStartupMessages({library(edgeR); library(DRomics); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
input <- read_json(args[[1]], simplifyVector = TRUE)
quiet <- function(expr) suppressWarnings(suppressMessages(expr))
out <- list(versions = as.list(c(R = as.character(getRversion()),
  DRomics = as.character(packageVersion("DRomics")))))
for (ct in names(input$cell_types)) {
  y <- input$cell_types[[ct]]$counts; cells <- input$cell_types[[ct]]$n_cells
  used <- cells >= input$min_cells & colSums(y) > 0
  yy <- y[, used, drop = FALSE]; dose <- input$doses[used]
  # The genes the gate tested, with counts per million of all genes.
  keep <- input$cell_types[[ct]]$tested
  logged <- log2(edgeR::cpm(calcNormFactors(DGEList(yy))) + 1)[keep, , drop = FALSE]
  ids <- paste0("g", seq_along(keep))
  table <- data.frame(c("item", ids), rbind(dose, logged), stringsAsFactors = FALSE,
                      row.names = NULL)
  colnames(table) <- paste0("V", seq_len(ncol(table)))
  continuous <- quiet(continuousomicdata(table))
  r <- list()
  for (method in c("quadratic", "linear")) {
    s <- quiet(itemselect(continuous, select.method = method, FDR = input$fdr))
    r[[method]] <- as.integer(s$selectindex)
  }
  out$cell_types[[ct]] <- r
}
write_json(out, args[[2]], digits = NA, auto_unbox = TRUE)
"""


def run_r(program: str, payload: dict[str, Any], variable: str = "RSCRIPT") -> Any:
    """Run an R program on a JSON payload; the variable names its Rscript."""
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "input.json").write_text(json.dumps(payload))
        (root / "program.R").write_text(program)
        command = [os.environ.get(variable, "Rscript"), "--vanilla"]
        command += [str(root / f) for f in ("program.R", "input.json", "output.json")]
        sys.stdout.flush()  # R's lines after this program's
        subprocess.run(command, check=True)
        return json.loads((root / "output.json").read_text())


# ---- The table ----------------------------------------------------------------------


@dataclass
class Rows:
    """The rows of the printed table, and how many failed."""

    rows: list[tuple[str, ...]] = field(default_factory=list)
    failed: int = 0

    def add(
        self, check: str, reference: str, value: str, tolerance: str, ok: bool
    ) -> None:
        self.failed += not ok
        self.rows.append((check, reference, value, tolerance, "pass" if ok else "FAIL"))

    def bounded(self, check: str, reference: str, value: float, bound: float) -> None:
        self.add(check, reference, f"{value:.1e}", f"{bound:g}", bool(value <= bound))

    def identical(
        self, check: str, reference: str, mismatches: int, total: int
    ) -> None:
        text = f"{mismatches:,} of {total:,} differ"
        self.add(check, reference, text, "0", mismatches == 0 and total > 0)

    def holds(self, check: str, reference: str, found: str, ok: bool) -> None:
        self.add(check, reference, found, "holds", ok)

    def information(self, check: str, reference: str, value: str) -> None:
        self.rows.append((check, reference, value, "n/a", "information"))

    def deliberate(self, check: str, reference: str, value: str) -> None:
        self.rows.append((check, reference, value, "n/a", "deliberate difference"))

    def print(self) -> None:
        print("| check | reference | value | tolerance | result |")
        print("| --- | --- | --- | --- | --- |")
        for row in self.rows:
            print("| " + " | ".join(row) + " |")
        print(f"{len(self.rows)} checks, {self.failed} failed")


def vector(values: Any) -> np.ndarray:
    return np.atleast_1d(np.asarray(values, dtype=float))


def scaled(ours: Any, reference: Any) -> float:
    """The largest difference over max(|reference|, 1); infinite when the shapes or
    the NaNs differ."""
    a, b = vector(ours), vector(reference)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return math.inf
    present = ~np.isnan(b)
    if not present.any():
        return 0.0
    return float(np.max(np.abs(a - b)[present] / np.maximum(np.abs(b[present]), 1.0)))


def p_scaled(ours: Any, reference: Any) -> float:
    """The largest difference of p-values over p max(1, |log p|), as the Validation
    page scales them; infinite when the shapes or the NaNs differ."""
    a, b = vector(ours), vector(reference)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return math.inf
    present = ~np.isnan(b)
    a, b = a[present], b[present]
    if not a.size:
        return 0.0
    scale = np.maximum(b, 1e-300) * np.maximum(
        1.0, np.abs(np.log(np.maximum(b, 1e-300)))
    )
    return float(np.max(np.abs(a - b) / scale))


# ---- Dose tests against limma ---------------------------------------------------------


def design_of(cube: Cube) -> Design:
    return Design(cube.samples, "~ 1")


def r_profiles(cube: Cube) -> dict[str, Any]:
    """Each cell type's counts (genes x samples) and nuclei, and each sample's dose,
    as R reads them."""
    return {
        "doses": np.asarray(cube.samples["dose"], dtype=float).tolist(),
        "cell_types": {
            group: {
                "counts": np.asarray(cube.layer("counts", group)).T.tolist(),
                "n_cells": cube.n_cells[:, k].tolist(),
            }
            for k, group in enumerate(cube.groups["group_id"].tolist())
        },
    }


def knots(result: DoseResponseResult) -> list[float]:
    """The knots of the result's spline, its boundary knots first and last."""
    basis = result.settings["spline_basis"]
    return [basis["boundary_knots"][0], *basis["knots"], basis["boundary_knots"][1]]


def limma_tests(cases: dict[str, tuple[Cube, DoseResponseResult]]) -> dict[str, Any]:
    """R's tests of each case, {label: (cube, result)}, with the result's spline df."""
    payload = {
        "min_cells": MIN_CELLS,
        "cases": {
            label: r_profiles(cube) | {"df": len(knots(result)) - 1}
            for label, (cube, result) in cases.items()
        },
    }
    return run_r(LIMMA, payload)


def compare_tests(
    label: str,
    cube: Cube,
    result: DoseResponseResult,
    theirs: dict[str, Any],
    rows: Rows,
) -> None:
    """The samples, dose groups, genes and df of each cell type, then each test's
    statistics and p-values, against limma."""
    features = cube.features["feature_id"]
    sample_ids = cube.samples["sample_id"].tolist()
    mismatches, statistics, p_values, n = 0, 0.0, 0.0, 0
    their_knots = vector(theirs["knots"])
    for k, group in enumerate(result.groups):
        reference = theirs["cell_types"][group]
        entry = result.provenance["groups"][k]
        summary = result.summary
        row = summary["group_id"].tolist().index(group)
        tested = result.table(group, "spline")["feature_id"].tolist()
        same = (
            entry["fit"]["samples"]
            == [
                sample_ids[i - 1]
                for i in np.atleast_1d(reference["samples"]).astype(int)
            ]
            and entry["doses"] == vector(reference["doses"]).tolist()
            and entry["samples"] == vector(reference["n"]).tolist()
            and tested == features[vector(reference["genes"]).astype(int) - 1].tolist()
            and summary["df_residual"][row] == reference["df_residual"]
            and scaled(summary["df_prior"][row], reference["df_prior"]) <= EXACT
            and scaled(knots(result), their_knots) <= EXACT
        )
        mismatches += not same
        for test, values in reference["tests"].items():
            table = result.table(group, test)
            n += 1
            if test == "linear_trend":
                statistics = max(
                    statistics,
                    scaled(table["log2_fold_change"], values["estimate"]),
                    scaled(table["standard_error"], values["se"]),
                    scaled(table["t"], values["t"]),
                )
            else:
                statistics = max(
                    statistics,
                    scaled(table["f_statistic"], values["F"]),
                    scaled(table["df"], values["df2"]),
                )
                mismatches += entry["f_test_df1"][test] != int(values["df1"])
            p_values = max(
                p_values,
                p_scaled(table["p_value"], values["p"]),
                p_scaled(table["adjusted_p_value"], values["adj"]),
                p_scaled(table["adjusted_p_value_across_groups"], values["p_across"]),
            )
    groups = len(result.groups)
    rows.identical(
        f"{label}samples, dose groups, genes, knots and df of {groups} cell types",
        "limma 3.62.1, edgeR 4.4.0, R's ns()",
        mismatches,
        groups,
    )
    rows.bounded(
        f"{label}F, df, slopes, standard errors and t of {n} tests in {groups} cell types",
        "limma, lm.wfit with voom's weights",
        statistics,
        EXACT,
    )
    rows.bounded(
        f"{label}p-values, adjusted within and across cell types, of {n} tests",
        "limma, p.adjust",
        p_values,
        EXACT,
    )


# ---- Composition trends against speckle -----------------------------------------------


def log10_doses(cube: Cube, offset: float) -> np.ndarray:
    """Each sample's position on log10(dose + offset), the vehicle's included."""
    axis = DoseAxis(
        "dose", unit="ug/kg", metric="administered", vehicle="on_axis", offset=offset
    )
    return axis.positions(np.asarray(cube.samples["dose"], dtype=float))


def composition(cube: Cube) -> tuple[Cube, dict[float, Any]]:
    """propeller's slope on log10(dose + offset) in each cell type, the hepatocytes of
    both zones merged, at each offset."""
    merged = cube.regroup({"Hepatocytes": list(HEPATOCYTES)})
    tables = {}
    for offset in (OFFSET, *OFFSETS):
        samples = cube.samples.with_columns(log10_dose=log10_doses(cube, offset))
        design = Design(samples, "~ log10_dose", contrasts={"slope": "log10_dose"})
        tables[offset] = propeller(merged, design).table("slope")
    return merged, tables


def speckle_slopes(merged: Cube) -> dict[str, Any]:
    """speckle's transformed proportions and limma's slope at each offset."""
    payload = {
        "n_cells": merged.n_cells.tolist(),  # samples x groups
        "groups": merged.groups["group_id"].tolist(),
        "samples": merged.samples["sample_id"].tolist(),
        "covariates": {
            str(offset): log10_doses(merged, offset).tolist()
            for offset in (OFFSET, *OFFSETS)
        },
    }
    return run_r(SPECKLE, payload, "SPECKLE_RSCRIPT")


def compare_composition(
    tables: dict[float, Any], theirs: dict[str, Any], rows: Rows
) -> None:
    largest = 0.0
    for offset, table in tables.items():
        fit = theirs["fits"][str(offset)]
        order = [fit["groups"].index(g) for g in table["group_id"].tolist()]
        largest = max(
            largest,
            scaled(table["t"], vector(fit["t"])[order]),
            p_scaled(table["p_value"], vector(fit["p"])[order]),
            p_scaled(table["adjusted_p_value"], vector(fit["fdr"])[order]),
        )
    n_groups = len(next(iter(tables.values())))
    rows.bounded(
        f"propeller: slope of log10(dose + offset), t, p and FDR of {n_groups} cell "
        f"types at offsets {', '.join(f'{o:g}' for o in tables)}",
        "speckle 1.6.0 getTransformedProps, limma eBayes(robust = TRUE)",
        largest,
        CLOSE,
    )
    table = tables[OFFSET]
    found = dict(
        zip(table["group_id"].tolist(), zip(table["t"], table["adjusted_p_value"]))
    )
    rise, fall = found["Macrophage"], found["Hepatocytes"]
    rows.holds(
        "Macrophages rise and hepatocytes of all zones fall with log10 dose at 5% FDR",
        "Nault et al. 2023",
        f"t {rise[0]:+.1f} (FDR {rise[1]:.1g}); t {fall[0]:+.1f} (FDR {fall[1]:.1g})",
        bool(rise[0] > 0 and rise[1] < FDR and fall[0] < 0 and fall[1] < FDR),
    )
    rows.information(
        "The other cell types' slopes at offset 0.003: t (FDR)",
        "Nault et al. 2023: cholangiocytes, LSECs, B, T cells and neutrophils rise",
        "; ".join(
            f"{group} {t:+.1f} ({q:.2g})"
            for group, (t, q) in found.items()
            if group not in ("Macrophage", "Hepatocytes")
        ),
    )
    for offset in OFFSETS:
        other = dict(
            zip(
                tables[offset]["group_id"].tolist(),
                zip(tables[offset]["t"], tables[offset]["adjusted_p_value"]),
            )
        )
        rows.information(
            f"Offset {offset:g}: macrophages and hepatocytes, t (FDR)",
            "the offset 0.003",
            f"{other['Macrophage'][0]:+.1f} ({other['Macrophage'][1]:.2g}); "
            f"{other['Hepatocytes'][0]:+.1f} ({other['Hepatocytes'][1]:.2g})",
        )


# ---- Known AhR targets ----------------------------------------------------------------


def feature_of(cube: Cube) -> dict[str, str]:
    """The feature id of each AhR target named, which one feature carries."""
    symbols = cube.features["symbol"].tolist()
    found = {}
    for symbol in (*AHR_SHARED, *AHR_NAMED):
        rows = [i for i, s in enumerate(symbols) if s == symbol]
        require(len(rows) == 1, f"one feature has the symbol {symbol}")
        found[symbol] = cube.features["feature_id"][rows[0]]
    return found


def top_dose_changes(result: DoseResponseResult, group: str) -> dict[str, float]:
    """Each gene's log2 fold change at 30 ug/kg against the vehicle, from the cell
    type's table of each dose."""
    each = result.table(group, "each_dose")
    top = each.filter(np.asarray(each["dose"]) == 30.0)
    return dict(
        zip(top["feature_id"].tolist(), np.asarray(top["log2_fold_change"]).tolist())
    )


def ahr_calls(
    result: DoseResponseResult, group: str, features: dict[str, str]
) -> dict[str, tuple[bool, float]]:
    """Whether each AhR target passes the gate in a cell type, and its log2 fold change
    at 30 ug/kg; a target the cell type did not test does not pass."""
    gate = result.table(group, "gate")
    passing = dict(
        zip(gate["feature_id"].tolist(), np.asarray(gate["passes_gate"]).tolist())
    )
    change = top_dose_changes(result, group)
    return {
        symbol: (bool(passing.get(feature, False)), change.get(feature, math.nan))
        for symbol, feature in features.items()
    }


def compare_ahr(cube: Cube, result: DoseResponseResult, rows: Rows) -> None:
    features = feature_of(cube)
    calls = {group: ahr_calls(result, group, features) for group in result.groups}
    shared = [(g, s) for g in HEPATOCYTES for s in AHR_SHARED]
    rows.holds(
        "Cyp1a1, Cyp1a2 and Tiparp pass the default gate in central and portal "
        "hepatocytes and rise at 30 ug/kg (log2 fold change)",
        "Nault et al. 2023",
        "; ".join(
            f"{g.split()[0].lower()} {s} {calls[g][s][1]:+.1f}" for g, s in shared
        ),
        all(calls[g][s][0] and calls[g][s][1] > 0 for g, s in shared),
    )
    rows.information(
        "Ahrr, Fabp12 and Gk in the hepatocytes: passes the gate, log2 fold change at 30",
        "Nault et al. 2023",
        "; ".join(
            f"{g.split()[0].lower()} {s} {'yes' if calls[g][s][0] else 'no'} "
            f"{calls[g][s][1]:+.1f}"
            for g in HEPATOCYTES
            for s in AHR_NAMED
        ),
    )
    rows.information(
        "The 6 targets passing the gate in the other cell types",
        "Nault et al. 2023",
        "; ".join(
            f"{group} {sum(calls[group][s][0] for s in features)}"
            for group in result.groups
            if group not in HEPATOCYTES
        ),
    )


# ---- ETAP's minimums -------------------------------------------------------------------

# The study's conditions, from GEO's sample records of GSE184506, beside which a record
# under ETAP's rules sets ETAP's.
CONDITIONS = {
    "species": "mouse",
    "strain": "C57BL/6",
    "sex": "male",
    "age": "postnatal day 28 at the first dose",
    "route": "oral gavage, in sesame oil",
    "exposure": "every 4 days for 28 days, 7 doses",
    "tissue": "liver nuclei, pooled per mouse and cell type",
}
# ETAP's own, from US EPA 2024, Sec. 3.4.2 and 3.4.3, in part.
ETAP_CONDITIONS = {"species": "rat", "sex": "male and female", "exposure": "five days"}


def shortfalls(counts: dict[float, int], least: int) -> dict[float, int]:
    return {dose: n for dose, n in counts.items() if n < least}


def expected_minimums(
    cube: Cube,
) -> dict[tuple[str | None, str], tuple[bool, dict[float, int]]]:
    """ETAP's minimums (US EPA 2024, Sec. 3.4.1.3, 3.4.2 and 3.4.5.2), derived here from
    the doses, sexes and nuclei: met, and the doses that fall short with their count."""
    doses = np.asarray(cube.samples["dose"], dtype=float)
    levels = sorted(set(doses.tolist()))
    treated = [d for d in levels if d > 0]
    # Half-log steps down from the highest dose, read to one decimal, and the lowest a
    # full log10.
    steps = [round(math.log10(b / a), 1) for a, b in zip(treated, treated[1:])]
    spacing = all(step == 0.5 for step in steps[1:]) and steps[0] == 1.0
    animals = {d: int(np.sum(doses == d)) for d in levels}
    found = {
        (None, "dose_levels"): (len(treated) >= 8, {}),
        (None, "dose_spacing"): (spacing, {}),
        (None, "sexes"): (len(set(cube.samples["sex"].tolist())) >= 2, {}),
        (None, "animals_per_sex_and_dose"): (
            min(animals.values()) >= 4,
            shortfalls(animals, 4),
        ),
    }
    for k, group in enumerate(cube.groups["group_id"].tolist()):
        passing = {
            d: int(np.sum((doses == d) & (cube.n_cells[:, k] >= MIN_CELLS)))
            for d in levels
        }
        per_dose = {d: passing[d] for d in treated}
        found[(group, "passing_samples_per_dose")] = (
            min(per_dose.values()) >= 2,
            shortfalls(per_dose, 2),
        )
        found[(group, "passing_vehicle_samples")] = (passing[0.0] >= 3, {})
    return found


def listed_shortfalls(observed: str) -> dict[float, int]:
    """The doses that a minimum's observed text lists as short, "2 at 0.01 ug/kg, ..."."""
    if " at " not in observed or observed.startswith("at least"):
        return {}
    found = {}
    for item in observed.split(", "):
        count, rest = item.split(" at ")
        found[float(rest.split()[0])] = int(count)
    return found


def compare_minimums(cube: Cube, etap: DoseResponseResult, rows: Rows) -> None:
    """check_dose_design's minimums and each record's departures and conditions against
    those derived here."""
    report = check_dose_design(
        cube, design_of(cube), dose=AXIS, rules="etap_2024", sex="sex"
    )
    table = report.minimums
    assert table is not None
    expected = expected_minimums(cube)
    found = {
        (group, minimum): (
            bool(met),
            listed_shortfalls(observed) if minimum != "passing_vehicle_samples" else {},
        )
        for group, minimum, met, observed in zip(
            table["group_id"].tolist(),
            table["minimum"].tolist(),
            np.asarray(table["met"]).tolist(),
            table["observed"].tolist(),
            strict=True,
        )
    }
    if set(found) != set(expected):
        mismatches = len(set(found) ^ set(expected))
    else:
        mismatches = sum(found[key] != expected[key] for key in expected)
    unmet = sorted(
        {m for (g, m), (met, _) in expected.items() if g is None and not met}
    )
    rows.identical(
        f"check_dose_design(rules='etap_2024', sex='sex'): {len(expected)} minimums met "
        f"or not, and their shortfalls; the study misses {', '.join(unmet)}",
        "US EPA 2024 Sec. 3.4.1.3, 3.4.2, 3.4.5.2, coded here",
        mismatches,
        len(expected),
    )
    # Each cell type's record: the unmet minimums of the design that dose_response
    # checks (one data set of one sex, so no sexes), its own, and the conditions.
    wrong = 0
    for group in etap.groups:
        record = etap.record(group, study_conditions=CONDITIONS)
        section = record["rule_set"]
        listed = {d.split(" (Sec.")[0] for d in section["departures"] if " (Sec." in d}
        wanted = {
            m
            for (g, m), (met, _) in expected.items()
            if not met and m != "sexes" and g in (None, group)
        }
        conditions = {c["condition"]: c for c in section["study_conditions"]}
        wrong += (
            listed != wanted
            or any(conditions[key]["stated"] != CONDITIONS[key] for key in CONDITIONS)
            or any(
                text not in conditions[key]["etap"]
                for key, text in ETAP_CONDITIONS.items()
            )
        )
    rows.identical(
        f"Each record of rules='etap_2024', {len(etap.groups)} cell types: departures "
        "name the unmet minimums; stated conditions beside ETAP's rats, both sexes and 5 "
        "days",
        "US EPA 2024 Sec. 3.4.2, 3.4.3; GEO's records",
        wrong,
        len(etap.groups),
    )


# ---- Curves against pybmds -------------------------------------------------------------

# pybmds 25.2 fits each task, normal errors of constant variance, BMDS's default bounds,
# every parameter counted, as dose_curves.py runs it; a program that imports no part
# of CytePool.
PYBMDS = r"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version


def fit(task):
    import pybmds
    from pybmds.models import continuous
    from pybmds.models.continuous import DistType

    classes = {
        "linear": continuous.Linear, "polynomial_2": continuous.Polynomial,
        "power": continuous.Power, "hill": continuous.Hill,
        "exponential_3": continuous.ExponentialM3, "exponential_5": continuous.ExponentialM5,
    }
    dataset = pybmds.ContinuousIndividualDataset(doses=task["doses"], responses=task["values"])
    settings = {"disttype": DistType.normal, "count_all_parameters_on_boundary": True,
                "is_increasing": task["increasing"]}
    if task["model"] == "polynomial_2":
        settings["degree"] = 2
    model = classes[task["model"]](dataset, settings=settings)
    model.execute()
    result = model.results.model_dump()
    return {"key": task["key"], "log_likelihood": result["fit"]["loglikelihood"],
            "names": result["parameters"]["names"], "values": result["parameters"]["values"]}


if __name__ == "__main__":
    tasks = json.loads(open(sys.argv[1]).read())
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fit, tasks, chunksize=4))
    out = {"versions": {"pybmds": version("pybmds"), "python": sys.version.split()[0]},
           "results": results}
    open(sys.argv[2], "w").write(json.dumps(out))
"""
# The six models that pybmds fits as BMDS does, with their parameters in the chapter's
# names, which pybmds uses too.
PARAMETERS = {
    "linear": ("g", "b1"),
    "polynomial_2": ("g", "b1", "b2"),
    "power": ("g", "v", "n"),
    "hill": ("g", "v", "k", "n"),
    "exponential_3": ("a", "b", "d"),
    "exponential_5": ("a", "b", "c", "d"),
}
PYBMDS_MODELS = tuple(PARAMETERS)


def run_pybmds(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "fits.py").write_text(PYBMDS)
        (root / "tasks.json").write_text(json.dumps(tasks))
        interpreter = os.environ.get("BMDS_PYTHON", "python")
        sys.stdout.flush()
        command = [interpreter, "-I", str(root / "fits.py")]
        # pybmds prints a line for each fit whose optimizer it cannot use.
        subprocess.run(
            command + [str(root / "tasks.json"), str(root / "out.json")],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        return json.loads((root / "out.json").read_text())


def bounds_of(model: str, doses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The bounds of the six models as the potency chapter documents them."""
    inf, top = math.inf, float(np.max(doses))
    rate = 100 / top
    table = {
        "linear": [(-inf, inf)] * 2,
        "polynomial_2": [(-inf, inf)] * 3,
        "power": [(-inf, inf), (-inf, inf), (1, 18)],
        "hill": [(-inf, inf), (-inf, inf), (0, 5 * top), (1, 18)],
        "exponential_3": [(0, inf), (-rate, rate), (1, 18)],
        "exponential_5": [(0, inf), (0, rate), (0, 1000), (1, 18)],
    }
    pairs = table[model]
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])


def curve_genes(cube: Cube, result: DoseResponseResult) -> list[str]:
    """The AhR targets that the central hepatocytes test, and genes drawn at random
    from those that pass their gate, CURVE_GENES in all."""
    gate = result.table("Central Hepatocytes", "gate")
    tested = gate["feature_id"].tolist()
    ahr = [f for f in feature_of(cube).values() if f in tested]
    passing = [
        f for f, p in zip(tested, np.asarray(gate["passes_gate"])) if p and f not in ahr
    ]
    rng = np.random.default_rng(SEED)
    drawn = rng.choice(passing, CURVE_GENES - len(ahr), replace=False).tolist()
    return ahr + sorted(drawn)


def compare_pybmds(cube: Cube, result: DoseResponseResult, rows: Rows) -> None:
    """Each model's maximum on the genes' values, rising and falling in pybmds."""
    group = "Central Hepatocytes"
    genes = curve_genes(cube, result)
    curves = dose_response(cube, design_of(cube), dose=AXIS, models="epa", groups=group)
    fits = curves.curve_fits(group)
    fit = curves.fit(group)
    ids = fit.features["feature_id"].tolist()
    doses = np.asarray(fit.samples["dose"], dtype=float)
    values = np.asarray(fit.log2_cpm)
    tasks = [
        {
            "key": f"{gene}|{model}|{increasing}",
            "model": model,
            "doses": doses.tolist(),
            "values": values[:, ids.index(gene)].tolist(),
            "increasing": increasing,
        }
        for gene in genes
        for model in PYBMDS_MODELS
        for increasing in (True, False)
    ]
    theirs = {r["key"]: r for r in run_pybmds(tasks)["results"]}
    require(fits.log_likelihood.shape[0] == len(ids), "a curve per gene of the fit")
    n, largest, lower, beyond, failed = 0, -math.inf, 0, 0, 0
    for gene in genes:
        g = ids.index(gene)
        for model in PYBMDS_MODELS:
            m = list(fits.models).index(model)
            # pybmds reports a fit that did not complete with no log-likelihood, or
            # -9999.
            found = {
                rising: theirs[f"{gene}|{model}|{rising}"]
                for rising in (True, False)
                if (theirs[f"{gene}|{model}|{rising}"]["log_likelihood"] or -1e4) > -9e3
            }
            if not found:
                failed += 1
                continue
            rising = max(found, key=lambda d: found[d]["log_likelihood"])
            best = found[rising]
            gap = math.expm1(
                2 * (best["log_likelihood"] - fits.log_likelihood[g, m]) / doses.size
            )
            # pybmds's exponential 3 has b >= 0 and its direction as a setting.
            reference = dict(zip(best["names"], best["values"]))
            theta = np.array(
                [
                    reference[name]
                    * (
                        -1.0
                        if name == "b" and model == "exponential_3" and not rising
                        else 1.0
                    )
                    for name in PARAMETERS[model]
                ]
            )
            low, high = bounds_of(model, doses)
            if gap < -LIKELIHOOD:
                lower += 1
            elif gap > LIKELIHOOD and not (
                np.all(theta >= low) and np.all(theta <= high)
            ):
                beyond += 1
            else:
                largest = max(largest, gap)
                n += 1
    rows.bounded(
        f"Each epa model's maximum under constant variance, {len(genes)} central "
        f"hepatocyte genes x {len(PYBMDS_MODELS)} models ({n} fits): not below pybmds's",
        "pybmds 25.2, normal, constant variance, rising and falling",
        max(largest, 0.0),
        LIKELIHOOD,
    )
    rows.deliberate(
        "pybmds's maximum below CytePool's; above it, beyond CytePool's bounds; no fit",
        "pybmds 25.2",
        f"{lower}; {beyond}; {failed}",
    )


# ---- DRomics' selection ----------------------------------------------------------------


def compare_dromics(cube: Cube, result: DoseResponseResult, rows: Rows) -> None:
    payload = r_profiles(cube) | {"min_cells": MIN_CELLS, "fdr": FDR}
    features = cube.features["feature_id"].tolist()
    index = {f: i for i, f in enumerate(features)}
    for group in result.groups:
        tested = result.table(group, "gate")["feature_id"].tolist()
        payload["cell_types"][group]["tested"] = [index[f] + 1 for f in tested]
    theirs = run_r(DROMICS, payload)
    found = []
    for group in result.groups:
        gate = result.table(group, "gate")
        passing = set(
            gate.filter(np.asarray(gate["passes_gate"]))["feature_id"].tolist()
        )
        tested = gate["feature_id"].tolist()
        picked = {
            method: {
                tested[i - 1]
                for i in np.atleast_1d(theirs["cell_types"][group][method]).astype(int)
            }
            for method in ("quadratic", "linear")
        }
        found.append(
            f"{group} {len(picked['quadratic']):,} ({len(picked['quadratic'] & passing):,}), "
            f"{len(picked['linear']):,} ({len(picked['linear'] & passing):,}) of "
            f"{len(passing):,}"
        )
    rows.information(
        "DRomics' quadratic and linear trend at 5% FDR on log2(CPM + 1): genes "
        "selected (of them passing the gate), of the gate's",
        "DRomics 2.6.3 itemselect",
        "; ".join(found),
    )


# ---- Gene sets and points of departure ---------------------------------------------------


def read_processes(path: Path, name: str) -> GeneSets:
    """GO's direct annotations of genes to biological processes, without NOT and
    protein complexes, one set per term by its id, as points_of_departure.py reads
    rat genes."""
    terms: dict[str, set[str]] = {}
    for line in gzip.open(path, "rt"):
        if line.startswith("!"):
            continue
        fields = line.rstrip("\n").split("\t")
        if (
            fields[8] != "P"
            or "NOT" in fields[3].split("|")
            or fields[11] == "protein_complex"
        ):
            continue
        terms.setdefault(fields[4], set()).add(fields[2])
    require(
        len(terms) > 10_000, f"{path.name} annotates genes to 10,000 processes or more"
    )
    return GeneSets(
        {term: sorted(genes) for term, genes in sorted(terms.items())},
        name=name,
        version="2026-08-05",
        licence="CC BY 4.0",
    )


def rule_set_points(cube: Cube, design: Design, sets: GeneSets) -> dict[str, Any]:
    """Each rule set's run and its points of departure under the six rules."""
    found = {}
    for rules in ("ntp_2018", "etap_2024"):
        result = dose_response(cube, design, dose=AXIS, rules=rules, rng=SEED)
        found[rules] = (
            result,
            points_of_departure(result, gene_sets=sets, id_column="symbol", rng=SEED),
        )
    return found


def value_text(summary: Any, row: int) -> str:
    status, value = summary["status"][row], summary["point_of_departure"][row]
    if not np.isfinite(value):
        return "none" if status == "no value" else status
    return f"{'< ' if status == 'below a tenth of the lowest dose' else ''}{value:.3g}"


def own_points(points: Any, rules: str) -> dict[str, tuple[str, float]]:
    """Each cell type's point of departure under its rule set's own rule."""
    summary = points.summary
    return {
        summary["group_id"][row]: (
            value_text(summary, row),
            float(summary["point_of_departure"][row]),
        )
        for row in range(len(summary))
        if summary["rule"][row] == rules
    }


def compare_points(found: dict[str, Any], rows: Rows) -> None:
    for rules, (result, points) in found.items():
        summary = points.summary
        for group in result.groups:
            chosen = [r for r in range(len(summary)) if summary["group_id"][r] == group]
            entered = summary["n_genes_entered"][chosen[0]]
            values = ", ".join(
                f"{summary['rule'][r]} {value_text(summary, r)}" for r in chosen
            )
            rows.information(
                f"rules='{rules}', {group}: genes entered; each rule's point of departure (ug/kg)",
                "mouse GO biological processes, 2026-08-05",
                f"{entered:.0f}; {values}",
            )
        own = own_points(points, rules)
        finite = {g: v for g, (_, v) in own.items() if np.isfinite(v)}
        lowest = min(finite, key=finite.get) if finite else "none"
        below = sum(v < LESION_DOSES["lipid accumulation"] for v in finite.values())
        rows.information(
            f"rules='{rules}': the cell type of the lowest point of departure; central and "
            "portal hepatocytes; cell types below 0.3 ug/kg, the lowest dose of lipid "
            "accumulation",
            "Nault et al. 2023: lesions start periportally; 900 against 734 genes changed",
            f"{lowest}; {own['Central Hepatocytes'][0]} and {own['Portal Hepatocytes'][0]}; "
            f"{below} of {len(own)}",
        )


# ---- All cell types pooled against bulk RNA of the same livers ---------------------------

# GSE203302: each liver's GEO sample and dose in ug/kg, from GEO's series matrix of
# 2026-11-30; its counts are in GSMnnnnnnn_P161_Lnn ReadsPerGene.out.tab.gz.
BULK_LIVERS = {
    "L01": ("GSM6166189", 0.0),
    "L02": ("GSM6166190", 0.0),
    "L03": ("GSM6166191", 0.0),
    "L07": ("GSM6166192", 0.03),
    "L08": ("GSM6166193", 0.03),
    "L11": ("GSM6166194", 0.1),
    "L12": ("GSM6166195", 0.1),
    "L13": ("GSM6166196", 0.3),
    "L15": ("GSM6166197", 0.3),
    "L16": ("GSM6166198", 1.0),
    "L17": ("GSM6166199", 1.0),
    "L18": ("GSM6166200", 1.0),
    "L19": ("GSM6166201", 3.0),
    "L20": ("GSM6166202", 3.0),
    "L21": ("GSM6166203", 3.0),
    "L22": ("GSM6166204", 10.0),
    "L24": ("GSM6166205", 10.0),
    "L25": ("GSM6166206", 30.0),
    "L27": ("GSM6166207", 30.0),
    "L28": ("GSM6166208", 0.0),
    "L29": ("GSM6166209", 0.0),
    "L34": ("GSM6166210", 0.03),
    "L35": ("GSM6166211", 0.03),
    "L36": ("GSM6166212", 0.03),
    "L37": ("GSM6166213", 0.1),
    "L38": ("GSM6166214", 0.1),
    "L39": ("GSM6166215", 0.1),
    "L40": ("GSM6166216", 0.3),
    "L41": ("GSM6166217", 0.3),
    "L42": ("GSM6166218", 0.3),
    "L43": ("GSM6166219", 1.0),
    "L44": ("GSM6166220", 1.0),
    "L47": ("GSM6166221", 3.0),
    "L48": ("GSM6166222", 3.0),
    "L49": ("GSM6166223", 10.0),
    "L50": ("GSM6166224", 10.0),
    "L51": ("GSM6166225", 10.0),
    "L52": ("GSM6166226", 30.0),
    "L53": ("GSM6166227", 30.0),
    "L54": ("GSM6166228", 30.0),
}
STAR_SUMMARY = ("N_unmapped", "N_multimapping", "N_noFeature", "N_ambiguous")
BULK_GENES = 55_359


def read_bulk(directory: Path, symbols: dict[str, str]) -> Cube:
    """The bulk livers of GSE203302: STAR's unstranded counts per gene (the column
    whose N_noFeature is smallest, as for an unstranded library), with the symbols that
    GSE184506's features give the same Ensembl ids (symbols); an id they lack keeps
    itself."""
    columns, ids = [], None
    with tarfile.open(directory / "GSE203302_RAW.tar") as archive:
        expected = {
            f"{a}_P161_{liver}ReadsPerGene.out.tab.gz"
            for liver, (a, _) in BULK_LIVERS.items()
        }
        require(
            set(archive.getnames()) == expected, "the bulk tar holds a file per liver"
        )
        for liver, (accession, _) in BULK_LIVERS.items():
            lines = member_text(
                archive, f"{accession}_P161_{liver}ReadsPerGene.out.tab.gz"
            ).splitlines()
            fields = [line.split("\t") for line in lines]
            require(
                [f[0] for f in fields[:4]] == list(STAR_SUMMARY),
                "STAR's 4 summary rows lead",
            )
            no_feature = [int(v) for v in fields[2][1:]]
            require(
                no_feature.index(min(no_feature)) == 0,
                f"{liver}'s library is unstranded",
            )
            genes = [f[0] for f in fields[4:]]
            if ids is None:
                ids = genes
            require(
                genes == ids and len(ids) == BULK_GENES,
                f"{liver} lists the {BULK_GENES:,} genes",
            )
            columns.append([int(f[1]) for f in fields[4:]])
    assert ids is not None
    return from_bulk(
        np.array(columns, dtype=np.int64),
        samples={
            "sample_id": list(BULK_LIVERS),
            "dose": [d for _, d in BULK_LIVERS.values()],
            "geo_accession": [a for a, _ in BULK_LIVERS.values()],
        },
        features={"feature_id": ids, "symbol": [symbols.get(i, i) for i in ids]},
    )


def compare_bulk(cube: Cube, bulk: Cube, sets: GeneSets, rows: Rows) -> None:
    shared = [liver for liver in LIVERS if liver in BULK_LIVERS]
    same = sum(LIVERS[liver][1] == BULK_LIVERS[liver][1] for liver in shared)
    rows.identical(
        f"Livers of both series, by liver id: {len(shared)}, each with one dose",
        "GEO's records of GSE184506 and GSE203302",
        len(shared) - same,
        len(shared),
    )
    pooled = cube.regroup({"Liver": list(CELL_TYPES)})
    both_doses = sorted(set(dose for _, dose in BULK_LIVERS.values()))
    nuclei_ids = [
        s
        for s, d in zip(pooled.samples["sample_id"].tolist(), pooled.samples["dose"])
        if d in both_doses
    ]
    for label, nuclei, bulk_part in (
        (
            f"the vehicle and the 7 shared doses, {len(nuclei_ids)} mice against 40",
            pooled.select(samples=nuclei_ids),
            bulk,
        ),
        (
            f"the {len(shared)} shared livers",
            pooled.select(samples=shared),
            bulk.select(samples=shared),
        ),
    ):
        values = []
        for rules in ("ntp_2018", "etap_2024"):
            points = []
            for part in (nuclei, bulk_part):
                result = dose_response(
                    part, design_of(part), dose=AXIS, rules=rules, rng=SEED
                )
                pods = points_of_departure(
                    result,
                    gene_sets=sets,
                    id_column="symbol",
                    rules=rules,
                    n_random_collections=0,
                )
                text, value = own_points(pods, rules)[part.groups["group_id"][0]]
                # Without a value, the rule set's status says why.
                status = str(result.summary["rule_set_status"][0])
                points.append((text if np.isfinite(value) else status, value))
            if all(np.isfinite(value) for _, value in points):
                ratio = math.log10(points[0][1] / points[1][1])
                values.append(
                    f"{rules} {points[0][0]} and {points[1][0]} ug/kg, log10 ratio "
                    f"{ratio:+.2f}"
                )
            else:
                values.append(f"{rules} nuclei: {points[0][0]}; bulk: {points[1][0]}")
        rows.information(
            f"All cell types pooled per mouse against bulk RNA, {label}: each rule set's "
            "point of departure",
            "GSE203302 (Orlowska et al. 2022)",
            "; ".join(values),
        )
    changes = []
    for part in (pooled.select(samples=shared), bulk.select(samples=shared)):
        tests = dose_response(part, design_of(part), dose=AXIS)
        changes.append(top_dose_changes(tests, part.groups["group_id"][0]))
    genes = sorted(set(changes[0]) & set(changes[1]))
    r = np.corrcoef([changes[0][g] for g in genes], [changes[1][g] for g in genes])[
        0, 1
    ]
    rows.information(
        f"Pearson correlation of the log2 fold changes at 30 ug/kg, {len(shared)} shared "
        "livers",
        "Nault et al. 2023's comparison of the two series",
        f"r = {r:.2f} over {len(genes):,} genes tested in both",
    )


# ---- A series in which nothing responds: GSE335985 ------------------------------------

# Each library's iPSC line and dose of acetaminophen in uM, from GEO's series matrix of
# 2026-11-30 ("NT", not treated, is the vehicle); its files are
# <library>.scRNA.filtered.{barcodes,features,matrix}.
ORGANOIDS = {
    "GSM9824722_1-NT": ("WT83 c6", 0.0),
    "GSM9824723_2-25": ("WT83 c6", 25.0),
    "GSM9824724_3-50": ("WT83 c6", 50.0),
    "GSM9824725_4-100": ("WT83 c6", 100.0),
    "GSM9824726_5-NT": ("TD55", 0.0),
    "GSM9824727_6-25": ("TD55", 25.0),
    "GSM9824728_7-50": ("TD55", 50.0),
    "GSM9824729_8-100": ("TD55", 100.0),
}
ORGANOID_GENES = 40_429
ORGANOID_AXIS = DoseAxis("dose", unit="uM", metric="nominal")


def read_organoids(directory: Path) -> Cube:
    """The nuclei of each library pooled into one profile, keyed by Ensembl id with
    symbols: GEO holds no cell types of this series."""
    blocks, labels, genes = [], [], None
    with tarfile.open(directory / "GSE335985_RAW.tar") as archive:
        expected = {
            f"{name}.scRNA.filtered.{part}" for name in ORGANOIDS for part in TENX_FILES
        }
        require(
            set(archive.getnames()) == expected,
            "the organoid tar holds 3 files per library",
        )
        for library in ORGANOIDS:
            features, barcodes, counts = read_tenx(
                archive, f"{library}.scRNA.filtered.", ORGANOID_GENES
            )
            if genes is None:
                genes = features
            require(features == genes, f"{library} lists the other libraries' genes")
            blocks.append(counts)
            labels += [library] * len(barcodes)
    assert genes is not None
    return from_cells(
        scipy.sparse.vstack(blocks, format="csr"),
        sample_labels=labels,
        group_labels=["Organoid nuclei"] * len(labels),
        samples={
            "sample_id": list(ORGANOIDS),
            "line": [line for line, _ in ORGANOIDS.values()],
            "dose": [dose for _, dose in ORGANOIDS.values()],
        },
        features={"feature_id": [g[0] for g in genes], "symbol": [g[1] for g in genes]},
        layers=["counts", "detected"],
    )


def compare_organoids(organoids: Cube, sets: GeneSets, rows: Rows) -> None:
    group = "Organoid nuclei"
    design = Design(organoids.samples, "~ line")
    result = dose_response(
        organoids,
        design,
        dose=ORGANOID_AXIS,
        models="epa",
        variance="weighted",
        bmr=BenchmarkResponse.sd(1.349),
    )
    points = points_of_departure(result, gene_sets=sets, id_column="symbol", rng=SEED)
    summary = points.summary
    by_rule = {summary["rule"][r]: r for r in range(len(summary))}
    gate = result.table(group, "gate")
    passing = int(np.sum(gate["passes_gate"]))
    no_value = [
        summary["status"][by_rule[rule]] == "no value"
        for rule in ("ntp_2018", "etap_2024")
    ]
    rows.holds(
        f"GSE335985, the organoids' pooled nuclei under ~ line: no gene-set point of "
        f"departure under NTP's or ETAP's rule ({passing} of {len(gate):,} genes pass "
        f"the gate, {summary['n_genes_entered'][0]:.0f} enter)",
        "Trovo et al. 2026: no change in expression",
        "; ".join(
            f"{rule} {value_text(summary, by_rule[rule])}"
            for rule in ("ntp_2018", "etap_2024")
        ),
        all(no_value),
    )
    rows.information(
        "GSE335985: the other rules' points of departure (uM)",
        "Trovo et al. 2026",
        "; ".join(
            f"{rule} {value_text(summary, r)}"
            for rule, r in by_rule.items()
            if rule not in ("ntp_2018", "etap_2024")
        ),
    )
    # NTP's rule set, whose Williams test and 1.5-fold change take no covariate, on ~ 1.
    ntp = dose_response(
        organoids,
        Design(organoids.samples, "~ 1"),
        dose=ORGANOID_AXIS,
        rules="ntp_2018",
        rng=SEED,
    )
    ntp_points = points_of_departure(ntp, gene_sets=sets, id_column="symbol", rng=SEED)
    table = ntp.summary
    rows.information(
        "GSE335985 under rules='ntp_2018' on ~ 1 (the line not modelled): genes passing "
        "the ANOVA test, the prefilter and accepted; NTP's point of departure",
        "BMDExpress's prefilter as NTP runs it",
        ", ".join(
            f"{x:.0f}" if np.isfinite(x) else "not run"
            for x in (
                table["n_genes_passing_anova"][0],
                table["n_genes_passing_prefilter"][0],
                table["n_genes_accepted"][0],
            )
        )
        + f"; {own_points(ntp_points, 'ntp_2018')[group][0]}",
    )


# ---- Fixtures, the machine and main ------------------------------------------------------


def fixture_cube(cube: Cube, result: DoseResponseResult) -> Cube:
    """The AhR targets and FIXTURE_GENES genes drawn at random from those that the
    central hepatocytes test, in every cell type and mouse."""
    tested = result.table("Central Hepatocytes", "spline")["feature_id"].tolist()
    ahr = set(feature_of(cube).values())
    rng = np.random.default_rng(SEED)
    drawn = rng.choice(sorted(set(tested) - ahr), FIXTURE_GENES, replace=False)
    chosen = set(drawn.tolist()) | ahr
    ids = cube.features["feature_id"].tolist()
    return cube.select(features=[i for i, f in enumerate(ids) if f in chosen])


def write_fixtures(cube: Cube, limma: dict[str, Any], speckle: dict[str, Any]) -> None:
    """The fixture's counts, nuclei and tables, and limma's and speckle's results."""
    arrays = {
        "counts": np.asarray(cube.layer("counts")),
        "detected": np.asarray(cube.layer("detected")),
        "n_cells": np.asarray(cube.n_cells),
    }
    for axis, table in (
        ("sample", cube.samples),
        ("group", cube.groups),
        ("feature", cube.features),
    ):
        # Text as unicode arrays, which numpy reads back without pickle.
        arrays |= {
            f"{axis} {name}": np.asarray(values).astype(str)
            if np.asarray(values).dtype == object
            else np.asarray(values)
            for name, values in table.to_dict().items()
        }
    FIXTURE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FIXTURE / "profiles.npz", **arrays)
    (FIXTURE / "limma.json").write_text(json.dumps(limma))
    (FIXTURE / "speckle.json").write_text(json.dumps(speckle))
    print(f"wrote profiles.npz, limma.json and speckle.json to {FIXTURE}")


def peak_memory() -> float:
    """The largest resident memory of this process so far, in MiB; NaN off Linux."""
    if sys.platform != "linux":
        return math.nan
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def machine() -> str:
    """The CPU, logical CPUs, memory, operating system, numba threads and date."""
    cpu = platform.processor() or platform.machine()
    try:
        info = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next(line.split(":")[1].strip() for line in info if "model name" in line)
    except (OSError, StopIteration):
        pass
    gib = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return (
        f"{cpu}, {os.cpu_count()} logical CPUs, {gib:.0f} GiB; {platform.platform()}; "
        f"{numba.get_num_threads()} numba threads; {datetime.date.today()}"
    )


def data_directory(given: Path | None) -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    directory = Path(
        given
        or os.environ.get("GSE184506_DATA")
        or cache / "cytepool-validation" / "GSE184506"
    ).expanduser()
    if directory.resolve().is_relative_to(FIXTURE.parents[2]):
        sys.exit(f"{directory} is in the repository; keep the data outside it")
    return directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, help="the directory of the downloads")
    parser.add_argument(
        "--write-fixtures", action="store_true", help="write test fixtures"
    )
    arguments = parser.parse_args()
    directory = data_directory(arguments.data)
    seconds: dict[str, float] = {}

    def timed(step: str, function: Any, *args: Any) -> Any:
        clock = time.perf_counter()
        value = function(*args)
        seconds[step] = time.perf_counter() - clock
        return value

    timed("downloading and checking the files", fetch, directory)
    nuclei = timed(
        "reading the nuclei and joining them to their livers", read_nuclei, directory
    )
    cube = timed("from_cells, pooling the nuclei", make_cube, nuclei)
    require(
        cube.fingerprint() == CUBE_FINGERPRINT,
        f"the cube is nault2022_liver of docs/datasets.py, {CUBE_FINGERPRINT}",
    )
    rows = Rows()
    counts, detected = pooling_differences(cube, nuclei)
    print(
        f"{nuclei.counts.shape[0]:,} nuclei x {nuclei.counts.shape[1]:,} genes, {nuclei.counts.nnz:,} stored; {nuclei.equal_totals:,} with the metadata's totals"
    )
    print(f"counts, from {directory}; {cube}")
    rows.identical(
        f"from_cells: counts and detecting nuclei of {cube.n_samples} mice x "
        f"{cube.n_groups} cell types x {cube.n_features:,} genes, as sums of nuclei",
        f"scipy {scipy.__version__}",
        counts + detected,
        2 * cube.n_samples * cube.n_groups * cube.n_features,
    )
    del nuclei
    loading = peak_memory()
    design = design_of(cube)
    clock = time.perf_counter()
    result = dose_response(cube, design, dose=AXIS)
    seconds["dose_response, default tests, 11 cell types"] = time.perf_counter() - clock
    print(result)
    cases = {"full": (cube, result)}
    if arguments.write_fixtures:
        small = fixture_cube(cube, result)
        cases["fixture"] = (small, dose_response(small, design_of(small), dose=AXIS))
    limma = timed("R, limma and edgeR", limma_tests, cases)
    print("Reference: " + ", ".join(f"{k} {v}" for k, v in limma["versions"].items()))
    for label, (case_cube, case_result) in cases.items():
        prefix = "" if label == "full" else f"{label}, "
        compare_tests(prefix, case_cube, case_result, limma["cases"][label], rows)
    merged, tables = timed("propeller, 3 offsets", composition, cube)
    speckle = timed("R, speckle", speckle_slopes, merged)
    compare_composition(tables, speckle, rows)
    compare_ahr(cube, result, rows)
    mouse = read_processes(
        directory / "MOUSE-mod.gaf.gz", "GO biological processes, mouse"
    )
    found = timed(
        "rule sets and points of departure, 11 cell types",
        rule_set_points,
        cube,
        design,
        mouse,
    )
    compare_minimums(cube, found["etap_2024"][0], rows)
    timed("curves against pybmds", compare_pybmds, cube, result, rows)
    timed("DRomics", compare_dromics, cube, result, rows)
    compare_points(found, rows)
    symbols = dict(
        zip(cube.features["feature_id"].tolist(), cube.features["symbol"].tolist())
    )
    bulk = timed("reading GSE203302", read_bulk, directory, symbols)
    timed("pooled nuclei against bulk RNA", compare_bulk, cube, bulk, mouse, rows)
    organoids = timed("reading GSE335985", read_organoids, directory)
    human = read_processes(
        directory / "HUMAN-uniprot.gaf.gz", "GO biological processes, human"
    )
    timed("GSE335985", compare_organoids, organoids, human, rows)

    print(
        f"CytePool {cytepool_version}, Python {platform.python_version()}, numpy "
        f"{np.__version__}, numba {numba.__version__}, scipy {scipy.__version__}; "
        f"speckle {speckle['versions']['speckle']}"
    )
    print(f"Machine: {machine()}")
    rows.print()
    print("| step | seconds |\n| --- | --- |")
    for step, value in seconds.items():
        print(f"| {step} | {value:.1f} |")
    print(
        f"Peak memory, MiB: {loading:,.0f} after reading and pooling the nuclei; "
        f"{peak_memory():,.0f} in all"
    )
    if arguments.write_fixtures and rows.failed:
        print("not writing fixtures: some checks failed")
    elif arguments.write_fixtures:
        write_fixtures(cases["fixture"][0], limma["cases"]["fixture"], speckle)
    return 1 if rows.failed else 0


if __name__ == "__main__":
    sys.exit(main())
