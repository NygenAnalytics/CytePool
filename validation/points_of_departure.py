"""Check gene_set_benchmark_doses, points_of_departure and the permutation check of
points of departure against BMDExpress 2.30.520, DRomics 2.6.3, R and random gene sets
drawn whole.

Data:

- (A) The liver samples of DE-71 in GEO series GSE147072 (Gwinn et al. 2020,
  Toxicological Sciences 176, 343-354): TempO-Seq counts of the rat S1500+ probes, the
  vehicle x 3 and nine doses x 4 (mg/kg), as ``toxicology_rule_sets.py`` reads them
  (5.7 MB and 61 KB, SHA-256 checked). Gene sets: the biological processes of the Gene
  Ontology for rat, from the direct annotations of GO release 2026-08-05
  (``RAT-mod.gaf.gz``, CC BY 4.0, SHA-256 checked; qualifiers with NOT left out),
  each term's genes among the probes' genes; each probe maps to the rat symbol its
  name starts with, compared without case. NTP's own category analysis of DE-71's
  livers, the lowest median BMD of an active GO biological process, comes from NTP's
  data set of the study in CEBS (``BMDs_for_GO_BPs.xlsx``, 1.0 MB, SHA-256 checked),
  beside CytePool's on the same livers (information).
- (B) Dose series simulated by ``simulate_dose_series`` from seeds 20261301 and
  20261302: the vehicle and 8 half-log doses x 3 in two cell types of 600 genes, and
  the vehicle and 3 doses x 3 in one of 400 genes, 30% of the genes responsive, with
  symbols that two features share for 5% of the genes, and 300 gene sets: 30 of
  responsive genes of neighbouring true BMDs with flat genes, and 270 at random.
  Each runs on the gate's path (``models="epa"``, ``bmr`` 1.349 SD) and under each
  rule set.
- (C) Gene tables at the rules' edges: ties of the median BMD, BMDL, genes and
  coverage; a median below a tenth of the lowest dose, and one at that tenth; a median
  exactly 3-fold below the lowest dose; 3 of 60 and of 61 genes; 24 and 25 genes;
  groups of equal size and a ratio of exactly 1.66; two bumps, an isolated gene and
  tied BMDs for the first mode.

References, each a separate program that sees the BMDs, sets, doses and settings and
nothing that CytePool chose:

- BMDExpress 2.30.520 (``BMDEXPRESS``): its Williams prefilter of DE-71's probes, BMD
  analyses of the first 300 probes it keeps under NTP's and ETAP's settings (as
  ``toxicology_rule_sets.py`` sets them), and its defined category analysis of the GO
  sets with each document's gene filters, but for NTP's ``nFoldBelowLowestDose``,
  which removes the genes NTP keeps flagged.
- R (``RSCRIPT``) codes the selection of genes, the averaging of a gene's features,
  the roll-up, both documents' choices, the four rules on the distribution of BMDs and
  the study rule from the texts (NTP 2018, pp. 3 and 9; US EPA 2024, Sec. 3.4.5.4 and
  3.4.5.5; Reardon et al. 2023; Crizer et al. 2021; Costa et al. 2024); its ``bw.nrd0``,
  ``density`` and ``uniroot`` find the first mode; and it draws random collections
  whole, each set's measured genes by ``sample()``.
- DRomics 2.6.3 (``sensitivityplot``, ``BMDsummary = "median"``) gives the median BMD
  and the number of genes of each set.

Tiers: identical for gene sets, counts, statuses and the sets chosen; exact (1e-10)
for medians, rules and the bandwidth on the same numbers; close for BMDExpress's
medians, which it prints to 6 significant digits (5e-6 relative), and for the first
mode against R's root of the density's slope (1e-6); identical for the first mode's
bump, within one step of R's grid of 16,384 points, and for the genes of its peak;
calibrated for the random collections against R's whole draws, within 4 Monte Carlo
standard errors, and for the permutation check of points of departure on null
series, within 4 standard errors of the share of null cell types with a value, a
bound below that share, so that a doubling of it would fail.

Requirements:
    Python 3.13 with numpy and numba, run from the repository root; access to
    ftp.ncbi.nlm.nih.gov and release.geneontology.org for the first run. BMDExpress
    2.30.520 (``BMDEXPRESS``) and R 4.4 with DRomics 2.6.3 and jsonlite (``RSCRIPT``).
    The data directory is --data, else POINTS_OF_DEPARTURE_DATA, else
    cytepool-validation/points_of_departure under XDG_CACHE_HOME or ~/.cache; it must
    be outside the repository.

Usage:
    PYTHONPATH=. python validation/points_of_departure.py
    PYTHONPATH=. python validation/points_of_departure.py --write-fixtures
    PYTHONPATH=. python validation/points_of_departure.py --benchmark
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np

from cytepool.benchmark_responses import BenchmarkResponse
from cytepool.cube import Cube
from cytepool.design import Design
from cytepool.dose_axes import DoseAxis
from cytepool.dose_responses import DoseResponseResult, dose_response
from cytepool.permutation_checks import permutation_check
from cytepool.simulated_dose_series import simulate_dose_series
from cytepool.stats._benchmark_dose_flags import FlagInputs, accepted_rows
from cytepool.stats._kernel_density import silverman_bandwidth
from cytepool.stats._points_of_departure import (
    choose_set,
    distribution_value,
    first_mode,
    random_collections,
)
from cytepool.table import Table
from cytepool.transcriptomic_points_of_departure import (
    PointsOfDeparture,
    gene_set_benchmark_doses,
    points_of_departure,
)

SERIES = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE147nnn/GSE147072/"
GO_RELEASE = "https://release.geneontology.org/2026-08-05/annotations/gaf/"
# NTP's category analyses of GSE147072 in CEBS (doi:10.22427/NTP-DATA-002-00058-0002-0000-7),
# which Gwinn et al. 2020 name as holding "all active GO BPs and BMDs".
CEBS = "https://cebs.niehs.nih.gov/cebs/get_file/accno/14731_19746/file/"
FILES = {  # URL: bytes and SHA-256, as downloaded on 2026-11-21 (GEO), 2026-11-23 (GO),
    # 2026-11-30 (CEBS)
    CEBS + "BMDs_for_GO_BPs.xlsx": (
        1_014_652,
        "03478a19425f8c6eef308a66eae367249b00f2ce6619189654507ea30a1817a0",
    ),
    SERIES + "suppl/GSE147072_SRA_20_Chemical_matrix.txt.gz": (
        5_728_043,
        "9da191f15dd7f56e88345c0a1ccbc3dfb7a9c0fe6396d0d5b955f82b24def594",
    ),
    SERIES + "matrix/GSE147072_series_matrix.txt.gz": (
        60_807,
        "26f1d85c1fa9ed92c2a64c5f28b5f47d565ccc573112fc571269c24cf4b5b50f",
    ),
    GO_RELEASE + "RAT-mod.gaf.gz": (
        8_213_329,
        "c34076e471912d3e00b2fc6ae4959d51d23d2d31de7dab35fcaa38955c8fa612",
    ),
}
DE71 = ("DE-71", (0.0, 0.38, 0.75, 1.5, 3.0, 15.0, 50.0, 100.0, 200.0, 500.0))
N_PROBES = 2654
DOCUMENTS = ("ntp_2018", "etap_2024")
BMR_SD = {"ntp_2018": 1.0, "etap_2024": 1.349}
RULES = (
    "ntp_2018",
    "etap_2024",
    "5th_percentile",
    "25th_gene",
    "first_mode",
    "lowest_consistent_response_dose",
)
PERMUTATIONS = 10_000
SEED = 20261301
SUBSET = 300  # the prefiltered probes of DE-71 that BMDExpress models
KILL_TIME = 60  # seconds per BMDExpress fit
AXIS = DoseAxis("dose", unit="mg/kg", metric="administered")
EXACT, CLOSE, PRINTED = 1e-10, 1e-6, 5e-6
RANDOM_RUNS = 2000
FIXTURE_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "tests" / "data" / "points_of_departure"
)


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
            with urllib.request.urlopen(request, timeout=300) as response:
                with partial.open("wb") as file:
                    shutil.copyfileobj(response, file, 1 << 20)
            found = sha256(partial)
            if found == checksum:
                break
            partial.unlink()
        require(found == checksum, f"three downloads of {url} have SHA-256 {found}")
        partial.replace(path)


# ---- (A) GSE147072's DE-71 and GO's biological processes for rat ----------------------


@dataclass(frozen=True)
class Chemical:
    """DE-71's liver samples: ids, doses and counts (samples x probes)."""

    samples: list[str]
    doses: np.ndarray
    probes: list[str]
    counts: np.ndarray


def read_de71(directory: Path) -> Chemical:
    """DE-71's liver samples, joined to the counts by the code that ends each
    sample's title, never by position."""
    characteristics: list[list[str]] = []
    rows: dict[str, list[str]] = {}
    for line in gzip.open(directory / "GSE147072_series_matrix.txt.gz", "rt"):
        if not line.startswith("!Sample_"):
            continue
        key, *values = line.rstrip("\n").split("\t")
        values = [value.strip('"') for value in values]
        if key == "!Sample_characteristics_ch1":
            characteristics.append(values)
        else:
            rows.setdefault(key, values)
    samples = []
    for i, title in enumerate(rows["!Sample_title"]):
        fields = dict(c[i].split(": ", 1) for c in characteristics)
        if fields["chemical"] == DE71[0] and fields["tissue"] == "liver":
            samples.append((float(fields["dose(mg/kg)"]), title.split()[-1]))
    samples.sort()
    text = gzip.open(directory / "GSE147072_SRA_20_Chemical_matrix.txt.gz", "rt").read()
    table = [line.split("\t") for line in text.splitlines() if line.strip()]
    start = next(i for i, row in enumerate(table) if row[0] == "ID_REF")
    codes = table[start][1:]
    probes = [row[0] for row in table[start + 1 :]]
    require(len(probes) == N_PROBES, f"{N_PROBES} probes, got {len(probes)}")
    counts = np.array([[int(v) for v in row[1:]] for row in table[start + 1 :]])
    column = {code: j for j, code in enumerate(codes)}
    doses = np.array([dose for dose, _ in samples])
    observed = tuple(int(np.sum(doses == level)) for level in DE71[1])
    require(observed == (3,) + (4,) * 9, f"DE-71's liver samples per dose {observed}")
    return Chemical(
        [code for _, code in samples],
        doses,
        probes,
        counts[:, [column[code] for _, code in samples]].T.astype(np.float64),
    )


def etap_values(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ETAP Sec. 3.4.5.2: probes whose mean count is at least 5 are kept, each sample's
    counts per million over them, then log2(CPM + 1)."""
    keep = counts.mean(axis=0) >= 5.0
    kept = counts[:, keep]
    return keep, np.log2(kept * 1e6 / kept.sum(axis=1, keepdims=True) + 1.0)


def stored(values: np.ndarray) -> np.ndarray:
    """The values as BMDExpress stores them, float32, in float64."""
    return values.astype(np.float32).astype(np.float64)


@dataclass(frozen=True)
class Annotation:
    """The probes' genes and GO's biological processes over them: each probe's rat
    symbol (None without one), the platform's genes, and each term's genes among
    them, in the order of the terms' ids."""

    symbol_of: dict[str, str | None]
    platform: list[str]
    sets: dict[str, list[str]]


def read_annotation(directory: Path, probes: list[str]) -> Annotation:
    """GO's direct annotations of rat genes to biological processes, without NOT,
    and each probe's symbol: the rat symbol its name starts with (the name before its
    last underscore), compared without case; a prefix that matches no symbol, or two,
    has none."""
    terms: dict[str, set[str]] = {}
    symbols: set[str] = set()
    for line in gzip.open(directory / "RAT-mod.gaf.gz", "rt"):
        if line.startswith("!"):
            continue
        fields = line.rstrip("\n").split("\t")
        # Biological processes, without NOT, of gene products other than complexes.
        if (
            fields[8] != "P"
            or "NOT" in fields[3].split("|")
            or fields[11] == "protein_complex"
        ):
            continue
        terms.setdefault(fields[4], set()).add(fields[2])
        symbols.add(fields[2])
    by_upper: dict[str, list[str]] = {}
    for symbol in symbols:
        by_upper.setdefault(symbol.upper(), []).append(symbol)
    symbol_of: dict[str, str | None] = {}
    for probe in probes:
        found = by_upper.get(probe.rsplit("_", 1)[0].upper(), [])
        symbol_of[probe] = found[0] if len(found) == 1 else None
    platform = sorted({s for s in symbol_of.values() if s is not None})
    on_platform = set(platform)
    sets = {}
    for term in sorted(terms):
        genes = sorted(terms[term] & on_platform)
        if genes:
            sets[term] = genes
    return Annotation(symbol_of, platform, sets)


# ---- R --------------------------------------------------------------------------------


def exact_text(value: float) -> str:
    """A number as R reads it back exactly: 17 significant digits, Inf or NA."""
    if math.isnan(value):
        return "NA"
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    return f"{value:.17g}"


def texts(values: Any) -> list[str]:
    return [exact_text(float(v)) for v in np.asarray(values, dtype=np.float64).ravel()]


def number(text: Any) -> float:
    """A number R wrote as text; NA and null as NaN."""
    if text is None or text == "NA":
        return math.nan
    return float(text)


def vector(values: Any) -> np.ndarray:
    if values is None:
        return np.zeros(0)
    if not isinstance(values, list):
        values = [values]
    return np.array([number(v) for v in values], dtype=np.float64)


def run_r(program: str, payload: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "input.json").write_text(json.dumps(payload))
        (root / "program.R").write_text(program)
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

    def identical(self, check: str, reference: str, same: int, total: int) -> None:
        passed = same == total and total > 0
        self.failed += not passed
        self.rows.append(
            (
                check,
                reference,
                f"{same:,} of {total:,} identical",
                "identical",
                "pass" if passed else "FAIL",
            )
        )

    def calibrated(
        self, check: str, reference: str, z: float, text: str, bound: float = 4.0
    ) -> None:
        passed = bool(abs(z) <= bound)
        self.failed += not passed
        self.rows.append(
            (
                check,
                reference,
                f"{text}, z = {z:.2f}",
                f"|z| <= {bound:g}",
                "pass" if passed else "FAIL",
            )
        )

    def above(self, check: str, reference: str, value: float, bound: float) -> None:
        passed = bool(value > bound)
        self.failed += not passed
        self.rows.append(
            (
                check,
                reference,
                f"{value:.3f}",
                f"> {bound:.3f}",
                "pass" if passed else "FAIL",
            )
        )

    def information(self, check: str, reference: str, value: str) -> None:
        self.rows.append((check, reference, value, "n/a", "info"))


def relative(ours: Any, theirs: Any) -> float:
    """The largest relative difference, infinite where finiteness or NaNs differ."""
    a = np.asarray(ours, dtype=np.float64).ravel()
    b = np.asarray(theirs, dtype=np.float64).ravel()
    if a.shape != b.shape or not np.array_equal(np.isfinite(a), np.isfinite(b)):
        return math.inf
    if not np.array_equal(a[~np.isfinite(a)], b[~np.isfinite(b)], equal_nan=True):
        return math.inf
    held = np.isfinite(b)
    if not held.any():
        return 0.0
    scale = np.maximum(np.abs(b[held]), np.finfo(float).tiny)
    return float(np.max(np.abs(a[held] - b[held]) / scale))


# ---- BMDExpress 2.30.520 from its command line ---------------------------------------

BMDEXPRESS_MODELS = [
    {"@type": "hill"},
    {"@type": "power"},
    {"@type": "poly", "degree": 1},
    {"@type": "poly", "degree": 2},
    {"@type": "exp", "expModel": 2},
    {"@type": "exp", "expModel": 3},
    {"@type": "exp", "expModel": 4},
    {"@type": "exp", "expModel": 5},
]
# Each document's model choice and the gene filters of its category analysis, as
# toxicology_rule_sets.py sets them, without NTP's nFoldBelowLowestDose, which removes
# the genes NTP keeps flagged.
BMDEXPRESS_RULES = {
    "etap_2024": (
        {
            "bestPolyTest": 2,
            "pValueCutoff": 0.05,
            "flagHillWithKParameter": True,
            "kParameterValue": 3,
            "bestModelSelectionWithFlaggedHill": 2,
            "modifyFlaggedHillWithFractionMinBMD": 0.5,
        },
        {
            "removeBMDGreaterHighDose": True,
            "bmdPValueCutoff": 0.1,
            "bmdBMDLRatioMin": 20.0,
        },
    ),
    "ntp_2018": (
        {
            "bestPolyTest": 2,
            "pValueCutoff": 0.05,
            "flagHillWithKParameter": False,
            "kParameterValue": 1,
            "bestModelSelectionWithFlaggedHill": 1,
            "modifyFlaggedHillWithFractionMinBMD": 0.5,
        },
        {
            "removeBMDGreaterHighDose": True,
            "bmdPValueCutoff": 0.1,
            "bmduBMDLRatioMin": 40.0,
        },
    ),
}


def bmdexpress_text(
    samples: list[str], doses: np.ndarray, probes: list[str], values: np.ndarray
) -> str:
    """BMDExpress's expression file: samples, doses, then one row per probe of the
    values as float32, the precision BMDExpress stores them in."""
    lines = [
        "Samples\t" + "\t".join(samples),
        "Probe set\t" + "\t".join(f"{d:g}" for d in doses),
    ]
    for j, probe in enumerate(probes):
        lines.append(probe + "\t" + "\t".join(str(np.float32(v)) for v in values[:, j]))
    return "\n".join(lines) + "\n"


def export_rows(path: Path) -> list[dict[str, str]]:
    """The rows of one of BMDExpress's tab-separated exports."""
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    start = next(i for i, line in enumerate(lines) if line.startswith("Analysis\t"))
    header = lines[start].split("\t")
    return [
        dict(zip(header, line.split("\t"), strict=False)) for line in lines[start + 1 :]
    ]


def bmdexpress_number(text: str | None) -> float:
    """BMDExpress's number; NaN for a blank, "NaN" and its failed fit's -9999."""
    try:
        value = float(text)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan
    return math.nan if value == -9999.0 else value


def analyze(command: str, root: Path, config: dict[str, Any], name: str) -> float:
    """One run of ``analyze``, stopping with its log's end when it fails."""
    path = root / f"{name}.json"
    path.write_text(json.dumps(config))
    log = root / f"{name}.log"
    start = time.perf_counter()
    with log.open("w") as out:
        done = subprocess.run(
            [command, "analyze", "--config-file", str(path)],
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    text = log.read_text()
    if done.returncode != 0 or "Exception in thread" in text or "Error:" in text:
        sys.exit("BMDExpress's analyze failed:\n" + "\n".join(text.splitlines()[-30:]))
    return time.perf_counter() - start


def export(command: str, bm2: Path, group: str, path: Path) -> list[dict[str, str]]:
    subprocess.run(
        [command, "export", "--analysis-group", group, "--input-bm2", str(bm2)]
        + ["--output-file-name", str(path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return export_rows(path)


@dataclass(frozen=True)
class Gse147072:
    """DE-71's values by ETAP's text, its probes' genes and GO's sets, and what
    BMDExpress found: the probes its prefilter keeps that it modelled, its BMD export
    and its category exports, by document."""

    chemical: Chemical
    probes: list[str]
    values: np.ndarray
    annotation: Annotation
    subset: list[str]
    bmd: dict[str, dict[str, dict[str, str]]]
    categories: dict[str, list[dict[str, str]]]
    seconds: float
    version: str


def run_bmdexpress(chemical: Chemical, annotation: Annotation) -> Gse147072:
    """BMDExpress's Williams prefilter of DE-71's probes (p below 0.05, 1.5-fold,
    10,000 permutations), then its BMD analyses of the first ``SUBSET`` probes it
    keeps under each document's settings, and its defined category analysis of the
    GO sets under each document's gene filters."""
    command = os.environ.get("BMDEXPRESS", "bmdexpress2-cmd")
    threads = os.cpu_count() or 2
    keep, values = etap_values(chemical.counts)
    probes = [p for p, k in zip(chemical.probes, keep, strict=True) if k]
    values = stored(values)
    codes = {gene: 300000 + i for i, gene in enumerate(annotation.platform)}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("base", "work"):
            (root / name).mkdir()
        (root / "de71.txt").write_text(
            bmdexpress_text(chemical.samples, chemical.doses, probes, values)
        )
        common = {"filterOutControlGenes": False, "numberOfThreads": threads}
        first = {
            "bm2FileName": str(root / "prefilter.bm2"),
            "overwrite": True,
            "basePath": str(root / "base"),
            "expressionDataConfigs": [
                {
                    "inputFileName": str(root / "de71.txt"),
                    "outputName": "de71",
                    "logTransformation": "BASE2",
                    "platform": "generic",
                }
            ],
            "preFilterConfigs": [
                common
                | {
                    "@type": "williams",
                    "inputName": "de71",
                    "outputName": "de71_prefilter",
                    "numberOfPermutations": PERMUTATIONS,
                    "useMultipleTestingCorrection": False,
                    "pValueCutoff": 0.05,
                    "useFoldChange": True,
                    "foldChange": 1.5,
                }
            ],
        }
        seconds = analyze(command, root, first, "prefilter")
        kept = {
            row["Probe ID"]
            for row in export(
                command, root / "prefilter.bm2", "williams", root / "w.txt"
            )
            if row["Analysis"] == "de71_prefilter"
        }
        subset = [p for p in probes if p in kept][:SUBSET]
        require(len(subset) == SUBSET, f"{SUBSET} probes pass the prefilter")
        columns = [probes.index(p) for p in subset]
        (root / "subset.txt").write_text(
            bmdexpress_text(
                chemical.samples, chemical.doses, subset, values[:, columns]
            )
        )
        (root / "probes.txt").write_text(
            "Probe\tGene\n"
            + "".join(
                f"{p}\t{codes[g]}\n"
                for p, g in annotation.symbol_of.items()
                if g is not None
            )
        )
        (root / "categories.txt").write_text(
            "Category ID\tCategory Name\tComponent\n"
            + "".join(
                f"{term}\t{term}\t{codes[g]}\n"
                for term, genes in annotation.sets.items()
                for g in genes
            )
        )
        second: dict[str, Any] = {
            "bm2FileName": str(root / "bmds.bm2"),
            "overwrite": True,
            "basePath": str(root / "base"),
            "expressionDataConfigs": [
                {
                    "inputFileName": str(root / "subset.txt"),
                    "outputName": "subset",
                    "logTransformation": "BASE2",
                    "platform": "generic",
                }
            ],
            "bmdsConfigs": [],
            "categoryAnalysisConfigs": [],
        }
        for rule, (selection, filters) in BMDEXPRESS_RULES.items():
            second["bmdsConfigs"].append(
                {
                    "modelConfigs": BMDEXPRESS_MODELS,
                    "bmdsBestModelSelection": selection,
                    "bmdsInputConfig": {
                        "maxIterations": 250,
                        "confidenceLevel": 0.95,
                        "constantVariance": True,
                        "restrictPower": True,
                        "bmrFactor": BMR_SD[rule],
                    },
                    "inputCategory": "expression",
                    "inputName": "subset",
                    "outputName": rule,
                    "numberOfThreads": threads,
                    "killTime": KILL_TIME,
                    "tmpFolder": str(root / "work"),
                }
            )
            second["categoryAnalysisConfigs"].append(
                {
                    "@type": "defined",
                    "inputName": rule,
                    "outputName": f"{rule}_sets",
                    "removePromiscuousProbes": False,
                    "identifyConflictingProbeSets": False,
                    "correlationCutoffForConflictingProbeSets": 0.5,
                    "probeFilePath": str(root / "probes.txt"),
                    "categoryFilePath": str(root / "categories.txt"),
                    "deduplicateGeneSets": False,
                }
                | filters
            )
        seconds += analyze(command, root, second, "bmds")
        bmd_rows = export(command, root / "bmds.bm2", "bmd", root / "bmd.txt")
        category_rows = export(
            command, root / "bmds.bm2", "categorical", root / "categories_out.txt"
        )
        version = subprocess.run(
            [command, "--version"], capture_output=True, text=True, check=False
        )
    return Gse147072(
        chemical=chemical,
        probes=probes,
        values=values,
        annotation=annotation,
        subset=subset,
        bmd={
            rule: {r["Probe ID"]: r for r in bmd_rows if r["Analysis"] == rule}
            for rule in DOCUMENTS
        },
        categories={
            rule: [r for r in category_rows if r["Analysis"] == f"{rule}_sets"]
            for rule in DOCUMENTS
        },
        seconds=seconds,
        version=((version.stdout or version.stderr).strip().splitlines() or [""])[-1],
    )


# ---- (A) The comparisons with BMDExpress ---------------------------------------------

BMDEXPRESS = "BMDExpress 2.30.520"


def passed_probes(rows: list[dict[str, str]]) -> set[str]:
    """The probes of the genes that passed a category analysis's filters into some
    category: its "Probe IDs", genes split by ";" and a gene's probes by ","."""
    found: set[str] = set()
    for row in rows:
        for gene in row["Probe IDs"].split(";"):
            found.update(probe for probe in gene.split(",") if probe)
    return found


def best_values(
    data: Gse147072, rule: str, probes: list[str], column: str
) -> np.ndarray:
    rows = data.bmd[rule]
    return np.array([bmdexpress_number(rows[p][f"Best {column}"]) for p in probes])


def genes_of_probes(data: Gse147072, rule: str, probes: list[str]) -> Table:
    """The genes table of probes: their symbols and their best models' BMD, BMDL and
    BMDU in BMDExpress's export."""
    return Table(
        {
            "symbol": [data.annotation.symbol_of[p] for p in probes],
            "bmd": best_values(data, rule, probes, "BMD"),
            "bmdl": best_values(data, rule, probes, "BMDL"),
            "bmdu": best_values(data, rule, probes, "BMDU"),
        }
    )


def their_table(data: Gse147072, rule: str) -> dict[str, dict[str, Any]]:
    """BMDExpress's categories holding a gene that passed its filters: genes, the
    platform's genes, the percentage and the medians."""
    symbol_of_code = {300000 + i: g for i, g in enumerate(data.annotation.platform)}
    found = {}
    for row in data.categories[rule]:
        if int(row["Genes That Passed All Filters"]) == 0:
            continue
        found[row["GO/Pathway/Gene Set/Gene ID"]] = {
            "genes": {
                symbol_of_code[int(c)] for c in row["Entrez Gene IDs"].split(";") if c
            },
            "n": int(row["Genes That Passed All Filters"]),
            "m": int(row["All Genes (Platform)"]),
            "percent": float(row["Percentage"]),
            "medians": [
                bmdexpress_number(row[f"{name} Median"])
                for name in ("BMD", "BMDL", "BMDU")
            ],
        }
    return found


def compare_bmdexpress(data: Gse147072, rows: Rows) -> dict[str, Any]:
    """The documents' acceptance and the roll-up against BMDExpress's category
    analysis; returns, per document, the roll-up's inputs for R."""
    sets = data.annotation.sets
    for_r: dict[str, Any] = {}
    for rule in DOCUMENTS:
        label = f"DE-71, {rule}"
        theirs = their_table(data, rule)
        passed = passed_probes(data.categories[rule])
        # The documents' acceptance (dose_response's checks) on BMDExpress's values.
        probes = data.subset
        p_values = best_values(data, rule, probes, "fitPValue")
        nan = np.full(len(probes), np.nan)
        accepted = accepted_rows(
            rule,
            FlagInputs(
                bmd=best_values(data, rule, probes, "BMD"),
                bmdl=best_values(data, rule, probes, "BMDL"),
                bmdu=best_values(data, rule, probes, "BMDU"),
                bounds=True,
                lowest_dose=float(DE71[1][1]),
                top_dose=float(DE71[1][-1]),
                fit_p_value=p_values,
                residual_near_bmd=nan,
                residual_at_vehicle=nan,
                vehicle_sd_ratio=nan,
                constant_variance_p_value=nan,
            ),
        )
        in_sets = {g for genes in sets.values() for g in genes}
        annotated = [data.annotation.symbol_of[p] in in_sets for p in probes]
        ours_probes = {
            p for p, a, k in zip(probes, accepted, annotated, strict=True) if a and k
        }
        edge = {p for p, v in zip(probes, p_values, strict=True) if v == 0.1}
        differ = ours_probes ^ passed
        # Only the probes of a gene in a GO set can enter either program's sets; a
        # probe of BMDExpress outside them would be a difference.
        n_annotated = sum(annotated)
        rows.identical(
            f"{label}: probes accepted, of the {n_annotated} modelled probes whose gene "
            f"is in a GO set (deliberately apart: {len(differ & edge)} of fit p-value "
            "0.1, which BMDExpress keeps and the documents' p > 0.1 does not)",
            f"{BMDEXPRESS} category filters",
            n_annotated - len(differ - edge),
            n_annotated,
        )
        # The roll-up of the probes BMDExpress passed, by gene.
        ordered = sorted(passed)
        genes = genes_of_probes(data, rule, ordered)
        ours = gene_set_benchmark_doses(
            genes, sets, measured_genes=data.annotation.platform, id_column="symbol"
        )
        position = {name: i for i, name in enumerate(ours["gene_set"].tolist())}
        names = sorted(set(theirs) | set(position))
        same_genes = same_counts = 0
        same_percent = 0
        median_gap = 0.0
        for name in names:
            i, their = position.get(name), theirs.get(name)
            if i is None or their is None:
                continue
            same_genes += set(ours["genes"][i].split("; ")) == their["genes"]
            same_counts += (
                int(ours["n_genes"][i]) == their["n"]
                and int(ours["n_genes_measured"][i]) == their["m"]
            )
            # BMDExpress prints the percentage to 2 decimals, half to even.
            same_percent += (
                round(float(ours["percent_coverage"][i]), 2) == their["percent"]
            )
            ours_medians = [
                ours[c][i] for c in ("median_bmd", "median_bmdl", "median_bmdu")
            ]
            median_gap = max(median_gap, relative(ours_medians, their["medians"]))
        reference = f"{BMDEXPRESS} defined category analysis"
        rows.identical(
            f"{label}: the genes of each set", reference, same_genes, len(names)
        )
        rows.identical(
            f"{label}: genes and All Genes (Platform) of each set",
            reference,
            same_counts,
            len(names),
        )
        rows.identical(
            f"{label}: Percentage, to the 2 decimals BMDExpress prints",
            reference,
            same_percent,
            len(names),
        )
        rows.bounded(
            f"{label}: median BMD, BMDL and BMDU of each set",
            reference,
            median_gap,
            EXACT,
        )
        for_r[rule] = {
            "sets": [
                {"set": name, **their, "genes": sorted(their["genes"])}
                for name, their in theirs.items()
            ],
            "ours": ours,
        }
    return for_r


# ---- (B) Simulated dose series --------------------------------------------------------

NINE_DOSES = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
FOUR_DOSES = [0.0, 1.0, 10.0, 100.0]
PATHS = ("gate", "ntp_2018", "etap_2024")


@dataclass(frozen=True)
class Series:
    """A simulated series with symbols and its gene sets, named by symbol."""

    name: str
    cube: Cube
    sets: dict[str, list[str]]


def series() -> list[Series]:
    """The two series of (B): symbols S0000 onwards, which 5% of the genes share with
    another; 30 sets of 20 responsive genes of neighbouring true BMDs in the first cell
    type and 10 flat genes, and 270 sets of 10 to 60 genes at random."""
    found = []
    for k, (name, doses, cell_types, n_genes) in enumerate(
        (
            ("nine doses", NINE_DOSES, ["hepatocyte", "kupffer"], 600),
            ("four doses", FOUR_DOSES, ["hepatocyte"], 400),
        )
    ):
        cube, truth = simulate_dose_series(
            doses,
            replicates=3,
            cell_types=cell_types,
            cells=300.0,
            n_genes=n_genes,
            responsive=0.3,
            unit="mg/kg",
            rng=SEED + k,
        )
        rng = np.random.default_rng([SEED + k, 1])
        symbols = [f"S{i:04d}" for i in range(n_genes)]
        pairs = rng.choice(n_genes, size=2 * (n_genes // 40), replace=False)
        for a, b in pairs.reshape(-1, 2):
            symbols[b] = symbols[a]
        cube = cube.with_columns(features={"symbol": symbols})
        truth_table = truth.table(cell_types[0])
        bmd = np.asarray(truth_table["bmd_expression_sd"], dtype=np.float64)
        responsive = np.flatnonzero(np.isfinite(bmd))
        flat = np.flatnonzero(~np.isfinite(bmd))
        ordered = responsive[np.argsort(bmd[responsive], kind="stable")]
        sets: dict[str, list[str]] = {}
        for i in range(30):
            chunk = ordered[np.arange(i, i + 20) % ordered.size]
            members = [*chunk.tolist(), *rng.choice(flat, 10, replace=False).tolist()]
            sets[f"planted_{i:02d}"] = sorted({symbols[j] for j in members})
        for i in range(270):
            members = rng.choice(n_genes, int(rng.integers(10, 61)), replace=False)
            sets[f"random_{i:03d}"] = sorted({symbols[j] for j in members})
        found.append(Series(name, cube, sets))
    return found


def analysed(case: Series, path: str) -> DoseResponseResult:
    cube = case.cube
    design = Design(cube.samples, "~ 1")
    if path == "gate":
        return dose_response(
            cube,
            design,
            dose=AXIS,
            models="epa",
            bmr=BenchmarkResponse.sd(1.349),
            rng=SEED,
        )
    return dose_response(cube, design, dose=AXIS, rules=path, rng=SEED)


def cell_for_r(
    result: DoseResponseResult, group: str, points: PointsOfDeparture
) -> dict[str, Any]:
    """What R needs of an analysed cell type: each feature's symbol, BMD, BMDL and
    BMDU, with the gate's call and fit p-value (BMDS's test 4), or the rule set's
    acceptance; the doses, and the cube's symbols."""
    cube = result.cube
    assert cube is not None
    symbol = dict(
        zip(
            cube.features["feature_id"].tolist(),
            cube.features["symbol"].tolist(),
            strict=True,
        )
    )
    row = int(np.flatnonzero(points.summary["group_id"] == group)[0])
    cell: dict[str, Any] = {
        "group": group,
        "lowest_dose": float(points.summary["lowest_dose"][row]),
        "top_dose": float(points.summary["top_dose"][row]),
        "measured": sorted(set(cube.features["symbol"].tolist())),
    }
    if result.settings["rules"] is not None:
        table = result.table(group, "rule_set")
        return cell | {
            "ids": [symbol[f] for f in table["feature_id"].tolist()],
            "bmd": texts(table["bmd"]),
            "bmdl": texts(table["bmdl"]),
            "bmdu": texts(table["bmdu"]),
            "accepted": np.asarray(table["accepted"], dtype=bool).tolist(),
        }
    doses = result.benchmark_doses(group)
    n = doses.bmd.shape[1]
    table = result.table(group, "benchmark_doses")
    return cell | {
        "ids": [symbol[f] for f in table["feature_id"].tolist()[:n]],
        "bmd": texts(doses.bmd[0]),
        "bmdl": texts(doses.bmdl[0]),
        "bmdu": texts(doses.bmdu[0]),
        "passes_gate": np.asarray(table["passes_gate"], dtype=bool)[:n].tolist(),
        "fit_p_value": texts(doses.fit_p_value),
    }


@dataclass
class Run:
    """A series' analysis on one path and its points of departure."""

    case: Series
    path: str
    result: DoseResponseResult
    points: PointsOfDeparture


def runs(cases: list[Series]) -> list[Run]:
    found = []
    for case in cases:
        for path in PATHS:
            result = analysed(case, path)
            points = points_of_departure(
                result,
                gene_sets=case.sets,
                id_column="symbol",
                study_rule="lowest",
                n_random_collections=0,
                rng=SEED,
            )
            found.append(Run(case, path, result, points))
    return found


def analysed_groups(points: PointsOfDeparture) -> list[str]:
    return [e["group_id"] for e in points.provenance["groups"] if e["analysed"]]


def case_for_r(run: Run) -> dict[str, Any]:
    return {
        "name": f"{run.case.name}, {run.path}",
        "rules": list(RULES),
        "sets": run.case.sets,
        "cells": [
            cell_for_r(run.result, group, run.points)
            for group in analysed_groups(run.points)
        ],
    }


# ---- (C) Gene tables at the rules' edges -----------------------------------------------


def edge_cases() -> list[dict[str, Any]]:
    """Seeded and hand-set gene tables where the rules turn: each a cell type whose
    genes are all accepted, with its lowest and top dose, its measured genes and its
    sets."""
    rng = np.random.default_rng([SEED, 3])
    cases = []

    def cell(
        group: str, bmd: Any, lowest: float, top: float, bmdl: Any = None
    ) -> dict[str, Any]:
        bmd = np.asarray(bmd, dtype=np.float64)
        ids = [f"{group}_{i:03d}" for i in range(bmd.size)]
        return {
            "group": group,
            "lowest_dose": lowest,
            "top_dose": top,
            "ids": ids,
            "bmd": texts(bmd),
            "bmdl": texts(bmd / 2.0 if bmdl is None else bmdl),
            "bmdu": texts(bmd * 2.0),
            "accepted": [True] * bmd.size,
            "measured": ids,
        }

    # Ties: every set's median BMD is 2. x, y, w and v have the median BMDL 0.6, z
    # 0.7; y, w and v hold 4 genes, x 3; w's coverage, 4 of 13, lies below y's and v's,
    # 4 of 10; v holds y's genes, so the two are named together. Leaving out any step
    # of ETAP's order, or swapping two, chooses another set.
    pairs = {
        "x": [(1.5, 0.5), (2.0, 0.6), (2.5, 0.7)],
        "y": [(1.8, 0.55), (2.0, 0.6), (2.0, 0.6), (2.2, 0.65)],
        "w": [(1.8, 0.55), (2.0, 0.6), (2.0, 0.6), (2.2, 0.65)],
        "z": [(1.0, 0.5), (1.5, 0.6), (2.0, 0.7), (2.5, 0.8), (3.0, 0.9)],
    }
    unentered = {"x": 3, "y": 6, "w": 9, "z": 0}
    bmd = [b for genes in pairs.values() for b, _ in genes]
    ties = cell(
        "ties", bmd, 1.0, 30.0, [low for genes in pairs.values() for _, low in genes]
    )
    members: dict[str, list[str]] = {}
    position = 0
    for name, genes in pairs.items():
        extra = [f"ties_{name}_unentered_{i}" for i in range(unentered[name])]
        members[name] = ties["ids"][position : position + len(genes)] + extra
        ties["measured"] = ties["measured"] + extra
        position += len(genes)
    sets = {"x": members["x"], "y": members["y"], "z": members["z"]}
    sets |= {"w": members["w"], "v": members["y"]}
    cases.append(
        {
            "name": "ties",
            "rules": ["ntp_2018", "etap_2024"],
            "sets": sets,
            "cells": [ties],
        }
    )
    # A median below a tenth of the lowest dose (10), and one at exactly a tenth; a set
    # listing a gene that is not measured counts the measured genes alone.
    for name, low in (("below a tenth", 0.999), ("at a tenth", 1.0)):
        c = cell(name.replace(" ", "_"), [low, low, low, 5.0, 6.0], 10.0, 100.0)
        sets = {"low": c["ids"][:3] + ["not_measured"], "high": c["ids"][2:]}
        cases.append(
            {
                "name": name,
                "rules": ["ntp_2018", "etap_2024"],
                "sets": sets,
                "cells": [c],
            }
        )
    # ETAP's 3-fold edge: the lowest dose 3, a median exactly 3-fold below, and below.
    for name, low in (("3-fold below", 1.0), ("more than 3-fold below", 0.999)):
        group = name.replace(" ", "_").replace("-", "_")
        c = cell(group, [low, low, low, 5.0], 3.0, 30.0)
        sets = {"s": c["ids"][:3]}
        cases.append({"name": name, "rules": ["etap_2024"], "sets": sets, "cells": [c]})
    # NTP's 5% edge: 3 genes of 60 and of 61 measured.
    c = cell("coverage", [1.0, 2.0, 3.0], 1.0, 30.0)
    measured = [f"coverage_m{i}" for i in range(58)]
    c["measured"] = c["ids"] + measured
    sets = {"sixty": c["ids"] + measured[:57], "sixty_one": c["ids"] + measured[:58]}
    cases.append(
        {"name": "5% coverage", "rules": ["ntp_2018"], "sets": sets, "cells": [c]}
    )
    # 24 and 25 genes; groups of equal size; 11 BMDs below 1.66 times the 11th and 14
    # from it, so that the split at exactly 1.66 makes the upper group the largest; two
    # bumps; an isolated gene; and tied BMDs, whose quartiles coincide.
    distribution = [
        "5th_percentile",
        "25th_gene",
        "first_mode",
        "lowest_consistent_response_dose",
    ]
    spread = 10.0 ** rng.uniform(-1.0, 1.0, 25)
    tables = {
        "24_genes": np.sort(spread)[:24],
        "25_genes": np.sort(spread),
        "equal_groups": np.concatenate(
            [1.1 ** np.arange(13), 100.0 * 1.1 ** np.arange(13)]
        ),
        "ratio_1_66": np.concatenate(
            [1.0 / 1.5 ** np.arange(10, -1, -1), 1.66 * 1.5 ** np.arange(14)]
        ),
        "two_bumps": 10.0
        ** np.concatenate([rng.normal(-1.5, 0.15, 30), rng.normal(0.5, 0.3, 100)]),
        "isolated_gene": 10.0 ** np.concatenate([[-3.0], rng.normal(0.0, 0.2, 40)]),
        "tied": np.concatenate([np.full(20, 2.0), 10.0 ** rng.normal(0.3, 0.4, 15)]),
    }
    for name, values in tables.items():
        c = cell(name, np.sort(values), 0.01, 1000.0)
        cases.append({"name": name, "rules": distribution, "sets": None, "cells": [c]})
    return cases


def edge_points(
    case: dict[str, Any],
) -> tuple[dict[str, tuple[float, str, str]], dict[str, Any] | None]:
    """CytePool's rules on an edge case: the roll-up by gene_set_benchmark_doses and
    the documents' choice on its sets in the collection's order, or the rules on the
    distribution of BMDs; and the roll-up."""
    (cell,) = case["cells"]
    bmd = vector(cell["bmd"])
    genes = Table(
        {
            "feature_id": cell["ids"],
            "bmd": bmd,
            "bmdl": vector(cell["bmdl"]),
            "bmdu": vector(cell["bmdu"]),
        }
    )
    found: dict[str, tuple[float, str, str]] = {}
    lowest = float(cell["lowest_dose"])
    if case["sets"] is None:
        ordered = np.sort(bmd)
        for rule in case["rules"]:
            value, _, _ = distribution_value(rule, ordered)
            status = (
                "no value"
                if math.isnan(value)
                else "within the doses"
                if value >= lowest
                else "below the lowest dose"
            )
            found[rule] = (value, status, "")
        return found, None
    table = gene_set_benchmark_doses(
        genes, case["sets"], measured_genes=cell["measured"]
    )
    order = {name: i for i, name in enumerate(table["gene_set"].tolist())}
    names = [name for name in case["sets"] if name in order]
    rows = [order[name] for name in names]
    for rule in case["rules"]:
        choice = choose_set(
            rule,
            np.asarray(table["n_genes"])[rows],
            np.asarray(table["n_genes_measured"])[rows],
            np.asarray(table["median_bmd"])[rows],
            np.asarray(table["median_bmdl"])[rows],
            np.asarray(table["median_bmdu"])[rows],
            lowest,
        )
        found[rule] = (
            choice.value,
            choice.status,
            "; ".join(names[i] for i in choice.sets),
        )
    sets = {
        str(table["gene_set"][i]): (
            int(table["n_genes"][i]),
            int(table["n_genes_measured"][i]),
            [float(table[c][i]) for c in ("median_bmd", "median_bmdl", "median_bmdu")],
        )
        for i in range(len(table))
    }
    return found, sets


# ---- R's program --------------------------------------------------------------------------

R_PROGRAM = r"""## Points of departure coded in R from the documents and papers, for
## validation/points_of_departure.py. Reads input.json, writes output.json.
##
## NTP 2018 (pp. 3 and 9): gene sets of at least 3 genes and at least 5% of their
## annotated genes are active, with the medians of their genes' BMD, BMDL and BMDU;
## the point of departure is the median BMD of the active set of lowest median BMD,
## reported as "<" a tenth of the lowest positive dose below that tenth. US EPA 2024
## (Sec. 3.4.5.4 and 3.4.5.5): classes of at least 3 genes; the class of lowest
## median BMD, ties by the lowest median BMDL, then the most genes, then the highest
## coverage; "no value" when that median BMD is more than 3-fold below the lowest
## positive dose; else its median BMDL. Reardon et al. 2023: the 5th percentile, the
## gene at floor(0.05 x n) of the ascending BMDs counted from 0; the 25th gene; the
## first mode of the density of log10 BMDs; the lowest dose of the largest group
## that ratios of 1.66 or more between neighbours (Crizer et al. 2021) split.
## Costa et al. 2024: at least 25 genes for these four rules.
suppressMessages(library(jsonlite))
arguments <- commandArgs(trailingOnly = TRUE)
input <- fromJSON(arguments[1], simplifyVector = FALSE)

## Numbers travel as text of 17 significant digits, "Inf" and "NA", which JSON's
## numbers cannot all hold.
numbers <- function(values) suppressWarnings(as.numeric(unlist(values)))
texts <- function(values) as.character(unlist(values))
exact <- function(values) {
  values <- as.numeric(values)
  ifelse(is.na(values), "NA", sprintf("%.17g", values))
}
exact_columns <- function(frame) {
  for (name in names(frame)) {
    if (is.numeric(frame[[name]])) frame[[name]] <- exact(frame[[name]])
  }
  frame
}
exact_list <- function(values) {
  lapply(values, function(value) if (is.numeric(value)) exact(value) else value)
}

WITHIN <- "within the doses"
BELOW <- "below the lowest dose"
CENSORED <- "below a tenth of the lowest dose"
NO_VALUE <- "no value"

status_of <- function(value, lowest) if (value >= lowest) WITHIN else BELOW

## The genes that enter: on the gate's path, those that pass the gate with a BMD
## below the top dose, a fit p-value above 0.1 and a BMDL above 0; under a
## rule set, those it accepted.
entered <- function(cell) {
  bmd <- numbers(cell$bmd)
  bmdl <- numbers(cell$bmdl)
  if (!is.null(cell$accepted)) {
    keep <- unlist(cell$accepted)
  } else {
    p <- numbers(cell$fit_p_value)
    keep <- unlist(cell$passes_gate) & !is.na(bmd) & bmd < cell$top_dose &
      !is.na(p) & p > 0.1 & !is.na(bmdl) & bmdl > 0
  }
  ids <- texts(cell$ids)
  named <- keep & !is.na(ids) & ids != ""
  data.frame(
    id = ids[named], bmd = bmd[named], bmdl = bmdl[named],
    bmdu = numbers(cell$bmdu)[named], stringsAsFactors = FALSE
  )
}

## Features of one gene averaged (US EPA 2024 Sec. 3.4.5.4).
averaged <- function(features) {
  if (nrow(features) == 0) {
    return(data.frame(id = character(0), n = integer(0), bmd = numeric(0),
                      bmdl = numeric(0), bmdu = numeric(0)))
  }
  levels <- sort(unique(features$id))
  key <- factor(features$id, levels = levels)
  data.frame(
    id = levels,
    n = as.integer(table(key)),
    bmd = as.numeric(tapply(features$bmd, key, mean)),
    bmdl = as.numeric(tapply(features$bmdl, key, mean)),
    bmdu = as.numeric(tapply(features$bmdu, key, mean)),
    stringsAsFactors = FALSE
  )
}

## Each set's genes among the measured ones, and among the genes that entered.
roll_up <- function(genes, sets, measured) {
  rows <- lapply(names(sets), function(name) {
    members <- texts(sets[[name]])
    members <- unique(members[members %in% measured])
    held <- match(members[members %in% genes$id], genes$id)
    data.frame(
      set = name, n = length(held), m = length(members),
      median_bmd = if (length(held)) median(genes$bmd[held]) else NA_real_,
      median_bmdl = if (length(held)) median(genes$bmdl[held]) else NA_real_,
      median_bmdu = if (length(held)) median(genes$bmdu[held]) else NA_real_,
      stringsAsFactors = FALSE
    )
  })
  table <- do.call(rbind, rows)
  table[table$m > 0, ]
}

choose_set <- function(table, rule, lowest) {
  eligible <- if (rule == "ntp_2018") {
    table$n >= 3 & 100 * table$n >= 5 * table$m
  } else {
    table$n >= 3
  }
  if (!any(eligible)) {
    return(list(value = NA_real_, status = NO_VALUE, sets = character(0),
                n_eligible = 0L, median_bmd = NA_real_, median_bmdl = NA_real_,
                median_bmdu = NA_real_))
  }
  held <- table[eligible, ]
  coverage <- held$n / held$m
  order_ <- order(held$median_bmd, held$median_bmdl, -held$n, -coverage,
                  seq_len(nrow(held)))
  best <- order_[1]
  tied <- held$set[held$median_bmd == held$median_bmd[best] &
                     held$median_bmdl == held$median_bmdl[best] &
                     held$n == held$n[best] & coverage == coverage[best]]
  bmd <- held$median_bmd[best]
  found <- list(sets = tied, n_eligible = sum(eligible), median_bmd = bmd,
                median_bmdl = held$median_bmdl[best],
                median_bmdu = held$median_bmdu[best])
  if (rule == "ntp_2018") {
    if (bmd < lowest / 10) {
      return(c(found, list(value = lowest / 10, status = CENSORED)))
    }
    return(c(found, list(value = bmd, status = status_of(bmd, lowest))))
  }
  if (bmd < lowest / 3) return(c(found, list(value = NA_real_, status = NO_VALUE)))
  c(found, list(value = held$median_bmdl[best],
                status = status_of(held$median_bmdl[best], lowest)))
}

## The first mode: the density of the log10 BMDs with R's default bandwidth, its
## first local maximum on R's own grid, and the root of the exact density's slope
## next to it.
first_mode <- function(bmds) {
  x <- log10(bmds)
  if (max(x) == min(x)) {
    return(list(value = bmds[1], bandwidth = NA_real_, peak = log10(bmds[1]),
                step = NA_real_, peak_genes = length(x)))
  }
  h <- bw.nrd0(x)
  slope <- function(t) -sum((t - x) * exp(-0.5 * ((t - x) / h)^2))
  grid <- density(x, bw = h, n = 2^14, from = min(x) - 3 * h, to = max(x) + 3 * h)
  y <- grid$y
  inner <- which(y[2:(length(y) - 1)] > y[1:(length(y) - 2)] &
                   y[2:(length(y) - 1)] >= y[3:length(y)]) + 1
  i <- inner[1]
  step <- grid$x[2] - grid$x[1]
  low <- grid$x[i] - 10 * step
  high <- grid$x[i] + 10 * step
  root <- uniroot(slope, c(low, high), tol = 1e-13)$root
  ## The genes of the peak: those below the first root after the peak where the
  ## exact density's slope turns from falling to rising, scanned on R's grid (its
  ## binned density can wiggle where the density nearly vanishes); every gene
  ## without one.
  after <- grid$x[i:length(grid$x)]
  s <- vapply(after, slope, numeric(1))
  turns <- which(s[-length(s)] <= 0 & s[-1] > 0)
  peak_genes <- length(x)
  if (length(turns)) {
    k <- turns[1]
    trough <- uniroot(slope, c(after[k], after[k + 1]), tol = 1e-13)$root
    peak_genes <- sum(x < trough)
  }
  list(value = 10^root, bandwidth = h, peak = grid$x[i], step = step,
       peak_genes = peak_genes)
}

consistent_response <- function(bmds) {
  n <- length(bmds)
  starts <- c(1, which(bmds[-1] / bmds[-n] >= 1.66) + 1)
  sizes <- diff(c(starts, n + 1))
  bmds[starts[which.max(sizes)]]
}

distribution_rule <- function(bmds, rule) {
  bmds <- sort(bmds)
  n <- length(bmds)
  if (n < 25) return(NA_real_)
  switch(rule,
    "5th_percentile" = bmds[floor(0.05 * n) + 1],
    "25th_gene" = bmds[25],
    "first_mode" = first_mode(bmds)$value,
    "lowest_consistent_response_dose" = consistent_response(bmds)
  )
}

## One cell type: its genes, roll-up and each rule.
cell_type <- function(cell, sets, rules) {
  genes <- averaged(entered(cell))
  lowest <- cell$lowest_dose
  values <- list()
  table <- NULL
  if (!is.null(sets)) table <- roll_up(genes, sets, texts(cell$measured))
  for (rule in rules) {
    if (rule %in% c("ntp_2018", "etap_2024")) {
      values[[rule]] <- choose_set(table, rule, lowest)
    } else {
      value <- distribution_rule(genes$bmd, rule)
      values[[rule]] <- list(
        value = value,
        status = if (is.na(value)) NO_VALUE else status_of(value, lowest)
      )
    }
  }
  list(genes = genes, table = table, values = values)
}

## The study's value by the lowest cell type: the lowest value of a rule; for a
## document, the chosen sets compared across cell types with the document's ties,
## censored or checked against the winning cell type's lowest dose.
study <- function(cells, found, rules) {
  out <- list()
  for (rule in rules) {
    if (rule %in% c("ntp_2018", "etap_2024")) {
      held <- Filter(function(k) length(found[[k]]$values[[rule]]$sets) > 0,
                     seq_along(found))
      if (!length(held)) {
        out[[rule]] <- list(value = NA_real_, status = NO_VALUE, group = "",
                            compared = 0L)
        next
      }
      choices <- lapply(held, function(k) found[[k]]$values[[rule]])
      key <- data.frame(
        bmd = sapply(choices, function(c) c$median_bmd),
        bmdl = sapply(choices, function(c) c$median_bmdl),
        n = sapply(held, function(k) {
          t <- found[[k]]$table
          t$n[t$set == found[[k]]$values[[rule]]$sets[1]]
        }),
        m = sapply(held, function(k) {
          t <- found[[k]]$table
          t$m[t$set == found[[k]]$values[[rule]]$sets[1]]
        })
      )
      win <- order(key$bmd, key$bmdl, -key$n, -key$n / key$m, seq_len(nrow(key)))[1]
      k <- held[win]
      lowest <- cells[[k]]$lowest_dose
      bmd <- key$bmd[win]
      if (rule == "ntp_2018") {
        value <- if (bmd < lowest / 10) lowest / 10 else bmd
        status <- if (bmd < lowest / 10) CENSORED else status_of(bmd, lowest)
      } else if (bmd < lowest / 3) {
        value <- NA_real_
        status <- NO_VALUE
      } else {
        value <- key$bmdl[win]
        status <- status_of(value, lowest)
      }
      out[[rule]] <- list(value = value, status = status, group = cells[[k]]$group,
                          compared = length(held))
    } else {
      values <- sapply(found, function(f) f$values[[rule]]$value)
      held <- which(!is.na(values))
      if (!length(held)) {
        out[[rule]] <- list(value = NA_real_, status = NO_VALUE, group = "",
                            compared = 0L)
        next
      }
      k <- held[which.min(values[held])]
      out[[rule]] <- list(value = values[k], status = found[[k]]$values[[rule]]$status,
                          group = cells[[k]]$group, compared = length(held))
    }
  }
  out
}

## Random collections drawn whole: each set draws its measured genes from the
## measured genes of any set, keeps those that entered, and the documents read them.
random_collections <- function(null) {
  set.seed(null$seed)
  universe <- texts(null$universe)
  ids <- texts(null$ids)
  bmd <- numbers(null$bmd)
  bmdl <- numbers(null$bmdl)
  sizes <- as.integer(unlist(null$sizes))
  lowest <- null$lowest_dose
  ntp <- etap <- rep(NA_real_, null$runs)
  for (run in seq_len(null$runs)) {
    stats <- NULL
    for (size in sizes) {
      drawn <- sample(universe, size)
      held <- match(drawn[drawn %in% ids], ids)
      if (length(held) >= 3) {
        stats <- rbind(stats, c(median(bmd[held]), median(bmdl[held]),
                                length(held), size))
      }
    }
    if (is.null(stats)) next
    active <- stats[100 * stats[, 3] >= 5 * stats[, 4], , drop = FALSE]
    if (nrow(active)) ntp[run] <- max(min(active[, 1]), lowest / 10)
    best <- order(stats[, 1], stats[, 2])[1]
    ## ETAP's no value more than 3-fold below the lowest dose lies below every value.
    etap[run] <- if (stats[best, 1] >= lowest / 3) stats[best, 2] else -Inf
  }
  list(ntp_2018 = ntp, etap_2024 = etap)
}

output <- list(versions = list(R = paste(R.version$major, R.version$minor, sep = ".")))
output$cases <- lapply(input$cases, function(case) {
  sets <- case$sets
  rules <- texts(case$rules)
  found <- lapply(case$cells, function(cell) cell_type(cell, sets, rules))
  list(
    name = case$name,
    cells = lapply(seq_along(found), function(k) {
      f <- found[[k]]
      list(group = case$cells[[k]]$group, genes = exact_columns(f$genes),
           table = if (is.null(f$table)) NULL else exact_columns(f$table),
           values = lapply(f$values, exact_list))
    }),
    study = lapply(study(case$cells, found, rules), exact_list)
  )
})
## The documents' choices on BMDExpress's category numbers.
output$tables <- lapply(input$tables, function(given) {
  table <- data.frame(
    set = texts(given$set), n = numbers(given$n), m = numbers(given$m),
    median_bmd = numbers(given$median_bmd), median_bmdl = numbers(given$median_bmdl),
    median_bmdu = numbers(given$median_bmdu), stringsAsFactors = FALSE
  )
  rules <- texts(given$rules)
  setNames(lapply(rules, function(rule) {
    exact_list(choose_set(table, rule, given$lowest_dose))
  }), rules)
})
## DRomics' summary of each set's BMDs: the median (its second quartile) and count.
if (!is.null(input$dromics)) {
  suppressMessages(library(DRomics))
  annotated <- data.frame(
    id = texts(input$dromics$id), BMD.zSD = numbers(input$dromics[["BMD.zSD"]]),
    BMD.xfold = NA_real_, set = texts(input$dromics$set), stringsAsFactors = FALSE
  )
  plot <- sensitivityplot(annotated, BMDtype = "zSD", group = "set",
                          BMDsummary = "median")
  output$dromics <- list(
    groupby = as.character(plot$data$groupby),
    nb_of_items = exact(plot$data$nb_of_items),
    secondquartile = exact(as.numeric(plot$data$secondquartile))
  )
  output$versions$DRomics <- as.character(packageVersion("DRomics"))
}
output$modes <- lapply(input$modes, function(bmds) exact_list(first_mode(numbers(bmds))))
output$nulls <- lapply(input$nulls, function(null) exact_list(random_collections(null)))
writeLines(toJSON(output, auto_unbox = TRUE, null = "null", dataframe = "columns"),
           arguments[2])
"""


# ---- The comparisons with R -------------------------------------------------------------

R_CODED = "rules coded in R from the texts"


def as_list(value: Any) -> list[Any]:
    """A vector R wrote: a list, one unboxed value, or null for none."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def compare_cases(
    names: list[str],
    ours: list[dict[str, Any]],
    theirs: list[dict[str, Any]],
    rows: Rows,
    label: str,
) -> None:
    """Each case's genes, roll-up, rules and study against R's."""
    same_genes = same_sets = same_rules = same_status = same_study = 0
    total_genes = total_sets = total_rules = total_study = 0
    gene_gap = set_gap = rule_gap = study_gap = 0.0
    for name, our, their in zip(names, ours, theirs, strict=True):
        assert their["name"] == name
        for cell in their["cells"]:
            group = cell["group"]
            mine = our["cells"][group]
            genes = cell["genes"]
            ids = as_list(genes["id"])
            if mine["genes"] is not None:
                total_genes += 1
                found = mine["genes"]
                same_genes += found["ids"] == ids and found["n"] == [
                    int(number(v)) for v in as_list(genes["n"])
                ]
                if found["ids"] == ids:
                    for column in ("bmd", "bmdl", "bmdu"):
                        gene_gap = max(
                            gene_gap,
                            relative(found[column], vector(as_list(genes[column]))),
                        )
            table = cell.get("table")
            if table is not None and mine["sets"] is not None:
                their_rows = {
                    s: i
                    for i, s in enumerate(as_list(table["set"]))
                    if number(as_list(table["n"])[i]) > 0
                }
                total_sets += 1
                same = set(their_rows) == set(mine["sets"])
                for s, i in their_rows.items():
                    if s not in mine["sets"]:
                        continue
                    n, m, medians = mine["sets"][s]
                    same &= n == int(number(as_list(table["n"])[i])) and m == int(
                        number(as_list(table["m"])[i])
                    )
                    set_gap = max(
                        set_gap,
                        relative(
                            medians,
                            [
                                number(as_list(table[c])[i])
                                for c in ("median_bmd", "median_bmdl", "median_bmdu")
                            ],
                        ),
                    )
                same_sets += same
            for rule, value in cell["values"].items():
                total_rules += 1
                ours_value, ours_status, ours_sets = mine["rules"][rule]
                same_status += ours_status == value[
                    "status"
                ] and ours_sets == "; ".join(as_list(value.get("sets")))
                rule_gap = max(rule_gap, relative(ours_value, number(value["value"])))
                same_rules += 1
        for rule, value in (their.get("study") or {}).items():
            if our["study"] is None:
                continue
            total_study += 1
            ours_value, ours_status, ours_group = our["study"][rule]
            same_study += (
                ours_status == value["status"] and ours_group == value["group"]
            )
            study_gap = max(study_gap, relative(ours_value, number(value["value"])))
    if total_genes:
        rows.identical(
            f"{label}: the genes that enter, by gene, with their features",
            R_CODED,
            same_genes,
            total_genes,
        )
        rows.bounded(
            f"{label}: each gene's mean BMD, BMDL and BMDU", R_CODED, gene_gap, EXACT
        )
    if total_sets:
        rows.identical(
            f"{label}: each set's genes and measured genes",
            R_CODED,
            same_sets,
            total_sets,
        )
        rows.bounded(
            f"{label}: each set's median BMD, BMDL and BMDU", R_CODED, set_gap, EXACT
        )
    rows.identical(
        f"{label}: each rule's status and chosen sets",
        R_CODED,
        same_status,
        total_rules,
    )
    rows.bounded(f"{label}: each rule's point of departure", R_CODED, rule_gap, EXACT)
    if total_study:
        rows.identical(
            f"{label}: study_rule='lowest', status and cell type",
            R_CODED,
            same_study,
            total_study,
        )
        rows.bounded(
            f"{label}: study_rule='lowest', the value", R_CODED, study_gap, EXACT
        )


def ours_of_run(run: Run) -> dict[str, Any]:
    """CytePool's genes, sets, rules and study of a run, by cell type."""
    points = run.points
    summary = points.summary
    cells = {}
    for group in analysed_groups(points):
        genes = points.table(group, "genes").sort("symbol")
        sets = points.table(group, "gene_sets")
        rows = np.flatnonzero(summary["group_id"] == group)
        cells[group] = {
            "genes": {
                "ids": genes["symbol"].tolist(),
                "n": [int(v) for v in genes["n_features"]],
                "bmd": genes["bmd"],
                "bmdl": genes["bmdl"],
                "bmdu": genes["bmdu"],
            },
            "sets": {
                str(sets["gene_set"][i]): (
                    int(sets["n_genes"][i]),
                    int(sets["n_genes_measured"][i]),
                    [
                        float(sets[c][i])
                        for c in ("median_bmd", "median_bmdl", "median_bmdu")
                    ],
                )
                for i in range(len(sets))
            },
            "rules": {
                str(summary["rule"][i]): (
                    float(summary["point_of_departure"][i]),
                    str(summary["status"][i]),
                    str(summary["gene_set"][i]),
                )
                for i in rows
            },
        }
    study = points.study
    assert study is not None
    return {
        "cells": cells,
        "study": {
            str(study["rule"][i]): (
                float(study["point_of_departure"][i]),
                str(study["status"][i]),
                str(study["group_id"][i]),
            )
            for i in range(len(study))
        },
    }


def ours_of_edge(case: dict[str, Any]) -> dict[str, Any]:
    (cell,) = case["cells"]
    rules, sets = edge_points(case)
    return {
        "cells": {cell["group"]: {"genes": None, "sets": sets, "rules": rules}},
        "study": None,
    }


def tables_for_r(tables: dict[str, Any]) -> list[dict[str, Any]]:
    """BMDExpress's category numbers of DE-71 under each document, its sets in the
    order of their ids, for R's choice."""
    found = []
    for rule in DOCUMENTS:
        sets = sorted(tables[rule]["sets"], key=lambda row: row["set"])
        found.append(
            {
                "name": rule,
                "rules": [rule],
                "lowest_dose": float(DE71[1][1]),
                "set": [row["set"] for row in sets],
                "n": texts([row["n"] for row in sets]),
                "m": texts([row["m"] for row in sets]),
                **{
                    name: texts([row["medians"][i] for row in sets])
                    for i, name in enumerate(
                        ("median_bmd", "median_bmdl", "median_bmdu")
                    )
                },
            }
        )
    return found


def compare_tables(
    tables: dict[str, Any],
    theirs: list[dict[str, Any]],
    annotation: Annotation,
    rows: Rows,
) -> None:
    """Each document's choice on the roll-up of BMDExpress's BMDs, its sets in the
    order of their ids, against R's choice on BMDExpress's own category numbers."""
    same = total = 0
    gap = 0.0
    for rule, their in zip(DOCUMENTS, theirs, strict=True):
        ours = tables[rule]["ours"]
        order = {n: i for i, n in enumerate(ours["gene_set"].tolist())}
        names = sorted(n for n in annotation.sets if n in order)
        found = [order[n] for n in names]
        choice = choose_set(
            rule,
            *(
                np.asarray(ours[c])[found]
                for c in (
                    "n_genes",
                    "n_genes_measured",
                    "median_bmd",
                    "median_bmdl",
                    "median_bmdu",
                )
            ),
            float(DE71[1][1]),
        )
        value = their[rule]
        total += 1
        same += choice.status == value["status"] and [
            names[i] for i in choice.sets
        ] == as_list(value.get("sets"))
        gap = max(gap, relative(choice.value, number(value["value"])))
    rows.identical(
        "DE-71: each document's chosen set and status, on BMDExpress's category numbers",
        R_CODED,
        same,
        total,
    )
    rows.bounded(
        "DE-71: each document's point of departure, on BMDExpress's category numbers",
        R_CODED,
        gap,
        EXACT,
    )


def compare_first_modes(
    vectors: list[np.ndarray], theirs: list[dict[str, Any]], rows: Rows
) -> None:
    """The bandwidth against R's bw.nrd0, the first mode's bump against R's density on
    its grid, its location against R's root of the exact density's slope, and the
    genes of its peak against those below R's root of the slope at the next
    minimum."""
    bandwidth_gap = root_gap = 0.0
    bumps = peaks = 0
    for bmds, their in zip(vectors, theirs, strict=True):
        ordered = np.sort(bmds)
        x = np.log10(ordered)
        ours, genes = first_mode(ordered)
        peaks += genes == int(number(their["peak_genes"]))
        if x[-1] == x[0]:
            bumps += ours == number(their["value"])
            continue
        bandwidth_gap = max(
            bandwidth_gap, relative(silverman_bandwidth(x), number(their["bandwidth"]))
        )
        bumps += abs(math.log10(ours) - number(their["peak"])) <= number(their["step"])
        root_gap = max(root_gap, relative(ours, number(their["value"])))
    reference = "R bw.nrd0, density and uniroot"
    rows.bounded(
        "first mode: Silverman's bandwidth of the log10 BMDs",
        "R bw.nrd0",
        bandwidth_gap,
        EXACT,
    )
    rows.identical(
        "first mode: the same bump, within one step of R's density grid of 16,384 points",
        "R density",
        bumps,
        len(vectors),
    )
    rows.bounded(
        "first mode: its dose, the root of the density's slope",
        reference,
        root_gap,
        CLOSE,
    )
    rows.identical(
        "first mode: the genes of its peak, below the density's next minimum",
        reference,
        peaks,
        len(vectors),
    )


def random_rows(run: Run, their: dict[str, Any], rows: Rows) -> None:
    """The random collections' share with a value and median against R's whole draws,
    within 4 Monte Carlo standard errors."""
    group = analysed_groups(run.points)[0]
    found = points_of_departure(
        run.result,
        gene_sets=run.case.sets,
        rules=list(DOCUMENTS),
        id_column="symbol",
        n_random_collections=RANDOM_RUNS,
        rng=SEED,
    ).summary
    rng = np.random.default_rng([SEED, 4])
    for rule in DOCUMENTS:
        row = int(
            np.flatnonzero((found["group_id"] == group) & (found["rule"] == rule))[0]
        )
        values = vector(their[rule])
        held = values[np.isfinite(values)]
        share_r = held.size / values.size
        share = float(found["share_of_random_collections_with_a_value"][row])
        pooled = (share + share_r) / 2
        se = math.sqrt(max(pooled * (1 - pooled), 0.25 / RANDOM_RUNS) * 2 / RANDOM_RUNS)
        rows.calibrated(
            f"random collections, {rule}: share with a value ({RANDOM_RUNS:,} each)",
            "R, sets drawn whole by sample()",
            (share - share_r) / se,
            f"{share:.3f} against {share_r:.3f}",
        )
        median = float(found["random_collections_point_of_departure"][row])
        medians = [float(np.median(rng.choice(held, held.size))) for _ in range(400)]
        se = float(np.std(medians, ddof=1)) * math.sqrt(2)
        their_median = float(np.median(held))
        rows.calibrated(
            f"random collections, {rule}: median point of departure",
            "R, sets drawn whole by sample()",
            0.0 if median == their_median else (median - their_median) / se,
            f"{median:.4g} against {their_median:.4g}",
        )


@dataclass(frozen=True)
class SyntheticNull:
    """Random collections of synthetic sets: what R needs to draw them whole,
    CytePool's collections from another seed than R's, and whether ETAP finds many of
    them more than 3-fold below the lowest dose."""

    label: str
    payload: dict[str, Any]
    ours: dict[str, np.ndarray]
    below: bool


def synthetic_null(
    label: str,
    stream: int,
    n_sets: int,
    sizes: tuple[int, int],
    bmd: np.ndarray,
    below: bool,
) -> SyntheticNull:
    """Random collections of ``n_sets`` sets of ``sizes`` genes among 2,000 measured
    genes, of which those given BMDs entered (BMDLs from 1.5 to 4 times lower); the
    lowest dose 0.1."""
    rng = np.random.default_rng([SEED, stream])
    universe = [f"u{i:04d}" for i in range(2000)]
    entered = sorted(rng.choice(universe, bmd.size, replace=False).tolist())
    bmdl = bmd / rng.uniform(1.5, 4.0, bmd.size)
    counts = rng.integers(sizes[0], sizes[1] + 1, n_sets).astype(np.int64)
    ours = random_collections(
        DOCUMENTS,
        counts,
        len(universe),
        bmd,
        bmdl,
        0.1,
        RANDOM_RUNS,
        np.random.default_rng([SEED, stream + 1]),
    )
    payload = {
        "seed": SEED + stream,
        "runs": RANDOM_RUNS,
        "sizes": counts.tolist(),
        "universe": universe,
        "ids": entered,
        "bmd": texts(bmd),
        "bmdl": texts(bmdl),
        "lowest_dose": 0.1,
    }
    return SyntheticNull(label, payload, ours, below)


def synthetic_nulls() -> list[SyntheticNull]:
    """Random collections of which many give no value (80 sets of 10 to 40 genes, 40
    of 2,000 genes entered with BMDs log-uniform from 0.03 to 30); and collections of
    which ETAP finds many more than 3-fold below the lowest dose (300 sets of 15 to 60
    genes, 300 genes entered, 5% of them with BMDs from 0.003 to 0.025, below a third
    of the lowest dose, the rest from 0.05 to 3)."""
    few = 10.0 ** np.random.default_rng([SEED, 8]).uniform(-1.5, 1.5, 40)
    rng = np.random.default_rng([SEED, 11])
    low = 10.0 ** rng.uniform(-2.5, math.log10(0.025), 15)
    rest = 10.0 ** rng.uniform(math.log10(0.05), math.log10(3.0), 285)
    return [
        synthetic_null(
            "random collections of 80 sets, 40 of 2,000 genes entered",
            9,
            80,
            (10, 40),
            few,
            False,
        ),
        synthetic_null(
            "random collections of 300 sets, 300 of 2,000 genes entered, 5% below a "
            "third of the lowest dose",
            12,
            300,
            (15, 60),
            rng.permutation(np.concatenate([low, rest])),
            True,
        ),
    ]


def compare_synthetic_null(
    null: SyntheticNull, their: dict[str, Any], rows: Rows
) -> None:
    """The share of collections with a value and their median, and for ETAP the share
    of collections more than 3-fold below the lowest dose, against R's whole draws,
    within 4 Monte Carlo standard errors of the difference; the medians' errors by
    bootstrap."""
    rng = np.random.default_rng([SEED, 11])
    reference = "R, sets drawn whole by sample()"
    for rule in DOCUMENTS:
        a, b = null.ours[rule], vector(their[rule])
        shares = [("share with a value", np.isfinite)]
        if rule == "etap_2024" and null.below:
            shares.append(("share more than 3-fold below the lowest dose", np.isneginf))
        for name, kind in shares:
            share_a, share_b = float(kind(a).mean()), float(kind(b).mean())
            pooled = (share_a + share_b) / 2
            se = math.sqrt(
                max(pooled * (1 - pooled), 0.25 / RANDOM_RUNS) * 2 / RANDOM_RUNS
            )
            rows.calibrated(
                f"{null.label}, {rule}: {name} ({RANDOM_RUNS:,} each)",
                reference,
                (share_a - share_b) / se,
                f"{share_a:.3f} against {share_b:.3f}",
            )
        held_a, held_b = a[np.isfinite(a)], b[np.isfinite(b)]
        boots = [
            float(np.median(rng.choice(held_a, held_a.size)))
            - float(np.median(rng.choice(held_b, held_b.size)))
            for _ in range(400)
        ]
        difference = float(np.median(held_a)) - float(np.median(held_b))
        rows.calibrated(
            f"{null.label}, {rule}: median point of departure",
            reference,
            difference / float(np.std(boots, ddof=1)),
            f"{np.median(held_a):.4g} against {np.median(held_b):.4g}",
        )


def null_for_r(run: Run) -> dict[str, Any]:
    """What R needs to draw random collections whole for a run's first cell type."""
    group = analysed_groups(run.points)[0]
    genes = run.points.table(group, "genes")
    cube = run.result.cube
    assert cube is not None
    measured = set(cube.features["symbol"].tolist())
    sets = {
        name: [g for g in members if g in measured]
        for name, members in run.case.sets.items()
    }
    universe = sorted({g for members in sets.values() for g in members})
    inside = set(universe)
    keep = [i for i, g in enumerate(genes["symbol"].tolist()) if g in inside]
    row = int(np.flatnonzero(run.points.summary["group_id"] == group)[0])
    return {
        "seed": SEED,
        "runs": RANDOM_RUNS,
        "sizes": [len(members) for members in sets.values() if members],
        "universe": universe,
        "ids": [genes["symbol"][i] for i in keep],
        "bmd": texts(np.asarray(genes["bmd"])[keep]),
        "bmdl": texts(np.asarray(genes["bmdl"])[keep]),
        "lowest_dose": float(run.points.summary["lowest_dose"][row]),
    }


def compare_without_top_dose(run: Run, rows: Rows) -> None:
    """The points of departure without the top dose against a run of dose_response on
    the series without it."""
    points = points_of_departure(
        run.result,
        gene_sets=run.case.sets,
        id_column="symbol",
        without_top_dose=True,
        n_random_collections=0,
        rng=SEED,
    )
    without = points.without_top_dose
    assert without is not None
    cube, design = run.case.cube, Design(run.case.cube.samples, "~ 1")
    kept = np.flatnonzero(np.asarray(design.samples["dose"]) < max(NINE_DOSES))
    reduced = Design(design.samples.take(kept), "~ 1")
    if run.path == "gate":
        again = dose_response(
            cube,
            reduced,
            dose=AXIS,
            models="epa",
            bmr=BenchmarkResponse.sd(1.349),
            rng=SEED,
        )
    else:
        again = dose_response(cube, reduced, dose=AXIS, rules=run.path, rng=SEED)
    expected = points_of_departure(
        again,
        gene_sets=run.case.sets,
        id_column="symbol",
        n_random_collections=0,
        rng=SEED,
    )
    same = sum(
        np.array_equal(
            np.asarray(without.summary[c]),
            np.asarray(expected.summary[c]),
            equal_nan=True,
        )
        if np.asarray(without.summary[c]).dtype.kind == "f"
        else without.summary[c].tolist() == expected.summary[c].tolist()
        for c in without.summary.columns
    )
    rows.identical(
        f"{run.case.name}, {run.path}: points of departure without the top dose, summary columns",
        "points_of_departure of dose_response on the series without it",
        same,
        len(without.summary.columns),
    )


def compare_permutation_run(run: Run, rows: Rows) -> None:
    """A run of the permutation check of points of departure made again from its
    record with dose_response and points_of_departure."""
    group = analysed_groups(run.points)[0]
    check = permutation_check(run.points, n_permutations=5, groups=group, rng=SEED)
    entry = next(e for e in check.provenance["groups"] if e["group_id"] == group)
    table = check.table(group)
    cube = run.case.cube
    samples = cube.samples
    position = {s: i for i, s in enumerate(samples["sample_id"].tolist())}
    same = total = held = 0
    for k, assignment in enumerate(entry["assignments"]):
        doses = np.asarray(samples["dose"], dtype=np.float64).copy()
        for sample, label in zip(entry["samples"], assignment, strict=True):
            doses[position[sample]] = entry["doses"][label]
        design = Design(samples.with_columns({"dose": doses}), "~ 1")
        if run.path == "gate":
            again = dose_response(
                cube,
                design,
                dose=AXIS,
                models="epa",
                bmr=BenchmarkResponse.sd(1.349),
                groups=[group],
                tests=[run.result.gate["test"]],
                rng=run.result.settings["seed"],
            )
        else:
            again = dose_response(
                cube,
                design,
                dose=AXIS,
                rules=run.path,
                groups=[group],
                tests=[run.result.gate["test"]],
                rng=run.result.settings["seed"],
            )
        found = points_of_departure(
            again,
            gene_sets=run.case.sets,
            id_column="symbol",
            n_random_collections=0,
            rng=0,
        ).summary
        for rule in RULES:
            total += 1
            ours = float(table[f"point_of_departure_{rule}"][k])
            row = int(np.flatnonzero(found["rule"] == rule)[0])
            theirs = float(found["point_of_departure"][row])
            # A run records ETAP's no value of a set more than 3-fold below the
            # lowest dose as -inf, a set named without a value in the summary.
            if found["status"][row] == "no value" and found["gene_set"][row]:
                theirs = -math.inf
            same += (math.isnan(ours) and math.isnan(theirs)) or ours == theirs
            held += math.isfinite(ours)
    rows.identical(
        f"{run.case.name}, {run.path}: each permutation run's points of departure, made "
        f"again from its record ({held} of {total} with a value)",
        "dose_response and points_of_departure on the recorded doses",
        same,
        total,
    )


def dromics_for_r(run: Run) -> dict[str, Any]:
    """A table of each set's genes and their BMDs, as DRomics' sensitivityplot reads
    an annotated result: one row per gene and set."""
    group = analysed_groups(run.points)[0]
    genes = run.points.table(group, "genes")
    bmd = dict(
        zip(genes["symbol"].tolist(), np.asarray(genes["bmd"]).tolist(), strict=True)
    )
    rows: dict[str, list[Any]] = {"id": [], "BMD.zSD": [], "set": []}
    for name, members in run.case.sets.items():
        for gene in members:
            if gene in bmd:
                rows["id"].append(gene)
                rows["BMD.zSD"].append(exact_text(bmd[gene]))
                rows["set"].append(name)
    return rows


def compare_dromics(run: Run, their: dict[str, Any], rows: Rows) -> None:
    group = analysed_groups(run.points)[0]
    sets = run.points.table(group, "gene_sets")
    position = {s: i for i, s in enumerate(sets["gene_set"].tolist())}
    names = as_list(their["groupby"])
    same = 0
    gap = 0.0
    for i, name in enumerate(names):
        j = position.get(name)
        if j is None:
            continue
        same += int(sets["n_genes"][j]) == int(number(as_list(their["nb_of_items"])[i]))
        gap = max(
            gap,
            relative(
                sets["median_bmd"][j], number(as_list(their["secondquartile"])[i])
            ),
        )
    total = max(len(names), len(sets))
    rows.identical(
        f"{run.case.name}, {run.path}: genes of each set",
        "DRomics 2.6.3 sensitivityplot",
        same,
        total,
    )
    rows.bounded(
        f"{run.case.name}, {run.path}: median BMD of each set",
        "DRomics 2.6.3 sensitivityplot, BMDsummary median",
        gap,
        EXACT,
    )


# ---- CytePool's own run of DE-71 --------------------------------------------------------


def ntp_published(directory: Path, series: str) -> tuple[float, str]:
    """The lowest median BMD of an active GO biological process in one of NTP's
    category analyses in CEBS, and its sets: the first row of the series in the
    workbook's one sheet (series, x, y, components), read as Office Open XML, which
    must hold the series' lowest x."""
    name = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(directory / "BMDs_for_GO_BPs.xlsx") as book:
        shared = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    strings = ["".join(t.text or "" for t in item.iter(name + "t")) for item in shared]
    found = []
    for row in sheet.iter(name + "row"):
        cells = {}
        for cell in row.iter(name + "c"):
            value = cell.find(name + "v")
            if value is not None and value.text is not None:
                column = re.match("[A-Z]+", cell.get("r", "")).group()  # type: ignore[union-attr]
                text = value.text
                cells[column] = strings[int(text)] if cell.get("t") == "s" else text
        if cells.get("A", "").startswith(series + "_williams"):
            found.append((float(cells["B"]), cells["D"]))
    if not found:
        sys.exit(
            "the data do not match what this script expects: CEBS's workbook has the "
            f"series {series}"
        )
    require(
        found[0][0] == min(x for x, _ in found),
        f"the first row of {series} in CEBS's workbook holds its lowest median BMD",
    )
    return found[0]


def own_rows(data: Gse147072, published: tuple[float, str], rows: Rows) -> None:
    """CytePool's rule sets on DE-71's counts, then its points of departure on GO's
    sets: the probes it accepts among those BMDExpress modelled, against BMDExpress's
    filters on BMDExpress's own fits, and its points of departure (information)."""
    from cytepool.cube.pool import from_bulk

    chemical = data.chemical
    symbols = [data.annotation.symbol_of[p] for p in chemical.probes]
    cube = from_bulk(
        chemical.counts.astype(np.int64),
        samples=Table({"sample_id": chemical.samples, "dose": chemical.doses}),
        features=Table({"feature_id": chemical.probes, "symbol": symbols}),
    )
    modelled = set(data.subset)
    for rule in DOCUMENTS:
        result = dose_response(
            cube, Design(cube.samples, "~ 1"), dose=AXIS, rules=rule, rng=SEED
        )
        points = points_of_departure(
            result,
            gene_sets=data.annotation.sets,
            rules=list(RULES),
            id_column="symbol",
            n_random_collections=1000,
            rng=SEED,
        )
        table = result.table(result.groups[0], "rule_set")
        ours = {
            p
            for p, a in zip(
                table["feature_id"].tolist(), table["accepted"], strict=True
            )
            if a and p in modelled
        }
        theirs = passed_probes(data.categories[rule])
        annotated = {p for p in modelled if data.annotation.symbol_of[p] is not None}
        alike = sum((p in ours) == (p in theirs) for p in annotated)
        rows.information(
            f"DE-71, {rule}: CytePool's own fits, probes accepted alike among the "
            f"{len(annotated)} BMDExpress modelled with a GO gene",
            f"{BMDEXPRESS} category filters on its own fits",
            f"{alike / len(annotated):.3f}",
        )
        summary = points.summary
        if rule == "ntp_2018":
            row = summary["rule"].tolist().index(rule)
            sets = " and ".join(s.split(" ", 2)[0] for s in published[1].split("///"))
            rows.information(
                "DE-71, ntp_2018: NTP's lowest median BMD of an active GO biological "
                "process, BMDExpress's category analysis of 2020, against CytePool's on "
                "GO's release of 2026-08-05",
                "CEBS BMDs_for_GO_BPs.xlsx (Gwinn et al. 2020)",
                f"{published[0]:.3g} mg/kg ({sets}) against "
                f"{float(summary['point_of_departure'][row]):.3g} mg/kg "
                f"({summary['gene_set'][row]})",
            )
        for i in range(len(summary)):
            value = float(summary["point_of_departure"][i])
            text = "no value" if math.isnan(value) else f"{value:.3g} mg/kg"
            if summary["gene_set"][i]:
                text += f" ({summary['gene_set'][i]}"
                p = float(summary["random_collections_p_value"][i])
                text += ")" if math.isnan(p) else f"; random collections p = {p:.2g})"
            peak = float(summary["n_genes_in_first_mode"][i])
            if math.isfinite(peak):
                text += f" ({peak:.0f} genes in its peak)"
            rows.information(
                f"DE-71, {rule}: CytePool's own point of departure, {summary['rule'][i]}",
                "information",
                f"{text}, {int(summary['n_genes_entered'][i])} genes",
            )


# ---- Null and vehicle-only series -------------------------------------------------------

NULL_DESIGNS = {
    "9 doses x 3": (NINE_DOSES, 3),
    "4 doses x 3": ([0.0, 0.1, 1.0, 10.0], 3),
}
NULL_DATASETS = 600
VEHICLE_ONLY = ((0.0, 1.0, 2.0, 3.0), 6)  # Lee et al. 2024: 4 mock groups of 6 samples
VEHICLE_ONLY_DATASETS = 50
# 1,200 null cell types and 40 series of 50 runs give the permutation row 4 standard
# errors below the null share of about 0.03, so that a doubling of it would fail.
CHECK_DATASETS, CHECK_RUNS = 40, 50


def null_sets(ids: list[str], seed: Any) -> dict[str, list[str]]:
    """200 sets of 20 to 50 genes at random."""
    rng = np.random.default_rng(seed)
    return {
        f"set_{i:03d}": sorted(
            rng.choice(ids, int(rng.integers(20, 51)), replace=False).tolist()
        )
        for i in range(200)
    }


def points_of_null(
    cube: Cube, sets: dict[str, list[str]], path: str, seed: int
) -> list[np.ndarray]:
    """Which rules, in the order of RULES, give each cell type a point of departure;
    on the gate's path, a cell type whose gate passes fewer than 3 genes gets none,
    and its curves are not fitted."""
    design = Design(cube.samples, "~ 1")
    if path != "gate":
        result = dose_response(cube, design, dose=AXIS, rules=path, rng=seed)
        found = points_of_departure(
            result, gene_sets=sets, n_random_collections=0, rng=0
        ).summary
        return [
            np.isfinite(found["point_of_departure"][found["group_id"] == g])
            for g in result.groups
        ]
    gate = dose_response(cube, design, dose=AXIS, rng=seed)
    found = []
    for g in gate.groups:
        passing = (g, "gate") in gate.tables and int(
            np.count_nonzero(gate.table(g, "gate")["passes_gate"])
        ) >= 3
        if not passing:
            found.append(np.zeros(len(RULES), dtype=bool))
            continue
        full = dose_response(
            cube,
            design,
            dose=AXIS,
            models="epa",
            bmr=BenchmarkResponse.sd(1.349),
            groups=[g],
            rng=seed,
        )
        summary = points_of_departure(
            full, gene_sets=sets, n_random_collections=0, rng=0
        ).summary
        found.append(np.isfinite(summary["point_of_departure"]))
    return found


def null_rows(rows: Rows) -> None:
    """The share of cell types without responsive genes that get a point of departure
    by any rule (information), on the gate's path and under each rule set; on the
    vehicle-only design of Lee et al. (2024), the same and a control, their prefilter
    of a Williams p-value below 0.05 and a 1.5-fold change without the ANOVA test,
    which must pass 3 genes in more than 5% plus 4 binomial SEs of the cell types;
    and permutation_check of points of departure under ETAP's rule set on null series,
    whose share of runs with a gene-set value must lie within 4 standard errors of the
    share of null cell types with one."""
    from cytepool._rule_sets import largest_log2_fold_changes, passes_prefilter
    from cytepool.stats.trend_tests import williams_trend_test

    null_shares: dict[tuple[str, str], np.ndarray] = {}
    for cell, (name, (doses, replicates)) in enumerate(NULL_DESIGNS.items()):
        shares: dict[str, list[np.ndarray]] = {path: [] for path in PATHS}
        for dataset in range(NULL_DATASETS):
            cube, _ = simulate_dose_series(
                doses,
                replicates=replicates,
                cell_types=2,
                n_genes=1000,
                responsive=0.0,
                unit="mg/kg",
                rng=np.random.default_rng([SEED, 1, cell, dataset]),
            )
            sets = null_sets(
                cube.features["feature_id"].tolist(), [SEED, 2, cell, dataset]
            )
            for path in PATHS:
                shares[path] += points_of_null(cube, sets, path, dataset)
        for path in PATHS:
            null_shares[(name, path)] = np.array(shares[path])
            found = null_shares[(name, path)].any(axis=1).astype(float)
            se = math.sqrt(max(found.mean() * (1 - found.mean()), 1e-12) / found.size)
            rows.information(
                f"null series, {name}, {path}: cell types with a point of departure by any rule",
                f"seed [{SEED}, 1, {cell}, dataset]",
                f"{found.mean():.3f} of {found.size} (SE {se:.3f})",
            )
    (doses, replicates) = VEHICLE_ONLY
    for cells in (30.0, 500.0):
        shares = {path: [] for path in PATHS}
        prefilter = []
        for dataset in range(VEHICLE_ONLY_DATASETS):
            cube, _ = simulate_dose_series(
                doses,
                replicates=replicates,
                cell_types=2,
                cells=cells,
                n_genes=1000,
                responsive=0.0,
                unit="mg/kg",
                rng=np.random.default_rng([SEED, 5, int(cells), dataset]),
            )
            sets = null_sets(
                cube.features["feature_id"].tolist(), [SEED, 6, int(cells), dataset]
            )
            for path in PATHS:
                shares[path] += points_of_null(cube, sets, path, dataset)
            labels = np.searchsorted(
                doses, np.asarray(cube.samples["dose"], dtype=np.float64)
            )
            for g in range(2):
                counts = np.asarray(cube.layer("counts", g), dtype=np.float64)
                _, values = etap_values(counts)
                p = williams_trend_test(
                    np.asarray(cube.samples["dose"], dtype=np.float64),
                    values,
                    n_permutations=1000,
                    rng=dataset,
                ).p_value
                changes = largest_log2_fold_changes(values, labels, len(doses))
                prefilter.append(
                    int(np.count_nonzero(passes_prefilter(p, changes))) >= 3
                )
        label = f"vehicle-only series in 4 mock dose groups of 6 (Lee et al. 2024), {cells:g} cells per profile"
        for path in PATHS:
            found = np.array(shares[path]).any(axis=1).astype(float)
            rows.information(
                f"{label}, {path}: cell types with a point of departure by any rule",
                f"seed [{SEED}, 5, {cells:g}, dataset]",
                f"{found.mean():.3f} of {found.size}",
            )
        found = np.array(prefilter, dtype=float)
        rows.above(
            f"{label}: control, cell types where the Williams plus 1.5-fold prefilter "
            "alone passes 3 genes, against 5% plus 4 binomial SEs",
            "the truth",
            float(found.mean()),
            0.05 + 4 * math.sqrt(0.05 * 0.95 / found.size),
        )
    # permutation_check of points of departure on null series of 9 doses x 3, under
    # ETAP's rule set, where a few percent of null cell types get a point of
    # departure: permuted doses must give one as often.
    doses, replicates = NULL_DESIGNS["9 doses x 3"]
    runs_share = []
    for dataset in range(CHECK_DATASETS):
        cube, _ = simulate_dose_series(
            doses,
            replicates=replicates,
            cell_types=1,
            n_genes=1000,
            responsive=0.0,
            unit="mg/kg",
            rng=np.random.default_rng([SEED, 7, 0, dataset]),
        )
        sets = null_sets(cube.features["feature_id"].tolist(), [SEED, 8, 0, dataset])
        result = dose_response(
            cube, Design(cube.samples, "~ 1"), dose=AXIS, rules="etap_2024", rng=dataset
        )
        points = points_of_departure(
            result, gene_sets=sets, rules=list(DOCUMENTS), n_random_collections=0, rng=0
        )
        check = permutation_check(points, n_permutations=CHECK_RUNS, rng=dataset)
        table = check.table(result.groups[0])
        values = np.column_stack(
            [np.asarray(table[f"point_of_departure_{r}"]) for r in DOCUMENTS]
        )
        runs_share.append(float(np.mean(np.isfinite(values).any(axis=1))))
    # The null cell types' share with a value by a gene-set rule, the first two of
    # RULES, as the runs count them.
    null = null_shares[("9 doses x 3", "etap_2024")][:, :2].any(axis=1)
    a, b = float(np.mean(runs_share)), float(null.mean())
    # The runs of one series share its data, so their share's error is that of the
    # mean over series.
    binomial = max(b * (1 - b), 1 / null.size)
    se = math.sqrt(
        binomial / null.size
        + max(float(np.var(runs_share, ddof=1)), binomial / CHECK_RUNS) / CHECK_DATASETS
    )
    rows.bounded(
        f"permutation_check of points of departure under etap_2024, {CHECK_DATASETS} "
        f"null series of 9 doses x 3, {CHECK_RUNS} runs each: the share of runs with a "
        f"gene-set point of departure, {a:.3f}, against the share of {null.size:,} "
        f"null cell types with one, {b:.3f}",
        f"seed [{SEED}, 7, 0, dataset]; within 4 SEs",
        abs(a - b),
        4 * se,
    )


# ---- Fixtures, benchmark and main --------------------------------------------------------


def write_fixtures(
    edges: list[dict[str, Any]],
    edge_r: list[dict[str, Any]],
    vectors: list[np.ndarray],
    modes: list[dict[str, Any]],
    data: Gse147072,
    tables: dict[str, Any],
) -> None:
    """The edge cases with R's values, the first modes' vectors with R's bandwidth,
    bump and root, and a slice of DE-71's roll-up against BMDExpress."""
    FIXTURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    rules = {
        "cases": [
            {"input": case, "r": their["cells"][0]}
            for case, their in zip(edges, edge_r, strict=True)
        ],
        "modes": [
            {"bmd": texts(v), **their} for v, their in zip(vectors, modes, strict=True)
        ],
    }
    (FIXTURE_DIRECTORY / "rules.json").write_text(json.dumps(rules) + "\n")
    rollup = {}
    for rule in DOCUMENTS:
        ordered = sorted(passed_probes(data.categories[rule]))
        genes = genes_of_probes(data, rule, ordered)
        theirs = [row for row in tables[rule]["sets"] if row["n"] >= 3][:40]
        names = {row["set"] for row in theirs}
        rollup[rule] = {
            "genes": {
                "symbol": genes["symbol"].tolist(),
                "bmd": texts(genes["bmd"]),
                "bmdl": texts(genes["bmdl"]),
                "bmdu": texts(genes["bmdu"]),
            },
            "sets": {name: data.annotation.sets[name] for name in sorted(names)},
            "bmdexpress": [
                {
                    k: (texts([v])[0] if isinstance(v, float) else v)
                    for k, v in row.items()
                }
                | {"medians": texts(row["medians"])}
                for row in theirs
            ],
        }
    (FIXTURE_DIRECTORY / "bmdexpress.json").write_text(
        json.dumps({"platform": data.annotation.platform, "documents": rollup}) + "\n"
    )
    for path in sorted(FIXTURE_DIRECTORY.glob("*.json")):
        print(
            f"wrote {path.relative_to(FIXTURE_DIRECTORY.parents[2])} ({path.stat().st_size:,} bytes)"
        )


def benchmark() -> None:
    """points_of_departure of 11 cell types of 2,000 genes that enter, 10,000 sets of
    10 to 200 genes of 15,000 measured and 1,000 random collections each, and one
    permutation run of points of departure on a cell type of 10,000 genes."""
    rng = np.random.default_rng(SEED)
    ids = [f"g{i:05d}" for i in range(15_000)]
    sets = {
        f"s{i:05d}": rng.choice(ids, int(rng.integers(10, 201)), replace=False).tolist()
        for i in range(10_000)
    }
    m = np.array([len(v) for v in sets.values()], dtype=np.int64)
    bmd = np.sort(10.0 ** rng.uniform(-2, 2, 2000))
    start = time.perf_counter()
    for k in range(11):
        random_collections(
            DOCUMENTS, m, 15_000, bmd, bmd / 2, 0.01, 1000, np.random.default_rng(k)
        )
    seconds = time.perf_counter() - start
    print(
        f"random collections: 11 cell types x 1,000 collections of 10,000 sets, 2,000 genes entered: {seconds:.1f} s ({seconds / 11:.2f} s per cell type)"
    )
    cube, _ = simulate_dose_series(
        NINE_DOSES,
        replicates=3,
        cell_types=1,
        n_genes=10_000,
        responsive=0.2,
        unit="mg/kg",
        rng=SEED,
    )
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="epa",
        bmr=BenchmarkResponse.sd(1.349),
        rng=1,
    )
    points = points_of_departure(result, rules=["25th_gene"])
    for runs in (1, 5):
        start = time.perf_counter()
        permutation_check(points, n_permutations=runs, rng=1)
        print(
            f"permutation_check of points of departure, 10,000 genes, {runs} run(s) and the true doses: {time.perf_counter() - start:.1f} s"
        )


def data_directory(given: Path | None) -> Path:
    directory = (
        given
        or (
            Path(os.environ["POINTS_OF_DEPARTURE_DATA"])
            if os.environ.get("POINTS_OF_DEPARTURE_DATA")
            else None
        )
        or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "cytepool-validation"
        / "points_of_departure"
    )
    repository = Path(__file__).resolve().parents[1]
    require(
        repository not in directory.resolve().parents
        and directory.resolve() != repository,
        "the data directory lies outside the repository",
    )
    return directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write-fixtures", action="store_true", help="write fixtures")
    parser.add_argument(
        "--benchmark", action="store_true", help="time points_of_departure"
    )
    parser.add_argument("--data", type=Path, default=None, help="the data directory")
    arguments = parser.parse_args()
    if arguments.benchmark:
        benchmark()
        return 0
    directory = data_directory(arguments.data)
    fetch(directory)
    chemical = read_de71(directory)
    annotation = read_annotation(directory, chemical.probes)
    print(
        f"GO release 2026-08-05: {len(annotation.sets):,} biological processes with a gene of the "
        f"platform; {sum(s is not None for s in annotation.symbol_of.values()):,} of {N_PROBES:,} "
        f"probes map to {len(annotation.platform):,} rat genes"
    )
    rows = Rows()
    data = run_bmdexpress(chemical, annotation)
    print(f"{BMDEXPRESS} ({data.version}): {data.seconds:.0f} s")
    tables = compare_bmdexpress(data, rows)
    cases = series()
    found = runs(cases)
    edges = edge_cases()
    vectors = [
        np.asarray(run.points.table(group, "genes")["bmd"])
        for run in found
        for group in analysed_groups(run.points)
        if len(run.points.table(group, "genes")) >= 25
    ] + [
        vector(case["cells"][0]["bmd"])
        for case in edges
        if case["sets"] is None and len(case["cells"][0]["bmd"]) >= 25
    ]
    gate_run = next(
        run for run in found if run.case.name == "nine doses" and run.path == "gate"
    )
    synthetics = synthetic_nulls()
    payload = {
        "cases": [case_for_r(run) for run in found] + edges,
        "tables": tables_for_r(tables),
        "modes": [texts(v) for v in vectors],
        "nulls": [null_for_r(gate_run)] + [null.payload for null in synthetics],
        "dromics": dromics_for_r(gate_run),
    }
    theirs = run_r(R_PROGRAM, payload)
    print("Reference: " + ", ".join(f"{k} {v}" for k, v in theirs["versions"].items()))
    simulated = len(found)
    compare_cases(
        [f"{run.case.name}, {run.path}" for run in found],
        [ours_of_run(run) for run in found],
        theirs["cases"][:simulated],
        rows,
        "simulated series",
    )
    compare_cases(
        [case["name"] for case in edges],
        [ours_of_edge(case) for case in edges],
        theirs["cases"][simulated:],
        rows,
        "edge tables",
    )
    compare_tables(tables, theirs["tables"], annotation, rows)
    compare_first_modes(vectors, theirs["modes"], rows)
    random_rows(gate_run, theirs["nulls"][0], rows)
    for null, their in zip(synthetics, theirs["nulls"][1:], strict=True):
        compare_synthetic_null(null, their, rows)
    compare_dromics(gate_run, theirs["dromics"], rows)
    compare_without_top_dose(gate_run, rows)
    for run in found:
        if run.case.name == "four doses" and run.path in ("gate", "etap_2024"):
            compare_permutation_run(run, rows)
    own_rows(data, ntp_published(directory, "DE71_Liver"), rows)
    null_rows(rows)
    print("| check | reference | value | tolerance | result |")
    print("| --- | --- | --- | --- | --- |")
    for row in rows.rows:
        print("| " + " | ".join(row) + " |")
    if arguments.write_fixtures:
        if rows.failed:
            print("not writing fixtures: some checks failed")
        else:
            write_fixtures(
                edges,
                theirs["cases"][simulated:],
                vectors,
                theirs["modes"],
                data,
                tables,
            )
    print(f"{len(rows.rows)} checks, {rows.failed} failed")
    return 1 if rows.failed else 0


if __name__ == "__main__":
    sys.exit(main())
