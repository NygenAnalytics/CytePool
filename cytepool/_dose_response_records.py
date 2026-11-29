"""Records of dose-response runs: one per cell type, in the shape of OECD's reporting
module for benchmark-dose analyses of omics data, and a methods paragraph.

A regulator who receives a transcriptomic point of departure has to judge what was
done to the data and to be able to run it again. The OECD Omics Reporting Framework
lists what a benchmark-dose analysis reports, in 31 items of its module 4.3, from the
input data and the software to the models, the benchmark responses and the files
handed over (OECD 2023); US EPA's ETAP reports carry it as an appendix (US EPA 2024,
Sec. 3.7). The module has no field for what a pseudobulk analysis adds: the cells
pooled per profile, voom's weights, the moderation's prior and random effects, and
no regulatory document defines dose response per cell type (Mitchell et al. 2025).
FDA asks for the software's version and build (US FDA 2015), ICH E9 for software
whose testing is documented (ICH 1998, Sec. 5.8).

``dose_response_record`` assembles the record of one cell type from a result's
provenance and tables, which ``DoseResponseResult.record`` returns:
https://docs.nygen.io/CytePool/reference/dose-response-records lists its keys and
https://docs.nygen.io/CytePool/statistics/potency#dose-response-records explains how
to use it. ``methods_text`` writes the methods paragraph of a run, with the works it
cites. :func:`~cytepool.write_dose_response_records` writes the records of every cell
type with the tables behind them. ``relevant``, ``spiked``, ``separated`` and
``first_failed_rule`` compute R-ODAF's three filters of genes on arrays (Verheijen et
al. 2022, Sec. 4.2), which a record checks on the genes its run selected.

References:
    ICH (1998). Statistical Principles for Clinical Trials. ICH guideline E9, Step 4
    version dated 5 February 1998. International Council for Harmonisation.

    Mitchell CA, Wehmas L, Rouquie D, Caiment F, Currie RA, Crute CE (2025).
    Navigating complexity in modern toxicology: the role of omics in short-term in
    vivo studies. Toxicological Sciences 208, 32-37. doi:10.1093/toxsci/kfaf120

    OECD (2023). OECD Omics Reporting Framework (OORF): Guidance on reporting
    elements for the regulatory use of omics data from laboratory-based toxicology
    studies. OECD Series on Testing and Assessment 390. OECD Publishing.
    doi:10.1787/6bb2e6ce-en

    US EPA (2024). Standard Methods for Development of EPA Transcriptomic Assessment
    Products (ETAPs). EPA/600/X-23/083, US Environmental Protection Agency, Office of
    Research and Development. doi:10.23645/epacomptox.25365496

    US FDA (2015). Statistical Software Clarifying Statement, 6 May 2015. US Food and
    Drug Administration. https://www.fda.gov/media/109552/download

    Verheijen MCT, Meier MJ, Asensio JO, Gant TW, Tong W, Yauk CL, Caiment F (2022).
    R-ODAF: omics data analysis framework for regulatory application. Regulatory
    Toxicology and Pharmacology 131, 105143. doi:10.1016/j.yrtph.2022.105143
"""

import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from ._messages import close_matches, listing
from ._reruns import recorded_arguments
from ._rule_sets import (
    ANOVA_FDR,
    BY_NAME,
    ETAP_2024,
    ETAP_PASSING_SAMPLES,
    FOLD_CHANGE,
    MODELS,
    N_PERMUTATIONS,
    NTP_COVERAGE,
    SET_GENES,
    WILLIAMS_P,
)
from .benchmark_responses import SD, BenchmarkResponse
from .dose_designs import INFERENTIAL
from .dose_responses import (
    BENCHMARK_DOSES,
    GATE,
    RULE_SET,
    DoseResponseResult,
    axis_text,
    gate_text,
)
from .normalization import _row_quantiles, cpm, median_ratio_size_factors
from .permutation_checks import PermutationCheck
from .stats._benchmark_dose_flags import check_texts
from .stats._dose_curve_models import bound_texts
from .stats._points_of_departure import MIN_GENES
from .stats.dose_curves import CONSTANT
from .stats.potency import BOUNDS, STATUSES
from .table import Table
from .transcriptomic_points_of_departure import PointsOfDeparture

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.intp]

FORMAT = "cytepool.dose_response_record"
"""The ``format`` of a record."""

FORMAT_VERSION = 1
"""The ``format_version`` of a record: a change to its keys or their meaning raises
it, since OECD may add a module for single-cell data."""

STUDY_CONDITIONS = ("species", "strain", "sex", "age", "route", "exposure", "tissue")
"""What the analyst may state about the study, which the samples cannot show."""

NOT_APPLICABLE = "NA"

REPOSITORY = "https://github.com/NygenAnalytics/CytePool"
DOCUMENTATION = "https://docs.nygen.io/CytePool/"
NOT_FOR_DOWNLOAD = "this library is not available for download"

OECD_ITEMS = {
    "4.3.1.1": "Data Input",
    "4.3.1.2": "Metadata Input",
    "4.3.2.1": "Software",
    "4.3.2.2": "Operating System",
    "4.3.2.3": "Additional Libraries Used",
    "4.3.2.4": "Software Availability",
    "4.3.3.1": "Dose Levels",
    "4.3.3.2": "Annotation for Model Substrate Data (MSD)",
    "4.3.3.3": "Version of Platform Annotation that Corresponds to Technology",
    "4.3.4.1": "Statistical Test Performed to Identify Dose-Responsive MSD",
    "4.3.4.2": "Statistical Threshold Applied",
    "4.3.4.3": "Statistical Multiple Testing Correction Method",
    "4.3.4.4": "Additional Statistical Test Parameters",
    "4.3.4.5": "Additional Filtering",
    "4.3.5.1": "BMD Modelling Approach",
    "4.3.5.2": "Method for Final Estimation of MSD BMD",
    "4.3.5.3": "List of Models Fit to the Data",
    "4.3.5.4": "Model Averaging Approach",
    "4.3.5.5": "Method for Determining Benchmark Response (BMR; a.k.a. BMR Type)",
    "4.3.5.6": "Benchmark Response (BMR, a.k.a. BMR factor)",
    "4.3.5.7": "Number of Filtering Iterations",
    "4.3.5.8": "Confidence Interval of the BMD (a.k.a. Confidence Level)",
    "4.3.5.9": "Power Parameter Restriction",
    "4.3.5.10": "Variance Assumption",
    "4.3.5.11": "Model Selection",
    "4.3.5.12": "Criteria to Identify Models that Extrapolate Outside the Dose Range",
    "4.3.6.1": "Biological Entity or Biological Set Annotation Used for the Analysis",
    "4.3.6.2": "MSD Acceptance Criteria for Use in Biological Entity or Set Analysis",
    "4.3.6.3": "Criteria for Identification of “Active” Biological Sets",
    "4.3.6.4": "Method of Estimating the BMD, BMDL and BMDU of the Individual "
    "Biological Entity or Biological Sets",
    "4.3.7.1": "Output and Supporting Files",
    "4.1.4.2": "Covariance",
    "4.1.5.3": "Effects Model",
}
"""The items a record reports, by their numbers in OECD (2023): module 4.3, and from
module 4.1 the covariance of samples and the effects model."""

# ETAP's study conditions (US EPA 2024, Sec. 3.4.2 and 3.4.3), beside which a record
# under rules="etap_2024" sets the analyst's statements of the same keys.
_ETAP_CONDITIONS = {
    "species": ("rat", "3.4.2"),
    "strain": ("Sprague Dawley (Crl:CD IGS)", "3.4.2"),
    "sex": ("male and female, at least four of each per dose group", "3.4.2"),
    "age": ("8 to 10 weeks at the first dose", "3.4.2"),
    "route": ("oral gavage, 5 or 10 ml/kg", "3.4.2"),
    "exposure": (
        "daily for five days, necropsy about 24 hours after the last",
        "3.4.3",
    ),
    "tissue": ("kidney, liver, adrenal gland, brain and other tissues", "3.4.3"),
}
_ETAP_REVIEW = (
    "ETAPs that follow the standardized methods receive internal review by at least "
    "two ORD technical experts; ETAPs with substantive modifications to the "
    "standardized methods also receive independent external peer review (US EPA "
    "2024, Sec. 3.8). Whether the departures listed here are substantive "
    "modifications is EPA's determination, not the record's."
)
_SCOPE = (
    "The pseudobulk profiles of one cell type, analysed as one data set: a "
    "stratified application of the methods named. No regulatory document defines "
    "dose response per cell type, so this record is not an NTP or ETAP assessment; "
    "a value for the study comes only from the study rule of points_of_departure, "
    "across the cell types."
)
_COVARIANCE_STATEMENT = (
    "Each sample's cells of the cell type are summed into one profile, so cells "
    "never enter as replicates. Samples processed or housed together (the same day, "
    "lane, chip or cage, littermates) may covary in ways the data do not record; "
    "stating them is the analyst's part."
)
_VERSION = re.compile(r"\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?")
_LOCAL = re.compile(r"\+g(?P<commit>[0-9a-f]+)(?P<changed>\.d\d{8})?")

# Verheijen et al. (2022), Fig. 2 and Sec. 4.2: R-ODAF's rules for RNA-seq data.
RELEVANT_CPM = 1.0
"""The CPM that a replicate reaches to count as expressed."""
RELEVANT_SHARE = 0.75
"""The share of a condition's replicates that are expressed for relevance."""
SPIKE_FACTOR = 1.4
SPIKE_EXPONENT = -0.66
"""A spike is a replicate holding more than ``1.4 n^-0.66`` of the condition's total."""

MEETS, RELEVANCE, SPURIOUS_SPIKE, THIRD_QUARTILE = 0, 1, 2, 3
"""The codes of :func:`first_failed_rule`: the rules in the order R-ODAF applies
them."""

_R_ODAF_SOURCE = (
    "the Regulatory Omics Data Analysis Framework (R-ODAF; Verheijen et al. 2022, "
    "Fig. 2 and Sec. 4.2)"
)
_READS = (
    "reads are properties of each sequencing library, which a cube does not hold; "
    "samples.tsv gives each profile's counts and cells"
)
_R_ODAF_SAMPLE_RULES = (
    ("read depth", "at least 5 million reads per sample", _READS),
    (
        "base quality",
        "at least 70% of bases above Q30, and forward and reverse reads within 25%",
        _READS,
    ),
    ("alignment", "at least 70% of reads aligned", _READS),
    (
        "outlier samples",
        "each sample clusters with its replicates on a PCA plot",
        "a visual judgement; leave outlier samples out of the design first",
    ),
)
_R_ODAF_GENE_RULES = {
    RELEVANCE: (
        "relevance",
        "75% or more of the replicates of the vehicle or the dose at 1 CPM or more",
    ),
    SPURIOUS_SPIKE: (
        "spurious spike",
        "no replicate holding more than 1.4 n^-0.66 of its group's normalized count "
        "of the gene, in the vehicle or the dose",
    ),
    THIRD_QUARTILE: (
        "third quartile",
        "the median of the vehicle or the dose above the third quartile of the other",
    ),
}
_R_ODAF_FDR = 0.01


# ---------------------------------------------------------------------------------
# The arguments.
# ---------------------------------------------------------------------------------


def checked_extras(
    result: DoseResponseResult,
    points_of_departure: Any,
    permutation_check: Any,
    study_conditions: Any,
) -> dict[str, str] | None:
    """Refuse points of departure or a permutation check of another result, and
    statements of the study that are not text under the documented keys; return the
    statements as a new dict, or None.

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For points of departure or a check of another run, or a key that
            is not one of ``STUDY_CONDITIONS``.
    """
    if not isinstance(result, DoseResponseResult):
        raise TypeError(
            "result must be a DoseResponseResult, from dose_response, got "
            f"{type(result).__name__}"
        )
    if points_of_departure is not None:
        if not isinstance(points_of_departure, PointsOfDeparture):
            raise TypeError(
                "points_of_departure must be a PointsOfDeparture, from "
                f"points_of_departure(result), got {type(points_of_departure).__name__}"
            )
        source = points_of_departure.result
        if source is None or source.provenance != result.provenance:
            raise ValueError(
                "points_of_departure were computed from another run of "
                "dose_response; pass those of this result, points_of_departure(result)"
            )
    if permutation_check is not None:
        if not isinstance(permutation_check, PermutationCheck):
            raise TypeError(
                "permutation_check must be a PermutationCheck, from "
                f"permutation_check(result), got {type(permutation_check).__name__}"
            )
        if permutation_check.provenance["result"] != _checked_run(result):
            raise ValueError(
                "permutation_check checked another run of dose_response; pass the "
                "check of this result, permutation_check(result)"
            )
    if study_conditions is None:
        return None
    if not isinstance(study_conditions, Mapping):
        raise TypeError(
            "study_conditions must be a mapping of a condition to text, such as "
            f"{{'species': 'mouse'}}, got {type(study_conditions).__name__}"
        )
    stated = {}
    for key, value in study_conditions.items():
        if key not in STUDY_CONDITIONS:
            raise ValueError(
                f"study_conditions has the unknown key {key!r}; the keys are "
                f"{listing(STUDY_CONDITIONS)}{close_matches(str(key), STUDY_CONDITIONS)}"
            )
        if not isinstance(value, str):
            raise TypeError(
                f"study_conditions[{key!r}] must be text, got {type(value).__name__}"
            )
        stated[key] = value
    return stated


def _checked_run(result: DoseResponseResult) -> dict[str, Any]:
    """What a permutation check records of the result it checked."""
    provenance = result.provenance
    return {
        "cube": provenance["cube"]["fingerprint"],
        "gate": result.gate,
        "seed": result.settings["seed"],
        "settings": result.settings,
        "analysis_settings": provenance["analysis_settings"],
    }


# ---------------------------------------------------------------------------------
# The record.
# ---------------------------------------------------------------------------------


def dose_response_record(
    result: DoseResponseResult,
    group: str,
    *,
    points_of_departure: PointsOfDeparture | None = None,
    permutation_check: PermutationCheck | None = None,
    study_conditions: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The record of one cell type of a result, as a new dict that JSON writes
    without NaN or infinities; ``DoseResponseResult.record`` documents it."""
    stated = checked_extras(
        result, points_of_departure, permutation_check, study_conditions
    )
    run = _Run(result, group, points_of_departure, permutation_check)
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "group_id": group,
        "status": run.entry["status"],
        "tested": run.entry["tested"],
        "reason": run.entry["reason"],
        "scope": _SCOPE,
        "oecd_2023": {
            "framework": "OECD Omics Reporting Framework (OORF), OECD Series on "
            "Testing and Assessment No. 390, ENV/CBC/MONO(2023)41, "
            "doi:10.1787/6bb2e6ce-en: module 4.3 and items 4.1.4.2 and 4.1.5.3",
            "items": _oecd_items(run),
        },
        "pseudobulk": _pseudobulk(run),
        "r_odaf": _r_odaf_statement(run),
        "rule_set": _rule_set_section(run, stated),
        "permutation_check": _permutation_section(run),
        "results": _results(run),
        "run_time": _run_time(run),
        "rerun": _rerun(run),
        "study_conditions": stated,
    }


class _Run:
    """What the record of one cell type reads: the result's provenance, the cell
    type's entry and summary row, and the extras."""

    def __init__(
        self,
        result: DoseResponseResult,
        group: str,
        pods: PointsOfDeparture | None,
        check: PermutationCheck | None,
    ) -> None:
        self.result = result
        self.group = group
        self.provenance = result.provenance
        self.settings = self.provenance["settings"]
        self.options = self.provenance["analysis_settings"] or {}
        self.entry = next(
            e for e in self.provenance["groups"] if e["group_id"] == group
        )
        row = result.summary["group_id"].tolist().index(group)
        self.summary = _rows(result.summary.take([row]))[0]
        self.pods = pods
        self.check = check
        self.rules = self.settings.get("rules")
        self.scores = self.provenance["scores"]

    @property
    def tested(self) -> bool:
        return bool(self.entry["tested"])

    @property
    def has_curves(self) -> bool:
        """Whether the cell type has curves: of the models named, or of the rule
        set."""
        if self.rules is not None:
            # The rule set fits curves to the genes that pass its prefilter.
            return bool(self.entry["rule_set"]["n_genes_passing_prefilter"])
        curves = self.entry.get("curves")
        return curves is not None and curves["n_genes"] > 0

    def no_curves(self) -> str:
        """Why the cell type has no curves."""
        if self.rules is not None:
            status = self.entry["rule_set"]["status"]
            if status != "analysed":
                return f"the rule set modelled no gene in the cell type: {status}"
            return "no gene passes the rule set's prefilter"
        if self.settings["models"] is None:
            return "dose_response ran without models or rules"
        return f"the cell type has no curves: {self.entry['curves']['reason']}"

    def rule_texts(self) -> dict[str, str]:
        """The rule set's settings and the steps it does not apply, each in words, by
        name."""
        rule_set = BY_NAME[self.rules]
        return {s.setting: s.value for s in (*rule_set.settings, *rule_set.not_applied)}

    @property
    def has_benchmark_doses(self) -> bool:
        return self.entry.get("benchmark_doses") is not None

    def table(self, name: str) -> Table | None:
        """The cell type's table, or None where it has none."""
        try:
            return self.result.table(self.group, name)
        except KeyError:
            return None


def _item(report: Any) -> dict[str, Any]:
    return {"report": report}


def _na(reason: str) -> dict[str, Any]:
    return {"report": NOT_APPLICABLE, "reason": reason}


def _oecd_items(run: _Run) -> dict[str, dict[str, Any]]:
    """Each item of OECD (2023) with its title and what the run did."""
    reports = {
        "4.3.1.1": _data_input(run),
        "4.3.1.2": _metadata_input(run),
        "4.3.2.1": _software(run),
        "4.3.2.2": _item(run.provenance["environment"]),
        "4.3.2.3": _item(_libraries(run)),
        "4.3.2.4": _item(_availability(run.provenance["versions"]["cytepool"])),
        "4.3.3.1": _item(_dose_levels(run)),
        "4.3.3.2": _item(_values(run)),
        "4.3.3.3": _platform(run),
        **_prefilter_items(run),
        **_curve_items(run),
        **_gene_set_items(run),
        "4.3.7.1": _item(
            "write_dose_response_records writes this record with the tables behind "
            "it and the methods paragraph, and lists each file in manifest.json with "
            "its description, its rows and columns, and its SHA-256"
        ),
        "4.1.4.2": _item(_covariance(run)),
        "4.1.5.3": _item(_effects_model(run)),
    }
    return {
        number: {"item": title, **reports[number]}
        for number, title in OECD_ITEMS.items()
    }


def _data_input(run: _Run) -> dict[str, Any]:
    cube = run.provenance["cube"]
    if run.scores is not None:
        return _item(
            {
                "scores": {
                    key: run.scores[key] for key in ("type", "method", "settings")
                },
                "n_scores": len(run.scores["names"]),
                "cube": None if cube is None else cube["fingerprint"],
                "cell_type": run.group,
            }
        )
    return _item(
        {
            "cube": cube["fingerprint"],
            "cube_provenance": cube["provenance"],
            "layer": run.provenance["layer"],
            "cell_type": run.group,
        }
    )


def _metadata_input(run: _Run) -> dict[str, Any]:
    design = run.result.design
    report: dict[str, Any] = {
        "samples": "the cube's sample table, matched to the design's rows by "
        "sample_id; samples.tsv gives each sample's cells, counts and use",
        "dose_column": run.settings["dose"]["column"],
    }
    if design is not None:
        report["design_variables"] = list(design.model_matrix.variables)
        report["random_effects"] = [str(effect) for effect in design.random]
    report["batch"] = run.settings["batch"]
    return _item(report)


def _software(run: _Run) -> dict[str, Any]:
    functions = ["cytepool.dose_response"]
    if run.pods is not None:
        functions.append("cytepool.points_of_departure")
    if run.check is not None:
        functions.append("cytepool.permutation_check")
    return _item(
        {
            "name": "CytePool",
            "version": run.provenance["versions"]["cytepool"],
            "functions": functions,
            "analysis": run.provenance["method"],
        }
    )


def library_link(name: str, version: str) -> str:
    """Where to download a version of a library, or OECD's words for a library
    that has no download (OECD 2023, Sec. 4.3.2)."""
    if name == "python":
        found = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version)
        if found is None:
            return NOT_FOR_DOWNLOAD
        return f"https://www.python.org/downloads/release/python-{''.join(found.groups())}/"
    if _VERSION.fullmatch(version):
        return f"https://pypi.org/project/{name}/{version}/"
    base, _, local = version.partition("+")
    found = _LOCAL.fullmatch("+" + local) if local else None
    if name != "cytepool" or found is None:
        return NOT_FOR_DOWNLOAD
    link = f"{REPOSITORY}/tree/{found['commit']}"
    if found["changed"]:
        return f"{link} (built from a working tree with changes after that commit)"
    return link


def _libraries(run: _Run) -> list[dict[str, Any]]:
    versions = run.provenance["versions"]
    environment = run.provenance["environment"]
    found = [
        {
            "name": name,
            "version": versions[name],
            "download": library_link(name, versions[name]),
        }
        for name in ("numpy", "numba")
    ]
    found[0]["blas"] = environment["blas"]
    found.append(
        {
            "name": "llvmlite",
            "version": environment["llvmlite"],
            "download": library_link("llvmlite", environment["llvmlite"]),
        }
    )
    found.append(
        {
            "name": "Python",
            "version": versions["python"],
            "implementation": environment["python_implementation"],
            "download": library_link("python", versions["python"]),
        }
    )
    return found


def _availability(version: str) -> dict[str, Any]:
    return {
        "source": REPOSITORY,
        "download": library_link("cytepool", version),
        "licence": "BSD-3-Clause",
        "documentation": DOCUMENTATION,
        "validation": f"{DOCUMENTATION}validation",
    }


def _used_samples(run: _Run) -> Table:
    samples = run.result.design_report.samples.filter(group_id=run.group)
    return samples.filter(np.asarray(samples["used"], dtype=bool))


def _left_out_by_rules(run: _Run) -> list[float]:
    record = run.entry.get("rule_set")
    return [] if record is None else list(record["dose_levels_left_out"])


def _dose_levels(run: _Run) -> dict[str, Any]:
    """Each dose group of the design with the samples the cell type kept, and
    whether the analysis read it, with the reason when not."""
    axis = run.settings["dose"]
    used = _used_samples(run)
    compared = set(run.entry["doses"])
    left_out = set(_left_out_by_rules(run))
    levels = []
    for dose in run.result.design_report.doses.filter(group_id=run.group)[
        "dose"
    ].tolist():
        ids = [
            sample
            for sample, level in zip(
                used["sample_id"].tolist(), used["dose"].tolist(), strict=True
            )
            if level == dose
        ]
        entry: dict[str, Any] = {"dose": dose, "n": len(ids), "samples": ids}
        if not run.tested:
            entry["reason"] = f"the cell type was not tested: {run.entry['reason']}"
        elif dose in left_out:
            entry["reason"] = (
                f"left out by ETAP's minimum of {ETAP_PASSING_SAMPLES} passing samples"
            )
        elif dose not in compared:
            entry["reason"] = (
                "no sample of the cell type kept (min_cells, min_counts)"
                if not ids
                else "the design cannot compare it with the vehicle"
            )
        entry["analysed"] = "reason" not in entry
        levels.append(entry)
    return {
        "unit": axis["unit"],
        "metric": axis["metric"],
        "axis": axis_text(run.result.dose, run.settings["spline_basis"]),
        "levels": levels,
    }


def _values(run: _Run) -> dict[str, Any]:
    features = ["feature_id"]
    if run.result.cube is not None and "symbol" in run.result.cube.features:
        features.append("symbol")
    if run.scores is not None:
        values = f"the {run.scores['type']} of each gene set or source, by {run.scores['method']}"
        features = ["gene_set" if run.scores["type"] == "PathwayScores" else "source"]
    elif run.rules is not None:
        values = (
            f"the rule set's tests and curves: {run.rule_texts()['values']}; the "
            f"gate beside them: {_log_cpm_text(run)}"
        )
    else:
        values = _log_cpm_text(run)
    report = {
        "features": "one value per feature and sample of the cell type; features are "
        "not merged before the tests and curves",
        "feature_ids": features,
        "values": values,
    }
    if run.pods is not None:
        report["merging"] = (
            "points_of_departure averages the BMD, BMDL and BMDU of the features of "
            f"one id of the column {run.pods.settings['id_column']!r}"
        )
    return report


def _log_cpm_text(run: _Run) -> str:
    """The values of the moderated tests, in words."""
    name = "voom's" if run.provenance["method"] != "limma_trend" else "the"
    factors = (
        "TMM normalization factors"
        if run.options.get("normalization") == "tmm"
        else "no normalization factors"
    )
    return (
        f"{name} log2 counts per million of the genes that pass the expression "
        f"filter, with {factors}"
    )


def _platform(run: _Run) -> dict[str, Any]:
    cube = run.provenance["cube"]
    source = None if cube is None else cube["provenance"].get("source")
    if source is None:
        return _item("not recorded in the cube: give from_cells or from_bulk a source")
    return _item(source)


def _prefilter_items(run: _Run) -> dict[str, dict[str, Any]]:
    if not run.tested:
        reason = f"the cell type was not tested: {run.entry['reason']}"
        return {
            number: _na(reason)
            for number in ("4.3.4.1", "4.3.4.2", "4.3.4.3", "4.3.4.4")
        } | {"4.3.4.5": _item(_filtering(run))}
    gate = run.settings["gate"]
    others = [test for test in run.entry["tests"]] + list(run.entry["contrast_tests"])
    if run.rules is not None:
        texts = run.rule_texts()
        steps = ("ANOVA pre-modelling test", "Williams' trend test", "fold change")
        test = {
            "rule_set": {step: texts[step] for step in steps},
            "gate": gate_text(gate),
            "other_tests": others,
        }
        threshold = (
            f"Williams' trend test p < {WILLIAMS_P:g}, not adjusted, and a change of "
            f"at least {FOLD_CHANGE:g}-fold; the cell type is analysed when a gene's "
            f"adjusted ANOVA p-value is below {ANOVA_FDR:g}; the gate beside them at "
            f"{100.0 * gate['fdr']:g}% FDR"
        )
        correction = (
            "Benjamini-Hochberg for the ANOVA pre-modelling test; none for Williams' "
            f"trend test; the gate: {run.provenance['gate_adjustment']}"
        )
    else:
        test = {"gate": gate_text(gate), "other_tests": others}
        threshold = f"adjusted p-value at most {gate['fdr']:g} (the gate's FDR)"
        correction = run.provenance["gate_adjustment"]
    return {
        "4.3.4.1": _item(test),
        "4.3.4.2": _item(threshold),
        "4.3.4.3": _item(correction),
        "4.3.4.4": _item(_test_parameters(run)),
        "4.3.4.5": _item(_filtering(run)),
    }


def _number(value: float) -> float | str | None:
    """A float as JSON writes it: NaN as null, infinities as text."""
    if math.isnan(value):
        return None
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    return value


def _test_parameters(run: _Run) -> dict[str, Any]:
    fit = run.entry["fit"] or {}
    d0 = float(run.summary["df_prior"])
    d = float(run.summary["df_residual"])
    share = 1.0 if math.isinf(d0) else d0 / (d0 + d)
    medians = run.provenance["method"] == "dream_voom" or bool(
        run.options.get("robust")
    )
    moderation = {
        "method": "empirical Bayes moderation of each gene's variance across the "
        "cell type's genes (limma)",
        "robust": run.options.get("robust", False),
        "df_prior": _number(d0),
        "df_residual": _number(d),
        "prior_share": _number(share),
        "note": (
            "df_prior and df_residual are medians over the genes, and so the prior's "
            "share d0 / (d0 + d)"
            if medians
            else "the prior's share of each moderated variance is d0 / (d0 + d)"
        )
        + "; result.fit(group).moderated.prior_variance gives the prior variance",
    }
    if run.provenance["method"] == "limma_trend":
        moderation["trend"] = True
    weights: dict[str, Any] = {}
    if run.provenance["method"] in ("limma_voom", "dream_voom"):
        weights["voom"] = {
            "precision_weights": True,
            "span": _number(float(fit.get("voom_span", math.nan))),
        }
    weights["quality_weights"] = run.options.get("quality_weights")
    weights["prior_weights"] = run.options.get("prior_weights")
    report: dict[str, Any] = {
        "spline": axis_text(run.result.dose, run.settings["spline_basis"]),
        "moderation": moderation,
        "weights": weights,
        "random_effects": [str(e) for e in run.result.design.random]
        if run.result.design is not None
        else [],
        "contrast_standard_errors": run.options.get("contrast_standard_errors"),
    }
    if run.entry["contrast_tests"]:
        report["multiple_contrast_tests"] = {
            "seed": run.settings["seed"],
            "p_values": "Monte Carlo integration of the multivariate t, with each "
            "p-value's standard error in the table",
        }
    if run.rules is not None:
        record = run.entry["rule_set"] or {}
        report["williams_permutations"] = {
            "n": N_PERMUTATIONS,
            "seed": record.get("seed"),
        }
    return report


def _filtering(run: _Run) -> Any:
    report: dict[str, Any] = {
        "min_cells": run.settings["min_cells"],
        "min_counts": run.settings["min_counts"],
    }
    if run.scores is None:
        report["expression_filter"] = (
            run.options.get("expression_filter") if run.options else None
        )
    fold = run.settings["gate"]["fold_change"]
    if fold is not None:
        report["fold_change"] = f"TREAT beyond {fold:g}-fold at one dose or more"
    if run.rules is not None:
        texts = run.rule_texts()
        report["rule_set"] = {step: texts[step] for step in ("values", "fold change")}
    return report


def _curve_items(run: _Run) -> dict[str, dict[str, Any]]:
    numbers = [n for n in OECD_ITEMS if n.startswith("4.3.5.")]
    if not run.has_curves:
        return {n: _na(run.no_curves()) for n in numbers}
    fitter = run.provenance["curves"]
    if run.rules is not None:
        texts = run.rule_texts()
        fits = run.result.curve_fits(run.group)
        model_set, variance = MODELS, CONSTANT
        fitted, not_fitted = list(fits.models), dict(fits.models_not_fitted)
        choice = texts["model choice"]
        given = [BenchmarkResponse.sd(BY_NAME[run.rules].bmr_sd)]
    else:
        curves = run.entry["curves"]
        model_set, variance = run.settings["models"], curves["variance"]
        fitted, not_fitted = curves["models"], curves["models_not_fitted"]
        choice = (
            "the model of lowest AICc"
            if run.settings["selection"] is None
            else "BMDS's recommended model, as pybmds 25.2 chooses it "
            f"(selection={run.settings['selection']!r})"
        )
        given = [BenchmarkResponse(**bmr) for bmr in run.settings["bmr"] or []]
    fit = (
        "by maximum likelihood under constant variance"
        if variance == CONSTANT
        else "by generalized least squares on the cell type's dose-group means"
    )
    items = {
        "4.3.5.1": _item(
            "parametric: each gene's values fitted with the models of the set "
            f"{model_set!r}, {fit}"
        ),
        "4.3.5.2": _item(f"one model per gene: {choice}"),
        "4.3.5.3": _item(
            {
                "models": {name: fitter["models"][name]["mean"] for name in fitted},
                "not_fitted": not_fitted,
            }
        ),
        "4.3.5.4": _na("no model averaging: each gene's BMD comes from one model"),
        "4.3.5.7": _item(
            {
                "fits": {name: fitter[name] for name in _FIT_SETTINGS},
                "benchmark_doses": run.provenance["benchmark_doses"],
            }
        ),
        "4.3.5.9": _item({name: bound_texts(model_set, name) for name in fitted}),
        "4.3.5.10": _item(_VARIANCE_TEXTS[variance]),
        "4.3.5.11": _item(choice),
    }
    benchmark = run.entry["benchmark_doses"]
    if benchmark is None:
        for number in ("4.3.5.5", "4.3.5.6", "4.3.5.8", "4.3.5.12"):
            items[number] = _na("dose_response ran without bmr")
        return {n: items[n] for n in numbers}
    responses = [BenchmarkResponse(**bmr) for bmr in benchmark["bmrs"]]
    items["4.3.5.5"] = _item(
        [
            {
                "bmr": bmr.label,
                "type": _BMR_TYPES[bmr.kind],
                "bounds": benchmark["thresholds"][bmr.label],
            }
            for bmr in responses
        ]
    )
    beside = [bmr.label for bmr in responses if bmr not in given]
    bmrs: dict[str, Any] = {
        "bmr": [bmr.label for bmr in given],
        "beside": [f"{label}, the comparison BMDS reports" for label in beside],
    }
    if run.rules is not None:
        bmrs["rule_set"] = run.rule_texts()["benchmark response"]
    items["4.3.5.6"] = _item(bmrs)
    items["4.3.5.8"] = _item(
        f"{BOUNDS}, BMDL and BMDU, together a 90% interval"
        if run.entry["status"] == INFERENTIAL
        else "none: the cell type supports only description"
    )
    items["4.3.5.12"] = _item(_extrapolation(run, benchmark))
    return {n: items[n] for n in numbers}


# The fitter's settings that 4.3.5.7 reports.
_FIT_SETTINGS = ("grid_sizes", "refinement_starts", "max_iterations", "stop_decrease")
_VARIANCE_TEXTS = {
    "constant": "constant variance: each gene's values in the cell type, as BMDS fits "
    "a gene's samples",
    "weighted": "the dose-group means of the moderated fit, weighted by their "
    "covariance with the gene's residual variance",
    "moderated": "the dose-group means of the moderated fit, weighted by their "
    "covariance with the gene's moderated variance",
}
_BMR_TYPES = {
    "sd": "a multiple of the SD of a vehicle replicate, the SD of the fitted curve's "
    "likelihood",
    "absolute": "a change in the values' units, log2 expression, from the curve's "
    "level at dose 0",
}


def _extrapolation(run: _Run, benchmark: Mapping[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {
        "doses_searched": run.provenance["benchmark_doses"]["range"],
        "doses_searched_here": benchmark["doses_searched"],
        "statuses": f"each BMD's bmd_status in benchmark_doses.tsv: {_all(list(STATUSES))}",
    }
    flags = run.settings["flags"] or []
    if flags:
        report["flags"] = {name: check_texts(name) for name in flags}
    if run.rules is not None:
        report["acceptance"] = run.rule_texts()["acceptance"]
    return report


def _gene_set_items(run: _Run) -> dict[str, dict[str, Any]]:
    numbers = [n for n in OECD_ITEMS if n.startswith("4.3.6.")]
    if run.pods is None:
        return {n: _na("points_of_departure was not given") for n in numbers}
    settings = run.pods.settings
    return {
        "4.3.6.1": _item(
            {
                "gene_sets": run.pods.provenance["gene_sets"],
                "id_column": settings["id_column"],
            }
        ),
        "4.3.6.2": _item(f"the genes {settings['genes']}"),
        "4.3.6.3": _item(
            f"a gene set enters the rules ntp_2018 and etap_2024 with at least "
            f"{SET_GENES} genes that entered, and ntp_2018 also asks that they make "
            f"{NTP_COVERAGE}% of its measured genes; the rules without gene sets read "
            f"at least {MIN_GENES} genes"
        ),
        "4.3.6.4": _item(
            "a gene's BMD, BMDL and BMDU are the means of its features'; a gene set's "
            "are the medians of its genes'"
        ),
    }


def _covariance(run: _Run) -> dict[str, Any]:
    design = run.result.design
    random = [] if design is None else [str(e) for e in design.random]
    if random:
        model = (
            f"the samples of one level of {listing(random)} covary through a random "
            "intercept (dream)"
        )
    else:
        model = "profiles independent given the design's terms"
    report: dict[str, Any] = {"model": model, "statement": _COVARIANCE_STATEMENT}
    batch = run.settings["batch"]
    if batch is not None:
        report["batch"] = {
            "column": batch,
            "checked": "dose groups confounded with the batch, by check_dose_design",
        }
    return report


def _effects_model(run: _Run) -> dict[str, Any]:
    design = run.result.design
    return {
        "formula": None if design is None else design.formula,
        "dose": "one indicator per treated dose group, the vehicle as reference "
        "(the dose groups' model); the tests are contrasts of it",
        "random_effects": [] if design is None else [str(e) for e in design.random],
        "model_formula": (run.provenance["design"] or {}).get("formula"),
    }


def _pseudobulk(run: _Run) -> dict[str, Any]:
    used = _used_samples(run)
    groups = []
    has_cells = "n_cells" in used
    for dose in sorted(set(used["dose"].tolist())):
        rows = used.filter(dose=dose)
        entry: dict[str, Any] = {"dose": dose, "n_samples": len(rows)}
        for column in ("n_cells", "total_counts"):
            if column in rows:
                values = np.asarray(rows[column], dtype=np.float64)
                entry[column] = {
                    "min": float(values.min()),
                    "median": float(np.median(values)),
                    "max": float(values.max()),
                }
        groups.append(entry)
    return {
        "dose_groups": groups,
        "min_cells": run.settings["min_cells"],
        "min_counts": run.settings["min_counts"],
        "cells": "each profile sums the counts of the sample's cells of the cell type"
        if has_cells
        else "the cube records no cell numbers",
    }


# ---------------------------------------------------------------------------------
# R-ODAF's three filters on arrays (Verheijen et al. 2022, Sec. 4.2), each read on a
# treatment and its control: relevance, 75% or more of a condition's replicates at
# 1 CPM or more; spurious spike, one replicate holding more than 1.4 n^-0.66 of the
# condition's total count of the gene, n its replicates, on DESeq2's normalized
# counts; third quartile, the median of one condition above the third quartile of
# the other (R's type 7). A dose series compares each treated dose with the vehicle,
# group 0.
# ---------------------------------------------------------------------------------


def spike_threshold(n: int) -> float:
    """The largest share of a condition's total count that one of its ``n``
    replicates may hold: ``1.4 n^-0.66``, above 1 (no spike possible) at one
    replicate."""
    return float(SPIKE_FACTOR * float(n) ** SPIKE_EXPONENT)


def relevant(cpm_values: FloatArray, groups: IntArray, n_groups: int) -> BoolArray:
    """Whether each group's replicates are expressed in each gene: 75% or more of them
    at 1 CPM or more.

    Args:
        cpm_values: Counts per million, samples x genes.
        groups: Each sample's group, 0 (the vehicle) to ``n_groups - 1``.
        n_groups: The groups; each holds a sample.

    Returns:
        Array of shape ``(n_groups, n_genes)``.
    """
    found = np.empty((n_groups, cpm_values.shape[1]), dtype=bool)
    for group in range(n_groups):
        rows = groups == group
        expressed = np.count_nonzero(cpm_values[rows] >= RELEVANT_CPM, axis=0)
        found[group] = expressed >= RELEVANT_SHARE * np.count_nonzero(rows)
    return found


def spiked(normalized: FloatArray, groups: IntArray, n_groups: int) -> BoolArray:
    """Whether one replicate holds more than ``1.4 n^-0.66`` of its group's total
    count of each gene; never in a group whose counts of the gene are all 0.

    Args:
        normalized: DESeq2's normalized counts, samples x genes.
        groups: Each sample's group, 0 (the vehicle) to ``n_groups - 1``.
        n_groups: The groups; each holds a sample.

    Returns:
        Array of shape ``(n_groups, n_genes)``.
    """
    found = np.empty((n_groups, normalized.shape[1]), dtype=bool)
    for group in range(n_groups):
        values = normalized[groups == group]
        total = values.sum(axis=0)
        largest = values.max(axis=0)
        threshold = spike_threshold(values.shape[0])
        with np.errstate(invalid="ignore", divide="ignore"):
            found[group] = (total > 0) & (largest / total > threshold)
    return found


def separated(normalized: FloatArray, groups: IntArray, n_groups: int) -> BoolArray:
    """Whether each treated group and the vehicle are apart in each gene: the median
    of one higher than the third quartile of the other, R's type 7 quantiles.

    Args:
        normalized: DESeq2's normalized counts, samples x genes.
        groups: Each sample's group, 0 (the vehicle) to ``n_groups - 1``.
        n_groups: The groups, at least two; each holds a sample.

    Returns:
        Array of shape ``(n_groups - 1, n_genes)``, row k - 1 for group k.
    """
    by_group = [
        np.ascontiguousarray(normalized[groups == group].T) for group in range(n_groups)
    ]
    medians = [_row_quantiles(values, 0.5) for values in by_group]
    quartiles = [_row_quantiles(values, 0.75) for values in by_group]
    return np.array(
        [
            (medians[group] > quartiles[0]) | (medians[0] > quartiles[group])
            for group in range(1, n_groups)
        ],
        dtype=bool,
    ).reshape(n_groups - 1, normalized.shape[1])


def first_failed_rule(
    relevance: BoolArray, spikes: BoolArray, separation: BoolArray
) -> IntArray:
    """The first rule each gene fails, in R-ODAF's order, or :data:`MEETS`.

    A gene meets the filters at a treated dose when the vehicle or the dose is
    relevant, neither spikes and the two are apart; it meets them when it does so at
    one dose or more, as the union of R-ODAF's genes over the comparisons with the
    vehicle. Otherwise it fails relevance when no group is relevant, the spike rule
    when each dose with relevance spikes in the vehicle or the dose, and the third
    quartile rule otherwise.

    Args:
        relevance, spikes: From :func:`relevant` and :func:`spiked`,
            ``(n_groups, n_genes)``.
        separation: From :func:`separated`, ``(n_groups - 1, n_genes)``.

    Returns:
        One code per gene: :data:`MEETS`, :data:`RELEVANCE`,
        :data:`SPURIOUS_SPIKE` or :data:`THIRD_QUARTILE`.
    """
    relevant_at = relevance[0] | relevance[1:]
    clean_at = relevant_at & ~(spikes[0] | spikes[1:])
    meets_at = clean_at & separation
    return np.select(
        [meets_at.any(axis=0), ~relevant_at.any(axis=0), ~clean_at.any(axis=0)],
        [MEETS, RELEVANCE, SPURIOUS_SPIKE],
        THIRD_QUARTILE,
    ).astype(np.intp)


# ---------------------------------------------------------------------------------
# R-ODAF.
# ---------------------------------------------------------------------------------


def _selection(run: _Run) -> tuple[Table | None, np.ndarray | None, str]:
    """The table of genes tested, which of them the run selected, and in words."""
    if run.rules is not None:
        table = run.table(RULE_SET)
        if table is None:
            return None, None, ""
        return (
            table,
            np.asarray(table["passes_prefilter"], dtype=bool),
            (
                f"the genes that pass {BY_NAME[run.rules].document}'s prefilter "
                "(Williams' trend test and the fold change)"
            ),
        )
    table = run.table(GATE)
    if table is None:
        return None, None, ""
    return (
        table,
        np.asarray(table["passes_gate"], dtype=bool),
        (f"the genes that pass the gate ({gate_text(run.settings['gate'])})"),
    )


def _r_odaf_statement(run: _Run) -> dict[str, Any]:
    rows: list[dict[str, Any]] = [
        {"rule": rule, "required": required, "status": "not assessed", "reason": reason}
        for rule, required, reason in _R_ODAF_SAMPLE_RULES
    ]
    table, selected, words = _selection(run)
    found = _r_odaf_genes(run, table, selected)
    for code, (rule, required) in _R_ODAF_GENE_RULES.items():
        rows.append({"rule": rule, "required": required, **found[code]})
    rows.append(
        {
            "rule": "differential expression",
            "required": "DESeq2's Wald test of each dose against the vehicle",
            "status": "differs",
            "analysis": words or "no test ran in the cell type",
        }
    )
    rows.append(_fdr_row(run))
    return {
        "source": _R_ODAF_SOURCE,
        "selection": None
        if selected is None
        else {
            "genes": words,
            "n_genes_tested": len(selected),
            "n_genes_selected": int(selected.sum()),
        },
        "reading": "each treated dose against the vehicle, a gene meeting the "
        "rules at one dose or more, as the union of R-ODAF's genes over its "
        "comparisons; each gene that does not is counted at the first rule it "
        "fails, in R-ODAF's order. The rules are checked on the genes the run "
        "selected; the run applies none of them",
        "rules": rows,
    }


def _not_assessed(reason: str) -> dict[int, dict[str, Any]]:
    return {
        code: {"status": "not assessed", "reason": reason}
        for code in _R_ODAF_GENE_RULES
    }


def _r_odaf_genes(
    run: _Run, table: Table | None, selected: np.ndarray | None
) -> dict[int, dict[str, Any]]:
    """The relevance, spike and quartile rows: their statuses and failing genes."""
    if run.scores is not None:
        return _not_assessed("the run tests scores, not counts")
    cube = run.result.cube
    if cube is None or table is None or selected is None:
        return _not_assessed(
            "the result keeps no cube"
            if cube is None
            else f"no gene was tested: {run.entry['reason'] or 'the rule set did not run'}"
        )
    if not selected.any():
        return _not_assessed("no gene was selected")
    samples = _r_odaf_samples(run)
    index = {s: i for i, s in enumerate(cube.samples["sample_id"].tolist())}
    rows = [index[s] for s in samples["sample_id"].tolist()]
    counts = np.asarray(cube.layer("counts", run.group), dtype=np.float64)[rows]
    levels = sorted(set(samples["dose"].tolist()))
    groups = np.array(
        [levels.index(d) for d in samples["dose"].tolist()], dtype=np.intp
    )
    features = {f: i for i, f in enumerate(cube.features["feature_id"].tolist())}
    tested = np.array(
        [features[f] for f in table["feature_id"].tolist()], dtype=np.intp
    )
    relevance = relevant(cpm(counts), groups, len(levels))[:, tested]
    ids = np.array(table["feature_id"].tolist(), dtype=object)
    fails_tested = ~(relevance[0] | relevance[1:]).any(axis=0)
    picked = np.flatnonzero(selected)
    try:
        factors = median_ratio_size_factors(counts)
    except ValueError:
        reason = "every feature has a zero count in some sample, so DESeq2's size factors are undefined"
        failing = ids[picked][fails_tested[picked]]
        found = {
            code: {"status": "not assessed", "reason": reason}
            for code in (SPURIOUS_SPIKE, THIRD_QUARTILE)
        }
        found[RELEVANCE] = _gene_row(failing, int(fails_tested.sum()))
        return found
    normalized = (counts / factors[:, None])[:, tested[picked]]
    codes = first_failed_rule(
        relevance[:, picked],
        spiked(normalized, groups, len(levels)),
        separated(normalized, groups, len(levels)),
    )
    found = {}
    for code in _R_ODAF_GENE_RULES:
        failing = ids[picked][codes == code]
        found[code] = _gene_row(
            failing, int(fails_tested.sum()) if code == RELEVANCE else None
        )
    return found


def _gene_row(failing: np.ndarray, failing_tested: int | None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "status": "met" if failing.size == 0 else "not met",
        "n_selected_failing": int(failing.size),
        "selected_failing": failing.tolist(),
    }
    if failing_tested is not None:
        row["n_tested_failing"] = failing_tested
    return row


def _r_odaf_samples(run: _Run) -> Table:
    """The samples the selection read: the cell type's used samples, without the
    dose levels a rule set left out."""
    used = _used_samples(run)
    left_out = set(_left_out_by_rules(run))
    if not left_out:
        return used
    keep = np.array([d not in left_out for d in used["dose"].tolist()], dtype=bool)
    return used.filter(keep)


def _fdr_row(run: _Run) -> dict[str, Any]:
    row = {"rule": "false discovery rate", "required": f"FDR below {_R_ODAF_FDR:g}"}
    if not run.tested:
        return row | {"status": "not assessed", "reason": "no gene was tested"}
    if run.rules is not None:
        return row | {
            "status": "not met",
            "analysis": "the rule set's prefilter takes Williams' p-value unadjusted",
        }
    fdr = run.settings["gate"]["fdr"]
    met = fdr <= _R_ODAF_FDR
    return row | {
        "status": "met" if met else "not met",
        "analysis": f"the gate's FDR is {fdr:g}; the test differs (see differential expression)",
    }


# ---------------------------------------------------------------------------------
# Rule sets, permutation checks, results, run time and reruns.
# ---------------------------------------------------------------------------------


def _rule_set_section(
    run: _Run, stated: Mapping[str, str] | None
) -> dict[str, Any] | None:
    if run.rules is None:
        return None
    rule_set = BY_NAME[run.rules]
    settings = _rows(run.result.rules(run.group))
    departures = [f"{row.setting}: {row.value}" for row in rule_set.not_applied]
    departures.append(
        "the pseudobulk profiles of one cell type in place of bulk RNA of the tissue"
    )
    section: dict[str, Any] = {
        "name": rule_set.name,
        "document": rule_set.document,
        "settings": settings,
    }
    if rule_set.name == ETAP_2024:
        minimums = run.result.design_report.minimums
        assert minimums is not None  # ETAP's check of the design lists them
        rows = minimums.filter(
            np.array(
                [g is None or g == run.group for g in minimums["group_id"].tolist()]
            )
        )
        section["minimums"] = [
            row | {"scope": "the study" if group is None else "the cell type"}
            for row, group in zip(
                _rows(rows, drop=("group_id",)), rows["group_id"].tolist(), strict=True
            )
        ]
        unmet = [m for m in section["minimums"] if not m["met"]]
        departures = [
            f"{m['minimum']} (Sec. {m['section']}): {m['required']} required, "
            f"{m['observed']} observed; {m['when_unmet']}"
            for m in unmet
        ] + departures
        section["study_conditions"] = [
            {
                "condition": key,
                "etap": etap,
                "section": section_number,
                "stated": (stated or {}).get(key, "not stated"),
            }
            for key, (etap, section_number) in _ETAP_CONDITIONS.items()
        ]
        section["review"] = _ETAP_REVIEW
    else:
        section["minimums"] = (
            "none stated: NTP 2018 gives advice on study design, no minimums (pp. 10 to 11)"
        )
    section["departures"] = departures
    return section


def _permutation_section(run: _Run) -> dict[str, Any] | None:
    if run.check is None:
        return None
    summary = run.check.summary
    groups = summary["group_id"].tolist()
    if run.group not in groups:
        return {
            "settings": run.check.settings,
            "checked": False,
            "reason": "the check did not ask for this cell type",
        }
    row = _rows(summary.take([groups.index(run.group)]), drop=("group_id",))[0]
    section = {"settings": run.check.settings} | row
    points = run.check.points_of_departure
    if points is not None:
        section["points_of_departure"] = _rows(
            points.filter(group_id=run.group), drop=("group_id",)
        )
    return section


def _rows(table: Table, drop: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """A table's rows as dicts of JSON values, without the columns ``drop``."""
    names = [name for name in table.columns if name not in drop]
    columns = {name: table[name].tolist() for name in names}
    return [
        {name: _json_value(columns[name][i]) for name in names}
        for i in range(len(table))
    ]


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return _number(value)
    return value


def _results(run: _Run) -> dict[str, Any]:
    summary = {
        name: _json_value(value)
        for name, value in run.summary.items()
        if name != "group_id"
    }
    report: dict[str, Any] = {"summary": summary}
    doses = run.table(BENCHMARK_DOSES) if run.has_benchmark_doses else None
    if doses is not None:
        statuses: dict[str, dict[str, int]] = {}
        for bmr, status in zip(
            doses["bmr"].tolist(), doses["bmd_status"].tolist(), strict=True
        ):
            counts = statuses.setdefault(bmr, {})
            counts[status] = counts.get(status, 0) + 1
        report["bmd_statuses"] = statuses
    if run.pods is not None:
        report["points_of_departure"] = _rows(
            run.pods.summary.filter(group_id=run.group), drop=("group_id",)
        )
    return report


def _run_time(run: _Run) -> dict[str, Any]:
    report: dict[str, Any] = {
        "dose_response": run.entry["run_time"],
        "whole_run": run.provenance["run_time"],
    }
    if run.pods is not None:
        record = run.pods.provenance
        entry = next((g for g in record["groups"] if g["group_id"] == run.group), None)
        report["points_of_departure"] = {
            "cell_type": None if entry is None else entry.get("run_time"),
            "whole_run": record.get("run_time"),
        }
    return report


def _rerun(run: _Run) -> dict[str, Any]:
    design = run.result.design
    report: dict[str, Any] = {
        "function": "cytepool.dose_response",
        "cube": None
        if run.provenance["cube"] is None
        else run.provenance["cube"]["fingerprint"],
    }
    if design is None:
        report["design"] = None
        report["note"] = (
            "the scores themselves are needed to run the analysis again; 4.3.1.1 names them"
        )
    else:
        report["design"] = {
            "formula": design.formula,
            "random": [str(e) for e in design.random] or None,
            "levels": {name: list(values) for name, values in design.levels.items()}
            or None,
            "samples": _design_columns(run),
        }
    report["arguments"] = recorded_arguments(run.result)
    if run.pods is not None:
        settings = run.pods.settings
        report["points_of_departure"] = {
            "function": "cytepool.points_of_departure",
            "arguments": {
                "rules": settings["rules"],
                "id_column": settings["id_column"],
                "study_rule": settings["study_rule"],
                "without_top_dose": settings["without_top_dose"],
                "n_random_collections": settings["n_random_collections"],
                "rng": settings["seed"],
            },
            "gene_sets": run.pods.provenance["gene_sets"],
        }
    if run.check is not None:
        settings = run.check.settings
        report["permutation_check"] = {
            "function": "cytepool.permutation_check",
            "arguments": {
                "n_permutations": settings["n_permutations"],
                "groups": settings["groups"],
                "rng": settings["seed"],
            },
        }
    return report


def _design_columns(run: _Run) -> dict[str, list[Any]]:
    """The columns of the design's samples that the run read: ids, doses, the
    formula's variables, random effects' groupings, the batch and a column of the
    expression filter."""
    design = run.result.design
    assert design is not None
    names = [
        "sample_id",
        run.settings["dose"]["column"],
        *design.model_matrix.variables,
    ]
    for effect in design.random:
        names += list(effect.grouping)
    if run.settings["batch"] is not None:
        names.append(run.settings["batch"])
    filter_settings = run.options.get("expression_filter") or {}
    if "sample_groups" in filter_settings:
        names.append(filter_settings["sample_groups"])
    samples = design.samples
    return {name: samples[name].tolist() for name in dict.fromkeys(names)}


# ---------------------------------------------------------------------------------
# The methods paragraph.
# ---------------------------------------------------------------------------------

# Each work the paragraph can cite, by its key in the documentation's bibliography:
# the citation and the reference.
_WORKS = {
    "law2014": (
        "Law et al. 2014",
        "Law CW, Chen Y, Shi W, Smyth GK (2014). voom: precision weights unlock linear model analysis tools for RNA-seq read counts. Genome Biology 15, R29. doi:10.1186/gb-2014-15-2-r29",
    ),
    "ritchie2015": (
        "Ritchie et al. 2015",
        "Ritchie ME, Phipson B, Wu D et al. (2015). limma powers differential expression analyses for RNA-sequencing and microarray studies. Nucleic Acids Research 43, e47. doi:10.1093/nar/gkv007",
    ),
    "smyth2004": (
        "Smyth 2004",
        "Smyth GK (2004). Linear models and empirical Bayes methods for assessing differential expression in microarray experiments. Statistical Applications in Genetics and Molecular Biology 3, Article 3. doi:10.2202/1544-6115.1027",
    ),
    "robinson2010a": (
        "Robinson and Oshlack 2010",
        "Robinson MD, Oshlack A (2010). A scaling normalization method for differential expression analysis of RNA-seq data. Genome Biology 11, R25. doi:10.1186/gb-2010-11-3-r25",
    ),
    "phipson2016": (
        "Phipson et al. 2016",
        "Phipson B, Lee S, Majewski IJ, Alexander WS, Smyth GK (2016). Robust hyperparameter estimation protects against hypervariable genes and improves power to detect differential expression. The Annals of Applied Statistics 10, 946-963. doi:10.1214/16-AOAS920",
    ),
    "ritchie2006": (
        "Ritchie et al. 2006",
        "Ritchie ME, Diyagama D, Neilson J et al. (2006). Empirical array quality weights in the analysis of microarray data. BMC Bioinformatics 7, 261. doi:10.1186/1471-2105-7-261",
    ),
    "liu2015": (
        "Liu et al. 2015",
        "Liu R, Holik AZ, Su S et al. (2015). Why weight? Modelling sample and observational level variability improves power in RNA-seq analyses. Nucleic Acids Research 43, e97. doi:10.1093/nar/gkv412",
    ),
    "hoffman2026a": (
        "Hoffman et al. 2026",
        "Hoffman GE, Lee D, Bendl J et al. (2026). Efficient differential expression analysis of large-scale single-cell transcriptomics data using Dreamlet. Nature Communications 17, 9597. doi:10.1038/s41467-026-75680-8",
    ),
    "hoffman2021": (
        "Hoffman and Roussos 2021",
        "Hoffman GE, Roussos P (2021). Dream: powerful differential expression analysis for repeated measures designs. Bioinformatics 37, 192-201. doi:10.1093/bioinformatics/btaa687",
    ),
    "chen2016": (
        "Chen, Lun and Smyth 2016",
        "Chen Y, Lun ATL, Smyth GK (2016). From reads to genes to pathways: differential expression analysis of RNA-Seq experiments using Rsubread and the edgeR quasi-likelihood pipeline. F1000Research 5, 1438. doi:10.12688/f1000research.8987.2",
    ),
    "benjamini1995": (
        "Benjamini and Hochberg 1995",
        "Benjamini Y, Hochberg Y (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. Journal of the Royal Statistical Society: Series B (Methodological) 57, 289-300. doi:10.1111/j.2517-6161.1995.tb02031.x",
    ),
    "mccarthy2009": (
        "McCarthy and Smyth 2009",
        "McCarthy DJ, Smyth GK (2009). Testing significance relative to a fold-change threshold is a TREAT. Bioinformatics 25, 765-771. doi:10.1093/bioinformatics/btp053",
    ),
    "dunnett1955": (
        "Dunnett 1955",
        "Dunnett CW (1955). A multiple comparison procedure for comparing several treatments with a control. Journal of the American Statistical Association 50, 1096-1121. doi:10.1080/01621459.1955.10501294",
    ),
    "bretz2006": (
        "Bretz 2006",
        "Bretz F (2006). An extension of the Williams trend test to general unbalanced linear models. Computational Statistics & Data Analysis 50, 1735-1748. doi:10.1016/j.csda.2005.02.005",
    ),
    "bretz2005": (
        "Bretz, Pinheiro and Branson 2005",
        "Bretz F, Pinheiro JC, Branson M (2005). Combining multiple comparisons and modeling techniques in dose-response studies. Biometrics 61, 738-748. doi:10.1111/j.1541-0420.2005.00344.x",
    ),
    "pinheiro2014": (
        "Pinheiro et al. 2014",
        "Pinheiro J, Bornkamp B, Glimm E, Bretz F (2014). Model-based dose finding under model uncertainty using general parametric models. Statistics in Medicine 33, 1646-1661. doi:10.1002/sim.6052",
    ),
    "hurvich1989": (
        "Hurvich and Tsai 1989",
        "Hurvich CM, Tsai CL (1989). Regression and time series model selection in small samples. Biometrika 76, 297-307. doi:10.1093/biomet/76.2.297",
    ),
    "crump1984": (
        "Crump 1984",
        "Crump KS (1984). A new method for determining allowable daily intakes. Fundamental and Applied Toxicology 4, 854-871. doi:10.1016/0272-0590(84)90107-6",
    ),
    "ntp2018": (
        "NTP 2018",
        "National Toxicology Program (2018). NTP Research Report on National Toxicology Program Approach to Genomic Dose-Response Modeling. NTP Research Report, 5, National Institute of Environmental Health Sciences. doi:10.22427/ntp-rr-5",
    ),
    "usepa2024": (
        "US EPA 2024",
        "US Environmental Protection Agency (2024). Standard Methods for Development of EPA Transcriptomic Assessment Products (ETAPs). EPA report, EPA/600/X-23/083, US Environmental Protection Agency, Office of Research and Development. doi:10.23645/epacomptox.25365496",
    ),
    "phillips2019": (
        "Phillips et al. 2019",
        "Phillips JR, Svoboda DL, Tandon A et al. (2019). BMDExpress 2: enhanced transcriptomic dose-response analysis workflow. Bioinformatics 35, 1780-1782. doi:10.1093/bioinformatics/bty878",
    ),
    "reardon2023": (
        "Reardon et al. 2023",
        "Reardon AJF, Farmahin R, Williams A et al. (2023). From vision toward best practices: evaluating in vitro transcriptomic points of departure for application in risk assessment using a uniform workflow. Frontiers in Toxicology 5, 1194895. doi:10.3389/ftox.2023.1194895",
    ),
    "costa2024": (
        "Costa et al. 2024",
        "Costa E, Johnson KJ, Walker CA, O'Brien JM (2024). Transcriptomic point of departure determination: a comparison of distribution-based and gene set-based approaches. Frontiers in Genetics 15, 1374791. doi:10.3389/fgene.2024.1374791",
    ),
    "phipson2010": (
        "Phipson and Smyth 2010",
        "Phipson B, Smyth GK (2010). Permutation p-values should never be zero: calculating exact p-values when permutations are randomly drawn. Statistical Applications in Genetics and Molecular Biology 9, Article 39. doi:10.2202/1544-6115.1585",
    ),
    "oecd2023": (
        "OECD 2023",
        "OECD (2023). OECD Omics Reporting Framework (OORF): Guidance on reporting elements for the regulatory use of omics data from laboratory-based toxicology studies. OECD Series on Testing and Assessment, 390, OECD Publishing. doi:10.1787/6bb2e6ce-en",
    ),
}

_CONTRAST_TEST_WORKS = {
    "dunnett": ("Dunnett's test", ("dunnett1955",)),
    "williams": ("the Williams-type test", ("bretz2006",)),
    "mcp": ("the MCP step of MCP-Mod", ("bretz2005", "pinheiro2014")),
}
_RULE_SET_WORKS = {"ntp_2018": "ntp2018", "etap_2024": "usepa2024"}
_RULE_SET_NAMES = {"ntp_2018": "NTP's", "etap_2024": "ETAP's"}


def methods_text(
    result: DoseResponseResult,
    *,
    points_of_departure: PointsOfDeparture | None = None,
    permutation_check: PermutationCheck | None = None,
) -> str:
    """The methods paragraph of a run and its references;
    ``DoseResponseResult.methods_text`` documents it."""
    checked_extras(result, points_of_departure, permutation_check, None)
    paragraph = _Paragraph()
    provenance = result.provenance
    settings = provenance["settings"]
    paragraph.add(
        "Dose response was analysed in each cell type with CytePool "
        f"{provenance['versions']['cytepool']} ({REPOSITORY})."
    )
    scores = provenance["scores"]
    if scores is None:
        counts = (
            f" or {settings['min_counts']:g} counts" if settings["min_counts"] else ""
        )
        paragraph.add(
            "The counts of each sample's cells of a cell type were summed into one "
            f"pseudobulk profile; profiles of fewer than {settings['min_cells']} "
            f"cells{counts} were left out."
        )
    else:
        paragraph.add(
            f"The {scores['type']} of one cell type's samples ({scores['method']}) "
            "were tested in place of genes."
        )
    paragraph.add(_design_sentence(result))
    if any(entry["tested"] for entry in provenance["groups"]):
        paragraph.add(_model_sentence(result, paragraph))
        paragraph.add(_gate_sentence(settings["gate"], paragraph))
        named = [t for t in _CONTRAST_TEST_WORKS if t in provenance["tests"]]
        if named:
            tests = [
                f"{_CONTRAST_TEST_WORKS[t][0]} ({paragraph.cite(*_CONTRAST_TEST_WORKS[t][1])})"
                for t in named
            ]
            paragraph.add(
                f"Multiple contrast tests: {_all(tests)}, each gene's contrasts "
                "together by the single-step max-t test."
            )
    if settings["models"] is not None:
        choice = (
            "BMDS's recommended model, as pybmds 25.2 chooses it"
            if settings["selection"] is not None
            else f"the model of lowest AICc ({paragraph.cite('hurvich1989')})"
        )
        paragraph.add(
            f"Curves of the models of the set {settings['models']!r} were fitted to "
            f"each gene ({_variance_words(settings['variance'])}), and {choice} kept."
        )
    if settings["bmr"] is not None:
        given = [BenchmarkResponse(**bmr) for bmr in settings["bmr"]]
        beside = (
            ""
            if BenchmarkResponse.sd(1.0) in given
            else ", with the BMD at 1 SD beside"
        )
        levels = _all([_bmr_words(bmr) for bmr in given])
        paragraph.add(
            f"Benchmark doses ({paragraph.cite('crump1984')}) at {levels} came with "
            f"{BOUNDS}, BMDL and BMDU, in the cell types that support tests{beside}."
        )
    if settings["rules"] is not None:
        rule_set = BY_NAME[settings["rules"]]
        paragraph.add(
            f"{_RULE_SET_NAMES[rule_set.name]} workflow "
            f"({paragraph.cite(_RULE_SET_WORKS[rule_set.name])}) ran in each cell "
            "type as BMDExpress 2.30.520 runs it "
            f"({paragraph.cite('phillips2019')}): log2(CPM + 1) of the genes with a "
            "mean count of at least 5, the ANOVA pre-modelling test, Williams' trend "
            "test with a 1.5-fold change, BMDS 2's models, the document's benchmark "
            f"response of {rule_set.bmr_sd:g} SD, model choice and acceptance."
        )
    if points_of_departure is not None:
        paragraph.add(_points_sentence(points_of_departure, paragraph))
    if permutation_check is not None:
        check = permutation_check.settings
        what = "the genes it passes"
        if permutation_check.points_of_departure is not None:
            what += " and of the cell type's points of departure"
        paragraph.add(
            f"The gate was run again on up to {check['n_permutations']:,} "
            "permutations of the doses in each cell type, for a permutation p-value "
            f"of {what} ({paragraph.cite('phipson2010')})."
        )
    seeds = _seeds(result, points_of_departure, permutation_check)
    if seeds:
        paragraph.add(f"Random numbers came from the seeds {_all(seeds)}.")
    paragraph.add(
        "Each cell type's analysis is recorded in the shape of OECD's reporting "
        "module for benchmark-dose analyses of omics data "
        f"({paragraph.cite('oecd2023')})."
    )
    return paragraph.text()


class _Paragraph:
    """Sentences, and the works they cite in the order cited."""

    def __init__(self) -> None:
        self._sentences: list[str] = []
        self._cited: list[str] = []

    def add(self, sentence: str) -> None:
        self._sentences.append(sentence)

    def cite(self, *keys: str) -> str:
        for key in keys:
            if key not in self._cited:
                self._cited.append(key)
        return "; ".join(_WORKS[key][0] for key in keys)

    def text(self) -> str:
        references = sorted(_WORKS[key][1] for key in self._cited)
        return " ".join(self._sentences) + "\n\nReferences\n" + "\n".join(references)


def _design_sentence(result: DoseResponseResult) -> str:
    summary = result.summary
    statuses = summary["status"].tolist()
    groups = summary["group_id"].tolist()
    n = len(groups)
    tested = [g for g, t in zip(groups, summary["tested"].tolist(), strict=True) if t]
    sentence = (
        f"A check of the design found {len(tested)} of {n} cell "
        f"type{'' if n == 1 else 's'} fit for tests"
    )
    for status, words in (
        ("descriptive", "supported only description"),
        ("refused", "refused"),
    ):
        found = [g for g, s in zip(groups, statuses, strict=True) if s == status]
        if found:
            verb = (
                ""
                if status == "descriptive"
                else ("was " if len(found) == 1 else "were ")
            )
            sentence += f"; {_all(found)} {verb}{words}"
    return sentence + "."


def _all(items: list[str]) -> str:
    """Every item, as "a, b and c"."""
    return listing(items, limit=len(items))


def _model_sentence(result: DoseResponseResult, paragraph: _Paragraph) -> str:
    provenance = result.provenance
    method = provenance["method"]
    options = provenance["analysis_settings"] or {}
    counts = (
        f"TMM-normalized counts ({paragraph.cite('robinson2010a')})"
        if options.get("normalization") == "tmm"
        else "counts without normalization factors"
    )
    if method == "limma":
        works = paragraph.cite("smyth2004", "ritchie2015")
        text = f"Each cell type's scores were fitted with limma ({works})"
    elif method == "limma_trend":
        works = paragraph.cite("law2014", "ritchie2015")
        text = (
            f"Each cell type's dose groups were fitted with limma-trend ({works}) on "
            f"log2-CPM of {counts}"
        )
    else:
        name = "dream" if method == "dream_voom" else "limma-voom"
        works = paragraph.cite(
            *(
                ("hoffman2021",)
                if method == "dream_voom"
                else ("law2014", "ritchie2015")
            )
        )
        text = (
            "Each cell type's dose groups, the vehicle and each treated dose, were "
            f"fitted with {name} ({works}) on {counts}"
        )
    design = result.design
    if design is not None and design.random:
        text += f", with random intercepts {listing([str(e) for e in design.random])}"
    if design is not None and design.formula.replace(" ", "") not in ("~1", "~0+1"):
        text += f", beside the terms of {design.formula}"
    if options.get("quality_weights"):
        text += f", with sample quality weights ({paragraph.cite('ritchie2006', 'liu2015')})"
    if options.get("prior_weights") == "n_cells":
        text += (
            f", each profile weighted by its cells ({paragraph.cite('hoffman2026a')})"
        )
    if options.get("expression_filter") is not None and method != "limma":
        text += f", after edgeR's expression filter ({paragraph.cite('chen2016')})"
    text += f"; each gene's variance was moderated by empirical Bayes ({paragraph.cite('smyth2004')})"
    if options.get("robust"):
        text += f", robust to outlying genes ({paragraph.cite('phipson2016')})"
    return text + "."


def _gate_sentence(gate: Mapping[str, Any], paragraph: _Paragraph) -> str:
    level = f"{100.0 * gate['fdr']:g}% FDR"
    within = (
        f"Benjamini-Hochberg within each cell type ({paragraph.cite('benjamini1995')})"
    )
    if gate["fold_change"] is None:
        return f"Genes were called responsive by the {gate['test']} test at {level}, {within}."
    return (
        f"Genes were called responsive when their change from the vehicle exceeded "
        f"{gate['fold_change']:g}-fold at one dose or more, by TREAT "
        f"({paragraph.cite('mccarthy2009')}), Bonferroni over the doses and {within}, "
        f"at {level}."
    )


def _bmr_words(bmr: BenchmarkResponse) -> str:
    """A BMR as a sentence names it: ``1.349 SD``, or ``a change of 0.584963``."""
    return bmr.label if bmr.kind == SD else f"a {bmr.label}"


def _variance_words(variance: str) -> str:
    return {
        "constant": "its values under constant variance",
        "weighted": "its dose-group means, weighted by their covariance",
        "moderated": "its dose-group means, weighted with its moderated variance",
    }[variance]


def _points_sentence(pods: PointsOfDeparture, paragraph: _Paragraph) -> str:
    settings = pods.settings
    works = []
    for rule in settings["rules"]:
        key = _RULE_SET_WORKS.get(rule, "reardon2023")
        if key not in works:
            works.append(key)
    sentence = (
        "Transcriptomic points of departure were read from the benchmark doses of "
        f"the genes {settings['genes']}, under the rules {_all(settings['rules'])} "
        f"({paragraph.cite(*works)})"
    )
    if settings["n_random_collections"] and pods.gene_sets is not None:
        sentence += (
            f", with {settings['n_random_collections']:,} random collections of the "
            f"gene sets' sizes ({paragraph.cite('costa2024')})"
        )
    if settings["study_rule"] is not None:
        sentence += (
            f"; the study's value was the {settings['study_rule']} of the cell types'"
        )
    return sentence + "."


def _seeds(
    result: DoseResponseResult,
    pods: PointsOfDeparture | None,
    check: PermutationCheck | None,
) -> list[str]:
    found = []
    seed = result.settings["seed"]
    if seed is not None:
        found.append(f"{seed} (dose_response)")
    if pods is not None and pods.settings["seed"] is not None:
        found.append(f"{pods.settings['seed']} (points_of_departure)")
    if check is not None and check.settings["seed"] is not None:
        found.append(f"{check.settings['seed']} (permutation_check)")
    return found
