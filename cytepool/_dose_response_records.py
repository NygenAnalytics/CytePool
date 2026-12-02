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
type with the tables behind them. A record checks R-ODAF's three filters of genes
(Verheijen et al. 2022, Sec. 4.2), which :mod:`cytepool.normalization` computes on
arrays, on the genes its run selected.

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

from ._dose_series import refuse_series
from ._messages import close_matches, listing
from ._reruns import recorded_arguments
from ._sample_scores import value_kind
from ._rule_sets import (
    ANOVA_FDR,
    BY_NAME,
    ETAP_2024,
    ETAP_PASSING_SAMPLES,
    FOLD_CHANGE,
    MEAN_COUNT,
    MODELS,
    N_PERMUTATIONS,
    NTP_COVERAGE,
    SET_GENES,
    WILLIAMS_P,
)
from .benchmark_responses import SD, BenchmarkResponse
from .cube import Cube
from .dose_designs import INFERENTIAL
from .dose_responses import (
    BENCHMARK_DOSES,
    DOSE_GROUPS,
    GATE,
    RULE_SET,
    SPLINE,
    DoseResponseResult,
    axis_text,
    gate_text,
    used_samples,
)
from .normalization import (
    RELEVANCE,
    SPURIOUS_SPIKE,
    THIRD_QUARTILE,
    cpm,
    first_failed_rule,
    median_ratio_size_factors,
    relevant,
    separated,
    spiked,
)
from .permutation_checks import PermutationCheck, checked_result
from .stats._benchmark_dose_flags import check_texts
from .stats._dose_curve_models import SETS, bound_texts
from .stats._points_of_departure import MIN_GENES
from .stats.dose_curves import CONSTANT
from .stats.potency import BOOTSTRAP_BOUNDS, BOUNDS, STATUSES
from .table import Table
from .transcriptomic_points_of_departure import PointsOfDeparture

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
_SCOPE_WITHOUT_CELLS = (
    "The profiles of one group, which record no cell numbers, such as bulk RNA of a "
    "tissue, analysed as one data set by the methods named."
)
_POOLED = (
    "Each sample's cells of the cell type are summed into one profile, so cells "
    "never enter as replicates."
)
_UNRECORDED = (
    "Samples processed or housed together (the same day, lane, chip or cage, "
    "littermates) may covary in ways the data do not record; stating them is the "
    "analyst's part."
)
_VERSION = re.compile(r"\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?")
_LOCAL = re.compile(r"\+g(?P<commit>[0-9a-f]+)(?P<changed>\.d\d{8})?")

# Verheijen et al. (2022), Fig. 2 and Sec. 4.2: R-ODAF's rules for RNA-seq data.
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

# The words of the runs' settings, which the items, the manifest and the methods
# paragraph share.
_SIDES = {
    "up": "one-sided, for a rise with dose",
    "down": "one-sided, for a fall with dose",
}
_GATE_F_TESTS = {
    SPLINE: "a moderated F-test of a natural cubic spline of {axis}",
    DOSE_GROUPS: "a moderated F-test of every treated dose against the vehicle",
}
_MODEL_SETS = {
    "epa": "the eight models of NTP and ETAP in BMDS's forms",
    "bmdexpress": "the eight models of NTP and ETAP with the bounds of BMDS 2's "
    "programs, as BMDExpress fits them",
    "ll4": "the four-parameter log-logistic model (drc's LL.4)",
    "dromics": "DRomics' models",
    "dosefinding": "DoseFinding's Emax, sigmoid Emax, exponential and quadratic models",
}
_POINT_RULES = {
    "ntp_2018": "NTP's gene-set rule",
    "etap_2024": "ETAP's gene-set rule",
    "5th_percentile": "the 5th percentile of the genes' BMDs",
    "25th_gene": "the 25th lowest gene BMD",
    "first_mode": "the first mode of the genes' BMDs",
    "lowest_consistent_response_dose": "the lowest consistent response dose",
}
_SCORE_METHODS = {
    "gsva": "GSVA",
    "ssgsea": "ssGSEA",
    "combined_z_scores": "combined z-scores",
    "plage": "PLAGE",
    "ulm": "a univariate linear model",
    "mlm": "a multivariate linear model",
    "weighted_aggregate": "a weighted aggregate",
}


# ---------------------------------------------------------------------------------
# The arguments.
# ---------------------------------------------------------------------------------


def checked_extras(
    result: DoseResponseResult,
    points_of_departure: Any,
    permutation_check: Any,
    study_conditions: Any,
    what: str,
) -> dict[str, str] | None:
    """Refuse points of departure or a permutation check of another result, and
    statements of the study that are not text under the documented keys; return the
    statements as a new dict, or None. ``what`` names the method or function
    called, which the messages name.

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
    refuse_series(
        result.settings,
        what,
        "run dose_response on one series' samples, with a design of them, for the "
        "records of that series",
    )
    kind = value_kind(result.provenance["scores"])
    if kind is not None and kind.rows_are_cell_types:
        raise ValueError(
            "the dose-response records describe the analysis of pseudobulk profiles "
            f"of a cell type, and this result tests {kind.description}, from "
            "composition_dose_response; its tables, settings and provenance describe it"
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
        if permutation_check.provenance["result"] != checked_result(result):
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
    without NaN or infinities, from extras that ``checked_extras`` checked;
    ``DoseResponseResult.record`` documents it."""
    run = _Run(result, group, points_of_departure, permutation_check)
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "group_id": group,
        "status": run.entry["status"],
        "tested": run.entry["tested"],
        "reason": run.entry["reason"],
        "scope": _SCOPE if run.has_cells else _SCOPE_WITHOUT_CELLS,
        "oecd_2023": {
            "framework": "OECD Omics Reporting Framework (OORF), OECD Series on "
            "Testing and Assessment No. 390, ENV/CBC/MONO(2023)41, "
            "doi:10.1787/6bb2e6ce-en: module 4.3 and items 4.1.4.2 and 4.1.5.3",
            "items": _oecd_items(run),
        },
        "pseudobulk": _pseudobulk(run),
        "r_odaf": _r_odaf_statement(run),
        "rule_set": _rule_set_section(run, study_conditions),
        "permutation_check": _permutation_section(run),
        "results": _results(run),
        "run_time": _run_time(run),
        "rerun": _rerun(run),
        "study_conditions": None
        if study_conditions is None
        else dict(study_conditions),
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
    def has_cells(self) -> bool:
        return _has_cells(self.provenance)

    @property
    def row(self) -> str:
        return _row_word(self.provenance)

    @property
    def random_effects(self) -> list[str]:
        return _random_effects(self.result)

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


def _has_cells(provenance: Mapping[str, Any]) -> bool:
    """Whether the cube analysed records cell numbers, so that each profile pools a
    sample's cells."""
    cube = provenance["cube"]
    return cube is not None and cube["digests"]["n_cells"] is not None


def _row_word(provenance: Mapping[str, Any]) -> str:
    """What a row of the tests is: a gene, or for scores a gene set or a source."""
    kind = value_kind(provenance["scores"])
    return "gene" if kind is None else kind.noun


def _random_effects(result: DoseResponseResult) -> list[str]:
    """The design's random effects as written; none for a result without a design."""
    design = result.design
    return [] if design is None else [str(effect) for effect in design.random]


def _scores_text(scores: Mapping[str, Any]) -> str:
    """Scores tested in place of genes, in words."""
    kind = value_kind(scores)
    assert kind is not None  # the record of scores
    what = kind.description
    return (
        f"the {what} of one cell type's samples, by {_SCORE_METHODS[scores['method']]}"
    )


def _sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:]


def gate_words(settings: Mapping[str, Any]) -> str:
    """The gate of a run's settings in words, as printouts give it, and its direction
    when it is one-sided; the items and the manifest describe the gate so."""
    side = _SIDES.get(settings["direction"])
    text = gate_text(settings["gate"])
    return text if side is None else f"{text}; {side}"


def _direction_text(direction: str | None) -> str:
    """Which tests the direction makes one-sided."""
    if direction is None:
        return "two-sided"
    return (
        f"{_SIDES[direction]}: the gate's test and the other tests with a sign; the "
        "F-tests and each dose against the vehicle stay two-sided"
    )


def _normalization(options: Mapping[str, Any]) -> str:
    """The normalization factors of the moderated fit, in words."""
    if options.get("normalization") == "tmm":
        return "TMM normalization factors"
    return "no normalization factors"


def _model_choice(selection: str | None) -> str:
    """How each gene's model is chosen for its BMDs, in words."""
    if selection is None:
        return "the model of lowest AICc"
    return "BMDS's recommended model, as pybmds 25.2 chooses it"


# A curve under averaging="akaike", in words.
_AVERAGED = "averaged over the set's models by their Akaike weights, from AICc"


def _variance_text(variance: str, row: str) -> str:
    """How the curves weigh a row's values under a variance mode."""
    if variance == CONSTANT:
        return (
            f"each {row}'s values under constant variance, by maximum likelihood, as "
            "BMDS fits a gene's samples"
        )
    which = "residual" if variance == "weighted" else "moderated"
    return (
        "the dose-group means of the moderated fit, by generalized least squares with "
        f"their covariance and the {row}'s {which} variance"
    )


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
        report["random_effects"] = run.random_effects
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


def _samples_used(run: _Run) -> Table:
    samples = run.result.design_report.samples.filter(group_id=run.group)
    return samples.filter(np.asarray(samples["used"], dtype=bool))


def _left_out_by_rules(run: _Run) -> list[float]:
    record = run.entry.get("rule_set")
    return [] if record is None else list(record["dose_levels_left_out"])


def _dose_levels(run: _Run) -> dict[str, Any]:
    """Each dose group of the design with the samples the cell type kept, and
    whether the analysis read it, with the reason when not."""
    axis = run.settings["dose"]
    used = _samples_used(run)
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
        entry: dict[str, Any] = {"dose": dose, "n_samples": len(ids), "samples": ids}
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
        values = _scores_text(run.scores)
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
    return (
        f"{name} log2 counts per million of the genes that pass the expression "
        f"filter, with {_normalization(run.options)}"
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
    direction = run.settings["direction"]
    side = "" if direction is None else f", {_SIDES[direction]}"
    test: dict[str, Any] = {
        "gate": gate_words(run.settings),
        "direction": _direction_text(direction),
        "other_tests": [*run.entry["tests"], *run.entry["contrast_tests"]],
    }
    if run.rules is not None:
        texts = run.rule_texts()
        steps = ("ANOVA pre-modelling test", "Williams' trend test", "fold change")
        test = {"rule_set": {step: texts[step] for step in steps}} | test
        threshold = (
            f"Williams' trend test p < {WILLIAMS_P:g}, not adjusted, and a change of "
            f"at least {FOLD_CHANGE:g}-fold; the cell type is analysed when a gene's "
            f"adjusted ANOVA p-value is below {ANOVA_FDR:g}; the gate beside them at "
            f"{100.0 * gate['fdr']:g}% FDR{side}"
        )
        correction = (
            "Benjamini-Hochberg for the ANOVA pre-modelling test; none for Williams' "
            f"trend test; the gate: {run.provenance['gate_adjustment']}"
        )
    else:
        threshold = f"adjusted p-value at most {gate['fdr']:g} (the gate's FDR){side}"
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
    d0 = float(run.summary["df_prior"])
    d = float(run.summary["df_residual"])
    share = 1.0 if math.isinf(d0) else d0 / (d0 + d)
    medians = run.provenance["method"] == "dream_voom" or bool(
        run.options.get("robust")
    )
    row = run.row
    note = (
        f"df_prior and df_residual are medians over the {row}s, and so the prior's "
        "share d0 / (d0 + d)"
        if medians
        else "the prior's share of each moderated variance is d0 / (d0 + d)"
    )
    if run.scores is None:
        note += "; result.fit(group).moderated.prior_variance gives the prior variance"
    moderation = {
        "method": f"none: limma does not moderate one or two {row}s, so each keeps its "
        "own variance"
        if d0 == 0.0
        else f"empirical Bayes moderation of each {row}'s variance across the {row}s "
        "tested (limma)",
        "robust": run.options.get("robust", False),
        "df_prior": _number(d0),
        "df_residual": _number(d),
        "prior_share": _number(share),
        "note": note,
    }
    if run.provenance["method"] == "limma_trend":
        moderation["trend"] = True
    weights: dict[str, Any] = {}
    if run.provenance["method"] in ("limma_voom", "dream_voom"):
        weights["voom"] = {
            "precision_weights": True,
            "span": _number(float(run.entry["fit"]["voom_span"])),
        }
    weights["quality_weights"] = run.options.get("quality_weights")
    weights["prior_weights"] = run.options.get("prior_weights")
    report: dict[str, Any] = {
        "spline": axis_text(run.result.dose, run.settings["spline_basis"]),
        "moderation": moderation,
        "weights": weights,
        "random_effects": run.random_effects,
        "contrast_standard_errors": run.options.get("contrast_standard_errors"),
    }
    if run.entry["contrast_tests"]:
        report["multiple_contrast_tests"] = {
            "seed": run.settings["seed"],
            "p_values": "Monte Carlo integration of the multivariate t, with each "
            "p-value's standard error in the table",
        }
    if run.rules is not None:
        report["williams_permutations"] = {
            "n": N_PERMUTATIONS,
            "seed": run.entry["rule_set"]["seed"],
        }
    return report


def _filtering(run: _Run) -> Any:
    report: dict[str, Any] = {
        "min_cells": run.settings["min_cells"],
        "min_counts": run.settings["min_counts"],
    }
    if run.scores is None:
        report["expression_filter"] = run.options.get("expression_filter")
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
        choice = _model_choice(run.settings["selection"])
        given = [BenchmarkResponse(**bmr) for bmr in run.settings["bmr"] or []]
    one_model = len(SETS[model_set]) == 1
    averaged = run.settings["averaging"] is not None
    fit = _variance_text(variance, run.row)
    if one_model:
        selection = _na(f"the set {model_set!r} has one model, so none is chosen")
    elif averaged:
        selection = _na(f"each {run.row}'s curve is {_AVERAGED}, so none is chosen")
    else:
        selection = _item(choice)
    items = {
        "4.3.5.1": _item(
            f"parametric: {_MODEL_SETS[model_set]}, the set {model_set!r}, fitted to "
            f"{fit}"
        ),
        "4.3.5.2": _item(
            f"each {run.row}'s curve {_AVERAGED}"
            if averaged
            else f"one model per {run.row}: "
            + ("the set's only model" if one_model else choice)
        ),
        "4.3.5.3": _item(
            {
                "models": {name: fitter["models"][name]["mean"] for name in fitted},
                "not_fitted": not_fitted,
            }
        ),
        "4.3.5.4": _item(
            f"the curves of the set's models fitted to each {run.row}, weighted by "
            "their Akaike weights from AICc and summed into one curve, whose BMDs are "
            "read within the doses (indirect averaging); its bounds as 4.3.5.8 says"
        )
        if averaged
        else _na("no model averaging: each gene's BMD comes from one model"),
        "4.3.5.7": _item(
            {
                "fits": {name: fitter[name] for name in _FIT_SETTINGS},
                "benchmark_doses": run.provenance["benchmark_doses"],
            }
        ),
        "4.3.5.9": _item({name: bound_texts(model_set, name) for name in fitted}),
        "4.3.5.10": _item(f"{variance}: {fit}"),
        "4.3.5.11": selection,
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
                "type": _bmr_type(bmr.kind, run.scores is None),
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
    if run.entry["status"] != INFERENTIAL:
        bounds = "none: the cell type supports only description"
    elif benchmark["n_resamples"]:
        bounds = (
            f"{BOOTSTRAP_BOUNDS}, BMDL and BMDU, together a 90% interval: the 5th and "
            f"95th percentiles of the BMDs of {benchmark['n_resamples']:,} resamples of "
            f"each {run.row}'s dose-group means, each refitted with every model and "
            f"averaged again, for the {benchmark['n_genes_bounded']:,} {run.row}s that "
            f"pass the gate, drawn from the cell type's seed {benchmark['seed']}"
        )
    else:
        bounds = f"{BOUNDS}, BMDL and BMDU, together a 90% interval"
    items["4.3.5.8"] = _item(bounds)
    items["4.3.5.12"] = _item(_extrapolation(run, benchmark))
    return {n: items[n] for n in numbers}


# The fitter's settings that 4.3.5.7 reports.
_FIT_SETTINGS = ("grid_sizes", "refinement_starts", "max_iterations", "stop_decrease")


def _bmr_type(kind: str, genes: bool) -> str:
    """What a kind of BMR measures, in words."""
    if kind == SD:
        return (
            "a multiple of the SD of a vehicle replicate, the SD of the fitted curve's "
            "likelihood"
        )
    units = "log2 expression" if genes else "the scores' units"
    return f"a change in {units} from the curve's level at dose 0"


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
    random = run.random_effects
    if random:
        model = (
            f"the samples of one level of {listing(random)} covary through a random "
            "intercept (dream)"
        )
    else:
        model = "profiles independent given the design's terms"
    statement = f"{_POOLED} {_UNRECORDED}" if run.has_cells else _UNRECORDED
    report: dict[str, Any] = {"model": model, "statement": statement}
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
        "random_effects": run.random_effects,
        "dose_group_model": (run.provenance["design"] or {}).get("formula"),
    }


def _pseudobulk(run: _Run) -> dict[str, Any]:
    used = _samples_used(run)
    groups = []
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
        "cells": _cells_text(run, "n_cells" in used),
    }


def _cells_text(run: _Run, counted: bool) -> str:
    """How the profiles were formed, from the cells the samples record."""
    if run.scores is not None:
        return "the scores hold no cell numbers"
    if counted:
        return "each profile sums the counts of the sample's cells of the cell type"
    return "the cube records no cell numbers, so min_cells did not apply"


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
    counts, groups, levels = _r_odaf_counts(run, cube)
    features = {f: i for i, f in enumerate(cube.features["feature_id"].tolist())}
    tested = np.array(
        [features[f] for f in table["feature_id"].tolist()], dtype=np.intp
    )
    relevance = relevant(cpm(counts), groups, levels.size)[:, tested]
    ids = np.array(table["feature_id"].tolist(), dtype=object)
    fails_tested = ~(relevance[0] | relevance[1:]).any(axis=0)
    picked = np.flatnonzero(selected)
    try:
        factors = median_ratio_size_factors(counts)
    except ValueError:
        reason = "every feature has a zero count in some sample, so DESeq2's size factors are undefined"
        failing = ids[picked][fails_tested[picked]]
        found = _not_assessed(reason)
        found[RELEVANCE] = _gene_row(failing, int(fails_tested.sum()))
        return found
    normalized = (counts / factors[:, None])[:, tested[picked]]
    codes = first_failed_rule(
        relevance[:, picked],
        spiked(normalized, groups, levels.size),
        separated(normalized, groups, levels.size),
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


def _r_odaf_counts(run: _Run, cube: Cube) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The counts of every feature, samples x features, of the samples the selection
    read: the cell type's used samples, without the dose levels a rule set left out;
    each sample's dose group, 0 for the vehicle; and the groups' doses."""
    samples = run.result.design_report.samples.filter(group_id=run.group)
    _, doses, counts = used_samples(cube, samples, run.group)
    keep = ~np.isin(doses, _left_out_by_rules(run))
    levels, groups = np.unique(doses[keep], return_inverse=True)
    return counts[keep], groups.astype(np.intp), levels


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
    if run.has_cells:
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
            f"{m['minimum']} (Sec. {m['section']}): required: {m['required']}; "
            f"observed: {m['observed']}; {m['when_unmet']}"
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
    summary = {name: value for name, value in run.summary.items() if name != "group_id"}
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
        "dose_response": {
            "cell_type": run.entry["run_time"],
            "whole_run": run.provenance["run_time"],
        }
    }
    if run.pods is not None:
        record = run.pods.provenance
        entry = next(g for g in record["groups"] if g["group_id"] == run.group)
        report["points_of_departure"] = {
            "cell_type": entry["run_time"],
            "whole_run": record["run_time"],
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
            "random": run.random_effects or None,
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
    "burnham2002": (
        "Burnham and Anderson 2002",
        "Burnham KP, Anderson DR (2002). Model Selection and Multimodel Inference: A Practical Information-Theoretic Approach, 2nd edition. Springer, New York. doi:10.1007/b97636",
    ),
    "bornkamp2026": (
        "Bornkamp et al. 2026",
        "Bornkamp B, Pinheiro J, Bretz F, Sandig L, Thomas M, Sabanés Bové D (2026). DoseFinding: Planning and Analyzing Dose Finding Experiments. R package version 1.4-2. https://cran.r-project.org/package=DoseFinding",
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
    """The methods paragraph of a run and its references, from extras that
    ``checked_extras`` checked; ``DoseResponseResult.methods_text`` documents it."""
    paragraph = _Paragraph()
    provenance = result.provenance
    settings = provenance["settings"]
    pooled = _has_cells(provenance)
    noun = "cell type" if pooled else "group"
    row = _row_word(provenance)
    paragraph.add(
        f"Dose response was analysed in each {noun} with CytePool "
        f"{provenance['versions']['cytepool']} ({REPOSITORY})."
    )
    scores = provenance["scores"]
    if scores is not None:
        paragraph.add(
            f"{_sentence_case(_scores_text(scores))}, were tested in place of genes."
        )
    elif pooled:
        counts = (
            f" or {settings['min_counts']:g} counts" if settings["min_counts"] else ""
        )
        paragraph.add(
            "The counts of each sample's cells of a cell type were summed into one "
            f"pseudobulk profile; profiles of fewer than {settings['min_cells']} "
            f"cells{counts} were left out."
        )
    elif settings["min_counts"]:
        paragraph.add(
            f"Profiles of fewer than {settings['min_counts']:g} counts were left out."
        )
    paragraph.add(_design_sentence(result, noun))
    if any(entry["tested"] for entry in provenance["groups"]):
        if settings["rules"] is not None:
            paragraph.add(_rule_set_sentence(settings["rules"], noun, paragraph))
        paragraph.add(_model_sentence(result, noun, paragraph))
        paragraph.add(_gate_sentence(result, noun, paragraph))
        named = [t for t in _CONTRAST_TEST_WORKS if t in provenance["tests"]]
        if named:
            tests = [
                f"{_CONTRAST_TEST_WORKS[t][0]} ({paragraph.cite(*_CONTRAST_TEST_WORKS[t][1])})"
                for t in named
            ]
            side = _SIDES.get(settings["direction"])
            paragraph.add(
                f"Multiple contrast tests: {_all(tests)}, each {row}'s contrasts "
                "together by the single-step max-t test"
                + ("." if side is None else f", {side}.")
            )
    if settings["models"] is not None:
        paragraph.add(_curves_sentence(result, noun, paragraph))
    if settings["bmr"] is not None:
        paragraph.add(_benchmark_sentence(result, noun, paragraph))
    if points_of_departure is not None:
        paragraph.add(
            _points_sentence(points_of_departure, settings["rules"], noun, paragraph)
        )
    if permutation_check is not None:
        check = permutation_check.settings
        what = f"the {row}s it passes"
        if permutation_check.points_of_departure is not None:
            what += f" and of the {noun}'s points of departure"
        paragraph.add(
            f"The gate was run again on up to {check['n_permutations']:,} "
            f"permutations of the doses in each {noun}, for a permutation p-value "
            f"of {what} ({paragraph.cite('phipson2010')})."
        )
    seeds = _seeds(result, points_of_departure, permutation_check)
    if seeds:
        paragraph.add(
            f"Random numbers came from the seed{'s' if len(seeds) > 1 else ''} "
            f"{_all(seeds)}."
        )
    paragraph.add(
        f"Each {noun}'s analysis is recorded in the shape of OECD's reporting "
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


def _design_sentence(result: DoseResponseResult, noun: str) -> str:
    summary = result.summary
    statuses = summary["status"].tolist()
    groups = summary["group_id"].tolist()
    n = len(groups)
    tested = [g for g, t in zip(groups, summary["tested"].tolist(), strict=True) if t]
    sentence = (
        f"A check of the design found {len(tested)} of {n} {noun}"
        f"{'' if n == 1 else 's'} fit for tests"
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


def _rule_set_sentence(name: str, noun: str, paragraph: _Paragraph) -> str:
    rule_set = BY_NAME[name]
    return (
        f"{_RULE_SET_NAMES[name]} workflow ({paragraph.cite(_RULE_SET_WORKS[name])}) "
        "ran as BMDExpress 2.30.520 runs it "
        f"({paragraph.cite('phillips2019')}) in each {noun} that supports tests: "
        f"log2(CPM + 1) of the genes with a mean count of at least {MEAN_COUNT:g}, "
        "the ANOVA pre-modelling test, Williams' trend test with a "
        f"{FOLD_CHANGE:g}-fold change, BMDS 2's models, the document's benchmark "
        f"response of {rule_set.bmr_sd:g} SD, model choice and acceptance."
    )


def _model_sentence(
    result: DoseResponseResult, noun: str, paragraph: _Paragraph
) -> str:
    provenance = result.provenance
    method = provenance["method"]
    options = provenance["analysis_settings"] or {}
    counts = f"counts with {_normalization(options)}"
    if options.get("normalization") == "tmm":
        counts += f" ({paragraph.cite('robinson2010a')})"
    groups = "the dose groups" if noun == "group" else f"the dose groups of each {noun}"
    if method == "limma":
        works = paragraph.cite("smyth2004", "ritchie2015")
        text = f"the scores of each {noun} were fitted with limma ({works})"
    elif method == "limma_trend":
        works = paragraph.cite("law2014", "ritchie2015")
        text = (
            f"{groups} were fitted with limma-trend ({works}) on log2-CPM of {counts}"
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
            f"{groups}, the vehicle and each treated dose, were fitted with {name} "
            f"({works}) on {counts}"
        )
    random = _random_effects(result)
    if random:
        text += f", with random intercepts {listing(random)}"
    design = result.design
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
    row = _row_word(provenance)
    summary = result.summary
    tested = np.asarray(summary["tested"], dtype=bool)
    if np.all(np.asarray(summary["df_prior"], dtype=np.float64)[tested] == 0.0):
        text += (
            f"; limma does not moderate the variances of one or two {row}s, so each "
            f"{row} kept its own"
        )
    else:
        text += (
            f"; each {row}'s variance was moderated by empirical Bayes "
            f"({paragraph.cite('smyth2004')})"
        )
        if options.get("robust"):
            text += f", robust to outlying {row}s ({paragraph.cite('phipson2016')})"
    if provenance["settings"]["rules"] is not None:
        return f"Beside the workflow, {text}."
    return f"{_sentence_case(text)}."


def _gate_sentence(result: DoseResponseResult, noun: str, paragraph: _Paragraph) -> str:
    settings = result.settings
    gate = settings["gate"]
    rows = f"{_row_word(result.provenance)}s"
    level = f"{100.0 * gate['fdr']:g}% FDR"
    within = (
        f"Benjamini-Hochberg within each {noun} ({paragraph.cite('benjamini1995')})"
    )
    if gate["fold_change"] is None:
        side = _SIDES.get(settings["direction"])
        test = f"by {_gate_test(gate['test'], result, paragraph)}"
        called = f"{test}{'' if side is None else f', {side},'} at {level}, {within}"
    else:
        called = (
            f"when their change from the vehicle exceeded {gate['fold_change']:g}-fold "
            f"at one dose or more, by TREAT ({paragraph.cite('mccarthy2009')}), "
            f"Bonferroni over the doses and {within}, at {level}"
        )
    if settings["rules"] is None:
        return f"{_sentence_case(rows)} were called responsive {called}."
    return (
        f"{_sentence_case(rows)} were also called responsive {called}; the workflow "
        "does not read these calls."
    )


def _gate_test(test: str, result: DoseResponseResult, paragraph: _Paragraph) -> str:
    """The gate's test in words, with the works that describe it."""
    if test in _GATE_F_TESTS:
        axis = "log10 dose" if result.dose.scale == "log10" else "dose"
        return _GATE_F_TESTS[test].format(axis=axis)
    words, works = _CONTRAST_TEST_WORKS[test]
    return f"{words} ({paragraph.cite(*works)})"


def _curves_sentence(
    result: DoseResponseResult, noun: str, paragraph: _Paragraph
) -> str:
    settings = result.settings
    model_set = settings["models"]
    row = _row_word(result.provenance)
    fitted = _variance_text(settings["variance"], row)
    if len(SETS[model_set]) == 1:
        sentence = f"{_sentence_case(_MODEL_SETS[model_set])} was fitted to {fitted}."
    elif settings["averaging"] is not None:
        sentence = (
            f"Curves of {_MODEL_SETS[model_set]} were fitted to {fitted}; each {row}'s "
            f"curve was {_AVERAGED} ({paragraph.cite('burnham2002', 'hurvich1989')})."
        )
    else:
        choice = _model_choice(settings["selection"])
        if settings["selection"] is None:
            choice += f" ({paragraph.cite('hurvich1989')})"
        sentence = (
            f"Curves of {_MODEL_SETS[model_set]} were fitted to {fitted}; each {row} "
            f"kept {choice}."
        )
    variances = {
        entry["curves"]["variance"]
        for entry in result.provenance["groups"]
        if entry["curves"]["n_genes"]
    }
    if settings["variance"] != CONSTANT and CONSTANT in variances:
        sentence += (
            f" In the {noun}s that support only description, the curves were fitted "
            f"to {_variance_text(CONSTANT, row)}."
        )
    return sentence


def _benchmark_sentence(
    result: DoseResponseResult, noun: str, paragraph: _Paragraph
) -> str:
    given = [BenchmarkResponse(**bmr) for bmr in result.settings["bmr"]]
    beside = (
        "" if BenchmarkResponse.sd(1.0) in given else ", with the BMD at 1 SD beside"
    )
    text = (
        f"Benchmark doses ({paragraph.cite('crump1984')}) at "
        f"{_all([_bmr_words(bmr) for bmr in given])}"
    )
    if INFERENTIAL in result.summary["status"].tolist():
        if result.settings["averaging"] is not None:
            row = _row_word(result.provenance)
            return (
                f"{text} were read on the averaged curves within the doses and came "
                f"with {BOOTSTRAP_BOUNDS}, BMDL and BMDU, from "
                f"{result.settings['n_resamples']:,} resamples of the dose-group means, "
                "each refitted with every model and averaged again "
                f"({paragraph.cite('bornkamp2026')}), for the {row}s that pass the "
                f"gate in the {noun}s that support tests{beside}."
            )
        return (
            f"{text} came with {BOUNDS}, BMDL and BMDU, in the {noun}s that support "
            f"tests{beside}."
        )
    return f"{text} were read without bounds, since no {noun} supports tests{beside}."


def _bmr_words(bmr: BenchmarkResponse) -> str:
    """A BMR as a sentence names it: ``1.349 SD``, or ``a change of 0.584963``."""
    return bmr.label if bmr.kind == SD else f"a {bmr.label}"


def _points_sentence(
    pods: PointsOfDeparture, rules: str | None, noun: str, paragraph: _Paragraph
) -> str:
    settings = pods.settings
    works = []
    for rule in settings["rules"]:
        key = _RULE_SET_WORKS.get(rule, "reardon2023")
        if key not in works:
            works.append(key)
    genes = (
        settings["genes"]
        if rules is None
        else f"accepted by {_RULE_SET_NAMES[rules]} workflow"
    )
    sentence = (
        "Transcriptomic points of departure were read from the benchmark doses of "
        f"the genes {genes}, by {_all([_POINT_RULES[r] for r in settings['rules']])} "
        f"({paragraph.cite(*works)})"
    )
    if settings["n_random_collections"] and pods.gene_sets is not None:
        sentence += (
            f", with {settings['n_random_collections']:,} random collections of the "
            f"gene sets' sizes ({paragraph.cite('costa2024')})"
        )
    if settings["study_rule"] is not None:
        sentence += (
            f"; the study's value was the {settings['study_rule']} of the {noun}s'"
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
