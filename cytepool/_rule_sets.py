"""NTP's and ETAP's rule sets: each setting with its value, BMDExpress's setting and its
source, as data; then the steps of the documents' workflow that run on arrays.

NTP 2018 and ETAP (US EPA 2024) run BMDExpress 2, whose settings the documents leave
partly open. NTP 2018 leaves the prefilter's thresholds to each platform; the NTP
rule set takes those of NTP's study of the S1500+ platform (Gwinn et al. 2020), which
match ETAP's, and takes ETAP's where neither states a setting, since ETAP states that
its steps are consistent with NTP 2018 (Sec. 3.4.5.3). ETAP states no number of
permutations of Williams' trend test, and both take Gwinn et al.'s 10,000.
:func:`~cytepool.dose_response` reads the data below for its
``rules`` option, :func:`~cytepool.check_dose_design` reads ETAP's design minimums,
and the documentation prints both rule sets from them.

References:
    NTP (2018). NTP research report on National Toxicology Program approach to
    genomic dose-response modeling. NTP Research Report 5. National Institute of
    Environmental Health Sciences. doi:10.22427/ntp-rr-5

    US EPA (2024). Standard Methods for Development of EPA Transcriptomic Assessment
    Products (ETAPs). EPA/600/X-23/083, US Environmental Protection Agency, Office of
    Research and Development. doi:10.23645/epacomptox.25365496

    Thomas RS, Allen BC, Nong A, Yang L, Bermudez E, Clewell HJ, Andersen ME (2007). A
    method to integrate benchmark dose estimates with genomic data to assess the
    functional effects of chemical exposure. Toxicological Sciences 98, 240-248.
    doi:10.1093/toxsci/kfm092

    Gwinn WM, Auerbach SS, Parham F, Stout MD, Waidyanatha S, Mutlu E, Collins B,
    Paules RS, Merrick BA, Ferguson S, Ramaiahgari S, Bucher JR, Sparrow B, Toy H,
    Gorospe J, Machesky N, Shah RR, Balik-Meisner MR, Mav D, Phadke DP, Roberts G,
    DeVito MJ (2020). Evaluation of 5-day in vivo rat liver and kidney with
    high-throughput transcriptomics for estimating benchmark doses of apical outcomes.
    Toxicological Sciences 176, 343-354. doi:10.1093/toxsci/kfaa081

    Ringblom J, Johanson G, Öberg M (2014). Current modeling practice may lead to
    falsely high benchmark dose estimates. Regulatory Toxicology and Pharmacology 69,
    171-177. doi:10.1016/j.yrtph.2014.03.004
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .normalization import cpm
from .stats.distributions import f_sf
from .stats.multiple_testing import adjust_p_values

FloatArray = npt.NDArray[np.float64]

NTP_2018, ETAP_2024 = "ntp_2018", "etap_2024"
RULE_SETS = (NTP_2018, ETAP_2024)

# ETAP's design minimums: a vehicle and at least 8 doses, spaced by half a log10 down
# from the highest, the lowest a full log10 below the second lowest (Sec. 3.4.1.3); 4
# animals of each sex per dose group (Sec. 3.4.2); 2 passing samples at each dose level
# and 3 passing vehicle samples (Sec. 3.4.5.2). A step's log10 is read to one decimal
# place, the precision of "half-log10".
ETAP_DOSES = 8
ETAP_STEP, ETAP_LOWEST_STEP, ETAP_STEP_TOLERANCE = 0.5, 1.0, 0.05
ETAP_ANIMALS = 4
ETAP_PASSING_SAMPLES = 2
ETAP_VEHICLE_SAMPLES = 3

# The steps both rule sets share (US EPA 2024 Sec. 3.4.5.2 and 3.4.5.3).
MEAN_COUNT = 5.0
"""Genes whose mean count over the cell type's samples is below this are left out."""
ANOVA_FDR = 0.05
"""A cell type is analysed when a gene's adjusted ANOVA p-value is below this."""
WILLIAMS_P = 0.05
"""A gene passes Williams' trend test when its p-value is below this, unadjusted."""
FOLD_CHANGE = 1.5
"""A gene passes the fold change when a dose's mean differs from the vehicle's by at
least this factor, either way."""
MODELS = "bmdexpress"
"""The curves both rule sets fit: the eight models with the bounds of BMDS 2's
programs, as BMDExpress 2 fits them."""
N_PERMUTATIONS = 10_000
"""The permutations of Williams' trend test, those of NTP's S1500+ study (Gwinn et al.
2020), which ETAP does not state; at this many, a p-value near 0.05 has a Monte Carlo
SD of about 0.003."""

# The roll-up of accepted genes into gene sets and the point of departure (NTP 2018,
# pp. 3 and 9; US EPA 2024 Sec. 3.4.5.4 and 3.4.5.5).
FIT_P_VALUE = 0.1
"""A BMD's fit p-value, BMDS's test 4, lies above this in both documents (NTP 2018,
p. 9; US EPA 2024, Sec. 3.4.5.3), the check that the genes of a gate share."""
SET_GENES = 3
"""A gene set enters either document's choice with at least this many genes."""
NTP_COVERAGE = 5
"""NTP's active sets also hold at least this percentage of their annotated genes."""
NTP_CENSORING = 10
"""NTP reports a median BMD below the lowest dose divided by this as "<" that dose,
without BMDL or BMDU."""
ETAP_NO_VALUE = 3
"""ETAP declares no value when the lowest median BMD lies below the lowest dose
divided by this."""


@dataclass(frozen=True)
class Setting:
    """One setting of a rule set: what it is, its value in plain words, the setting of
    BMDExpress 2.30.520 that gives it (empty where BMDExpress has none), and where it
    comes from."""

    setting: str
    value: str
    bmdexpress: str
    source: str


@dataclass(frozen=True)
class RuleSet:
    """A document's workflow: its benchmark response in SDs, the fraction of the
    lowest dose below which a Hill fit's k leaves it out of the choice (None for no
    such rule), and its settings in workflow order, then the steps it names that
    CytePool does not apply."""

    name: str
    document: str
    bmr_sd: float
    hill_k_fraction: float | None
    settings: tuple[Setting, ...]
    not_applied: tuple[Setting, ...]


_ETAP = "US EPA 2024"
_NTP = "NTP 2018"
_GWINN = "Gwinn et al. 2020"
_PREFILTER = "williams prefilter"

_BOUNDS = Setting(
    "bounds",
    "one-sided 95% profile-likelihood bounds of the BMD, the ends of the piece of the "
    "likelihood's region that holds it",
    "confidenceLevel 0.95",
    "BMDS 2's programs in BMDExpress 2.30.520, observed",
)

_NO_SPARE_GROUP = Setting(
    "models without a spare dose group",
    "not fitted: a model of p mean parameters needs K - p >= 1 dose groups, where "
    "BMDExpress fits it",
    "",
    "Ringblom et al. 2014",
)

_PREFILTER_CALIBRATION = Setting(
    "calibration of the prefilter",
    "not applied: NTP sets the prefilter's thresholds for each platform on null data "
    "sets of vehicle controls, and none exist for pseudobulk profiles; "
    "permutation_check checks the user's design",
    "",
    f"{_NTP}, p. 5",
)

_ONE_GENE = (
    "applied by points_of_departure: each feature takes one gene id from the id "
    "column, and the BMD, BMDL and BMDU of a gene's accepted features are averaged"
)
_ONE_GENE_BMDEXPRESS = (
    "categoryAnalysisConfigs: removePromiscuousProbes true; a gene's probes averaged"
)
_ROLL_UP_BMDEXPRESS = "category analysis: median BMD, BMDL and BMDU per category"


ETAP = RuleSet(
    name=ETAP_2024,
    document=_ETAP,
    bmr_sd=1.349,
    hill_k_fraction=1.0 / 3.0,
    settings=(
        Setting(
            "data set",
            "one chemical, sex and tissue: the samples of one call in one cell type",
            "expressionDataConfigs: one file per data set",
            f"{_ETAP}, Sec. 3.4.5.3",
        ),
        Setting(
            "design minimums",
            f"{ETAP_DOSES} doses and a vehicle, spaced by half a log10 with the lowest "
            f"step a full log10; {ETAP_ANIMALS} animals per dose group; a dose level "
            f"with fewer than {ETAP_PASSING_SAMPLES} passing samples is left out, and "
            f"a cell type with fewer than {ETAP_VEHICLE_SAMPLES} passing vehicle "
            "samples is not modelled",
            "",
            f"{_ETAP}, Sec. 3.4.1.3, 3.4.2 and 3.4.5.2",
        ),
        Setting(
            "values",
            f"genes with a mean count of at least {MEAN_COUNT:g}, counts per million "
            "over them, log2(CPM + 1)",
            "logTransformation: BASE2",
            f"{_ETAP}, Sec. 3.4.5.2",
        ),
        Setting(
            "ANOVA pre-modelling test",
            "one-way ANOVA of the dose groups; the cell type is analysed when a gene's "
            f"Benjamini-Hochberg adjusted p-value is below {ANOVA_FDR:g}, and is "
            "inactive otherwise",
            f"anova prefilter: pValueCutoff {ANOVA_FDR:g}, "
            "useMultipleTestingCorrection true",
            f"{_ETAP}, Sec. 3.4.5.3",
        ),
        Setting(
            "Williams' trend test",
            "rising or falling, whichever statistic is larger, on "
            f"{N_PERMUTATIONS:,} permutations; p < {WILLIAMS_P:g}, not adjusted",
            f"{_PREFILTER}: numberOfPermutations {N_PERMUTATIONS}, pValueCutoff "
            f"{WILLIAMS_P:g}, useMultipleTestingCorrection false",
            f"{_ETAP}, Sec. 3.4.5.3; permutations not stated, {_GWINN}'s",
        ),
        Setting(
            "fold change",
            f"at least {FOLD_CHANGE:g}-fold from the vehicle's mean at one dose or "
            "more, either way",
            f"{_PREFILTER}: useFoldChange true, foldChange {FOLD_CHANGE:g}",
            f"{_ETAP}, Sec. 3.4.5.3",
        ),
        Setting(
            "models",
            "linear, polynomial 2 (unrestricted), power, Hill and exponential 2 to 5, "
            "with the bounds of BMDS 2's programs",
            "modelConfigs: poly 1, poly 2, power, hill, exp 2 to 5",
            f"{_ETAP}, Sec. 3.4.5.3",
        ),
        Setting(
            "variance",
            "constant",
            "constantVariance true",
            f"{_ETAP}, Sec. 3.4.5.3",
        ),
        Setting(
            "power exponent",
            "at least 1, at most 18",
            "restrictPower true",
            f"{_ETAP}, Sec. 3.4.5.3",
        ),
        Setting(
            "benchmark response",
            "1.349 SD, the SD of the fitted curve as BMDExpress estimates it; the "
            "BMD at 1.349 times the vehicle replicates' SD, ETAP's wording, prints "
            "beside it",
            "bmrFactor 1.349",
            f"{_ETAP}, Sec. 3.4.5.3; Thomas et al. 2007",
        ),
        _BOUNDS,
        Setting(
            "model choice",
            "the lowest AIC, counting the parameters not at a bound, among the "
            "models with a BMD, BMDL and BMDU, after leaving out a Hill fit whose k "
            "is below a third of the lowest dose",
            "bestPolyTest 2; flagHillWithKParameter true, kParameterValue 3, "
            "bestModelSelectionWithFlaggedHill 2",
            f"{_ETAP}, Sec. 3.4.5.3",
        ),
        Setting(
            "fit test",
            "BMDS's test 4: the likelihood ratio of the curve against a mean for "
            "each dose group",
            "fitPValue",
            f"{_ETAP}, Sec. 3.4.5.3",
        ),
        Setting(
            "acceptance",
            "BMD below the highest dose, fit p-value above 0.1 and BMD / BMDL below 20",
            "categoryAnalysisConfigs: removeBMDGreaterHighDose true, bmdPValueCutoff "
            "0.1, bmdBMDLRatioMin 20",
            f"{_ETAP}, Sec. 3.4.5.3",
        ),
        Setting(
            "one gene per feature",
            _ONE_GENE,
            _ONE_GENE_BMDEXPRESS,
            f"{_ETAP}, Sec. 3.4.5.4",
        ),
        Setting(
            "gene-set roll-up",
            f"applied by points_of_departure: GO biological process classes of at "
            f"least {SET_GENES} accepted genes, each with the median BMD and BMDL of "
            "its genes",
            _ROLL_UP_BMDEXPRESS,
            f"{_ETAP}, Sec. 3.4.5.4",
        ),
        Setting(
            "point of departure",
            "applied by points_of_departure: the median BMDL of the class of lowest "
            "median BMD, ties broken by the lowest median BMDL, then the most genes, "
            "then the highest coverage; no value when that median BMD lies more than "
            f"{ETAP_NO_VALUE}-fold below the lowest dose",
            "",
            f"{_ETAP}, Sec. 3.4.5.5",
        ),
    ),
    not_applied=(
        Setting(
            "sample quality",
            "not applied: check the cells and counts of each sample when pooling "
            "(min_cells, min_counts)",
            "",
            f"{_ETAP}, Sec. 3.4.5.1",
        ),
        Setting(
            "outlier samples",
            "not applied: leave outlier samples out of the design first",
            "",
            f"{_ETAP}, Sec. 3.4.5.2",
        ),
        Setting(
            "conflicting probes",
            "not applied: ETAP flags a gene whose probes correlate below 0.5 across "
            "doses for review, which changes no value",
            "categoryAnalysisConfigs: identifyConflictingProbeSets, "
            "correlationCutoffForConflictingProbeSets 0.5",
            f"{_ETAP}, Sec. 3.4.5.4",
        ),
        Setting(
            "GO level of a tie",
            "not applied: a collection of gene sets holds no GO levels; sets still "
            "tied are named together, and share the value",
            "",
            f"{_ETAP}, Sec. 3.4.5.5",
        ),
        _NO_SPARE_GROUP,
    ),
)

NTP = RuleSet(
    name=NTP_2018,
    document=_NTP,
    bmr_sd=1.0,
    hill_k_fraction=None,
    settings=(
        Setting(
            "data set",
            "one chemical: the samples of one call in one cell type",
            "expressionDataConfigs: one file per data set",
            f"{_NTP}, p. 5",
        ),
        Setting(
            "design minimums",
            "none stated",
            "",
            f"{_NTP}, pp. 10 to 11",
        ),
        Setting(
            "values",
            f"genes with a mean count of at least {MEAN_COUNT:g}, counts per million "
            "over them, log2(CPM + 1)",
            "logTransformation: BASE2",
            f"{_NTP}, p. 9: log2 values after normalization; {_GWINN}: log2(CPM + "
            "1); ETAP's count filter",
        ),
        Setting(
            "ANOVA pre-modelling test",
            "one-way ANOVA of the dose groups; the cell type is analysed when a gene's "
            f"Benjamini-Hochberg adjusted p-value is below {ANOVA_FDR:g}",
            f"anova prefilter: pValueCutoff {ANOVA_FDR:g}, "
            "useMultipleTestingCorrection true",
            f"{_NTP}, p. 5",
        ),
        Setting(
            "Williams' trend test",
            "rising or falling, whichever statistic is larger, on "
            f"{N_PERMUTATIONS:,} permutations; p < {WILLIAMS_P:g}, not adjusted",
            f"{_PREFILTER}: numberOfPermutations {N_PERMUTATIONS}, pValueCutoff "
            f"{WILLIAMS_P:g}, useMultipleTestingCorrection false",
            f"{_NTP}, pp. 5 to 6: thresholds set per platform; {_GWINN}, the S1500+ "
            "platform",
        ),
        Setting(
            "fold change",
            f"at least {FOLD_CHANGE:g}-fold from the vehicle's mean at one dose or "
            "more, either way",
            f"{_PREFILTER}: useFoldChange true, foldChange {FOLD_CHANGE:g}",
            f"{_NTP}, pp. 5 to 6: set per platform; {_GWINN}: more than 1.5-fold, "
            "where ETAP's 1.5x or greater keeps 1.5 itself",
        ),
        Setting(
            "models",
            "linear, polynomial 2 (unrestricted), power, Hill and exponential 2 to 5, "
            "with the bounds of BMDS 2's programs",
            "modelConfigs: poly 1, poly 2, power, hill, exp 2 to 5",
            f"{_NTP}, p. 6",
        ),
        Setting(
            "variance",
            "constant",
            "constantVariance true",
            f"{_NTP}, p. 7",
        ),
        Setting(
            "power exponent",
            "at least 1, at most 18; NTP's equation allows exponents above 0",
            "restrictPower true",
            f"{_NTP}, p. 7; BMDExpress's default",
        ),
        Setting(
            "benchmark response",
            "1 SD, the SD of the fitted curve under constant variance",
            "bmrFactor 1",
            f"{_NTP}, p. 7",
        ),
        _BOUNDS,
        Setting(
            "model choice",
            "the lowest AIC, counting the parameters not at a bound, among the "
            "models with a BMD, BMDL and BMDU",
            "bestPolyTest 2; flagHillWithKParameter false",
            f"{_NTP}, p. 8",
        ),
        Setting(
            "fit test",
            "BMDS's test 4: the likelihood ratio of the curve against a mean for "
            "each dose group",
            "fitPValue",
            f"{_NTP}, p. 9",
        ),
        Setting(
            "acceptance",
            "BMD, BMDL and BMDU computed, BMD below the highest dose, fit p-value "
            "above 0.1 and BMDU / BMDL below 40; a BMD more than 10-fold below the "
            "lowest dose is flagged and kept",
            "categoryAnalysisConfigs: removeBMDGreaterHighDose true, bmdPValueCutoff "
            "0.1, bmduBMDLRatioMin 40",
            f"{_NTP}, pp. 8 to 9",
        ),
        Setting(
            "one gene per feature",
            _ONE_GENE,
            _ONE_GENE_BMDEXPRESS,
            f"{_NTP}, p. 9; averaging, BMDExpress 2",
        ),
        Setting(
            "gene-set roll-up",
            f"applied by points_of_departure: gene sets of at least {SET_GENES} "
            f"accepted genes and at least {NTP_COVERAGE}% of their annotated genes "
            "are active, each with the median BMD, BMDL and BMDU of its genes",
            _ROLL_UP_BMDEXPRESS,
            f"{_NTP}, p. 9",
        ),
        Setting(
            "point of departure",
            "applied by points_of_departure: the median BMD of the active set of "
            "lowest median BMD; below a tenth of the lowest dose it is reported as "
            "below that tenth, without BMDL or BMDU",
            "",
            f"{_NTP}, pp. 3, 9 and 11",
        ),
    ),
    not_applied=(_NO_SPARE_GROUP, _PREFILTER_CALIBRATION),
)

BY_NAME = {NTP_2018: NTP, ETAP_2024: ETAP}


# The steps that run on arrays.


def etap_dose_levels(doses: FloatArray) -> tuple[npt.NDArray[np.bool_], FloatArray]:
    """The samples ETAP keeps, leaving out the treated dose levels of fewer than
    ``ETAP_PASSING_SAMPLES`` passing samples (Sec. 3.4.5.2), and the levels left out.

    Args:
        doses: The dose of each passing sample, 0 for the vehicle.
    """
    levels, per_level = np.unique(doses, return_counts=True)
    short = levels[(levels > 0.0) & (per_level < ETAP_PASSING_SAMPLES)]
    return ~np.isin(doses, short), short


def genes_kept_by_etap(counts: FloatArray) -> npt.NDArray[np.bool_]:
    """Whether ETAP keeps each gene (Sec. 3.4.5.2): its mean count over the samples is
    at least ``MEAN_COUNT``.

    Args:
        counts: ``(n_samples, n_genes)`` counts of one cell type's samples.
    """
    return np.asarray(counts.mean(axis=0) >= MEAN_COUNT)


def log2_cpm_by_etap(counts: FloatArray) -> FloatArray:
    """The values ETAP models (Sec. 3.4.5.2): counts per million over the genes given,
    without normalization factors, then log2(CPM + 1).

    Args:
        counts: ``(n_samples, n_genes)`` counts of the genes kept, each sample with
            some.
    """
    return np.log2(cpm(counts) + 1.0)


def anova_premodelling_test(
    values: FloatArray, labels: npt.NDArray[np.intp], n_groups: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Each gene's one-way ANOVA of the dose groups: F, its p-value on K - 1 and N - K
    degrees of freedom and the Benjamini-Hochberg adjusted p-values over the genes.
    A gene whose values do not vary gets NaN and is left out of the adjustment; one
    whose groups have no spread within them gets an infinite F and p-value 0.

    Args:
        values: ``(n_samples, n_genes)`` values.
        labels: The dose group of each sample, 0 to K - 1.
        n_groups: K.
    """
    n = values.shape[0]
    centred = values - values.mean(axis=0)
    sizes, sums = _group_sums(centred, labels, n_groups)
    between = (sums**2 / sizes[:, None]).sum(axis=0)
    total = (centred**2).sum(axis=0)
    within = np.maximum(total - between, 0.0)
    constant = np.ptp(values, axis=0) == 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (between / (n_groups - 1)) / (within / (n - n_groups))
    f = np.where(constant, np.nan, f)
    p = np.where(constant, np.nan, f_sf(f, n_groups - 1, n - n_groups))
    return f, p, adjust_p_values(p)


def passes_anova_premodelling_test(adjusted_p_values: FloatArray) -> np.ndarray:
    """An adjusted p-value below ``ANOVA_FDR``, strictly, as both documents write it
    ("FDR < 0.05"); NaN does not pass."""
    with np.errstate(invalid="ignore"):
        return np.asarray(adjusted_p_values < ANOVA_FDR)


def largest_log2_fold_changes(
    values: FloatArray, labels: npt.NDArray[np.intp], n_groups: int
) -> FloatArray:
    """Each gene's change from the vehicle's mean (group 0) at the dose whose change
    is largest either way, the lower dose on a tie, in the values' log2 units."""
    sizes, sums = _group_sums(values, labels, n_groups)
    means = sums / sizes[:, None]
    changes = means[1:] - means[0]
    largest = np.argmax(np.abs(changes), axis=0)
    return np.asarray(changes[largest, np.arange(values.shape[1])], dtype=np.float64)


def passes_prefilter(p_values: FloatArray, log2_changes: FloatArray) -> np.ndarray:
    """Williams' p-value below ``WILLIAMS_P`` and a change of at least ``FOLD_CHANGE``
    fold either way; NaN passes neither."""
    with np.errstate(invalid="ignore"):
        return np.asarray(
            (p_values < WILLIAMS_P) & (np.abs(log2_changes) >= np.log2(FOLD_CHANGE))
        )


def _group_sums(
    values: FloatArray, labels: npt.NDArray[np.intp], n_groups: int
) -> tuple[FloatArray, FloatArray]:
    """The samples of each dose group and the sums of each gene's values in it,
    ``(K,)`` and ``(K, n_genes)``."""
    sizes = np.bincount(labels, minlength=n_groups).astype(np.float64)
    one_hot = (labels[None, :] == np.arange(n_groups)[:, None]).astype(np.float64)
    return sizes, one_hot @ values
