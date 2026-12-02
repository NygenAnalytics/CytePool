"""Which genes respond to a dose in each cell type, by moderated tests of one model of
the dose groups.

:func:`~cytepool.dose_response` tests a dose series in every cell type (group) of a
cube that supports tests, in one call, or the scores of one cell type's samples
(https://docs.nygen.io/CytePool/statistics/dose-response#dose-response-tests):

1. The check. :func:`~cytepool.check_dose_design` says which cell types support
   tests, which only description and which nothing, and which dose groups each
   keeps; only cell types that support tests are fitted.
2. One model of the dose groups per cell type. The design holds the terms other than
   dose, such as ``"~ 1"`` or ``"~ sex"``; an intercept and an indicator of each
   treated dose join them, so that the coefficient theta_k of dose d_k is the
   difference of its mean from the vehicle's at the other terms. The model is
   fitted by :func:`~cytepool.limma_voom` (Law et al. 2014), the default,
   :func:`~cytepool.limma_trend` or :func:`~cytepool.dream_voom` (Hoffman and
   Roussos 2021), with their expression filter, normalization and empirical Bayes
   moderation (Smyth 2004).
3. The tests, as contrasts of that one fit, so that every test of a gene uses its
   one moderated variance: ``spline``, whether the gene responds at all, along a
   natural cubic spline of dose (Desquilbet and Mariotti 2010; Harrell 2015);
   ``nonlinearity``, whether the spline departs from a straight line along the dose
   axis; ``linear_trend``, the slope of a straight line along the axis; and
   ``dose_groups``, whether any dose group differs from the vehicle, the one-way
   analysis of variance of the dose groups with moderated variances: the moderated
   counterpart of the ANOVA pre-modelling test of NTP's genomic dose-response approach,
   which at least one gene must pass for a data set to be analysed further (NTP 2018).
   When named, three multiple contrast tests refer the largest of several correlated
   moderated t-statistics to the multivariate t distribution: ``dunnett``, each dose
   against the vehicle (Dunnett 1955); ``williams``, the Williams-type test of the
   vehicle against the pooled top doses (Bretz 2006); and ``mcp``, the MCP step, the
   multiple comparison procedure, of MCP-Mod (multiple comparison procedure and
   modelling): the contrasts that best detect each of a few candidate shapes (Bretz,
   Pinheiro and Branson 2005; Pinheiro et al. 2014). Also when named,
   ``average_change``, the average of the treated doses' changes from the vehicle
   along the axis: the area between the changes and 0 by the trapezoidal rule,
   divided by the axis length, the form of the activity areas of drug screens
   (Barretina et al. 2012).
4. The gate, which decides which genes count as responding: one test of any
   response at a stated false discovery rate, after the dose-blind expression
   filter (Bourgon, Gentleman and Huber 2010), with any fold change in the null
   hypothesis of each dose against the vehicle by TREAT (McCarthy and Smyth 2009).
5. On demand, the lowest effective dose of each gene the gate passes: the lowest
   dose called by stage-wise testing (Heller et al. 2009; Van den Berge et al.
   2017).

The spline:
    In each cell type the spline is fitted by least squares to the means of the dose
    groups that the cell type compares, each weighted by its samples: with Z the
    columns at those doses, an intercept first, and N the samples of each group, the
    coefficients are A mu, A = (Z'NZ)^-1 Z'N. The rows of A after the intercept's
    sum to zero, so each coefficient is a contrast of the theta_k. Without
    observation weights or other terms, these are the coefficients of the spline
    fitted to the samples themselves, which the limma User's Guide fits for a time
    course (section 9.6.2); with voom's weights or other terms, the means are those
    of the weighted fit, and the spline passes through them by least squares. The
    basis is placed once, on the doses of the design's samples, so that knots and
    curves compare across cell types.

Curves of named models:
    With ``models``, each cell type's genes also get dose-response curves of a set of
    named models (:mod:`cytepool.stats.dose_curves`): under ``variance="constant"``,
    each gene's values in the cell type's fit, refitted against dose as BMDS refits a
    gene's samples; under ``"weighted"`` or ``"moderated"``, the dose-group means of
    the fit by generalised least squares with their covariance, which carries voom's
    weights and the design's other terms, and the residual or moderated variance
    (Pinheiro et al. 2014). Cell types that support only description get curves under
    constant variance, without lack-of-fit p-values.

Scores of samples:
    Pathway scores (:class:`~cytepool.PathwayScores`) and activities of samples
    (:class:`~cytepool.Activities`) of one cell type are tested on the same model and
    contrasts, fitted as :func:`~cytepool.limma` fits scores: limma's linear model
    without observation weights, a score with missing values on the samples it has,
    and empirical Bayes moderation across the scores (Smyth 2004), as GSVA's guide
    tests its scores (Haenzelmann, Castelo and Guinney 2013). limma does not moderate
    one or two scores, so a signature tested alone is an ordinary linear model
    (https://docs.nygen.io/CytePool/statistics/dose-response#dose-response-signatures).

Tests in one direction:
    With ``direction``, each test with a sign is one-sided: the linear trend's
    p-value is P(T >= t) for a rise and P(T <= t) for a fall, p / 2 or 1 - p / 2 of
    its two-sided p, on any distribution of t symmetric about 0; the multiple
    contrast tests refer the largest of their t-statistics in the stated direction
    to the multivariate t distribution (Hothorn, Bretz and Westfall 2008). The
    contrasts rise with dose, as DoseFinding's increasing models do, and a fall is
    their mirror image. The gate's test is then the Williams-type test, which
    compares the top doses with the vehicle. The F-tests have no direction, and
    each dose against the vehicle stays two-sided
    (https://docs.nygen.io/CytePool/statistics/dose-response#one-sided-dose-tests).

Benchmark doses:
    With ``bmr`` as well, each gene's best curve gives its benchmark dose at each
    benchmark response, and at 1 SD beside them, with one-sided 95% profile-likelihood
    bounds given the chosen model in cell types that support tests and without bounds
    in those that support only description (:mod:`cytepool.stats.potency`). With
    ``averaging="akaike"``, each gene's curve is averaged over the set's models by
    their Akaike weights, and its benchmark doses get bootstrap bounds for the genes
    that pass the gate;
    :meth:`DoseResponseResult.target_doses <cytepool.DoseResponseResult.target_doses>`
    reads the dose of a target change on the same curves.

Adjustment for multiple testing:
    ``adjusted_p_value`` adjusts the p-values of one cell type and test by
    Benjamini-Hochberg (Benjamini and Hochberg 1995), as limma's ``topTable`` does,
    and ``adjusted_p_value_across_groups`` adjusts them over every cell type that ran
    the test, stacked into one family. The tests of each dose against the vehicle
    are adjusted within the cell type and dose only. A multiple contrast test's
    ``p_value`` is already adjusted for the gene's contrasts (single-step, Hothorn,
    Bretz and Westfall 2008), and its adjusted p-values adjust it across genes. The
    gate adjusts its p-values by Benjamini-Hochberg within each cell type; a gate
    with a fold change first takes, for each gene, the smallest of its doses' TREAT
    p-values times the doses (Bonferroni), so that a gene counts once.

References:
    Law CW, Chen Y, Shi W, Smyth GK (2014). voom: precision weights unlock linear model
    analysis tools for RNA-seq read counts. Genome Biology 15, R29.
    doi:10.1186/gb-2014-15-2-r29

    Buckland ST, Burnham KP, Augustin NH (1997). Model selection: an integral part of
    inference. Biometrics 53, 603-618. doi:10.2307/2533961

    Hoffman GE, Roussos P (2021). Dream: powerful differential expression analysis for
    repeated measures designs. Bioinformatics 37, 192-201.
    doi:10.1093/bioinformatics/btaa687

    Smyth GK (2004). Linear models and empirical Bayes methods for assessing
    differential expression in microarray experiments. Statistical Applications in
    Genetics and Molecular Biology 3, article 3. doi:10.2202/1544-6115.1027

    Haenzelmann S, Castelo R, Guinney J (2013). GSVA: gene set variation analysis for
    microarray and RNA-seq data. BMC Bioinformatics 14, 7.
    doi:10.1186/1471-2105-14-7

    Desquilbet L, Mariotti F (2010). Dose-response analyses using restricted cubic
    spline functions in public health research. Statistics in Medicine 29,
    1037-1057. doi:10.1002/sim.3841

    Harrell FE (2015). Regression Modeling Strategies, 2nd edition. Springer, Cham.
    doi:10.1007/978-3-319-19425-7

    NTP (2018). NTP research report on National Toxicology Program approach to
    genomic dose-response modeling. NTP Research Report 5. National Institute of
    Environmental Health Sciences. doi:10.22427/ntp-rr-5

    Tukey JW, Ciminera JL, Heyse JF (1985). Testing the statistical certainty of a
    response to increasing doses of a drug. Biometrics 41, 295-301.
    doi:10.2307/2530666

    Barretina J, Caponigro G, Stransky N, et al. (2012). The Cancer Cell Line
    Encyclopedia enables predictive modelling of anticancer drug sensitivity. Nature
    483, 603-607. doi:10.1038/nature11003

    Benjamini Y, Hochberg Y (1995). Controlling the false discovery rate: a practical
    and powerful approach to multiple testing. Journal of the Royal Statistical
    Society B 57, 289-300. doi:10.1111/j.2517-6161.1995.tb02031.x

    Dunnett CW (1955). A multiple comparison procedure for comparing several
    treatments with a control. Journal of the American Statistical Association 50,
    1096-1121. doi:10.1080/01621459.1955.10501294

    Bretz F (2006). An extension of the Williams trend test to general unbalanced
    linear models. Computational Statistics and Data Analysis 50, 1735-1748.
    doi:10.1016/j.csda.2005.02.005

    Bretz F, Pinheiro JC, Branson M (2005). Combining multiple comparisons and
    modeling techniques in dose-response studies. Biometrics 61, 738-748.
    doi:10.1111/j.1541-0420.2005.00344.x

    Pinheiro J, Bornkamp B, Glimm E, Bretz F (2014). Model-based dose finding under
    model uncertainty using general parametric models. Statistics in Medicine 33,
    1646-1661. doi:10.1002/sim.6052

    Hothorn T, Bretz F, Westfall P (2008). Simultaneous inference in general
    parametric models. Biometrical Journal 50, 346-363. doi:10.1002/bimj.200810425

    Heller R, Manduchi E, Grant GR, Ewens WJ (2009). A flexible two-stage procedure
    for identifying gene sets that are differentially expressed. Bioinformatics 25,
    1019-1025. doi:10.1093/bioinformatics/btp076

    Van den Berge K, Soneson C, Robinson MD, Clement L (2017). stageR: a general
    stage-wise method for controlling the gene-level false discovery rate in
    differential expression and differential transcript usage. Genome Biology 18,
    151. doi:10.1186/s13059-017-1277-0

    Bourgon R, Gentleman R, Huber W (2010). Independent filtering increases detection
    power for high-throughput experiments. Proceedings of the National Academy of
    Sciences 107, 9546-9551. doi:10.1073/pnas.0914005107

    McCarthy DJ, Smyth GK (2009). Testing significance relative to a fold-change
    threshold is a TREAT. Bioinformatics 25, 765-771. doi:10.1093/bioinformatics/btp053

    Benjamini Y, Heller R (2008). Screening for partial conjunction hypotheses.
    Biometrics 64, 1215-1222. doi:10.1111/j.1541-0420.2007.00984.x
"""

import inspect
import json
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from ._analysis_records import (
    cube_record,
    cube_samples,
    design_record,
    mixed_design_record,
    only_key,
    software_versions,
)
from ._columns import text_column
from ._counts import effective_library_sizes
from ._dose_series import compound_run, series_key, series_labels
from ._doses import SAME_DOSE, checked_doses, dose_group_column, dose_label, dose_text
from ._expression_values import MIN_CELLS
from ._group_fits import (
    COUNTS_LAYER,
    FITTED,
    GroupInputs,
    check_sample_groups,
    expressed_features,
    filter_setting,
    group_positions,
    threads_setting,
)
from ._linear_algebra import column_space
from ._masked_arrays import read_only, reject_masked
from ._messages import close_matches, fitted_lines, listing, quoted
from ._options import (
    checked_choice,
    checked_flag,
    positive_integer,
    real_number,
    recorded_seed,
)
from ._rule_sets import (
    ANOVA_FDR,
    BY_NAME,
    ETAP_2024,
    ETAP_VEHICLE_SAMPLES,
    MEAN_COUNT,
    MODELS,
    N_PERMUTATIONS,
    RULE_SETS,
    WILLIAMS_P,
    RuleSet,
    anova_premodelling_test,
    etap_dose_levels,
    genes_kept_by_etap,
    largest_log2_fold_changes,
    log2_cpm_by_etap,
    passes_anova_premodelling_test,
    passes_prefilter,
)
from ._run_environment import RunTimes, computing_environment
from ._sample_scores import (
    VALUE_KINDS,
    SampleScores,
    contrast_table,
    fit_scores,
    sample_scores,
    tests_cell_types,
    value_kind,
)
from .activity import Activities
from .benchmark_responses import BenchmarkResponse
from .candidate_shapes import BETA_SCALE_FACTOR, CandidateShapes
from .cube import Cube
from .design import Contrasts, Design
from .design.checks import _aliasing
from .design.formula import quote_name
from .differential_expression import (
    DifferentialExpressionResult,
    GroupFit,
    ScreenFit,
    _limma_f_test,
    analysis_settings,
    dream_voom,
    fit_screen_group,
    limma_trend,
    limma_voom,
    screen_series_fit,
)
from .dose_axes import DoseAxis
from .dose_designs import DESCRIPTIVE, INFERENTIAL, DoseDesignReport, check_dose_design
from .normalization import library_sizes, log2_cpm, tmm_factors
from .pathway_scores import PathwayScores
from .stats._benchmark_dose_flags import checked_flag_sets
from .stats._benchmark_dose_search import search_settings
from .stats._dose_curve_models import SETS, curve_values, model_of
from .stats._dose_curve_search import fitter_settings
from .stats._mean_variance_trend import voom_log_cpm
from .stats.distributions import t_ppf
from .stats.dose_curves import (
    CONSTANT,
    VARIANCES,
    DoseCurveFits,
    _model_counts,
    _checked_model_set,
    _constant_variance_data,
    _CurveData,
    _fit_means,
    _no_model_fits,
    _turn_text,
    _unchecked_turns,
    fit_dose_curves,
)
from .stats.combined_p_values import partial_conjunction
from .stats.dream import ModeratedFixedEffectTests
from .stats.empirical_bayes import ModeratedFit, treat
from .stats.linear_models import LinearModelFit
from .stats.multiple_contrasts import (
    dunnett_contrasts,
    multiple_contrast_test,
    optimal_contrasts,
    stage_wise_adjusted_p_values,
    williams_contrasts,
)
from .stats.multiple_testing import adjust_p_values
from .stats.potency import (
    AVERAGE,
    BEST,
    BMDS_2026,
    N_RESAMPLES,
    BenchmarkDoses,
    EC50s,
    TargetDoses,
    _benchmark_doses,
    _averaged_values,
    _benchmark_record,
    _bmds_at_changes,
    _checked_responses,
    _mixture,
    _status_counts,
    _target_doses,
    benchmark_doses,
    ec50s,
)
from .stats.smoothing import NaturalSplineBasis
from .stats.trend_tests import williams_trend_test
from .table import Table

if TYPE_CHECKING:
    from .permutation_checks import PermutationCheck
    from .transcriptomic_points_of_departure import PointsOfDeparture

__all__ = ["DoseResponseResult", "dose_response"]

FloatArray = npt.NDArray[np.float64]
TableKey = tuple[str | None, ...]
"""The key of a table of a result: (cell type, table), or with by (cell type, table,
series), the series None for the interaction tests."""
INTERACTION_SUFFIX = "_interaction"
"""The suffix of the name of an interaction test, whether the series respond alike."""

# One assignment each, whose type mypy reads before it checks the modules that
# import them in a cycle.
SPLINE = "spline"
NONLINEARITY = "nonlinearity"
LINEAR_TREND = "linear_trend"
AVERAGE_CHANGE = "average_change"
DOSE_GROUPS = "dose_groups"
TESTS = (SPLINE, NONLINEARITY, LINEAR_TREND, AVERAGE_CHANGE, DOSE_GROUPS)
"""The tests of one moderated fit, in the order of tables and printouts; ``spline``
is read first, and ``average_change`` runs only when named."""
ONE_CONTRAST_TESTS = (LINEAR_TREND, AVERAGE_CHANGE)
"""The tests of one contrast, moderated t-tests in the analysis's table of a
contrast; the others are F-tests."""
DUNNETT, WILLIAMS, MCP = "dunnett", "williams", "mcp"
CONTRAST_TESTS = (DUNNETT, WILLIAMS, MCP)
"""The multiple contrast tests, run only when named, in the order of tables and
printouts."""
_ALL_TESTS = (*TESTS, *CONTRAST_TESTS)
EACH_DOSE = "each_dose"
"""The table of each dose against the vehicle, and the test of a gate with a fold
change."""
GATE = "gate"
"""The table of the gate's calls."""
GATE_TESTS = (SPLINE, DOSE_GROUPS, *CONTRAST_TESTS)
"""The tests of any response that a gate can take without a fold change."""
UP, DOWN = "up", "down"
DIRECTIONS = (UP, DOWN)
"""The directions of one-sided tests: a rise or a fall with dose, DoseFinding's
``"increasing"`` and ``"decreasing"``."""
SIGNED_TESTS = (*ONE_CONTRAST_TESTS, *CONTRAST_TESTS)
"""The tests of a change with a sign, which ``direction`` makes one-sided."""
# The alternative of the multiple contrast tests in each direction: the contrasts rise
# with dose, so a fall is a contrast below 0.
_ALTERNATIVES = {None: "two-sided", UP: "greater", DOWN: "less"}
# The options of the fit of scores, as limma takes them, and the threads of the
# multiple contrast tests and curves.
_SCORE_OPTIONS = ("trend", "robust", "n_threads")
# The analysis of scores, whose name the result records.
_LIMMA = "limma"
CURVES = "curves"
"""The table of the curves of named models, built from the fits on demand."""
BENCHMARK_DOSES = "benchmark_doses"
"""The table of the benchmark doses of the curves, built on demand."""
RULE_SET = "rule_set"
"""The table of the rule set's steps of each gene, with rules."""
EC50S = "ec50s"
"""The table of the EC50s of the curves' Hill curves, computed when asked for."""
# The tables that a result builds when asked for, beside those of its tests.
_BUILT_TABLES = (CURVES, BENCHMARK_DOSES, EC50S)
# The options of the analyses that change the values a fit would use, which curves of
# cell types that support only description use too.
_VALUE_OPTIONS = ("expression_filter", "normalization", "prior_count")
_BEST = "best"
AKAIKE = "akaike"
AVERAGING = (AKAIKE,)
"""How curves are averaged over a set's models: by their Akaike weights."""
# What the id column of a table names, in messages and printouts: a cube's genes, or
# the gene sets, sources or cell types of values of samples.
_NOUNS = {
    "feature_id": "gene",
    **{kind.id_column: kind.noun for kind in VALUE_KINDS.values()},
}
# The columns that name the rows of a table.
_ID_COLUMNS = ("feature_id", "symbol", *list(_NOUNS)[1:])
# The numbers of a cell type's fit that the summary reports.
_FIT_NUMBERS = ("n_features_tested", "df_residual", "df_prior")
# Of two tests of the same hypothesis in a cell type, the first of this order runs
# when the tests are chosen by default.
_PRIORITY = (SPLINE, DOSE_GROUPS, LINEAR_TREND, NONLINEARITY)
ANALYSES: dict[str, Callable[..., DifferentialExpressionResult]] = {
    "limma_voom": limma_voom,
    "limma_trend": limma_trend,
    "dream_voom": dream_voom,
}
"""The analyses of dose_response, by the name its results record."""
# The options of the analysis that dose_response sets itself.
_SET_HERE = ("contrasts", "f_tests", "adjust_across_groups")
SET_BY_DOSE_RESPONSE = (*_SET_HERE, "groups", "min_cells", "min_counts")
"""The options of the analysis that dose_response sets, or takes as arguments of its
own, and so does not pass on from its other options."""
_ACROSS_GROUPS = "adjusted_p_value_across_groups"
# The settings of a gate.
_GATE_SETTINGS = ("test", "fdr", "fold_change")
# The level of the calls a printout counts and of the default gate, and of the
# confidence bands.
_FDR = 0.05
_LEVEL = 0.95
# The default gate of a screen with a shared vehicle: in null screens of sci-Plex's
# size, it held each compound's gene calls to their FDR where the spline test's did
# not, and its active calls held theirs.
_SCREEN_GATE = {"fold_change": 1.5}
# The fewest genes that make a compound of a screen active.
_ACTIVE_GENES = 2
# The doses of a curve by default, evenly spaced along the dose axis.
_CURVE_POINTS = 100
# The names of the contrasts of the spline's coefficients, after the column of the
# dose axis they weigh, such as "spline_dose_s1".
_SPLINE_PREFIX = "spline_"
# The vehicle's name in the names of the multiple contrast tests' contrasts.
_VEHICLE = "vehicle"
# A candidate shape whose largest change at a cell type's treated doses is below the
# smallest normal double does not change there, to double precision.
_FLAT = float(np.finfo(np.float64).tiny)
# A score whose residual standard deviation is at most this share of its largest value
# has residuals of rounding alone.
_ROUNDING = 64.0 * float(np.finfo(np.float64).eps)


class _Estimates(NamedTuple):
    """The estimates of a cell type's dose groups against the vehicle, gene by gene,
    from the moderated fit of its dose-group model.

    ``theta`` holds each gene's estimates, ``(n_genes, n_doses)``; ``covariance``
    their unscaled covariance, ``(n_genes, n_doses, n_doses)``, which times
    ``posterior_variance`` is their covariance; and ``df_total`` the degrees of
    freedom of the moderated t-tests: one per gene, ``(n_genes,)``, under limma, and
    one per gene and dose, ``(n_genes, n_doses)``, under dream.
    """

    theta: FloatArray
    covariance: FloatArray
    posterior_variance: FloatArray
    df_total: FloatArray


class DoseResponseResult:
    """The dose tests of every cell type of a cube, or of one cell type's scores, from
    :func:`dose_response`.

    Tables, by cell type and test (:meth:`table`), one row per gene tested, in the
    cube's feature order:

    - ``"spline"``, ``"nonlinearity"`` and ``"dose_groups"``: F-tests, with
      ``feature_id``, ``symbol`` (when the cube's feature table has one),
      ``average_log2_cpm``, ``f_statistic``, ``df`` (its denominator degrees of
      freedom), ``p_value``, ``adjusted_p_value`` (Benjamini-Hochberg over the cell
      type's genes), ``adjusted_p_value_across_groups`` (over every cell type that
      ran the test) and ``standardized_f_statistic``, the F-statistic on infinite
      denominator degrees of freedom with the same p-value. The numerator degrees of
      freedom are in the cell type's entry of ``provenance["groups"]``
      (``f_test_df1``).
    - ``"linear_trend"`` and ``"average_change"``: the analysis's table of a
      contrast. For ``"linear_trend"``, ``log2_fold_change`` is the slope of the
      straight line, the change in log2 expression per log10 unit of dose on a log10
      axis (of dose plus the offset, with the vehicle on the axis) or per unit of
      dose on a linear one. For ``"average_change"``, it is the average change from
      the vehicle over the treated doses along the axis, in log2 units. Both have
      ``standard_error`` (not for dream), ``average_log2_cpm``, ``t``, ``p_value``,
      ``adjusted_p_value``, ``adjusted_p_value_across_groups`` and ``log_odds``;
      dream adds ``df`` and ``z_statistic``.
    - ``"dunnett"``, ``"williams"`` and ``"mcp"``: multiple contrast tests, each
      gene as a whole, with ``feature_id``, ``symbol``, ``average_log2_cpm``,
      ``contrast`` (the contrast of the most extreme t: the largest \\|t\\|, or with a
      direction the largest t for ``"up"`` and the smallest for ``"down"``; such as
      ``"10 - vehicle"``, ``"3 to 30 - vehicle"`` or a candidate shape's name: for
      the MCP step, the candidate whose contrast best matches the observed changes,
      not a fitted shape, since the shapes' contrasts are strongly correlated and
      fitting the shapes is MCP-Mod's modelling step, the curves of
      ``models="dosefinding"``), its ``t``,
      ``df`` (of the multivariate t), ``p_value`` (adjusted for the gene's
      contrasts, the single-step max-t test) and ``p_value_error`` (its Monte Carlo
      standard error), ``adjusted_p_value`` (Benjamini-Hochberg over the cell
      type's genes) and ``adjusted_p_value_across_groups``. Each contrast's weights
      on the treated doses are in the cell type's entry of ``provenance["groups"]``
      (``contrast_tests``).
    - ``"each_dose"``: each treated dose the cell type compares against the vehicle,
      the rows of a dose together, doses ascending, each dose's genes in the cube's
      feature order: ``feature_id``, ``symbol``, ``dose`` (in the axis's unit), then
      the columns of the analysis's table of a contrast, adjusted within the cell
      type and dose.
    - ``"gate"``: the gate's call of each gene (:attr:`gate`), with ``feature_id``,
      ``symbol``, ``p_value`` (the p-value of the gate's test, or with a fold change
      the smallest of the gene's TREAT p-values times the doses, capped at 1),
      ``adjusted_p_value`` (Benjamini-Hochberg over the cell type's genes) and
      ``passes_gate``, whether ``adjusted_p_value`` is at most the gate's FDR.

    - ``"curves"``, with ``models``: one row per gene and model fitted, the columns of
      :meth:`DoseCurveFits.table <cytepool.stats.dose_curves.DoseCurveFits.table>`
      with ``symbol`` after ``feature_id`` and, where the gate ran, ``passes_gate``
      after them, as in the table ``"gate"``, built from :meth:`curve_fits` when
      asked for; also for cell types that support only description, which have no
      gate.
    - ``"benchmark_doses"``, with ``bmr``: one row per BMR and gene with curves, the
      columns of :meth:`BenchmarkDoses.table <cytepool.stats.potency.BenchmarkDoses.table>`
      with ``symbol`` and ``passes_gate`` (as in the table ``"gate"``, in cell types
      where the gate ran) after ``feature_id``, and a column of failed checks per set
      of ``flags``, built from :meth:`benchmark_doses` when asked for; for cell types
      that support only description, without bounds or ``passes_gate``. Under
      ``averaging="akaike"``, the BMDs of each gene's averaged curve (``model``
      ``"average"``), with bootstrap bounds for the genes that pass the gate.
    - ``"ec50s"``, with ``models`` or ``rules``: one row per gene with curves, the
      columns of :meth:`EC50s.table <cytepool.stats.potency.EC50s.table>` with
      ``symbol`` and ``passes_gate`` after ``feature_id``, as for the benchmark doses:
      each gene's EC50 with its two-sided 95% profile-likelihood interval, Hill slope
      and plateaus, read from the Hill curve of the set, built from :meth:`ec50s`
      when asked for; for cell types that support only description, without
      intervals or ``passes_gate``. Each call computes the EC50s again, at about 5 ms
      of computing per gene, shared among the threads: 23 s for 10,000 genes on 2
      threads in the benchmark.
    - ``"rule_set"``, with ``rules``: one row per gene the rule set kept in the cell
      type (mean count of at least 5), with ``feature_id``, ``symbol`` (when the cube
      has one), ``anova_p_value``, ``anova_adjusted_p_value``,
      ``williams_trend_p_value``, ``direction`` (``"up"`` or ``"down"``),
      ``max_log2_fold_change`` (signed, at the dose whose change from the vehicle is
      largest), ``passes_prefilter``, ``model`` and ``model_choice`` (why it was
      chosen), ``fit_p_value`` (BMDS's test 4), ``bmd``, ``bmdl``, ``bmdu`` and
      ``bmd_status`` at the document's BMR, for ETAP ``bmd_vehicle_sd`` (the BMD at
      1.349 times the vehicle replicates' SD), ``failed_checks`` (the document's checks
      the BMD fails, joined by "; ", NTP's flag of a gene it keeps ending "(NTP keeps
      the gene)"; the ``flags_<set>`` column of the benchmark-dose table at the first
      BMR, under the rule set's name) and ``accepted``. Under ``rules`` the tables
      ``"curves"``, ``"benchmark_doses"`` and ``"ec50s"`` hold the rule set's curves of
      the genes that pass its prefilter, without ``passes_gate``.

    The tables of pathway scores or activities have one row per gene set or source,
    in the scores' order, with the columns :func:`~cytepool.limma` gives scores:
    ``gene_set`` or ``source`` in place of ``feature_id`` and ``symbol``;
    ``estimate``, the change in the scores' units, in place of ``log2_fold_change``;
    and ``average``, the mean score over the samples fitted, in place of
    ``average_log2_cpm``
    (https://docs.nygen.io/CytePool/statistics/dose-response#dose-response-signatures).
    Those of the composition of cell types, from
    :func:`~cytepool.composition_dose_response`, have one row per cell type, named in
    ``cell_type``, with ``estimate`` in log2 units, and no
    ``adjusted_p_value_across_groups``, as Benjamini-Hochberg adjusts each test over
    the cell types already
    (https://docs.nygen.io/CytePool/statistics/composition#composition-along-dose).

    :meth:`lowest_effective_doses` calls each dose against the vehicle in the genes
    that pass the gate, and gives each gene's lowest effective dose; with ``models``,
    :meth:`target_doses` reads the dose at which each gene's curve reaches a target
    change, with its bootstrap interval.

    With ``by``, each series of a cell type has every table above but the curves'
    and the rule set's, for its own doses, keyed (cell type, table, series) and read
    with ``table(group, name, series=...)``. With a shared vehicle, the series are a
    screen's compounds: :meth:`compound_summary` says which are active, and no
    interaction tests run. Otherwise each cell type has its interaction tests, which
    compare each series with the first, the reference, keyed (cell
    type, table, None): ``"spline_interaction"``, ``"nonlinearity_interaction"`` and
    ``"dose_groups_interaction"``, F-tests with the columns of the F-tests above, and
    ``"linear_trend_interaction"`` and ``"average_change_interaction"``, a contrast's
    table for two series, whose ``log2_fold_change`` is the second series' slope or
    average change minus the first's, and an F-test's for more. The slopes and splines
    of the interaction tests weigh each dose by its samples pooled over the series, so
    they equal the difference of the series' own ``linear_trend`` estimates and curves
    where the series keep proportional replicates at each dose
    (https://docs.nygen.io/CytePool/statistics/dose-response#dose-crossed-factors).

    ``summary`` has one row per cell type checked, or per cell type and series with
    ``by``, the series in the column ``series`` after ``group_id``: ``group_id``;
    ``status``, the check's (``"inferential"``, ``"descriptive"`` or ``"refused"``);
    ``tested``; ``reason``, why a cell type was not tested, the check's reason or the
    analysis's when its fit stopped, empty when tested; ``n_dose_groups_tested``, the
    vehicle and the treated doses compared; ``n_samples_used``; ``n_features_tested``;
    ``df_residual`` and ``df_prior`` of the fit (medians for dream; with ``by``, of the
    cell type's one fit), NaN where not tested; ``tests_not_run``, the tests of the
    design that a tested cell type did not run, whose reasons :meth:`table` gives; and
    ``n_genes_passing_gate``, NaN where the gate did not run, which is not a cell
    type without responding genes. With ``rules``, also ``rule_set_status``
    (``"analysed"``, ``"inactive: no gene passes the ANOVA pre-modelling test"``,
    ``"not modelled: ..."`` or ``"not analysed: ..."`` with the reason),
    ``n_genes_passing_anova``, ``n_genes_passing_prefilter`` and
    ``n_genes_accepted``, each NaN where its step did not run, which is not a cell
    type without such genes.

    Built by :func:`dose_response` from the summary, the tables, the design check
    (``design_report``), the provenance, as ``fits``, each tested cell type's result
    of the analysis without its tables, from which :meth:`fit` and :meth:`curve`
    compute the cell type's fit again, or the moderated fit of scores
    (:class:`~cytepool.stats.empirical_bayes.ModeratedFit`), which :meth:`curve`
    reads; as ``curves``, each cell type's genes fitted (``feature_id``, and
    ``symbol`` when the cube has one) with their
    :class:`~cytepool.stats.dose_curves.DoseCurveFits`; as ``benchmark_doses``, the
    :class:`~cytepool.stats.potency.BenchmarkDoses` of each cell type's curves; and
    with the ``cube`` and ``design`` analysed, from which
    :func:`~cytepool.permutation_check` runs the analysis again; a result of scores,
    or one built without them, cannot be checked. A pickled result carries the cube:
    a cube read from a cube file refers to its file, and a cube in memory carries its
    arrays. Immutable.

    Raises:
        TypeError: If ``summary`` is not a ``Table``, ``tables`` not a mapping of
            (cell type, test) to ``Table``, or of (cell type, test, series) to
            ``Table`` for every table of a result with ``by``, the series None for
            the interaction tests, ``fits`` not a mapping of cell type to
            ``DifferentialExpressionResult`` or ``ModeratedFit``, ``design_report``
            not a ``DoseDesignReport``, ``provenance`` not a mapping that JSON can
            write, ``curves`` not a mapping of cell type to a pair of a ``Table``
            and a ``DoseCurveFits``, ``benchmark_doses`` not a mapping of cell type
            to ``BenchmarkDoses``, ``cube`` not a ``Cube`` or ``design`` not a
            ``Design``.
        ValueError: If ``provenance`` holds a NaN or an infinity, or one of
            ``cube`` and ``design`` is given without the other.
    """

    __slots__ = (
        "_summary",
        "_tables",
        "_fits",
        "_report",
        "_record",
        "_curves",
        "_benchmark_doses",
        "_cube",
        "_design",
        "_last_screen",
    )

    _summary: Table
    _tables: Mapping[TableKey, Table]
    _fits: Mapping[str, DifferentialExpressionResult | ModeratedFit]
    _report: DoseDesignReport
    _record: str
    _curves: Mapping[str, tuple[Table, DoseCurveFits]]
    _benchmark_doses: Mapping[str, BenchmarkDoses]
    _cube: Cube | None
    _design: Design | None
    _last_screen: tuple[str, ScreenFit] | None

    def __init__(
        self,
        summary: Table,
        tables: Mapping[TableKey, Table],
        fits: Mapping[str, DifferentialExpressionResult | ModeratedFit],
        design_report: DoseDesignReport,
        provenance: Mapping[str, Any],
        *,
        curves: Mapping[str, tuple[Table, DoseCurveFits]] | None = None,
        benchmark_doses: Mapping[str, BenchmarkDoses] | None = None,
        cube: Cube | None = None,
        design: Design | None = None,
    ) -> None:
        if not isinstance(summary, Table):
            raise TypeError(f"summary must be a Table, got {type(summary).__name__}")
        if not isinstance(tables, Mapping):
            raise TypeError(
                "tables must be a mapping of (cell type, test) to Table, got "
                f"{type(tables).__name__}"
            )
        sizes = {len(key) if isinstance(key, tuple) else 0 for key in tables}
        for key, table in tables.items():
            pair = isinstance(key, tuple) and len(key) == 2 and sizes == {2}
            triple = isinstance(key, tuple) and len(key) == 3 and sizes == {3}
            named = isinstance(key, tuple) and all(
                isinstance(part, str) for part in key[:2]
            )
            series = triple and isinstance(key[2], str | None)
            if not (named and (pair or series)):
                raise TypeError(
                    "tables must be keyed by (cell type, test), or by (cell type, "
                    "test, series) for every table of a result with by, got the key "
                    f"{key!r}"
                )
            if not isinstance(table, Table):
                raise TypeError(
                    f"tables[{key!r}] must be a Table, got {type(table).__name__}"
                )
        if not isinstance(fits, Mapping):
            raise TypeError(
                "fits must be a mapping of cell type to DifferentialExpressionResult, "
                f"or to the ModeratedFit of scores, got {type(fits).__name__}"
            )
        for group, fit in fits.items():
            if not isinstance(fit, DifferentialExpressionResult | ModeratedFit):
                raise TypeError(
                    f"fits[{group!r}] must be a DifferentialExpressionResult, or the "
                    f"ModeratedFit of scores, got {type(fit).__name__}"
                )
        if not isinstance(design_report, DoseDesignReport):
            raise TypeError(
                "design_report must be a DoseDesignReport, got "
                f"{type(design_report).__name__}"
            )
        if not isinstance(provenance, Mapping):
            raise TypeError(
                f"provenance must be a mapping, got {type(provenance).__name__}"
            )
        curves = {} if curves is None else curves
        if not isinstance(curves, Mapping):
            raise TypeError(
                "curves must be a mapping of cell type to a pair of a Table of genes "
                f"and their DoseCurveFits, got {type(curves).__name__}"
            )
        for group, item in curves.items():
            if not (
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[0], Table)
                and isinstance(item[1], DoseCurveFits)
            ):
                raise TypeError(
                    f"curves[{group!r}] must be a pair of a Table of genes and their "
                    f"DoseCurveFits, got {type(item).__name__}"
                )
        benchmark_doses = {} if benchmark_doses is None else benchmark_doses
        if not isinstance(benchmark_doses, Mapping):
            raise TypeError(
                "benchmark_doses must be a mapping of cell type to BenchmarkDoses, got "
                f"{type(benchmark_doses).__name__}"
            )
        for group, found in benchmark_doses.items():
            if not isinstance(found, BenchmarkDoses):
                raise TypeError(
                    f"benchmark_doses[{group!r}] must be a BenchmarkDoses, got "
                    f"{type(found).__name__}"
                )
        if cube is not None and not isinstance(cube, Cube):
            raise TypeError(f"cube must be a Cube or None, got {type(cube).__name__}")
        if design is not None and not isinstance(design, Design):
            raise TypeError(
                f"design must be a Design or None, got {type(design).__name__}"
            )
        if (cube is None) != (design is None):
            raise ValueError(
                "give both the cube and the design that dose_response analysed, or "
                "neither: permutation_check needs both to run the analysis again"
            )
        state = {
            "_summary": summary,
            "_tables": MappingProxyType(dict(tables)),
            "_fits": MappingProxyType(dict(fits)),
            "_report": design_report,
            # JSON holds no arrays: json.dumps raises TypeError for one.
            "_record": json.dumps(provenance, allow_nan=False),
            "_curves": MappingProxyType(dict(curves)),
            "_benchmark_doses": MappingProxyType(dict(benchmark_doses)),
            "_cube": cube,
            "_design": design,
            # A screen's cell type fitted last by a series' refit, and its fit.
            "_last_screen": None,
        }
        for name, value in state.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("DoseResponseResult is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("DoseResponseResult is immutable")

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (
            _restore_result,
            (
                self._summary,
                dict(self._tables),
                dict(self._fits),
                self._report,
                self.provenance,
                dict(self._curves),
                dict(self._benchmark_doses),
                self._cube,
                self._design,
            ),
        )

    @property
    def summary(self) -> Table:
        """The status of each cell type checked, whether it was tested and why not,
        its dose groups, samples, genes and degrees of freedom, and the genes that
        pass the gate."""
        return self._summary

    @property
    def tables(self) -> Mapping[TableKey, Table]:
        """The tables of the tests, by (cell type, test), (cell type, ``"each_dose"``)
        and (cell type, ``"gate"``), or with ``by`` by (cell type, test, series) and
        (cell type, interaction test, None); the tables of curves, benchmark doses and
        EC50s are built by :meth:`table` when asked for."""
        return self._tables

    @property
    def cube(self) -> Cube | None:
        """The cube analysed; None for a result built without it."""
        return self._cube

    @property
    def design(self) -> Design | None:
        """The design given, of the terms other than dose; None for a result built
        without it."""
        return self._design

    @property
    def gate(self) -> dict[str, Any]:
        """The gate's ``test``, ``fdr`` and ``fold_change``, as a new dict that
        ``dose_response(..., gate=result.gate)`` takes back."""
        gate: dict[str, Any] = json.loads(self._record)["settings"]["gate"]
        return gate

    @property
    def design_report(self) -> DoseDesignReport:
        """The check of the design, from :func:`~cytepool.check_dose_design`."""
        return self._report

    @property
    def groups(self) -> tuple[str, ...]:
        """The cell types checked, in order."""
        return tuple(dict.fromkeys(self._summary["group_id"].tolist()))

    @property
    def tests(self) -> tuple[str, ...]:
        """The tests of the design, those named or, when none were, those it
        supports, in the order spline, nonlinearity, linear_trend, average_change
        and dose_groups, then the multiple contrast tests named, in the order
        dunnett, williams and mcp; the gate's test is among them, named or not."""
        return tuple(json.loads(self._record)["tests"])

    @property
    def method(self) -> str:
        """The analysis, ``"limma_voom"``, ``"limma_trend"`` or ``"dream_voom"``, or
        ``"limma"`` for scores."""
        return str(json.loads(self._record)["method"])

    @property
    def dose(self) -> DoseAxis:
        """The dose axis."""
        return DoseAxis(**self.settings["dose"])

    @property
    def spline_basis(self) -> NaturalSplineBasis | None:
        """The basis of the spline of dose, placed on the doses of the design's
        samples; None when fewer than two doses are on the axis."""
        basis = self.settings["spline_basis"]
        return None if basis is None else NaturalSplineBasis(**basis)

    @property
    def candidates(self) -> CandidateShapes | None:
        """The candidate shapes of the MCP step, given or spread over the design's
        doses; None when ``"mcp"`` was not named."""
        record = self.settings["candidates"]
        return None if record is None else CandidateShapes(**record)

    @property
    def settings(self) -> dict[str, Any]:
        """The settings of the analysis, as a new dict, also in the provenance.

        They hold the axis (``dose``, as :meth:`DoseAxis.to_dict` gives it), the
        column of the series crossed with dose (``by``; None for one series), the
        spline's basis (``spline_basis``, as
        :meth:`~cytepool.stats.smoothing.NaturalSplineBasis.to_dict` gives it), the
        tests and ``spline_df`` as given, the candidate shapes of ``"mcp"``
        (``candidates``, as :meth:`CandidateShapes.to_dict` gives them; None without
        ``"mcp"``), the seed of the multiple contrast tests (``seed``; None when none
        ran), the gate (``gate``, as :attr:`gate` gives it), the ``direction`` of
        one-sided tests (None for two-sided ones), the curves' ``models`` and
        ``variance``, the BMRs given (``bmr``, as :meth:`BenchmarkResponse.to_dict`
        gives each; None without) and the sets of checks (``flags``), the analysis,
        and ``batch``, ``groups``, ``min_cells`` and ``min_counts`` (None for
        scores). The analysis's other options are in the provenance's
        ``analysis_settings``, as the analysis records them, and for scores
        ``trend`` and ``robust``.
        """
        settings: dict[str, Any] = json.loads(self._record)["settings"]
        return settings

    @property
    def provenance(self) -> dict[str, Any]:
        """A JSON-serialisable record of what produced every number, as a new dict.

        It holds the analysis (``method``) and the versions of the software; the cube
        (``cube``): its fingerprint, the digests it is built from and its own
        provenance, for scores the record of the cube they were computed from, None
        for scores of an array; the layer read (None for scores); for scores
        (``scores``, None for a cube) their type, method, settings and names; the
        model of the dose groups (``design``): its
        formula, columns, levels and the values of its variables for every sample;
        the settings, and the analysis's settings in full (``analysis_settings``,
        null when no cell type was fitted); the gate's adjustment for multiple testing
        (``gate_adjustment``); the tests of the design; and, for every
        cell type (``groups``), its status, whether it was tested and why not, the
        doses it compares with their samples, the contrasts of each test it ran
        (``tests``), the tests it did not run with the reasons, the numerator
        degrees of freedom of each test it ran (``f_test_df1``), the weights of
        every contrast of its fit on the model's columns (``contrasts``), the
        weights on the treated doses of each multiple contrast test's contrasts, with
        the dimensions the MCP step's contrasts span and the candidate shapes it left
        out (``contrast_tests``), the analysis's record of its fit (``fit``: the
        samples used and left out, the features tested, the span of voom's trend and
        the warnings; for scores the samples used and left out, the columns aliased
        and the scores tested), and, with ``models``, its curves (``curves``: the
        variance mode, the data they were fitted to, the models fitted and not fitted
        with the reasons, why turns could not be checked for a dose group that drives
        them (``turns_unchecked``, empty when they could), the genes, the scores left
        out with their reasons (``left_out``, empty for a cube's genes), or why the
        cell type has none), and, with ``bmr``, its benchmark doses
        (``benchmark_doses``: the BMRs with the 1 SD comparison added, the bounds or
        why there are none, the threshold of each BMR's bounds, the range of doses
        searched and the count of BMDs whose bounds could not be computed; None
        without curves). With ``models``, ``curves`` also holds each model's mean
        and parameters, the sizes of the grids and the refinement's settings, and
        with ``bmr``, ``benchmark_doses`` how BMDs and their bounds are searched. With
        ``rules``, each cell type's ``rule_set`` holds its status, the samples and
        doses it read, the dose levels ETAP's minimums left out, the genes kept, the
        genes that pass each step and the seed of Williams' permutations. With
        ``by``, ``groups`` holds an entry per cell type and series, whose ``series``
        names its series, and ``interactions`` one per cell type: its interaction tests'
        contrasts (``tests``), those that did not run with the reasons
        (``tests_not_run``) and the numerator degrees of freedom of each that ran
        (``f_test_df1``). Each cell type's ``run_time`` gives the seconds of each of its
        stages that ran (``linear_model``, which also computes the fit again for the
        multiple contrast tests and the curves, ``multiple_contrast_tests``, ``gate``,
        which with a fold change computes the fit again too, ``curves``,
        ``benchmark_doses`` and ``rule_set``, which holds the rule set's curves and
        benchmark doses); the provenance's ``run_time`` gives the start (``started_at``,
        UTC), the seconds of the design check (``design_check``) and of the whole run
        (``total``); and ``environment`` the computer that ran it: the operating system,
        the machine, Python's implementation, llvmlite's version, numpy's BLAS and the
        instruction sets numpy uses (``cpu_features``), and numba's threads.
        """
        record: dict[str, Any] = json.loads(self._record)
        return record

    def table(
        self, group: str | None = None, name: str | None = None, series: Any = None
    ) -> Table:
        """Return the table of one cell type and test, or of each dose.

        Args:
            group: A cell type; it may be left out when one cell type was checked,
                as for the one group of a composition of cell types, whose cell types
                are the tables' rows.
            name: A test the cell type ran, ``"spline"``, ``"nonlinearity"``,
                ``"linear_trend"``, ``"average_change"``, ``"dose_groups"``,
                ``"dunnett"``, ``"williams"`` or ``"mcp"``; ``"each_dose"`` for each
                dose against the vehicle; ``"gate"`` for the gate's calls;
                ``"curves"`` for the curves of named models; ``"benchmark_doses"``
                for their benchmark doses; ``"ec50s"`` for the EC50s of their Hill
                curves; or ``"rule_set"`` for the rule set's steps of each gene; with
                ``by``, also ``"spline_interaction"``, ``"nonlinearity_interaction"``,
                ``"linear_trend_interaction"``, ``"average_change_interaction"`` or
                ``"dose_groups_interaction"`` for the interaction tests. The class
                documentation gives the columns.
            series: With ``by``, the series of a table of one series, as the summary's
                column ``series`` names it or as the value of the sample table's column;
                None for the interaction tests, and without ``by``.

        Raises:
            ValueError: If ``group`` is left out and several cell types were
                checked, ``name`` is left out, or ``series`` is left out for a table
                of one series of a result with ``by``, given for an interaction
                test, or given without ``by``.
            TypeError: If ``group`` is not a string, or ``series`` is not text,
                True or False, or a number.
            KeyError: If the cell type was not checked or not tested, or the test, or
                the gate's test, or the rule set, was not run there, or it has no
                curves, or, for ``"ec50s"``, its Hill curve was not fitted; the message
                says why.
        """
        reject_masked(series, "series")
        group = self._group(group)
        name = only_key(name, self._table_names(), "name", "tables")
        if name == CURVES:
            genes, fits = self._curve_pair(group)
            rows = np.repeat(np.arange(len(genes)), len(fits.models))
            rules = self.settings.get("rules")
            return _with_gene_columns(
                fits.table(feature_ids=genes[genes.columns[0]]),
                genes,
                rows,
                self._tables.get((group, GATE)) if rules is None else None,
            )
        if name == BENCHMARK_DOSES:
            genes, _ = self._curve_pair(group)
            doses = self.benchmark_doses(group)
            rules = self.settings.get("rules")
            table = doses.table(
                flags=self.settings["flags"] if rules is None else rules
            )
            rows = np.tile(np.arange(len(genes)), len(doses.benchmark_responses))
            # A rule set's genes follow its document's count filter, not the
            # analysis's, so its tables carry no gate calls.
            gate = self._tables.get((group, GATE)) if rules is None else None
            return _with_gene_columns(table, genes, rows, gate)
        if name == EC50S:
            genes, _ = self._curve_pair(group)
            rules = self.settings.get("rules")
            return _with_gene_columns(
                self.ec50s(group).table(),
                genes,
                np.arange(len(genes)),
                self._tables.get((group, GATE)) if rules is None else None,
            )
        names = self._table_names()
        vehicle = self.settings.get("shared_vehicle")
        if vehicle is not None and name.endswith(INTERACTION_SUFFIX):
            raise KeyError(f"{name!r} was not run: {_NO_INTERACTIONS}")
        if name not in (*names, RULE_SET):
            known = [*_ALL_TESTS, EACH_DOSE, GATE, *_BUILT_TABLES, RULE_SET, *names]
            raise KeyError(
                f"no table {name!r}; the tables are: "
                f"{listing(names)}{close_matches(str(name), known)}"
            )
        key, label = self._key(group, name, series)
        found = self._tables.get(key)
        if found is not None:
            return found
        if name.endswith(INTERACTION_SUFFIX):
            record = next(
                e for e in self.provenance["interactions"] if e["group_id"] == group
            )
            raise KeyError(
                f"{name!r} was not run in {group!r}: {record['tests_not_run'][name]}"
            )
        if name == RULE_SET:
            if self.settings.get("rules") is None:
                raise KeyError(
                    "dose_response ran without a rule set, so no cell type has the "
                    "table 'rule_set'; pass rules='ntp_2018' or 'etap_2024'"
                )
            record = next(
                e for e in self.provenance["groups"] if e["group_id"] == group
            )["rule_set"]
            raise KeyError(
                f"{self.settings['rules']} did not run in {group!r}: {record['status']}"
            )
        entry = self._tested(group, label)
        where = repr(group) if label is None else f"{group!r}, series {label!r}"
        if name == GATE:
            raise KeyError(f"the gate was not run in {where}: {self._no_gate(entry)}")
        raise KeyError(
            f"{name!r} was not run in {where}: {entry['tests_not_run'][name]}"
        )

    def _table_names(self) -> list[str]:
        """The names of the tables: the tests, each dose, the gate and, with models
        or rules, curves and EC50s, with bmr or rules, benchmark doses, with rules,
        the rule set's steps, and with by but no shared vehicle, the interaction
        tests."""
        settings = self.settings
        rules = settings.get("rules") is not None
        curves = [CURVES, EC50S] if settings.get("models") is not None or rules else []
        doses = [BENCHMARK_DOSES] if settings.get("bmr") is not None or rules else []
        crossed = (
            [test + INTERACTION_SUFFIX for test in self.tests if test in TESTS]
            if settings.get("by") is not None and settings.get("shared_vehicle") is None
            else []
        )
        return [
            *self.tests,
            EACH_DOSE,
            GATE,
            *curves,
            *doses,
            *([RULE_SET] if rules else []),
            *crossed,
        ]

    def _key(self, group: str, name: str, series: Any) -> tuple[TableKey, str | None]:
        """The key of a table of a cell type and the label of its series: (cell
        type, table) without by; with by, (cell type, table, series), the series
        None for the interaction tests, which only a result with by has."""
        if name.endswith(INTERACTION_SUFFIX):
            if series is not None:
                raise ValueError(
                    f"{name!r} compares the series of {self.settings['by']!r}, so it "
                    "takes no series; leave series out"
                )
            return (group, name, None), None
        label = self._series_label(group, series)
        return ((group, name) if label is None else (group, name, label)), label

    def _series_label(self, group: str, series: Any) -> str | None:
        """The label of a series of a cell type asked for, None without by."""
        by = self.settings.get("by")
        if by is None:
            if series is not None:
                raise ValueError(
                    "series names a series of a result with by, and dose_response ran "
                    "without; leave series out"
                )
            return None
        labels = self._summary["series"][self._summary["group_id"] == group].tolist()
        return series_key(series, labels, by)

    def _n_threads(self) -> int | None:
        """The threads the analysis was given, which the tables built when asked for
        use; None for scores, whose analysis records none."""
        settings = self.provenance.get("analysis_settings") or {}
        found = settings.get("n_threads")
        return None if found is None else int(found)

    def fit(self, group: str | None = None) -> GroupFit:
        """Compute the fit of a tested cell type again: its values, weights and
        moderated tests.

        The fit of the cell type's model of the dose groups, as
        :meth:`DifferentialExpressionResult.fit` computes it again from the cube and
        settings the result keeps; it takes the time of the cell type's analysis.
        Its moderated tests are those of the contrasts in the cell type's entry of
        ``provenance["groups"]``: each dose against the vehicle, named after its
        indicator such as ``dose_0.1``, the spline's coefficients, the linear trend
        and, for curves of weighted or moderated variance, the vehicle's mean at the
        samples' average of the design's other terms (``vehicle_mean``). With ``by``,
        the one fit of the cell type's series, whose contrasts end with the series,
        such as ``dose_0.1_genotype_KO`` and ``linear_trend_genotype_KO``, beside the
        contrasts of the interaction tests.

        Args:
            group: A cell type that was tested; it may be left out when one cell
                type was checked.

        A result of scores or of the composition of cell types has no such fit: its
        tables and :meth:`curve` give the tests of its values; nor has a screen with a
        shared vehicle, whose series are tested one at a time.

        Raises:
            ValueError: If ``group`` is left out and several cell types were
                checked, the fit no longer gives what the result records (a lazy
                cube whose source changed), or the result tests scores or a screen
                with a shared vehicle.
            TypeError: If ``group`` is not a string.
            KeyError: If the cell type was not checked or not tested.
        """
        group = self._group(group)
        if self.settings.get("shared_vehicle") is not None:
            raise ValueError(
                "fit() computes a cell type's fit again with every contrast of its "
                "tests, and a screen with a shared vehicle tests its series one at a "
                "time from one fit, whose contrasts of every series together would "
                "fill memory; the tables, lowest_effective_doses(group, series) and "
                "curve(group, genes, series=...) give each series' tests"
            )
        if self.settings.get("by") is None:
            self._tested(group)
        elif group not in self._fits:
            reasons = "; ".join(
                f"{e['series']}, {e['status']}: {e['reason']}"
                for e in self.provenance["groups"]
                if e["group_id"] == group
            )
            raise KeyError(
                f"cell type {group!r} was not tested in any series ({reasons})"
            )
        found = self._fits[group]
        if isinstance(found, ModeratedFit):
            kind = value_kind(self.provenance["scores"])
            assert kind is not None  # a result of values of samples keeps their fit
            tested = (
                f"{kind.description}, whose values are their own: the tables and "
                "curve() give their tests"
                if kind.rows_are_cell_types
                else "scores, whose values are their own: the tables, curve() and "
                "limma give their tests"
            )
            raise ValueError(
                "fit() computes the fit of a cube's cell type again, with voom's "
                f"values and weights, and this result tests {tested}"
            )
        return found.fit(group)

    def curve(
        self,
        group: str | None = None,
        genes: str | Sequence[str] | None = None,
        *,
        at: npt.ArrayLike | None = None,
        model: str | None = None,
        series: Any = None,
    ) -> Table:
        """Return the fitted spline of genes against the vehicle, with a 95% band, or
        their curves of a named model.

        The curve at dose x is the fitted spline minus the vehicle's mean,
        f(x) - mu_0, a contrast a(x)'theta of the cell type's dose groups: with the
        vehicle in a group of its own, 0 at the vehicle with a standard error of 0;
        with the vehicle on the axis, the spline need not pass through the
        vehicle's mean, and its value at the vehicle shows how far it misses. The
        standard error is (a(x)' V a(x))^(1/2) times the gene's posterior standard
        deviation, with V the unscaled covariance of the dose groups' estimates,
        each gene's own under voom's weights; the band is pointwise, the estimate
        plus and minus the 0.975 quantile of t on the degrees of freedom of the
        gene's moderated t-tests, as limma's ``topTable(confint = TRUE)`` forms
        intervals (https://docs.nygen.io/CytePool/statistics/dose-response#dose-response-curves).
        The fit of a cube's cell type is computed again
        (:meth:`DifferentialExpressionResult.fit`), which takes the time of its
        analysis; a result of scores keeps theirs. A screen with a shared vehicle
        keeps the cell type it fitted again last, so that the first series read in a
        cell type takes the time of its fit, about 10 s for a line of sci-Plex, and
        each other series of it a fraction of a second.

        With ``model``, the curve at dose x is the fitted model minus the mean of the
        vehicle that the curves were fitted to, f(x) - ybar_0, from the parameters of
        :meth:`curve_fits`, without a band; its value at the vehicle shows how far
        the model misses the vehicle's mean
        (https://docs.nygen.io/CytePool/statistics/dose-response#dose-response-model-curves).

        Args:
            group: A cell type that was tested, or with ``model`` one with curves; it
                may be left out when one cell type was checked, as for the one group
                of a composition of cell types.
            genes: A feature id or symbol, or a list of them, among the genes tested
                there, or fitted with ``model``; for scores, gene sets or sources by
                name, and for a composition, cell types; None for every gene.
            at: Doses in the axis's unit: the vehicle's 0, and doses from the lowest
                to the highest dose the cell type compares, or from 0 when the
                vehicle sits on the axis; with ``model``, any dose from 0 to the
                highest, as every model is fitted with the vehicle at dose 0. The
                curve is not extrapolated. None gives 100 doses evenly spaced along
                the dose axis, from the lowest dose the cell type compares, or from
                the vehicle when it sits on the axis, to the highest; a vehicle in a
                group of its own, where the curve is 0, is left out.
            model: None for the spline; a model of the cell type's curves, such as
                ``"hill"``; ``"best"`` for each gene's best model; or ``"average"``
                for each gene's curve averaged over its models by their Akaike
                weights, for a set of several models; genes without one are left out
                when ``genes`` is None.
            series: With ``by``, the series whose spline to give, as for
                :meth:`table`; refused without ``by``.

        Returns:
            One row per gene and dose, the genes in the order given and each gene's
            doses in the order of ``at``: ``feature_id``, ``symbol`` (when the
            cube's feature table has one), ``dose``, ``log2_fold_change``,
            ``standard_error``, ``ci_lower`` and ``ci_upper``; with ``model``,
            ``feature_id``, ``symbol``, ``model``, ``dose`` and
            ``log2_fold_change``. For scores, ``gene_set`` or ``source``, and for a
            composition ``cell_type``, with ``estimate``, in place of the genes'
            columns and ``log2_fold_change``.

        Raises:
            TypeError: If ``group`` is not a string, ``genes`` is not a feature id
                or symbol or a list of them, or ``at`` is not real-valued, or either
                is or holds a numpy masked array.
            ValueError: If ``group`` is left out and several cell types were
                checked; the result is of ``dream_voom``, whose fits do not keep
                the degrees of freedom a band needs; the cell type's doses cannot
                estimate the spline, or no spline is placed; a symbol names several
                genes tested there; or a dose of ``at`` is not finite, is negative,
                or lies outside the doses the cell type compares; ``model`` is not
                one of the cell type's models, ``"best"`` or ``"average"``, is
                ``"average"`` for a set of one model, or a gene named has no best
                model.
            KeyError: If the cell type was not checked or not tested, or has no
                curves with ``model``, or a gene was not tested or fitted there.
        """
        reject_masked(genes, "genes")
        reject_masked(at, "at")
        reject_masked(model, "model")
        reject_masked(series, "series")
        group = self._group(group)
        label = self._series_label(group, series)
        if model is not None:
            return self._model_curve(group, genes, at, model)
        entry = self._tested(group, label)
        if self.method == "dream_voom":
            raise ValueError(
                "curve() needs each curve point's degrees of freedom, which dream's "
                "fits do not keep; the tests of a dream_voom result are complete, "
                "and limma_voom gives curves with bands"
            )
        axis, basis = self.dose, self.spline_basis
        doses = np.array(entry["doses"], dtype=np.float64)
        samples = np.array(entry["samples"], dtype=np.float64)
        weights = (
            None if basis is None else _spline_weights(axis, basis, doses, samples)
        )
        if basis is None or weights is None:
            raise ValueError(
                f"no curve in {group!r}: {_no_spline_reason(axis, basis, doses)}"
            )
        at_doses = (
            _curve_grid(axis, doses)
            if at is None
            else _curve_doses(at, axis, doses, group)
        )
        features, moderated = self._moderated(group, label)
        names = _indicator_names(axis, doses[1:], self._suffix(label))
        estimates = _dose_group_estimates(moderated, names)
        rows = gene_rows(genes, features, group)
        columns = axis.design_columns({axis.column: at_doses}, basis)
        z = np.column_stack([np.ones(at_doses.size), *columns.values()])
        # The curve's weights on the treated doses: f(x) - mu_0 = c(x)'theta. With
        # the vehicle in a group of its own, the spline passes through the vehicle's
        # mean, so the curve is 0 there, exactly.
        c = (z @ weights)[:, 1:]
        if axis.vehicle == "own_group":
            c[at_doses == 0.0] = 0.0
        theta = estimates.theta[rows]
        estimate = theta @ c.T
        variance = (
            np.einsum("ak,gkl,al->ga", c, estimates.covariance[rows], c)
            * estimates.posterior_variance[rows, None]
        )
        error = np.sqrt(np.maximum(variance, 0.0))
        quantile = np.asarray(
            t_ppf(0.5 + _LEVEL / 2.0, estimates.df_total[rows]), dtype=np.float64
        )
        margin = quantile[:, None] * error
        # The features' columns repeated by position, which keeps them as they were
        # checked.
        genes_of_rows = features.take(np.repeat(rows, at_doses.size))
        return genes_of_rows.select(
            [name for name in _ID_COLUMNS if name in genes_of_rows]
        ).with_columns(
            {
                "dose": np.tile(at_doses, rows.size),
                self._change(): estimate.ravel(),
                "standard_error": error.ravel(),
                "ci_lower": (estimate - margin).ravel(),
                "ci_upper": (estimate + margin).ravel(),
            }
        )

    def lowest_effective_doses(
        self, group: str | None = None, series: Any = None
    ) -> Table:
        """Return the lowest dose from which each gene of a cell type responds, by
        stage-wise calls of each dose against the vehicle in the genes that pass the
        gate.

        The calls of the stage-wise procedure of stageR (Heller et al. 2009; Van den
        Berge et al. 2017), with the gate (:attr:`gate`) as its screen: the gate
        passes R of the G genes it tested at its FDR, alpha; in each gene it passes,
        each dose against the vehicle is called by Holm's step-down procedure with
        Shaffer's first step at the level R alpha / G, through
        :func:`~cytepool.stats.multiple_contrasts.stage_wise_adjusted_p_values`, on
        the moderated t-tests of the table ``"each_dose"``, or, under a gate with a
        fold change, on each dose's TREAT p-value against that fold change, from the
        cell type's fit computed again, as :meth:`fit` computes it, or, for a screen
        with a shared vehicle, as :meth:`curve` computes it, once per cell type. The
        lowest effective dose is the lowest dose called: the lowest whose change is
        called or, with a fold change, the lowest whose change beyond it is called.
        The calls control the overall false discovery rate (OFDR) at alpha: the
        expected share of the genes passed with at least one false call, the gate's
        or a dose's, proved under independence between genes (Heller et al. 2009)
        and expected wherever Benjamini-Hochberg controls the false discovery rate
        (Van den Berge et al. 2017). With ``direction``, the gate is one-sided, a
        test that every dose equals the vehicle as valid as a two-sided one, and the
        doses stay two-sided, so that a dose called can move either way
        (https://docs.nygen.io/CytePool/statistics/dose-response#one-sided-dose-tests).

        An effective dose here is a dose whose change is detectable at the stage-wise
        level, with no threshold on its size but the gate's fold change: toxicology's
        lowest observed effect level (LOEL), and the ICH E4 sense of a dose that
        shows an effect; the clinical minimum effective dose usually adds a
        clinically relevant size. It is a tested dose, not a potency between doses,
        and it moves with the replicates, the spacing of the doses and the gate's
        FDR. A gene can pass the gate with no dose called. The values hold only at the
        gate's FDR, and a call is a value at most it, as stageR counts; another
        level or another test is another gate, such as ``gate={"test": "williams",
        "fdr": 0.1}`` in :func:`dose_response`
        (https://docs.nygen.io/CytePool/statistics/dose-response#lowest-effective-dose).

        Args:
            group: A cell type that was tested; it may be left out when one cell type
                was checked.
            series: With ``by``, the series whose doses to call, as for
                :meth:`table`; refused without ``by``.

        Returns:
            A table of one row per gene tested in the cell type, in the cube's
            feature order, with ``feature_id``, ``symbol`` (when the cube's feature
            table has one), ``passes_gate`` (as in the table ``"gate"``),
            ``lowest_effective_dose`` (in the axis's unit; NaN when no dose is
            called), ``log2_fold_change`` and ``stage_wise_adjusted_p_value`` (that
            dose's change from the vehicle and its stage-wise adjusted p-value; NaN
            with the dose), and ``n_doses_called``; for scores, ``gene_set`` or
            ``source`` and ``estimate`` in place of the genes' columns and
            ``log2_fold_change``.

        Raises:
            ValueError: If ``group`` is left out and several cell types were
                checked, or, under a gate with a fold change, the fit computed again
                no longer gives what the result records.
            KeyError: If the cell type was not checked or not tested, or the gate was
                not run there; the message says why.
            TypeError: If ``group`` is not a string.
        """
        reject_masked(series, "series")
        group = self._group(group)
        gate_key, label = self._key(group, GATE, series)
        entry = self._tested(group, label)
        gate = self._tables.get(gate_key)
        if gate is None:
            raise KeyError(f"the gate was not run in {group!r}: {self._no_gate(entry)}")
        doses = np.array(entry["doses"][1:], dtype=np.float64)
        each = self._tables[self._key(group, EACH_DOSE, label)[0]]
        genes = len(gate)

        def by_dose(column: str) -> FloatArray:
            values = np.asarray(each[column], dtype=np.float64)
            return values.reshape(doses.size, genes).T

        setting = self.gate
        if setting["fold_change"] is None:
            per_dose = by_dose("p_value")
        else:
            per_dose = _treat_p_values(
                self._moderated(group, label)[1].fit,
                _indicator_names(self.dose, doses, self._suffix(label)),
                setting["fold_change"],
                self.method,
                self.provenance["analysis_settings"]["robust"],
            )
        level = setting["fdr"]
        adjusted = stage_wise_adjusted_p_values(
            np.asarray(gate["p_value"], dtype=np.float64),
            per_dose,
            alpha=level,
            method="holm",
        )
        called = adjusted <= level
        lowest = np.argmax(called, axis=1)
        rows = np.arange(genes)
        some = called.any(axis=1)
        columns = [name for name in _ID_COLUMNS if name in gate]
        change = self._change()
        return Table(
            {
                **{name: gate[name] for name in columns},
                "passes_gate": gate["passes_gate"],
                "lowest_effective_dose": np.where(some, doses[lowest], np.nan),
                change: np.where(some, by_dose(change)[rows, lowest], np.nan),
                "stage_wise_adjusted_p_value": np.where(
                    some, adjusted[rows, lowest], np.nan
                ),
                "n_doses_called": called.sum(axis=1).astype(np.int64),
            }
        )

    def compound_summary(self) -> Table:
        """Return which compounds of a screen change expression in each cell type.

        A compound is active in a cell type when the hypothesis that fewer than two
        of its genes pass the gate's test is rejected at the gate's false discovery
        rate among the cell type's compounds: by default, that fewer than two
        change beyond 1.5-fold at a dose. Its p-value is the partial conjunction
        p-value of its gate's p-values over its m genes tested (Benjamini and Heller
        2008), min over j >= 2 of (m - 1) p_(j) / (j - 1), Simes's combination of
        all but the smallest; the compounds of a cell type are then adjusted by
        Benjamini-Hochberg, and a compound is active at an adjusted p-value at most
        the gate's FDR. One gene alone does not make a compound active: the
        p-value of one gene's test, at the level that hundreds of compounds and
        thousands of genes ask, falls in the far tail where limma-voom's null
        p-values are too small, and in null screens of sci-Plex's size it made an
        active compound out of a null one in 26% of the screens under the 1.5-fold
        gate, where two genes made none
        (https://docs.nygen.io/CytePool/statistics/dose-response#dose-compound-screens).

        The active calls control the false discovery rate among a cell type's
        compounds, and each compound's gate the false discovery rate among its
        genes; the genes of the compounds called active can hold a larger share of
        false calls than the gate's FDR, as in any two-stage selection (Heller et al.
        2009).

        Returns:
            A table of one row per cell type and series, in the summary's order,
            with ``group_id``, ``series``, ``status``, ``tested``, ``reason`` and
            ``n_genes_passing_gate``, as in the summary; ``p_value``, the series'
            partial conjunction p-value of two genes, NaN where its gate did not
            run or tested fewer than two genes; ``adjusted_p_value``,
            Benjamini-Hochberg over the series of the cell type that have one; and
            ``active``.

        Raises:
            ValueError: If the result is not of a screen with a shared vehicle.
        """
        if self.settings.get("shared_vehicle") is None:
            raise ValueError(
                "compound_summary() reads a screen whose series share one vehicle, "
                "and this result has none; run dose_response with by and "
                "shared_vehicle, such as by='compound', shared_vehicle='vehicle'"
            )
        summary = self._summary
        groups, series = summary["group_id"].tolist(), summary["series"].tolist()
        p_values = np.full(len(summary), np.nan)
        for row, (group, label) in enumerate(zip(groups, series, strict=True)):
            gate = self._tables.get((group, GATE, label))
            if gate is not None:
                gate_p = np.asarray(gate["p_value"], dtype=np.float64)
                found = partial_conjunction(gate_p, _ACTIVE_GENES).p_value
                p_values[row] = float(found)
        adjusted = np.full(len(summary), np.nan)
        for group in dict.fromkeys(groups):
            rows = np.flatnonzero((summary["group_id"] == group) & ~np.isnan(p_values))
            if rows.size:
                adjusted[rows] = adjust_p_values(p_values[rows], "bh")
        columns = ["group_id", "series", "status", "tested", "reason"]
        return summary.select([*columns, "n_genes_passing_gate"]).with_columns(
            p_value=p_values,
            adjusted_p_value=adjusted,
            active=np.nan_to_num(adjusted, nan=np.inf) <= self.gate["fdr"],
        )

    def _no_gate(self, entry: Mapping[str, Any]) -> str:
        """Why the gate did not run in a tested cell type: its test did not."""
        test = self.gate["test"]
        why = entry["tests_not_run"].get(test, "it did not run there")
        return f"its test, {test!r}, was not run: {why}"

    def curve_fits(self, group: str | None = None) -> DoseCurveFits:
        """Return the curves of named models of a cell type, with the dose-group
        means and covariance they were fitted to.

        Args:
            group: A cell type with curves; it may be left out when one cell type
                was checked.

        Raises:
            ValueError: If ``group`` is left out and several cell types were
                checked.
            TypeError: If ``group`` is not a string.
            KeyError: If the cell type was not checked, or has no curves; the message
                says why.
        """
        return self._curve_pair(self._group(group))[1]

    def benchmark_doses(self, group: str | None = None) -> BenchmarkDoses:
        """Return the benchmark doses of a cell type's curves, with their bounds, the
        statistics that the checks of BMDS, NTP, ETAP and EFSA read, and the genes'
        ids.

        Their table with other sets of checks needs no new bounds:
        ``result.benchmark_doses(group).table(flags="ntp_2018")``, whose rows carry the
        genes' ids, as the table ``"benchmark_doses"`` does, without ``symbol`` and
        ``passes_gate``.

        Args:
            group: A cell type with curves; it may be left out when one cell type
                was checked.

        Raises:
            ValueError: If ``group`` is left out and several cell types were
                checked.
            TypeError: If ``group`` is not a string.
            KeyError: If the cell type was not checked or has no curves, or
                dose_response ran without ``bmr``, or with ``selection`` in a cell
                type that supports only description; the message says why.
        """
        group = self._group(group)
        by = self.settings.get("by")
        if by is not None:
            raise KeyError(
                f"no benchmark doses were computed: a run with by={by!r} computes "
                "none; run dose_response with models and bmr on one series' samples, "
                "with a design of them, for that series' benchmark doses"
                + self._compound_run()
            )
        if self.settings.get("bmr") is None and self.settings.get("rules") is None:
            raise KeyError(
                "no benchmark doses were computed: dose_response ran without bmr; "
                "pass bmr=BenchmarkResponse.sd(1), for instance, with models"
            )
        self._curve_pair(group)
        found = self._benchmark_doses.get(group)
        if found is None:
            raise KeyError(
                f"no benchmark doses in {group!r}: selection="
                f"{self.settings['selection']!r} reads each model's BMDL, and a cell "
                "type that supports only description has no bounds"
            )
        return found

    def ec50s(self, group: str | None = None) -> EC50s:
        """Return the EC50s, Hill slopes and plateaus of a cell type's Hill curves,
        with the EC50s' intervals and the genes' ids, computed when called.

        The EC50s of :func:`~cytepool.stats.potency.ec50s` on :meth:`curve_fits`,
        with the analysis's threads; without intervals for a cell type that supports
        only description. Their printout counts the EC50s by where they lie, the
        genes with two doses beyond each bend, the limits and the open intervals,
        and says why an interval was not computed. Each call computes them again,
        at about 5 ms of computing per gene, shared among the threads.

        Args:
            group: A cell type with curves; it may be left out when one cell type
                was checked.

        Raises:
            ValueError: If ``group`` is left out and several cell types were
                checked.
            TypeError: If ``group`` is not a string.
            KeyError: If the cell type was not checked or has no curves, or its Hill
                curve was not fitted; the message says why.
        """
        group = self._group(group)
        genes, fits = self._curve_pair(group)
        entry = next(e for e in self.provenance["groups"] if e["group_id"] == group)
        try:
            found = ec50s(
                fits,
                intervals=entry["status"] == INFERENTIAL,
                n_threads=self._n_threads(),
            )
        except ValueError as error:
            raise KeyError(f"no EC50s in {group!r}: {error}") from error
        return replace(
            found,
            feature_ids=read_only(
                np.asarray(genes[genes.columns[0]].tolist(), dtype=object)
            ),
        )

    def target_doses(
        self,
        group: str | None = None,
        *,
        change: float | Sequence[float],
        genes: str | Sequence[str] | None = None,
        intervals: bool = True,
    ) -> TargetDoses:
        """Return the dose at which each gene's curve reaches a target change, with
        its two-sided 95% bootstrap interval, computed when called.

        The target doses of :func:`~cytepool.stats.potency.target_doses` on
        :meth:`curve_fits`, DoseFinding's TD: the lowest dose whose change from dose 0
        reaches ``change`` in its direction, read on each gene's averaged curve under
        ``averaging="akaike"`` and on its best curve otherwise, with the result's
        resamples (``n_resamples``) and the cell type's seed of the bootstrap, so
        that a gene's interval is the same whether it is named or passes the gate.
        Each resample refits every model of the set: at 1,000 resamples, about
        0.2 s per gene with ``"dosefinding"`` and 1 s with ``"epa"`` on 2 threads,
        and each call resamples again. Several changes in one call share the
        resamples' fits; ``genes`` keeps the cost small, and ``intervals=False``
        costs one crossing per gene. A cell type that supports only description gets
        target doses without intervals.
        https://docs.nygen.io/CytePool/statistics/potency#target-doses explains them.

        Args:
            group: A cell type with curves; it may be left out when one cell type
                was checked.
            change: The target change from dose 0 in log2 units (the scores' units
                for scores), such as -1.0 for a halving; finite and not 0. A list
                gives several.
            genes: A feature id or symbol, or a list of them, among the genes with
                curves there; None for the genes that pass the gate, or every gene
                of a cell type that supports only description.
            intervals: False for target doses without intervals.

        Returns:
            The target doses of the genes, in the order given or the curves' order,
            with their ids.

        Raises:
            ValueError: If ``group`` is left out and several cell types were
                checked, the result ran ``rules``, whose documents choose each gene's
                model for its BMDs, or a change is 0, not finite or repeated.
            TypeError: If ``group`` is not a string, ``change`` is not a number or a
                list of them, ``genes`` is not a feature id or symbol or a list of
                them, or ``intervals`` is not True or False.
            KeyError: If the cell type was not checked or has no curves, the gate
                did not run there with ``genes`` left out, or a gene has no curves
                there; the message says why.
        """
        reject_masked(genes, "genes")
        resampled = checked_flag(intervals, "intervals")
        group = self._group(group)
        settings = self.settings
        if settings.get("rules") is not None:
            raise ValueError(
                f"target doses read each gene's best or averaged curve, and "
                f"rules={settings['rules']!r} chooses each gene's model by its "
                "document's rules for its BMDs; run dose_response with models, "
                "without rules"
            )
        found, fits = self._curve_pair(group)
        entry = next(e for e in self.provenance["groups"] if e["group_id"] == group)
        inferential = entry["status"] == INFERENTIAL
        if genes is not None:
            rows = gene_rows(genes, found, group, "fitted")
        elif inferential:
            gate = self._tables.get((group, GATE))
            if gate is None:
                raise KeyError(
                    f"the gate was not run in {group!r}: {self._no_gate(entry)}; name "
                    "the genes with genes="
                )
            rows = np.flatnonzero(_gate_calls(found, gate))
        else:
            rows = np.arange(len(found))
        model = AVERAGE if settings["averaging"] == AKAIKE else BEST
        bootstrap = inferential and resampled
        doses = _target_doses(
            fits,
            change,
            model,
            bootstrap,
            settings["n_resamples"] if bootstrap else None,
            _cell_type_seed(settings["seed"], group) if bootstrap else None,
            rows,
            self._n_threads(),
        )
        ids = found[found.columns[0]].tolist()
        return replace(
            doses,
            feature_ids=read_only(np.asarray([ids[r] for r in rows], dtype=object)),
        )

    def _curve_pair(self, group: str) -> tuple[Table, DoseCurveFits]:
        """The genes and curves of a checked cell type, which must have curves."""
        found = self._curves.get(group)
        if found is not None:
            return found
        by = self.settings.get("by")
        if by is not None:
            raise KeyError(
                f"no curves were fitted: a run with by={by!r} fits none; run "
                "dose_response with models on one series' samples, with a design of "
                "them, for that series' curves" + self._compound_run()
            )
        entry = next(e for e in self.provenance["groups"] if e["group_id"] == group)
        if self.settings.get("rules") is not None:
            record = entry["rule_set"]
            why = (
                f"no gene passes the prefilter of {self.settings['rules']}"
                if record["status"] == "analysed"
                else record["status"]
            )
            raise KeyError(f"no curves in {group!r}: {why}")
        if self.settings.get("models") is None:
            raise KeyError(
                "no curves were fitted: dose_response ran without models; pass "
                "models='epa', 'll4' or 'dromics'"
            )
        raise KeyError(f"no curves in {group!r}: {entry['curves']['reason']}")

    def _model_curve(self, group: Any, genes: Any, at: Any, model: Any) -> Table:
        """The curves of a named model, or of each gene's best, minus the vehicle's
        mean that they were fitted to."""
        group = self._group(group)
        found, fits = self._curve_pair(group)
        if not isinstance(model, str):
            raise TypeError(
                f"model must be a model name (str), got {type(model).__name__}"
            )
        if model not in (_BEST, AVERAGE) and model not in fits.models:
            raise ValueError(
                f"model {model!r} is not one of the curves of {group!r}, "
                f"{quoted(list(fits.models))}, 'best' or 'average'"
                + close_matches(model, [*fits.models, _BEST, AVERAGE])
            )
        if model == AVERAGE and len(SETS[fits.model_set]) == 1:
            raise ValueError(
                f"model='average' averages a set's models, and {fits.model_set!r} "
                "holds one; pass model='best' for its curve"
            )
        axis = self.dose
        doses = np.asarray(fits.doses, dtype=np.float64)
        at_doses = (
            _curve_grid(axis, doses)
            if at is None
            else _model_curve_doses(at, axis, doses, group)
        )
        rows = gene_rows(genes, found, group, "fitted")
        if model in (_BEST, AVERAGE):
            chosen = np.asarray(fits.best[rows], dtype=np.int64)
            missing = chosen < 0
            if missing.any():
                if genes is not None:
                    names = found[found.columns[0]][rows[missing]].tolist()
                    raise ValueError(
                        f"{quoted(names)} {'has' if len(names) == 1 else 'have'} no "
                        f"{model} curve in {group!r}: no model was fitted to it there, "
                        "as the not_fitted_reason column of its curves table says"
                    )
                rows, chosen = rows[~missing], chosen[~missing]
        else:
            chosen = np.full(rows.size, fits.models.index(model), dtype=np.int64)
        if model == AVERAGE:
            kinds, theta, weights = _mixture(fits)
            values = _averaged_values(kinds, theta[rows], weights[rows], at_doses)
            names = [AVERAGE] * (rows.size * at_doses.size)
        else:
            values = np.empty((rows.size, at_doses.size))
            for m in np.unique(chosen):
                mine = chosen == m
                spec = model_of(fits.model_set, fits.models[m])
                positions = [fits.parameter_names.index(n) for n in spec.parameters]
                values[mine] = curve_values(
                    spec, fits.parameters[rows[mine], m][:, positions], at_doses
                )
            names = [fits.models[m] for m in np.repeat(chosen, at_doses.size)]
        change = values - fits.means[rows, 0][:, None]
        genes_of_rows = found.take(np.repeat(rows, at_doses.size))
        return genes_of_rows.with_columns(
            {
                "model": text_column(names),
                "dose": np.tile(at_doses, rows.size),
                self._change(): change.ravel(),
            }
        )

    def _moderated(self, group: str, series: str | None = None) -> tuple[Table, Any]:
        """The features tested in a cell type and their moderated tests: the cube's
        cell type's fit computed again, the moderated fit of scores the result keeps,
        or a screen's series' contrasts of its cell type's fit computed again."""
        if self.settings.get("shared_vehicle") is not None:
            assert series is not None  # a screen's tables are read per series
            return self._series_fit_again(group, series)
        found = self._fits[group]
        if isinstance(found, ModeratedFit):
            record = self.provenance["scores"]
            kind = value_kind(record)
            assert kind is not None  # a result of values of samples keeps their fit
            return Table({kind.id_column: text_column(record["names"])}), found
        fit = found.fit(group)
        return fit.features, fit.moderated

    def _series_fit_again(self, group: str, series: str) -> tuple[Table, ModeratedFit]:
        """The genes tested in a cell type of a screen and a series' moderated
        contrasts of its one fit, computed again from the cube, the design and the
        settings the result keeps, as the run computed them. The result keeps the
        cell type fitted last, whose fit serves every series of it."""
        cube, design = self._cube, self._design
        if cube is None or design is None:
            raise ValueError(
                "a screen's series are fitted again from its cube and design, and "
                "this result was built without them"
            )
        entry = self._tested(group, series)
        settings, axis = self.settings, self.dose
        by, vehicle = settings["by"], settings["shared_vehicle"]
        model = _dose_group_model(
            design, axis, np.unique(self._report.doses["dose"]), by, vehicle
        )
        doses = np.array(entry["doses"], dtype=np.float64)
        contrasts = _as_contrasts(
            model,
            _placed(
                model,
                _indicator_names(axis, doses[1:], self._suffix(series)),
                entry["contrasts"],
            ),
        )
        last = self._last_screen
        if last is None or last[0] != group:
            record = self.provenance
            fitted, screen, _ = _fit_screen(
                cube,
                model,
                group,
                contrasts,
                self.method,
                record["analysis_settings"],
                axis,
                by,
                vehicle,
            )
            kept = next(e for e in record["screen_fits"] if e["group_id"] == group)
            if screen is None or fitted.tested.size != kept["n_features_tested"]:
                raise ValueError(
                    f"the fit of {group!r} no longer gives what the result records "
                    f"({fitted.status}, {fitted.tested.size} genes tested; the result "
                    f"records {kept['n_features_tested']}): the cube's values changed "
                    "since the analysis, as a lazy cube's source can"
                )
            last = (group, screen)
            object.__setattr__(self, "_last_screen", last)
        return last[1].identity, screen_series_fit(last[1], contrasts)[0]

    def _compound_run(self) -> str:
        """With a shared vehicle, how one compound runs on its own, after a semicolon;
        nothing otherwise."""
        vehicle = self.settings.get("shared_vehicle")
        if vehicle is None:
            return ""
        return "; " + compound_run(self.settings["by"], vehicle)

    def _change(self) -> str:
        """The column of a change from the vehicle: the log2 fold change of a gene,
        or the estimate of a score, as limma names it."""
        scores = json.loads(self._record).get("scores")
        return "log2_fold_change" if scores is None else "estimate"

    def _group(self, group: Any) -> str:
        """A cell type that was checked; the only one when ``group`` is left out."""
        groups = list(self.groups)
        name = only_key(group, groups, "group", "cell types")
        if not isinstance(name, str):
            reject_masked(name, "group")
            raise TypeError(
                f"group must be a cell type (str), got {type(name).__name__}"
            )
        if name in groups:
            return name
        if name in (*_ALL_TESTS, EACH_DOSE, GATE, *_BUILT_TABLES):
            raise KeyError(
                f"{name!r} is a table, not a cell type; pass name={name!r}, with the "
                "cell type as group, which may be left out when one was checked"
            )
        scores = self.provenance["scores"]
        if tests_cell_types(scores) and name in scores["names"]:
            raise KeyError(
                f"{name!r} is a row of this result's one group, {groups[0]!r}, whose "
                "tables have a row per cell type: leave group out, read its rows with "
                "table(name=...) and the column cell_type, and pass it as genes to "
                "curve() and plot_dose_response()"
            )
        raise KeyError(
            f"no cell type {name!r} was checked; cell types are: "
            f"{listing(groups) or '(none)'}"
        )

    def _tested(self, group: str, series: str | None = None) -> dict[str, Any]:
        """The record of a checked cell type, or of its series with by, which must
        have been tested."""
        entry: dict[str, Any] = next(
            e
            for e in self.provenance["groups"]
            if e["group_id"] == group and e.get("series") == series
        )
        if not entry["tested"]:
            what = "cell type" if series is None else f"series {series!r} of"
            raise KeyError(
                f"{what} {group!r} was not tested ({entry['status']}): "
                f"{entry['reason']}"
            )
        return entry

    def _suffix(self, label: str | None) -> str:
        """What the names of a series' contrasts end with in the cell type's fit, ""
        without by."""
        return "" if label is None else _series_suffix(self.settings["by"], label)

    def __repr__(self) -> str:
        record = self.provenance
        settings = record["settings"]
        axis = self.dose
        tested = len(
            dict.fromkeys(self._summary["group_id"][self._summary["tested"]].tolist())
        )
        n_groups = len(self._summary)
        n_cell_types = len(self.groups)
        dose = "  dose: " + axis_text(axis, settings["spline_basis"])
        if LINEAR_TREND in self.tests:
            dose += f"; linear_trend slopes {_slope_unit(axis)}"
        direction = settings.get("direction")
        side = "" if direction is None else f"; one-sided, {direction}"
        scores = record.get("scores")
        kind = value_kind(scores)
        noun = "gene" if kind is None else kind.noun
        checked = (
            f"{n_cell_types:,} cell type{'' if n_cell_types == 1 else 's'}, "
            f"{tested:,} tested"
        )
        if kind is not None and kind.rows_are_cell_types:
            checked = kind.description
        by = settings.get("by")
        vehicle = settings.get("shared_vehicle")
        if vehicle is not None:
            series = list(dict.fromkeys(self._summary["series"].tolist()))
            checked += (
                f"; {len(series):,} series of {by} against the shared vehicle "
                f"{vehicle!r}"
            )
        elif by is not None:
            series = list(dict.fromkeys(self._summary["series"].tolist()))
            checked += f"; {len(series)} series of {by}, {listing(series)}"
        lines = [
            f"DoseResponseResult ({record['method']}): {checked}; tests: "
            + ", ".join(self.tests)
            + side,
            dose,
            "  gate: " + gate_text(settings["gate"], scores),
        ]
        if settings.get("models") is not None:
            averaged = (
                "; averaged by Akaike weights"
                if settings.get("averaging") == AKAIKE
                else ""
            )
            lines.append(
                f"  curves: {settings['models']}, {settings['variance']} variance"
                + averaged
            )
        if settings.get("rules") is not None:
            rule_set = BY_NAME[settings["rules"]]
            lines.append(
                f"  rules: {rule_set.name} ({rule_set.document}), curves "
                f"{MODELS} under constant variance, BMR {rule_set.bmr_sd:g} SD"
            )
        if settings.get("bmr") is not None:
            labels = [_bmr_text(BenchmarkResponse(**bmr)) for bmr in settings["bmr"]]
            text = "  benchmark doses at " + ", ".join(labels)
            if settings["flags"]:
                text += "; flags: " + ", ".join(settings["flags"])
            lines.append(text)
        if vehicle is not None:
            for group in self.groups:
                lines += self._screen_lines(group)
            return fitted_lines("\n".join(lines))
        for entry, row in zip(record["groups"], range(n_groups), strict=True):
            group = entry["group_id"]
            series = entry.get("series")
            name = group if by is None else f"{group}, {by} {series}"
            if not entry["tested"]:
                lines.append(
                    f"  {name}: not tested, {entry['status']}: {entry['reason']}"
                    + self._curve_text(group)
                    + self._benchmark_text(group, noun)
                )
                lines += self._interaction_lines(group, row)
                continue
            genes = int(self._summary["n_features_tested"][row])

            def key(table: str) -> TableKey:
                return (group, table) if by is None else (group, table, series)

            calls = [
                f"{test} {self._calls(key(test)):,}"
                for test in self.tests
                if key(test) in self._tables
            ]
            gate = self._tables.get(key(GATE))
            passed = (
                "gate not run"
                if gate is None
                else f"{int(np.count_nonzero(gate['passes_gate'])):,} pass the gate"
            )
            text = (
                f"  {name}: {len(entry['doses'])} dose groups, "
                f"{sum(entry['samples']):g} samples, {genes:,} "
                f"{noun}{'' if genes == 1 else 's'}; {passed}; calls at {_FDR:.0%} "
                "FDR: " + ", ".join(calls)
            )
            if entry["tests_not_run"]:
                text += "; not run: " + ", ".join(entry["tests_not_run"])
            mcp = entry["contrast_tests"].get(MCP)
            notes = [] if mcp is None else _mcp_notes(mcp, len(entry["doses"]) - 1)
            if notes:
                text += "; mcp: " + ", and ".join(notes)
            lines.append(
                text + self._curve_text(group) + self._benchmark_text(group, noun)
            )
            if entry.get("rule_set") is not None:
                lines.append(f"    {self._rule_text(group, entry['rule_set'])}")
            lines += self._interaction_lines(group, row)
        if tests_cell_types(scores):
            # The cell types without cells, which a composition does not test.
            left_out = record["scores"]["left_out"]
            if left_out:
                lines.append(f"  left out: {_left_out_text(left_out)}")
        return fitted_lines("\n".join(lines))

    def _screen_lines(self, group: str) -> list[str]:
        """A cell type of a screen: its series tested, those with a gene through
        their gate, and the five with the most; compound_summary() lists them all."""
        mine = self._summary.filter(self._summary["group_id"] == group)
        tested = np.asarray(mine["tested"], dtype=bool)
        if not tested.any():
            reasons = list(dict.fromkeys(mine["reason"].tolist()))
            return [f"  {group}: no series tested: {'; '.join(reasons[:3])}"]
        passing = np.asarray(mine["n_genes_passing_gate"], dtype=np.float64)
        with_genes = np.flatnonzero(np.nan_to_num(passing) > 0)
        genes = int(mine["n_features_tested"][np.flatnonzero(tested)[0]])
        text = (
            f"  {group}: {int(tested.sum()):,} of {len(mine):,} series tested, "
            f"{genes:,} genes; {with_genes.size:,} with a gene through the gate"
        )
        if with_genes.size:
            top = with_genes[np.argsort(-passing[with_genes], kind="stable")][:5]
            text += "; most: " + ", ".join(
                f"{mine['series'][row]} {int(passing[row]):,}" for row in top
            )
        return [text]

    def _interaction_lines(self, group: str, row: int) -> list[str]:
        """The line of a cell type's interaction tests, which compare each series
        with the first, after the line of its last series; none without by or after
        another row."""
        by = self.settings.get("by")
        last = row + 1 == len(self._summary) or (
            self._summary["group_id"][row + 1] != group
        )
        if by is None or not last:
            return []
        record = next(
            e for e in self.provenance["interactions"] if e["group_id"] == group
        )
        first = self._summary["series"][self._summary["group_id"] == group][0]
        name = f"  {group}, interactions with {by} {first}"
        if not record["tests"]:
            reasons = list(dict.fromkeys(record["tests_not_run"].values()))
            return [f"{name}: not run: {'; '.join(reasons)}"]
        calls = [
            f"{test} {self._calls((group, test, None)):,}" for test in record["tests"]
        ]
        text = f"{name}: calls at {_FDR:.0%} FDR: " + ", ".join(calls)
        if record["tests_not_run"]:
            text += "; not run: " + ", ".join(record["tests_not_run"])
        return [text]

    def _rule_text(self, group: str, record: Mapping[str, Any]) -> str:
        """What a cell type's rule set found, for the printout: ETAP's minimums, the
        status, the genes that pass each step and the models the document chose."""
        name = self.settings["rules"]
        parts = [f"{name}: {record['status']}"]
        if name == ETAP_2024:
            unmet = [minimum for minimum, _ in _unmet_minimums(self._report, group)]
            minimums = f"minimums {self._report.rules_status(group)}" + (
                f" ({', '.join(unmet)})" if unmet else ""
            )
            parts = [f"{name}: {minimums}", record["status"]]
        if record["n_genes_passing_anova"]:
            parts.append(
                f"ANOVA pre-modelling test passed by {record['n_genes_passing_anova']:,} "
                "genes"
            )
        if record["status"] == "analysed":
            parts.append(
                f"{record['n_genes_passing_prefilter']:,} pass Williams' trend test "
                "and the fold change"
            )
            found = self._benchmark_doses.get(group)
            if found is not None:
                models = self._curves[group][1].models
                chosen = np.array(
                    [models.index(m) if m else -1 for m in found.gene_models],
                    dtype=np.int64,
                )
                parts.append(f"models chosen: {_model_counts(models, chosen)}")
            parts.append(f"{record['n_genes_accepted']:,} accepted")
        return "; ".join(parts)

    def rules(self, group: str | None = None) -> Table:
        """Return the rule set's settings: each step's value in plain words, the
        setting of BMDExpress 2.30.520 that gives it and its source, then the steps
        the documents name that CytePool does not apply, with the reason
        (https://docs.nygen.io/CytePool/statistics/potency#rule-sets).

        Args:
            group: A cell type, to add ``outcome``, what each step found there;
                None for the settings alone.

        Returns:
            A table of ``setting``, ``value``, ``bmdexpress`` and ``source``, with
            ``outcome`` for a cell type.

        Raises:
            ValueError: If dose_response ran without ``rules``.
            TypeError: If ``group`` is not a string.
            KeyError: If the cell type was not checked.

        Example:
            A table's printout shortens long text, so read each setting in full::

                steps = result.rules("Hepatocyte")
                for setting, value, bmdexpress, source, outcome in zip(
                    *(steps[c].tolist() for c in steps.columns)
                ):
                    print(f"{setting}: {value} [{bmdexpress}; {source}] {outcome}")
        """
        name = self.settings.get("rules")
        if name is None:
            raise ValueError(
                "dose_response ran without a rule set; pass rules='ntp_2018' or "
                "'etap_2024'"
            )
        rule_set = BY_NAME[name]
        rows = [*rule_set.settings, *rule_set.not_applied]
        columns = {
            "setting": text_column([row.setting for row in rows]),
            "value": text_column([row.value for row in rows]),
            "bmdexpress": text_column([row.bmdexpress for row in rows]),
            "source": text_column([row.source for row in rows]),
        }
        if group is not None:
            group = self._group(group)
            entry = next(e for e in self.provenance["groups"] if e["group_id"] == group)
            found = _rule_outcomes(entry["rule_set"], self._report, group, name)
            columns["outcome"] = text_column(
                [found.get(row.setting, "") for row in rows]
            )
        return Table(columns)

    def record(
        self,
        group: str | None = None,
        *,
        points_of_departure: "PointsOfDeparture | None" = None,
        permutation_check: "PermutationCheck | None" = None,
        study_conditions: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Return the dose-response record of one cell type: what a reviewer needs to
        judge its analysis and run it again, as a new dict that JSON writes.

        The record answers the reporting items of OECD's module for benchmark-dose
        analyses of omics data (OECD 2023, module 4.3, with items 4.1.4.2 and
        4.1.5.3 on the covariance of samples and the effects model), keyed by their
        numbers, with what the run did for each, or ``"NA"`` and the reason where a
        step did not run. It adds what the module has no field for: the cells pooled
        per profile, voom's weights, the moderation's prior and random effects; which
        of the rules of the Regulatory Omics Data Analysis Framework (R-ODAF) the
        genes the run selected meet; with ``rules``, the rule set's
        settings, minimums and departures; the run time of each stage; and the
        arguments that run the analysis again. A NaN is written as null, with its
        status or reason beside it, and an infinity as ``"Inf"`` or ``"-Inf"``.
        https://docs.nygen.io/CytePool/reference/dose-response-records lists every
        key, and :func:`~cytepool.write_dose_response_records` writes the records of
        every cell type with the tables behind them.

        Args:
            group: A cell type; it may be left out when one cell type was checked.
            points_of_departure: The :class:`~cytepool.PointsOfDeparture` of this
                result, for the items of gene sets and the cell type's points of
                departure.
            permutation_check: The :class:`~cytepool.PermutationCheck` of this
                result, for how often its gate passes genes with the doses permuted.
            study_conditions: What the samples cannot show, as the analyst states it:
                text for any of ``"species"``, ``"strain"``, ``"sex"``, ``"age"``,
                ``"route"``, ``"exposure"`` and ``"tissue"``; under
                ``rules="etap_2024"`` each is set beside ETAP's study conditions.

        Returns:
            A dict with the keys ``format``, ``format_version``, ``group_id``,
            ``status``, ``tested``, ``reason``, ``scope``, ``oecd_2023``,
            ``pseudobulk``, ``r_odaf``, ``rule_set``, ``permutation_check``,
            ``results``, ``run_time``, ``rerun`` and ``study_conditions``. The items
            are in ``record["oecd_2023"]["items"]``, by number: each holds ``item``,
            its title, and ``report``, or ``report`` ``"NA"`` with a ``reason``.

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If ``group`` is left out and several cell types were checked,
                ``points_of_departure`` or ``permutation_check`` come from another
                run, or ``study_conditions`` names an unknown key.
            KeyError: If the cell type was not checked.
        """
        # The records module reads this one's results, so it is imported here.
        from ._dose_response_records import checked_extras, dose_response_record

        stated = checked_extras(
            self, points_of_departure, permutation_check, study_conditions, "record"
        )
        return dose_response_record(
            self,
            self._group(group),
            points_of_departure=points_of_departure,
            permutation_check=permutation_check,
            study_conditions=stated,
        )

    def methods_text(
        self,
        *,
        points_of_departure: "PointsOfDeparture | None" = None,
        permutation_check: "PermutationCheck | None" = None,
    ) -> str:
        """Return a methods paragraph for a paper or report, and its references.

        One paragraph names CytePool and its version, the pooling and the samples
        left out, the design check, the model and its moderation, the gate, the
        multiple contrast tests, the curves, the benchmark responses and bounds, the
        rule set, the points of departure, the permutation check and the seeds, each
        sentence present when the run used that step, with the works it cites; then
        a blank line, "References" and one reference per line, for exactly the works
        cited. The versions of the other libraries are in each :meth:`record`.

        Args:
            points_of_departure: The :class:`~cytepool.PointsOfDeparture` of this
                result, to describe them.
            permutation_check: The :class:`~cytepool.PermutationCheck` of this
                result, to describe it.

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If ``points_of_departure`` or ``permutation_check`` come from
                another run.
        """
        # The records module reads this one's results, so it is imported here.
        from ._dose_response_records import checked_extras, methods_text

        checked_extras(
            self, points_of_departure, permutation_check, None, "methods_text"
        )
        return methods_text(
            self,
            points_of_departure=points_of_departure,
            permutation_check=permutation_check,
        )

    def _curve_text(self, group: str) -> str:
        """The best models of a cell type's curves and its turning best fits, for
        the printout; empty without curves."""
        found = self._curves.get(group)
        if found is None:
            return ""
        fits = found[1]
        # Under a rule set, the document chooses each gene's model, which the rule
        # line gives; the curves' own best is by AICc.
        best = "best by AICc" if self.settings.get("rules") is not None else "best"
        text = (
            f"; curves ({fits.variance} variance): {best} "
            f"{_model_counts(fits.models, fits.best)}"
        )
        turns = _turn_text(fits)
        return f"{text}; {turns}" if turns else text

    def _benchmark_text(self, group: str, noun: str) -> str:
        """Where a cell type's BMDs lie, for each BMR, for the printout, ``noun``
        naming a row, such as "gene"; empty without them."""
        found = self._benchmark_doses.get(group)
        if found is None:
            return ""
        parts = [
            f"BMDs at {_bmr_text(bmr)}: {_status_counts(found.status[i])}"
            for i, bmr in enumerate(found.benchmark_responses)
        ]
        if not found.bounds:
            bounds = " (no bounds)"
        elif found.n_resamples:
            bounded = int(np.count_nonzero(found.bounded))
            bounds = (
                f"; bootstrap bounds for {bounded:,} {noun}{'' if bounded == 1 else 's'} "
                "that pass the gate"
            )
        else:
            bounds = ""
        return "; " + "; ".join(parts) + bounds

    def _calls(self, key: TableKey) -> int:
        """The genes whose adjusted p-value of a test, the table at ``key``, is at
        most the printout's FDR, as the gate calls them."""
        adjusted = self._tables[key]["adjusted_p_value"]
        return int(np.count_nonzero(adjusted <= _FDR))


def _bmr_text(bmr: BenchmarkResponse) -> str:
    """A BMR as printouts write it after "at": "1.349 SD", "a change of 0.584963"."""
    return bmr.label if bmr.kind == "sd" else f"a {bmr.label}"


def _with_gene_columns(
    table: Table, genes: Table, rows: np.ndarray, gate: Table | None
) -> Table:
    """A table of a cell type's genes, the gene of each row at ``rows`` of ``genes``:
    its ``feature_id`` named as in ``genes`` (``gene_set`` or ``source`` for scores),
    with ``symbol`` after it when the cube has symbols, and the gate's call of each
    gene, ``passes_gate``, after them where the gate ran."""
    column = genes.columns[0]
    if column != "feature_id":
        table = table.rename({"feature_id": column})
    added: dict[str, Any] = {}
    if "symbol" in genes:
        added["symbol"] = genes["symbol"][rows]
    if gate is not None:
        added["passes_gate"] = _gate_calls(genes, gate)[rows]
    columns = list(table.columns)
    return table.with_columns(added).select([columns[0], *added, *columns[1:]])


def _mcp_notes(record: Mapping[str, Any], treated: int) -> list[str]:
    """What a printout says of the MCP step in a cell type: the shapes it left out,
    and more shapes than the dimensions their contrasts span."""
    notes = []
    if record["shapes_left_out"]:
        left_out = listing(list(record["shapes_left_out"]))
        notes.append(f"{left_out} left out, flat at the doses compared")
    if len(record["contrasts"]) > record["dimensions"]:
        notes.append(
            f"{len(record['contrasts'])} candidate shapes on {treated} treated doses, "
            f"whose contrasts span {record['dimensions']} dimensions"
        )
    return notes


def dose_response(
    data: Cube | PathwayScores | Activities,
    design: Design,
    *,
    dose: DoseAxis,
    by: str | None = None,
    shared_vehicle: Any = None,
    tests: str | Sequence[str] | None = None,
    direction: str | None = None,
    spline_df: int | None = None,
    candidates: CandidateShapes | None = None,
    gate: Mapping[str, Any] | None = None,
    models: str | None = None,
    variance: str = CONSTANT,
    bmr: BenchmarkResponse | Sequence[BenchmarkResponse] | None = None,
    flags: str | Sequence[str] | None = None,
    selection: str | None = None,
    averaging: str | None = None,
    n_resamples: int | None = None,
    rules: str | None = None,
    analysis: Callable[..., DifferentialExpressionResult] = limma_voom,
    batch: str | None = None,
    groups: str | Sequence[str] | None = None,
    min_cells: int = MIN_CELLS,
    min_counts: float = 0,
    rng: Any = None,
    **options: Any,
) -> DoseResponseResult:
    """Test which genes respond to a dose in every cell type of a cube, or which
    scores of a cell type's samples do.

    For every cell type (group) of the cube that supports tests: one moderated fit
    of the dose groups, the vehicle and the doses that keep samples there, by
    ``analysis``, and four tests as contrasts of it (the module documentation gives
    the model):

    - ``"spline"``: whether the gene responds at all, by the F-test of a natural
      cubic spline of dose fitted to the means of the dose groups, with a jump from
      the vehicle to the lowest dose (the axis's ``dose_treated`` column, for a dose
      column named ``dose``) when the vehicle is a group of its own. Read it first.
    - ``"nonlinearity"``: whether the spline departs from a straight line along the
      axis, by the F-test of its restricted cubic columns after the first; with the
      vehicle in its own group, the line runs through the treated doses.
    - ``"linear_trend"``: the slope of a straight line fitted to the means along the
      axis, by a moderated t-test, as a change in log2 expression per log10 unit of
      dose on a log10 axis (of dose plus the offset, with the vehicle on the axis)
      or per unit of dose on a linear one. With the vehicle in a group of its own,
      the line runs through the treated doses only, so a gene that jumps at the
      lowest dose and then stays flat has a slope near 0, and the vehicle's
      difference is tested by ``spline`` and ``dose_groups``; with the vehicle on
      the axis, it runs through every dose, the regression on log dose of Tukey's
      trend test (Tukey, Ciminera and Heyse 1985).
    - ``"dose_groups"``: whether any dose group differs from the vehicle, by the
      F-test of every dose against the vehicle, the one-way analysis of variance of
      the dose groups with moderated variances: the moderated counterpart of the
      ANOVA pre-modelling test of NTP's genomic dose-response approach (NTP 2018).

    Each dose against the vehicle is also tested, in the table ``"each_dose"``.
    https://docs.nygen.io/CytePool/statistics/dose-response#dose-response-tests
    explains the tests and how to read them.

    ``"average_change"`` runs when named: the average of the treated doses' changes
    from the vehicle along the axis, by a moderated t-test, in log2 units: the area
    between the changes and 0 by the trapezoidal rule, from the lowest to the top
    treated dose that the cell type compares, divided by the axis length between
    them, so that a gene whose every dose lies 0.7 above the vehicle has an average
    change of 0.7. A gene that responds from a low dose on has a larger one than a
    gene of the same size that responds at the top dose only, so the average change
    sums potency and size, as the activity areas of drug screens do (Barretina et
    al. 2012), and compares across cell types over the same doses. Changes of
    opposite signs cancel, so it is no test of any response
    (https://docs.nygen.io/CytePool/statistics/dose-response#average-change).

    Three multiple contrast tests run when named, each two-sided, or one-sided with
    ``direction``, with one error rate for the gene's contrasts (the single-step
    max-t test, from the multivariate t distribution on the gene's df) and
    Benjamini-Hochberg across genes:

    - ``"dunnett"``: each dose against the vehicle (Dunnett 1955).
    - ``"williams"``: the Williams-type test (Bretz 2006), the vehicle against the
      mean of the top one, two or more doses, weighted by the cell type's samples,
      which detects changes that grow in dose order. It is not Williams' (1971)
      trend test of BMDExpress and NTP's rules, which compares each dose with the
      vehicle after fitting means that change in dose order.
    - ``"mcp"``: the MCP step of MCP-Mod, multiple comparison procedure and
      modelling (Bretz, Pinheiro and Branson 2005; Pinheiro et al. 2014): the
      optimal contrasts of the ``candidates`` for the cell type's doses and samples.

    None runs by default: on 20,000 genes of the vehicle and 7 doses in three
    replicates, on two threads, Dunnett's test and the MCP step each added about
    10 s to the 0.9 s of the default tests and the Williams-type test 23 s; with 3
    doses the MCP step took 0.6 ms per gene and the other two under 0.1 ms. Each
    gene's covariance of its doses' estimates, voom's weights included, sets the
    contrasts' correlation, so limma's approximate standard errors
    (``contrast_standard_errors="limma"``) are refused with them. Under dream the
    multivariate t takes the smallest df of the gene's doses, an approximation:
    contrasts that combine doses can have fewer.
    https://docs.nygen.io/CytePool/statistics/dose-response#dose-response-contrasts
    explains them.

    The gate decides which genes count as responding: one test of any response at a
    stated false discovery rate, Benjamini-Hochberg within each cell type, after the
    expression filter, which does not read the doses (Bourgon, Gentleman and Huber
    2010). Its calls are the table ``"gate"``, with ``passes_gate``; the genes it
    passes are those whose doses
    :meth:`DoseResponseResult.lowest_effective_doses` calls. A fold change enters
    the null hypothesis of each dose against the vehicle by TREAT (McCarthy and
    Smyth 2009), and a gene passes when its change beyond the fold change at one dose
    or more is called: the smallest of its doses' TREAT p-values times the doses
    (Bonferroni), then Benjamini-Hochberg. The gate takes the place of BMDExpress's
    prefilter, the step that picks the genes that go on to curves: BMDExpress's
    default prefilter takes an unadjusted Williams p-value and cuts the estimated
    fold change, where the gate adjusts its p-values and puts any fold change inside
    the test. It is not the ANOVA pre-modelling test of NTP's and ETAP's rule sets, a
    test of the data set that at least one gene must pass before the set is analysed
    further. In simulated series where no gene responds, a cell type of 1,000 genes
    had a gene pass the default gate at 5% FDR in 10.9% to 17.3% of series with 2
    replicates per dose, 6.6% to 9.6% with 3 and 5.3% to 7.4% with 4
    (https://docs.nygen.io/CytePool/statistics/dose-response#dose-response-gate):
    :func:`~cytepool.permutation_check` runs the gate again with the doses permuted
    and tests whether the true doses pass more genes.

    With ``models``, every gene tested in a cell type, and every gene that passes the
    expression filter in a cell type that supports only description, also gets the
    curves of a set of named models, with their AICc, Akaike weights, lack-of-fit
    tests and best model (:mod:`cytepool.stats.dose_curves`), in the table
    ``"curves"`` and in :meth:`DoseResponseResult.curve_fits`.
    https://docs.nygen.io/CytePool/statistics/dose-response#dose-response-model-curves
    explains the models, the variance modes and how to read the curves. With ``bmr``
    as well, each gene's best curve gives its benchmark dose (BMD), the dose at which
    the curve departs from its level at dose 0 by the benchmark response (BMR), with
    one-sided 95% profile-likelihood bounds given each gene's chosen model, BMDL and
    BMDU, in cell types that support tests
    (:func:`~cytepool.stats.potency.benchmark_doses`), in the table
    ``"benchmark_doses"`` and in :meth:`DoseResponseResult.benchmark_doses`;
    https://docs.nygen.io/CytePool/statistics/potency#benchmark-doses explains them.
    The table ``"ec50s"`` and :meth:`DoseResponseResult.ec50s` read each gene's Hill
    curve as pharmacologists read it: the EC50 with its two-sided 95%
    profile-likelihood interval, the Hill slope and the two plateaus
    (:func:`~cytepool.stats.potency.ec50s`;
    https://docs.nygen.io/CytePool/statistics/potency#ec50s).

    The pathway scores or activities of one cell type's samples, such as those of
    ``gsva(cube, sets, group="pDC")``, are tested in place of the genes, with every
    test, table and curve: fitted as :func:`~cytepool.limma` fits scores, by limma's
    linear model without observation weights and empirical Bayes moderation across
    the scores, which limma leaves out for one or two scores, so that a signature
    tested alone is an ordinary linear model. Their tables name the gene sets or
    sources, with the change in the scores' units as ``estimate``
    (https://docs.nygen.io/CytePool/statistics/dose-response#dose-response-signatures).

    With ``direction``, the tests with a sign are one-sided: ``"dunnett"`` and
    ``"williams"`` test a change from the vehicle that way, ``"linear_trend"`` a
    slope, ``"average_change"`` an average change, and ``"mcp"`` agreement with the
    candidate shapes or their mirror images, which a response that moves the other
    way at some doses can show. The F-tests have no direction and are refused with
    it; each dose against the vehicle, the curves and the lowest effective doses stay
    two-sided. Use a direction fixed before the data, such as the expected effect of
    a drug on a pharmacodynamic signature
    (https://docs.nygen.io/CytePool/statistics/dose-response#one-sided-dose-tests).

    With ``by``, a column such as the time, genotype or drug, each of whose values holds
    a dose series with a vehicle of its own, every cell type is fitted once, with an
    indicator of each series and of each dose of a series, so that the series share one
    moderated variance per gene, and each series runs every test, the gate, each dose
    against the vehicle and the multiple contrast tests, as one series does:
    ``table(group, name, series=...)`` gives its tables. The interaction tests, whether
    the series respond alike, ``"spline_interaction"``, ``"nonlinearity_interaction"``,
    ``"linear_trend_interaction"``, ``"average_change_interaction"`` and
    ``"dose_groups_interaction"``, compare each series after the first with the first
    over the same doses, with the spline and the line weighted by each dose's samples
    pooled over the series: an F-test, or a moderated t-test for a test of one contrast
    and two series, whose ``log2_fold_change`` is the second series' minus the first's.
    They run where every series of the cell type is tested and the series compare the
    same doses. Each series' tests and the interaction tests share one variance per
    gene, so their error rates hold when the series share their spread; with
    ``quality_weights=True``, voom weighs each sample by its own spread
    (https://docs.nygen.io/CytePool/statistics/dose-response#dose-crossed-factors).
    A run with ``by`` takes no curves, benchmark doses, averaging, rule set or
    scores: ``dose_response`` on one series' samples gives them.

    With ``shared_vehicle`` as well, the value of ``by`` that marks the vehicle samples
    every series shares, such as the vehicle wells of a compound screen's plates,
    each other value of ``by`` is a series compared with that one vehicle: every cell
    type is fitted once, with the design's terms (such as the plate) and an indicator
    of each dose of each series, and each series runs every test, the gate, each dose
    against the vehicle and the multiple contrast tests, read with ``series=``. The
    fit is computed with the dose groups swept out, which gives the estimates of
    fitting the full design gene by gene, to rounding, so that a line of 188
    compounds at 4 doses and 10,000 genes runs in about a minute, where each gene's
    fit of the full design takes about 0.2 s. The default gate of a screen tests
    each dose against a 1.5-fold change, and
    :meth:`DoseResponseResult.compound_summary` calls a compound active when at
    least two of its genes pass it, at the gate's FDR across the compounds of a cell
    type. Where every plate holds wells of every dose, filter the genes within
    plates, ``expression_filter={"sample_groups": "plate"}``: the design's filter
    takes its smallest group from a dose group of a few wells and keeps genes seen
    in that many, which can stop voom. A shared vehicle takes no interaction tests,
    random intercepts, sample quality weights or
    ``contrast_standard_errors="limma"``
    (https://docs.nygen.io/CytePool/statistics/dose-response#dose-compound-screens).

    The design is checked first by :func:`~cytepool.check_dose_design`, with ``by``,
    ``batch``, ``groups``, ``min_cells`` and ``min_counts``, and the check is kept as
    the result's ``design_report``: cell types that it calls descriptive or refused are
    listed with its reason and not fitted. A cell type tests the dose groups that keep a
    sample there and that the design can compare with the vehicle; a test that its dose
    groups cannot estimate, such as a spline of more columns than its doses support, is
    not run there, with the reason.

    Args:
        data: A cube with a ``counts`` layer, as :func:`~cytepool.limma_voom` takes;
            or the :class:`~cytepool.PathwayScores` or :class:`~cytepool.Activities`
            of the samples of one cell type, such as :func:`~cytepool.gsva` and
            :func:`~cytepool.ulm` give for a cube's group or an array, whose
            profiles are matched to the design's rows by ``sample_id``. Scores of an
            array, which name no cell type, form the cell type ``"bulk"``.
        design: A :class:`~cytepool.Design` of the terms other than dose, such as
            ``Design(cube.samples, "~ 1")`` or ``"~ sex"``, with random intercepts
            for ``dream_voom``, whose sample table has a ``sample_id`` column with
            cube sample ids and the dose column; its rows may be some of the cube's
            samples, in any order. Its terms may not use the dose column or the
            axis's columns, and it may not name contrasts: dose_response adds the
            dose groups and tests them itself.
        dose: The :class:`~cytepool.DoseAxis` of the series. The dose groups are the
            distinct doses of the design's samples.
        by: A column of the design's samples, such as the time, genotype or drug,
            each of whose values holds a dose series with a vehicle of its own,
            crossed with dose; None (default) for one series. The series are ordered
            as the design orders a factor's levels: by the levels the design was
            given for the column, such as
            ``Design(samples, "~ 1", levels={"genotype": ["WT", "KO"]})``, or a
            pandas categorical's categories, else numbers ascending, False before
            True and text sorted by Unicode code point. The first is the reference
            that the interaction tests compare the others with. The design's terms
            may not use it.
        shared_vehicle: With ``by``, the value of its column that marks the vehicle
            samples every series is compared with, such as ``"vehicle"`` or
            ``"DMSO"``, by label or by value; None (default) gives each series a
            vehicle of its own. Every sample of that value has dose 0, no other
            sample has dose 0, and the value is not a series, so a screen of one
            compound runs.
        tests: A test name, or a list of them, among ``"spline"``,
            ``"nonlinearity"``, ``"linear_trend"``, ``"average_change"``,
            ``"dose_groups"``, ``"dunnett"``, ``"williams"`` and ``"mcp"``; None runs
            the spline, nonlinearity, linear trend and dose groups tests that the
            design supports (not with ``direction``), leaving out in each cell type a
            test of the same hypothesis as another, which happens when the dose
            groups are few. ``"spline"`` and ``"linear_trend"`` need two doses on
            the axis (the treated doses when the vehicle is a group of its own, every
            dose when it is on the axis), ``"nonlinearity"`` a spline of two columns
            or more, and ``"average_change"`` and ``"mcp"`` two treated doses; a cell
            type that compares one treated dose does not run them, with the reason.
            The gate's test, the spline by default (the Williams-type test with
            ``direction``), also runs when ``tests`` does not name it, and decides
            which genes pass the gate and whose lowest effective doses are called:
            ``tests="williams"`` runs the spline too, and
            ``gate={"test": "williams"}`` makes the Williams-type test decide.
        direction: ``"up"`` or ``"down"`` for tests of a rise or a fall with dose
            only, DoseFinding's ``"increasing"`` and ``"decreasing"``, of the tests
            with a sign that ``tests`` names; None (default) for two-sided tests.
            With ``by``, each series' tests take the direction and the interaction
            tests stay two-sided.
        spline_df: The number of spline columns, at least 1 and at most the doses on
            the axis minus 1; None gives 2 when the axis holds 4 doses or more, and
            1 otherwise, counted with ``by`` in the series with the fewest, since
            each series fits the spline to its own doses, and with a shared vehicle
            as most series have them. The knots are placed by
            :meth:`DoseAxis.spline_basis` with its rule ``"levels"`` on the doses of
            all the design's samples, in the restricted cubic form.
        candidates: The :class:`~cytepool.CandidateShapes` of ``"mcp"``, with a
            ``beta_scale`` of at least the top dose; None spreads the default shapes
            over the design's doses, ``CandidateShapes.spread(dose,
            design.samples)``. Given only with ``"mcp"``, in ``tests`` or as the
            gate's test. A shape that does not change at a cell type's doses is left
            out there, with the reason in the record.
        gate: None for the default gate, the spline test at 5% FDR (with
            ``direction``, the one-sided Williams-type test), or a mapping of its
            settings: ``"test"``, a test of any response, ``"spline"`` (the
            default), ``"dose_groups"``, ``"dunnett"``, ``"williams"`` or
            ``"mcp"``, which runs whether ``tests`` names it or not, with
            ``"dose_groups"`` the default when fewer than two doses are on the axis,
            where it asks the spline's question; ``"fdr"``, the false discovery rate
            of the calls, between 0 and 1 (0.05); and ``"fold_change"``, a fold
            change above 1, up or down, that a gene's change from the vehicle must
            exceed at one dose or more, by TREAT, which the gate records as the test
            ``"each_dose"``. With ``shared_vehicle`` and no ``direction``, None
            gives ``{"fold_change": 1.5}``: a screen's active calls held their error
            rate under it, and its genes their FDR within each compound, where the
            spline test's let null genes through in 13% of null compounds of
            sci-Plex's size. ``gate=result.gate`` gives a result's gate back. With
            ``direction``, the gate's test is ``"dunnett"``, ``"williams"`` or
            ``"mcp"``, one-sided, ``"williams"`` by default, which compares the top
            doses with the vehicle: the MCP step's one-sided test calls agreement
            with the mirror image of a rising shape, which a response that rises at
            the top doses only, or rises and returns, also shows. Scores take no
            fold change.
        models: A set of dose-response models to fit to each cell type's genes,
            ``"epa"`` (the eight models of NTP and ETAP in BMDS's forms),
            ``"bmdexpress"`` (the same with the bounds of BMDS 2's programs, as
            BMDExpress fits them), ``"ll4"`` (drc's four-parameter log-logistic
            curve), ``"dromics"`` (DRomics' models, with curves that rise and then
            fall) or ``"dosefinding"`` (DoseFinding's Emax, sigmoid Emax,
            exponential and quadratic models, the modelling step of MCP-Mod); None
            (default) for no curves.
        variance: How the curves weigh each cell type's dose groups:
            ``"constant"`` (default), each gene's values in the cell type's fit
            refitted against dose under constant variance, as BMDS refits a gene's
            samples, with a design of no terms but dose; ``"weighted"``, the
            dose-group means of the cell type's moderated fit by generalised least
            squares with their covariance, which carries voom's weights and the
            design's other terms, and the gene's residual variance; or
            ``"moderated"``, the same with the gene's moderated variance. Cell types
            that support only description are fitted under constant variance.
        bmr: The benchmark response, a :class:`~cytepool.BenchmarkResponse` such as
            ``BenchmarkResponse.sd(1.349)`` or ``BenchmarkResponse.absolute(0.5)``,
            or a list of them, for the BMDs of each gene's best curve, with the 1 SD
            BMD beside them; None (default) for none. Needs ``models``.
        flags: The checks of regulatory guidance whose failures the table
            ``"benchmark_doses"`` lists: those of BMDS (``"bmds_2026"``), NTP 2018
            (``"ntp_2018"``), EPA's ETAP 2024 (``"etap_2024"``) or EFSA 2022
            (``"efsa_2022"``), a set's name or a list of names; None (default) for
            none. Needs ``bmr``.
        selection: How each gene's model is chosen for its BMDs: None (default),
            the model of lowest AICc; ``"bmds_2026"``, BMDS's recommended model as
            pybmds 25.2 chooses it among the six continuous models it fits (linear,
            polynomial 2, power, Hill, exponential 3 and 5): of those that pass
            BMDS's checks, the lowest AIC when their BMDLs lie within 3-fold, the
            lowest BMDL otherwise, the choice that
            :func:`~cytepool.stats.potency.benchmark_doses` makes with
            ``model="bmds_2026"``. Needs ``models="epa"``, ``bmr`` and constant
            variance; a cell type that supports only description, whose BMDs have
            no bounds, gets curves without BMDs.
        averaging: None (default) for each gene's best curve by AICc;
            ``"akaike"`` for each gene's curve averaged over the set's models fitted
            to it by their Akaike weights (Buckland et al. 1997), whose BMDs, with
            ``bmr``, and target doses (:meth:`DoseResponseResult.target_doses`)
            carry the uncertainty of the model's choice: the BMDs' bounds are the
            5th and 95th percentiles of the BMDs of ``n_resamples`` resamples of the
            dose-group means, each refitted with every model and averaged again,
            computed for the genes that pass the gate in cell types that support
            tests, none where the gate's test did not run
            (https://docs.nygen.io/CytePool/statistics/potency#averaged-curves).
            An averaged curve is read within the doses: one that has not reached
            the BMR by the top dose has the status "not reached". The table
            ``"ec50s"`` still reads each gene's Hill curve, a model's parameter that
            the averaged curve does not have. Needs a set of several models; refused
            with ``selection`` and ``rules``, which choose one model per gene as
            their documents do.
        n_resamples: The resamples of the bootstrap of each gene's curves, for the
            bounds of averaged curves and the intervals of target doses; None gives
            1,000, DRomics' least number and DoseFinding's default. Each resample
            refits every model of the set: a gene's 1,000 resamples take about 1 s
            with ``"epa"`` and 0.2 s with ``"dosefinding"`` on 2 threads, so a cell
            type of 200 genes that pass the gate takes about 3 minutes with
            ``"epa"``. Needs ``models``.
        rules: ``"ntp_2018"`` or ``"etap_2024"`` to run that document's workflow in
            every cell type that supports tests, as BMDExpress 2.30.520 runs it:
            log2(CPM + 1) values of the genes with a mean count of at least 5, the
            ANOVA pre-modelling test, Williams' trend test with a 1.5-fold change,
            the curves of ``"bmdexpress"``, the document's BMR and model choice,
            BMDS's test 4 and the document's acceptance; ETAP's design minimums
            leave out a dose level of fewer than 2 passing samples and do not model
            a cell type of fewer than 3 passing vehicle samples. A cell type left
            with fewer than 3 dose groups is not modelled, since a line needs a
            spare one, and one with a sample that has no counts in the genes kept
            is not analysed. The moderated tests and the gate run beside it,
            unchanged. :meth:`DoseResponseResult.rules` gives each setting with its
            source; None (default) for none. A rule set reads a cube's counts, so it
            does not run on scores.
        analysis: :func:`~cytepool.limma_voom` (by default),
            :func:`~cytepool.limma_trend` or :func:`~cytepool.dream_voom`; a design
            with random intercepts needs ``dream_voom``. Left at its default for
            scores, which are fitted as :func:`~cytepool.limma` fits them.
        batch: A column of the design's samples that names each sample's processing
            batch, which the check uses to find dose groups confounded with it. It
            is checked, not modelled: a batch to adjust for belongs in the design.
        groups: A group id or a list of them; all groups by default.
        min_cells: The fewest cells a sample needs in a cell type, as in
            :func:`~cytepool.limma_voom`; for the check and the fits.
        min_counts: The fewest counts, summed over all features, a sample needs in a
            cell type, as in :func:`~cytepool.limma_voom`; for the check and the
            fits. ``groups``, ``min_cells`` and ``min_counts`` stay at their defaults
            for scores, which chose their samples when they were computed.
        rng: A numpy random generator, an integer seed, or None, for the Monte Carlo
            error of the multiple contrast tests' p-values, the permutations of
            Williams' trend test under ``rules`` and the bootstrap of curves.
            dose_response takes one seed, the integer given or one drawn from the
            generator, and records it in ``settings["seed"]``; each cell type and
            test draws from a generator seeded by it, the cell type's name and the
            test, so that ``rng=<recorded seed>`` gives the same p-values and bounds
            whatever the other cell types, the other tests named and the threads.
            The bootstrap of a cell type's curves draws gene g from
            ``numpy.random.default_rng([s, g])``, s the cell type's seed and g the
            gene's row in its curves, so that the potency functions given ``rng=s``
            draw the same resamples: the ``seed`` of ``target_doses(group, ...)``
            records s, and under ``averaging="akaike"`` so does the ``seed`` of
            ``benchmark_doses(group)``. Tests of two contrasts or fewer use no random
            numbers.
        **options: The analysis's other options, such as ``prior_weights``,
            ``quality_weights``, ``robust``, ``expression_filter``,
            ``contrast_standard_errors``, ``n_threads`` (which the multiple contrast
            tests also follow), ``prior_count`` (``limma_trend``) or ``df_method``
            (``dream_voom``); their values are checked by the analysis. For scores,
            ``trend`` and ``robust``, as :func:`~cytepool.limma` takes them, and
            ``n_threads``. Moderating 30 sets or more of different sizes, pass
            ``trend=scores.n_genes``, which lets the prior variance follow the set
            sizes, or ``trend=activities.n_targets.mean(axis=0)``, the sources'
            targets: on null series it held the sets' error near 5%, where the
            default, as in limma, called the smallest third of the sets in up to
            15%. With fewer sets, test each set alone
            (https://docs.nygen.io/CytePool/statistics/dose-response#dose-response-signatures).

    Returns:
        The tables of every cell type tested, the summary, the design check, each
        cell type's fit and curves, the settings and a provenance record.

    Warns:
        RuntimeWarning: As the analysis warns, such as when sample quality weights
            cannot be estimated in a cell type.

    Raises:
        TypeError: If ``analysis`` is not one of the three functions, an option is
            one the analysis does not take or one that dose_response sets
            (``contrasts``, ``f_tests``, ``adjust_across_groups``), or for scores
            other than ``trend``, ``robust`` and ``n_threads``; ``tests``, ``direction``,
            ``spline_df``, ``candidates``, ``gate`` or one of its settings,
            ``models``, ``variance``, ``bmr``, ``flags``, ``selection``,
            ``averaging``, ``n_resamples``, ``rules`` or ``rng`` has the wrong type,
            or an argument is of a type that
            :func:`~cytepool.check_dose_design` or the analysis refuses.
        ValueError: If ``tests`` names no test or a test twice, or names a test
            that the design cannot support; ``spline_df`` is below 1 or above the
            doses on the axis minus 1, or given without two doses on the axis;
            ``candidates`` are given without ``"mcp"`` or with a ``beta_scale``
            below the top dose; a multiple contrast test is named with
            ``contrast_standard_errors="limma"``; ``gate`` has a setting it does not
            know, a test that is not a test of any response or that the design
            cannot support, an FDR outside (0, 1), or a fold change that is not
            finite and above 1, given with another test than ``"each_dose"``, with
            ``dream_voom`` or with scores, or ``"each_dose"`` without one; ``rng``
            is a negative seed; the design names contrasts, has random intercepts
            with an analysis of limma or none with ``dream_voom``; the sample table
            already holds a column of the name of a dose group's indicator;
            ``models`` or ``variance`` names no set or mode, ``variance`` is other
            than ``"constant"`` without ``models``, ``models`` is given with
            ``dream_voom``, or ``variance="constant"`` with a design of other terms
            than dose; ``direction`` names no direction, or is given with
            ``tests=None``, with an F-test or with a gate of a test without a sign;
            with scores, ``analysis`` is not the default; ``bmr`` is empty, repeats
            a BMR or is given without ``models``; ``flags`` names an unknown set or
            one twice, or is given without ``bmr``; ``selection`` is not
            ``"bmds_2026"``, or is given with ``rules``, without ``models="epa"``
            and ``bmr``, or with variance other than constant; ``averaging`` is not
            ``"akaike"``, or is given without ``models``, with a set of one model,
            with ``selection`` or with ``rules``; ``n_resamples`` is below 1 or given
            without ``models``; ``rules`` names no rule set, or is given with
            ``models``, ``variance``, ``bmr``, ``flags`` or ``averaging``, which it
            sets, with scores, or with a design of other terms or random
            intercepts; ``by`` is given with scores, ``models``, ``variance``,
            ``bmr``, ``flags``, ``selection``, ``averaging``, ``n_resamples`` or
            ``rules``; ``shared_vehicle`` is given with ``dream_voom``,
            ``quality_weights`` or ``contrast_standard_errors="limma"``; or as
            :func:`~cytepool.check_dose_design` and the analysis raise.
        KeyError: If a group is not in the cube.
    """
    # Every argument as given, which a run with by checks against what it takes.
    arguments = dict(locals())
    clock = RunTimes()
    given = _tests_setting(tests)
    side = _direction_setting(direction, given)
    asked = _signed_gate(_gate_setting(gate), side)
    if gate is None and shared_vehicle is not None and side is None:
        asked = _gate_setting(_SCREEN_GATE)
    linear = None if given is None else [test for test in given if test in TESTS]
    # The gate's multiple contrast test runs whether tests names it or not.
    named = [
        test
        for test in CONTRAST_TESTS
        if (given is not None and test in given) or test == asked["test"]
    ]
    if spline_df is not None:
        spline_df = positive_integer(spline_df, "spline_df")
    if candidates is not None and not isinstance(candidates, CandidateShapes):
        raise TypeError(
            "candidates must be a CandidateShapes, such as CandidateShapes.spread(axis, "
            f"design.samples) gives, got {type(candidates).__name__}"
        )
    if candidates is not None and MCP not in named:
        raise ValueError(
            "candidates are the shapes of the MCP step, and neither tests nor the gate "
            "names 'mcp'; add 'mcp' to tests, or leave candidates out"
        )
    # The seed is checked whatever the tests, and recorded when one draws on it.
    seed = recorded_seed(rng)
    scores: SampleScores | None = None
    if isinstance(data, SampleScores):
        scores = data  # the values composition_dose_response computed
    elif isinstance(data, PathwayScores | Activities):
        scores = sample_scores(data, "dose_response")
    _series_options(by, scores is not None, arguments)
    _screen_options(by, shared_vehicle, analysis, options)
    if scores is None:
        method = _analysis_name(analysis, design)
        _check_options(method, options)
    else:
        _score_options(analysis, options, asked)
        method = _LIMMA
    if named and options.get("contrast_standard_errors") == "limma":
        raise ValueError(
            f"the multiple contrast tests, {quoted(named)}, need each gene's covariance "
            "of its doses' estimates, which limma's approximate standard errors "
            "(contrast_standard_errors='limma') do not give, so multiple_contrast_test "
            "refuses them too; leave contrast_standard_errors out, for the exact default"
        )
    rule_set = _rule_set_setting(
        rules,
        models,
        variance,
        bmr,
        flags,
        selection,
        averaging,
        design,
        scores is not None,
    )
    model_set, variance = _curve_settings(
        models, variance, method, design, "gene" if scores is None else scores.kind.noun
    )
    responses, flag_sets = _benchmark_settings(
        bmr, flags, selection, model_set, variance
    )
    averaged, resamples = _averaging_settings(
        averaging, n_resamples, model_set, selection
    )
    if isinstance(design, Design) and "expression_filter" in options:
        # The column of sample groups, if any, is checked here for every cell type,
        # also those that only describe and so run no analysis.
        check_sample_groups(
            {"expression_filter": filter_setting(options["expression_filter"])},
            design.samples,
        )
    if isinstance(design, Design) and len(design.contrasts):
        raise ValueError(
            f"the design names contrasts ({quoted(list(design.contrasts.names))}), "
            "which dose_response does not test: it adds the dose groups and tests "
            "them itself; build the design without contrasts, and test other "
            "contrasts with limma_voom"
        )
    with clock.stage("design_check"):
        report = check_dose_design(
            data,
            design,
            dose=dose,
            by=by,
            shared_vehicle=shared_vehicle,
            batch=batch,
            rules=ETAP_2024
            if rule_set is not None and rule_set.name == ETAP_2024
            else None,
            min_cells=min_cells,
            min_counts=min_counts,
            groups=groups,
        )
    # The check refused data that are neither a cube nor scores.
    source = cast(Cube, data) if scores is None else scores
    levels = np.unique(report.doses["dose"])
    chosen = _gate(asked, dose, levels, method, side)
    if linear is not None and chosen["test"] in TESTS and chosen["test"] not in linear:
        linear.append(chosen["test"])
    doses_of_series = (
        []
        if by is None
        else [
            np.unique(report.doses["dose"][report.doses["series"] == label])
            for label in dict.fromkeys(report.doses["series"].tolist())
        ]
    )
    splines = _splines(
        dose,
        design.samples,
        levels,
        linear,
        spline_df,
        doses_of_series,
        shared=report.settings["shared_vehicle"] is not None,
    )
    shapes = _candidates(candidates, dose, design, levels) if MCP in named else None
    statuses = report.summary["status"].tolist()
    reasons = report.summary["reason"].tolist()
    needs_model = INFERENTIAL in statuses or (
        model_set is not None and DESCRIPTIVE in statuses
    )
    vehicle = report.settings["shared_vehicle"]
    model = (
        _dose_group_model(design, dose, levels, by, vehicle) if needs_model else None
    )
    fits: list[_CellTypeFit] = []
    curves: dict[str, tuple[Table, DoseCurveFits]] = {}
    curve_records: dict[str, dict[str, Any]] = {}
    doses_of: dict[str, BenchmarkDoses] = {}
    rule_tables: dict[str, Table] = {}
    rule_records: dict[str, dict[str, Any]] = {}
    interaction_fits: list[_InteractionFit] = []
    if by is not None:
        fits, interaction_fits = _crossed_fits(
            cast(Cube, source),
            report,
            model,
            dose,
            splines,
            given is None,
            named,
            shapes,
            chosen,
            side,
            seed,
            analysis,
            method,
            options,
            clock,
            min_cells=min_cells,
            min_counts=min_counts,
        )
    else:
        groups_checked = report.summary["group_id"].tolist()
        for group, status, reason in zip(
            groups_checked, statuses, reasons, strict=True
        ):
            if status != INFERENTIAL:
                fits.append(_CellTypeFit(group, status, reason))
            else:
                assert model is not None  # built when a cell type supports tests
                comparison = _comparison(
                    report.doses.filter(group_id=group),
                    dose,
                    splines,
                    given is None,
                    named,
                    shapes,
                    chosen["test"],
                )
                extra = {}
                if model_set is not None and variance != CONSTANT:
                    rows = report.samples.filter(group_id=group)
                    used = rows["sample_id"][np.asarray(rows["used"], dtype=bool)]
                    extra[VEHICLE_MEAN] = _vehicle_mean_weights(
                        model, used.tolist(), _indicator_columns(dose, levels)
                    )
                with clock.stage("linear_model", group):
                    if isinstance(source, Cube):
                        (fit,), _ = _fit_cell_type(
                            source,
                            model,
                            group,
                            [comparison],
                            analysis,
                            min_cells=min_cells,
                            min_counts=min_counts,
                            options=options,
                            extra_contrasts=extra,
                        )
                    else:
                        fit = _fit_scores(
                            source,
                            model,
                            report.samples.filter(group_id=group),
                            comparison,
                            options,
                            extra,
                        )
                if fit.result is not None:
                    stage = None
                    # The first stage, computed once for the tests and the curves.
                    needed = comparison.contrast_tests or model_set is not None
                    if needed and isinstance(fit.result, DifferentialExpressionResult):
                        with clock.stage("linear_model", group):
                            stage = _first_stage(fit.result.fit(group), dose)
                    fit = _series_tests(
                        fit,
                        stage,
                        chosen,
                        side,
                        seed,
                        method,
                        options.get("n_threads"),
                        clock,
                    )
                fits.append(fit)
            if model_set is not None:
                with clock.stage("curves", group):
                    found, curve_records[group] = _cell_type_curves(
                        source,
                        design,
                        model,
                        report,
                        fits[-1],
                        dose,
                        model_set,
                        variance,
                        analysis,
                        options,
                    )
                if found is not None:
                    curves[group] = found
                    # BMDS's recommendation reads each model's BMDL, which a cell type
                    # that supports only description does not have.
                    if responses is not None and (
                        selection is None or status == INFERENTIAL
                    ):
                        with clock.stage("benchmark_doses", group):
                            doses_of[group] = _cell_type_benchmark_doses(
                                found,
                                fits[-1],
                                responses,
                                selection,
                                averaged,
                                resamples,
                                seed,
                                options.get("n_threads"),
                            )
            if rule_set is not None:
                # The rule sets refuse scores, so the data are a cube here. Their stage
                # holds the rule set's curves and benchmark doses.
                with clock.stage("rule_set", group):
                    table, modelled, rule_records[group] = _cell_type_rule_set(
                        cast(Cube, source),
                        report,
                        fits[-1],
                        rule_set,
                        seed,
                        options.get("n_threads"),
                    )
                if table is not None:
                    rule_tables[group] = table
                if modelled is not None:
                    genes, curve_fits, rule_doses = modelled
                    curves[group], doses_of[group] = (genes, curve_fits), rule_doses
    if scores is None or not scores.kind.rows_are_cell_types:
        # The cell types of the composition are the rows of one group's tables.
        _adjust_across_groups(fits, (*splines.tests, *named))
    _adjust_across_groups(
        interaction_fits, [test + INTERACTION_SUFFIX for test in splines.tests]
    )
    return _result(
        source,
        design,
        report,
        model,
        splines,
        fits,
        given,
        spline_df,
        method,
        shapes,
        # Target doses can draw resamples after the run, from the seed of a result
        # with curves.
        seed if named or rule_set is not None or model_set is not None else None,
        named,
        chosen,
        (model_set, variance, averaged, resamples, curves, curve_records),
        side,
        (responses, flag_sets, doses_of),
        (rule_set, selection, rule_tables, rule_records),
        interaction_fits,
        clock,
    )


# The checks of the arguments.


def _tests_setting(value: Any) -> list[str] | None:
    """The tests named, in the order given, or None for every test the design
    supports."""
    reject_masked(value, "tests")
    if value is None:
        return None
    named = [value] if isinstance(value, str) else value
    every = _ALL_TESTS
    if isinstance(named, Mapping) or not isinstance(named, Sequence | np.ndarray):
        raise TypeError(
            f"tests must be a test name or a list of them, among {quoted(every)}, or "
            f"None for every test the design supports, got {type(value).__name__}"
        )
    listed = list(named)
    if not listed:
        raise ValueError(
            "tests is empty; name at least one test, or pass None for every test the "
            "design supports"
        )
    for name in listed:
        if not isinstance(name, str):
            raise TypeError(
                f"tests must be test names (str), got {type(name).__name__} {name!r}"
            )
        if name not in every:
            raise ValueError(
                f"tests names {name!r}, which is not a test"
                f"{close_matches(name, every)}; the tests are {quoted(every)}"
            )
    repeated = sorted({name for name in listed if listed.count(name) > 1})
    if repeated:
        raise ValueError(f"tests names {quoted(repeated)} more than once")
    return listed


# The arguments every run takes, and the options of dose_response that a run with by
# takes besides the analysis's options; it refuses any other given away from its
# default.
_ALWAYS_TAKEN = ("data", "design", "dose", "by", "shared_vehicle", "options")
_SERIES_TAKES = (
    "tests",
    "direction",
    "spline_df",
    "candidates",
    "gate",
    "analysis",
    "batch",
    "groups",
    "min_cells",
    "min_counts",
    "rng",
)


def _series_options(by: Any, scores: bool, arguments: Mapping[str, Any]) -> None:
    """Refuse, in one message, what a run of series crossed with dose does not take:
    scores, and every argument of ``arguments`` but those of ``_ALWAYS_TAKEN`` and
    ``_SERIES_TAKES`` given away from its default."""
    if by is None:
        return
    parameters = inspect.signature(dose_response).parameters
    refused = [
        name
        for name, value in arguments.items()
        if name not in (*_ALWAYS_TAKEN, *_SERIES_TAKES)
        and not _is_default(value, parameters[name].default)
    ]
    if scores:
        refused.insert(0, "scores")
    if refused:
        vehicle = arguments["shared_vehicle"]
        tests = "" if vehicle is not None else " and the interaction tests"
        instead = (
            "run dose_response on one series' samples, with a design of them, such "
            f"as Design(samples.filter(samples[{by!r}] == series), '~ 1')"
            if vehicle is None
            else compound_run(by, vehicle)
        )
        raise ValueError(
            f"with by, dose_response does not take {listing(refused)}: it runs the "
            f"tests of each series of a cube's genes{tests}, and takes "
            f"{listing(_SERIES_TAKES, limit=len(_SERIES_TAKES))} and the analysis's "
            f"options. For curves, benchmark doses, rule sets or scores, {instead}"
        )


def _screen_options(
    by: Any, shared_vehicle: Any, analysis: Any, options: Mapping[str, Any]
) -> None:
    """Refuse what a screen with a shared vehicle does not take: dream_voom, sample
    quality weights and limma's approximate standard errors, which its fit, with the
    dose groups swept out, does not compute."""
    if by is None or shared_vehicle is None:
        return
    reasons = []
    if analysis is dream_voom:
        reasons.append(
            "dream_voom: its random intercepts would join every compound's samples "
            "in one mixed model per gene; put the plate in the design as a fixed "
            "term, as Design(cube.samples, '~ plate')"
        )
    if options.get("quality_weights") not in (None, False):
        reasons.append(
            "quality_weights: sample weights estimated per well would refit the "
            "whole screen design per gene; drop wells of few cells with min_cells"
        )
    if options.get("contrast_standard_errors") == "limma":
        reasons.append(
            "contrast_standard_errors='limma': a screen's fit gives each gene's exact "
            "covariance; leave the option out"
        )
    if reasons:
        raise ValueError(
            "with shared_vehicle, dose_response does not take " + "; ".join(reasons)
        )


def _is_default(value: Any, default: Any) -> bool:
    """Whether an argument holds its default: the default itself, or equal text."""
    return value is default or (isinstance(value, str) and value == default)


def _direction_setting(direction: Any, given: list[str] | None) -> str | None:
    """The direction of one-sided tests, or None for two-sided ones; refused with
    the tests that have no direction."""
    if direction is None:
        return None
    if not isinstance(direction, str):
        reject_masked(direction, "direction")
        raise TypeError(
            "direction must be 'up' or 'down', or None for two-sided tests, got "
            f"{type(direction).__name__}"
        )
    if direction not in DIRECTIONS:
        raise ValueError(
            "direction must be 'up' (DoseFinding's 'increasing') or 'down' "
            f"('decreasing'), or None for two-sided tests, got {direction!r}"
        )
    signed = quoted(SIGNED_TESTS)
    if given is None:
        raise ValueError(
            f"direction={direction!r} makes the tests with a sign one-sided, and "
            "tests=None runs the default tests, whose F-tests (spline, nonlinearity, "
            f"dose_groups) test a change either way; name tests among {signed}, such "
            "as tests=('linear_trend', 'mcp')"
        )
    unsigned = [test for test in given if test not in SIGNED_TESTS]
    if unsigned:
        one = len(unsigned) == 1
        raise ValueError(
            f"direction={direction!r} makes the tests with a sign one-sided, and "
            f"{quoted(unsigned)} {'is an F-test' if one else 'are F-tests'} of a "
            f"change either way, with no one-sided form; leave "
            f"{'it' if one else 'them'} out of tests, or leave direction out for "
            "two-sided tests"
        )
    return direction


def _score_options(
    analysis: Any, options: Mapping[str, Any], gate: Mapping[str, Any]
) -> None:
    """Refuse an analysis, options and a gate that values of samples do not take:
    they are fitted as limma fits scores, with its options ``trend`` and ``robust``,
    and take no fold change, which composition_dose_response refuses in its own
    words; ``n_threads`` is checked here, since the fit does not read it."""
    if gate["test"] == EACH_DOSE:
        raise ValueError(
            "a gate with a fold change tests each dose's log2 fold change against it "
            "by TREAT, and scores have no fold change: their changes are in the "
            "scores' own units; leave the fold change out"
        )
    if analysis is not limma_voom:
        raise ValueError(
            "scores are fitted as limma fits them, by its linear model and empirical "
            "Bayes moderation across the scores, without voom's weights, which are "
            "for counts; leave analysis out"
        )
    for name, value in options.items():
        reject_masked(value, name)
        if name not in _SCORE_OPTIONS:
            raise TypeError(
                f"the fit of scores has no option {name!r}"
                f"{close_matches(name, _SCORE_OPTIONS)}; its options are trend and "
                "robust, as limma takes them, and n_threads"
            )
    threads_setting(options.get("n_threads"))


def _gate_setting(value: Any) -> dict[str, Any]:
    """The gate's settings as given, checked: its test (None for the default), its
    FDR and its fold change; a fold change makes the test ``"each_dose"``."""
    reject_masked(value, "gate")
    if value is None:
        return {"test": None, "fdr": _FDR, "fold_change": None}
    if not isinstance(value, Mapping):
        raise TypeError(
            "gate must be a mapping of its settings, such as {'test': 'spline', 'fdr': "
            "0.05} or {'fold_change': 1.5}, or None for the spline test at 5% FDR, got "
            f"{type(value).__name__}"
        )
    for key in value:
        if key not in _GATE_SETTINGS:
            raise ValueError(
                f"gate has no setting {key!r}{close_matches(str(key), _GATE_SETTINGS)}; "
                f"its settings are {quoted(_GATE_SETTINGS)}"
            )
    test = value.get("test")
    if test is not None and not isinstance(test, str):
        raise TypeError(f"gate['test'] must be a test name, got {type(test).__name__}")
    if test in (LINEAR_TREND, NONLINEARITY, AVERAGE_CHANGE):
        what = (
            "an average change, in which changes of opposite signs cancel"
            if test == AVERAGE_CHANGE
            else "a straight line or a departure from one"
        )
        raise ValueError(
            f"gate['test'] is {test!r}, which tests {what}, not any response; the "
            f"gate's tests are {quoted(GATE_TESTS)}"
        )
    if test is not None and test not in (*GATE_TESTS, EACH_DOSE):
        hint = (
            " (the one-way ANOVA of the dose groups is 'dose_groups')"
            if "anova" in test.lower()
            else close_matches(test, (*GATE_TESTS, EACH_DOSE))
        )
        raise ValueError(
            f"gate['test'] is {test!r}, which is not one of the gate's tests{hint}; "
            f"they are {quoted(GATE_TESTS)}, and 'each_dose' with a fold change"
        )
    fdr = real_number(value.get("fdr", _FDR), "gate['fdr']", finite=True)
    if not 0.0 < fdr < 1.0:
        raise ValueError(f"gate['fdr'] must be between 0 and 1, got {fdr}")
    fold_change = value.get("fold_change")
    if fold_change is None:
        if test == EACH_DOSE:
            raise ValueError(
                "the gate 'each_dose' tests each dose against a fold change by TREAT and "
                "needs gate['fold_change'], such as 1.5; without one, 'dunnett' tests "
                "each dose against the vehicle with control over the gene's doses"
            )
        return {"test": test, "fdr": fdr, "fold_change": None}
    change = real_number(fold_change, "gate['fold_change']", finite=True)
    if not change > 1.0:
        raise ValueError(
            "gate['fold_change'] must be above 1, the change from the vehicle, up or "
            f"down, that a gene must exceed at one dose or more, such as 1.5; got {change}"
        )
    if test not in (None, EACH_DOSE):
        raise ValueError(
            f"the gate's test {test!r} takes no fold change; pass "
            f"gate={{'fold_change': {change:g}}} alone, which tests each dose against "
            "the vehicle beyond that fold change by TREAT"
        )
    return {"test": EACH_DOSE, "fdr": fdr, "fold_change": change}


def _gate(
    asked: Mapping[str, Any],
    axis: DoseAxis,
    levels: npt.NDArray[np.float64],
    method: str,
    direction: str | None,
) -> dict[str, Any]:
    """The gate of the design: its test as given, or the spline, or the dose groups
    when fewer than two doses are on the axis, where no spline is placed and the
    dose-group test asks the same question (with a direction, a multiple contrast
    test, chosen already); refused where the design cannot run it."""
    on_axis = _doses_on_axis(axis, levels)
    test = asked["test"]
    if test is None:
        test = SPLINE if on_axis >= 2 else DOSE_GROUPS
    treated = levels[levels > 0.0]
    if test == SPLINE and on_axis < 2:
        raise ValueError(
            "the gate's test 'spline' runs along the dose axis and needs two doses on "
            f"it, and the design has {'one' if on_axis else 'none'}; pass "
            "gate={'test': 'dose_groups'}, which asks the same question, or leave the "
            "gate's test out"
        )
    if test == MCP and treated.size < 2:
        other = "dunnett" if direction is not None else "dose_groups"
        raise ValueError(
            "the gate's test 'mcp' compares candidate shapes along the treated doses, "
            f"and the design has {treated.size}; pass gate={{'test': {other!r}}}"
        )
    if test == EACH_DOSE and method == "dream_voom":
        raise ValueError(
            "a gate with a fold change tests each dose by TREAT on limma's moderated "
            "t-tests, which dream_voom's tests are not; leave the fold change out. "
            "TREAT runs under limma_voom and limma_trend, which fit designs without "
            "random effects"
        )
    return {**asked, "test": test}


def _signed_gate(asked: dict[str, Any], direction: str | None) -> dict[str, Any]:
    """The gate's settings with a direction: its test a multiple contrast test,
    which has a sign, as given, or by default the Williams-type test, which then runs
    too; as given without a direction.

    The Williams-type test compares the pooled top doses with the vehicle, as
    Dunnett's test compares each dose, so a gate for a fall passes no response that
    stays above the vehicle; the MCP step's contrasts compare the dose groups among
    themselves, and a response that rises only at the top doses or rises and returns
    follows the mirror image of a rising shape."""
    if direction is None:
        return asked
    test = asked["test"]
    if test is None:
        return {**asked, "test": WILLIAMS}
    if test not in CONTRAST_TESTS:
        what = (
            "each dose against a fold change either way, by TREAT"
            if test == EACH_DOSE
            else "a change either way"
        )
        raise ValueError(
            f"direction={direction!r} makes the gate one-sided, and the gate's test "
            f"{test!r} tests {what}; gate on one of {quoted(CONTRAST_TESTS)}, or "
            "leave direction out"
        )
    return asked


def _doses_on_axis(axis: DoseAxis, levels: npt.NDArray[np.float64]) -> int:
    """The doses on the axis: the treated ones when the vehicle is a group of its
    own, all of them when it sits on the axis."""
    if axis.vehicle == "own_group":
        return int(np.count_nonzero(levels > 0.0))
    return int(levels.size)


def _candidates(
    candidates: CandidateShapes | None,
    axis: DoseAxis,
    design: Design,
    levels: npt.NDArray[np.float64],
) -> CandidateShapes:
    """The candidate shapes of the MCP step: those given, or spread over the doses of
    the design's samples; the design needs two treated doses, and beta shapes a scale
    of at least the top dose."""
    treated = levels[levels > 0.0]
    if treated.size < 2:
        raise ValueError(
            "the MCP step compares candidate shapes along the treated doses, and the "
            f"design has {treated.size}: {dose_text(treated, axis.unit)}; leave 'mcp' "
            "out of tests, or test each dose with 'dunnett'"
        )
    if candidates is None:
        return CandidateShapes.spread(axis, design.samples)
    top = float(levels[-1])
    if candidates.beta_scale is not None and candidates.beta_scale < top:
        raise ValueError(
            f"the candidates' beta_scale, {candidates.beta_scale:g} {axis.unit}, is "
            f"below the design's top dose, {top:g} {axis.unit}, where the beta shapes "
            "are not defined; give a beta_scale of at least the top dose, such as "
            f"{BETA_SCALE_FACTOR:g} times it ({BETA_SCALE_FACTOR * top:g})"
        )
    return candidates


def _analysis_name(analysis: Any, design: Any) -> str:
    """The name of the analysis, which must be one of the three and suit the
    design's random effects."""
    method = next((name for name, known in ANALYSES.items() if analysis is known), None)
    if method is None:
        given = (
            f"the name {analysis!r}" if isinstance(analysis, str) else repr(analysis)
        )
        raise TypeError(
            "analysis must be one of the functions limma_voom, limma_trend and "
            f"dream_voom, such as analysis=cytepool.limma_trend, got {given}"
        )
    if not isinstance(design, Design):
        return method  # check_dose_design refuses it, with its own message
    if design.random and method != "dream_voom":
        effects = ", ".join(str(effect) for effect in design.random)
        raise ValueError(
            f"the design has random effects, {effects}, which {method} cannot fit; "
            "pass analysis=dream_voom, which fits random intercepts"
        )
    if not design.random and method == "dream_voom":
        raise ValueError(
            "dream_voom fits random effects, and the design has none; give the "
            "design random intercepts such as random='(1 | donor)', or use the "
            "default analysis, limma_voom"
        )
    return method


def _check_options(method: str, options: Mapping[str, Any]) -> None:
    """Refuse the options the analysis does not take and those dose_response sets,
    before anything runs."""
    for name, value in options.items():
        reject_masked(value, name)
    accepted = [
        name
        for name, parameter in inspect.signature(ANALYSES[method]).parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    ]
    for name in options:
        if name in _SET_HERE:
            raise TypeError(
                f"dose_response sets {name} itself, from the dose groups of each cell "
                "type; leave it out"
            )
        if name not in accepted:
            # The options to name are those dose_response neither sets nor takes.
            others = [o for o in accepted if o not in SET_BY_DOSE_RESPONSE]
            raise TypeError(
                f"{method} has no option {name!r}{close_matches(name, others)}; its "
                f"options are: {listing(others, limit=len(others))}"
            )


def _curve_settings(
    models: Any, variance: Any, method: str, design: Any, noun: str
) -> tuple[str | None, str]:
    """The model set of the curves and their variance mode, refused before anything
    runs when they do not suit each other, the analysis or the design; ``noun`` names
    a row of the tables, such as "gene"."""
    reject_masked(models, "models")
    reject_masked(variance, "variance")
    mode = checked_choice(variance, "variance", VARIANCES)
    if models is None:
        if mode != CONSTANT:
            raise ValueError(
                f"variance={mode!r} sets how curves weigh the dose groups, and models "
                "is None, so no curves are fitted; name a model set, such as "
                "models='epa', or leave variance out"
            )
        return None, mode
    model_set = _checked_model_set(models)
    if method == "dream_voom":
        raise ValueError(
            "dose_response fits curves to the fits of limma_voom and limma_trend, "
            "which give each cell type's dose-group means and their covariance; "
            "dream_voom's tests run without models"
        )
    others = list(design.terms) if isinstance(design, Design) else []
    if mode == CONSTANT and others:
        raise ValueError(
            f"variance='constant' refits each {noun}'s values against dose alone, as "
            f"BMDS does, which would leave out the design's other terms "
            f"({quoted(others)}); use variance='weighted' or 'moderated', which fit "
            "the dose-group means of the fit, adjusted for them"
        )
    return model_set, mode


def _benchmark_settings(
    bmr: Any, flags: Any, selection: Any, model_set: str | None, variance: str
) -> tuple[list[BenchmarkResponse] | None, tuple[str, ...] | None]:
    """The BMRs, the sets of checks and the choice of model of the benchmark doses,
    refused before anything runs when they do not suit the curves."""
    reject_masked(selection, "selection")
    if selection is not None:
        checked_choice(selection, "selection", (BMDS_2026,))
        if model_set != "epa" or bmr is None:
            raise ValueError(
                "selection='bmds_2026' is the model that pybmds 25.2 recommends among "
                "BMDS's continuous models, so it needs their curves and a BMR: give "
                "models='epa' and bmr, such as BenchmarkResponse.sd(1)"
            )
        if variance != CONSTANT:
            raise ValueError(
                "selection='bmds_2026' bins each model by BMDS's checks, which read "
                "its likelihood of the samples (test 4 and the test of constant "
                f"variance); the {variance!r} curves have none, so use "
                "variance='constant'"
            )
    if bmr is None:
        if flags is not None:
            raise ValueError(
                "flags name the checks of BMDS, NTP, ETAP or EFSA of benchmark doses, "
                "and bmr is None, so no benchmark doses are computed; give bmr, such "
                "as BenchmarkResponse.sd(1), or leave flags out"
            )
        return None, None
    responses = _checked_responses(bmr)
    flag_sets = checked_flag_sets(flags)
    if model_set is None:
        raise ValueError(
            "bmr sets the change that defines each gene's benchmark dose on its curve, "
            "and models is None, so no curves are fitted; name a model set, such as "
            "models='epa'"
        )
    return responses, flag_sets


def _averaging_settings(
    averaging: Any, n_resamples: Any, model_set: str | None, selection: str | None
) -> tuple[str | None, int | None]:
    """Whether curves are averaged by Akaike weights, and the resamples of their
    bounds and of target doses' intervals, recorded with curves (1,000 by default);
    refused before anything runs when they do not suit the curves."""
    reject_masked(averaging, "averaging")
    reject_masked(n_resamples, "n_resamples")
    if averaging is not None:
        expected = (
            "averaging must be None or 'akaike' (curves averaged by their Akaike "
            "weights)"
        )
        if not isinstance(averaging, str):
            raise TypeError(f"{expected}, got {type(averaging).__name__}")
        if averaging != AKAIKE:
            raise ValueError(
                f"{expected}, got {averaging!r}"
                f"{close_matches(averaging.lower(), AVERAGING)}"
            )
        if model_set is None:
            raise ValueError(
                "averaging='akaike' averages each gene's curves over the models of a "
                "set, and models is None, so no curves are fitted; name a model set, "
                "such as models='epa'"
            )
        if len(SETS[model_set]) == 1:
            raise ValueError(
                f"averaging='akaike' averages a set's models, and {model_set!r} holds "
                "one; name a set of several, such as models='epa' or 'dosefinding'"
            )
        if selection is not None:
            raise ValueError(
                f"selection={selection!r} chooses one model per gene, as BMDS does, "
                "and averaging='akaike' averages the models; give one or the other"
            )
    if model_set is None:
        if n_resamples is not None:
            raise ValueError(
                "n_resamples sets the resamples of the bootstrap of curves, and "
                "models is None, so no curves are fitted; name a model set, such as "
                "models='epa', or leave n_resamples out"
            )
        return averaging, None
    count = (
        N_RESAMPLES
        if n_resamples is None
        else positive_integer(n_resamples, "n_resamples")
    )
    return averaging, count


# The splines of the design.


@dataclass(frozen=True)
class _Splines:
    """The bases placed on the design's doses, and the tests of the design."""

    basis: NaturalSplineBasis | None  # None with fewer than two doses on the axis
    slope_basis: NaturalSplineBasis | None  # one column, the position minus the lowest
    tests: tuple[str, ...]


def _splines(
    axis: DoseAxis,
    samples: Table,
    levels: npt.NDArray[np.float64],
    given: list[str] | None,
    spline_df: int | None,
    series_levels: Sequence[npt.NDArray[np.float64]] = (),
    *,
    shared: bool = False,
) -> _Splines:
    """The spline bases on the design's doses, and the tests the design supports:
    those given, refused with the reason when it cannot support them, or every test
    it supports. With by, ``series_levels`` holds each series' doses: each series
    fits the spline to its own, so the series with the fewest doses on the axis sets
    the default number of columns; with a ``shared`` vehicle, the number of doses on
    the axis that most series have, the smallest of a tie, so that a compound tested
    at fewer doses in the design does not set the spline of every other, and runs no
    spline test where its doses cannot estimate the spline."""
    m = _doses_on_axis(axis, levels)
    if m < 2 and spline_df is None:
        along = [test for test in (given or []) if test != DOSE_GROUPS]
        if along:
            one = len(along) == 1
            where, fix = "", "a dose series needs the vehicle and a treated dose"
            if levels.size >= 2:  # the vehicle in a group of its own, and one dose
                where = " (the treated doses: the vehicle is a group of its own)"
                fix = (
                    "test dose_groups, or place the vehicle on the axis with "
                    "DoseAxis(..., vehicle='on_axis')"
                )
            raise ValueError(
                f"{quoted(along)} {'runs' if one else 'run'} along the dose axis and "
                f"{'needs' if one else 'need'} two doses on it, and the design has "
                f"{'one' if m else 'none'}{where}; {fix}"
            )
        wanted = given is None or DOSE_GROUPS in given
        return _Splines(None, None, (DOSE_GROUPS,) if wanted else ())
    counts = [_doses_on_axis(axis, found) for found in series_levels]
    fewest = min(counts, default=m)
    if shared and counts:
        values, frequency = np.unique(counts, return_counts=True)
        fewest = int(values[frequency == frequency.max()].min())
    df = spline_df if spline_df is not None else (2 if fewest >= 4 else 1)
    try:
        basis = axis.spline_basis(samples, df=df)
    except ValueError as error:
        error.add_note(
            "(df is dose_response's spline_df; left out, it is chosen from the doses "
            "on the axis)"
        )
        raise
    if given is not None and NONLINEARITY in given and df < 2:
        fix = (
            "pass spline_df=2"
            if m >= 3
            else "it needs three doses on the axis, and the design has two"
        )
        raise ValueError(
            "nonlinearity tests the spline's columns after the first, so it needs a "
            f"spline of two columns or more, and the spline has {df}; {fix}"
        )
    slope_basis = axis.spline_basis(samples, df=1)
    # The average change runs only when named.
    supported = [
        test
        for test in TESTS
        if (test != NONLINEARITY or df >= 2) and test != AVERAGE_CHANGE
    ]
    chosen = supported if given is None else [t for t in TESTS if t in given]
    return _Splines(basis, slope_basis, tuple(chosen))


# The model of the dose groups.


def _dose_group_model(
    design: Design,
    axis: DoseAxis,
    levels: npt.NDArray[np.float64],
    by: str | None = None,
    shared_vehicle: str | None = None,
) -> Design:
    """The design's terms, an intercept, and an indicator of each treated dose; with
    ``by``, an indicator of each series after the first and of each treated dose of
    each series in place of the doses'; with a shared vehicle, the label of the value
    of ``by`` that marks its samples, no indicator of the series, which share it."""
    samples = design.samples
    doses = np.asarray(samples[axis.column], dtype=np.float64)
    if by is None:
        treated = levels[levels > 0.0]
        indicators = [dose_group_column(axis.column, level) for level in treated]
        columns = {
            name: (doses == level).astype(np.float64)
            for level, name in zip(treated, indicators, strict=True)
        }
    else:
        labels, series = series_labels(design, by)
        of_sample = np.array(labels, dtype=object)
        columns = {
            f"{by}_{label}": (of_sample == label).astype(np.float64)
            for label in series[1:]
            if shared_vehicle is None
        }
        columns |= _treated_indicators(design, axis, by, shared_vehicle)
        indicators = list(columns)
    taken = [name for name in indicators if name in samples]
    if taken:
        raise ValueError(
            f"the sample table already has the column(s) {quoted(taken)}, the names "
            "dose_response gives the indicators of the dose groups; rename them"
        )
    # "+ 1" keeps the vehicle's mean as the intercept, even under "~ 0".
    formula = (
        f"{design.formula} + 1 + {' + '.join(quote_name(name) for name in indicators)}"
    )
    random = [str(effect) for effect in design.random] or None
    return Design(
        samples.with_columns(columns),
        formula,
        random=random,
        levels={name: list(values) for name, values in design.levels.items()},
    )


def _treated_indicators(
    design: Design, axis: DoseAxis, by: str, shared_vehicle: str | None
) -> dict[str, npt.NDArray[np.float64]]:
    """The indicator of each treated dose of each series of a design crossed with
    ``by``, by name, such as ``dose_0.1_genotype_KO``: 1 for the samples of that
    series given that dose; none for a shared vehicle's value."""
    doses = np.asarray(design.samples[axis.column], dtype=np.float64)
    labels, series = series_labels(design, by)
    of_sample = np.array(labels, dtype=object)
    columns = {}
    for label in series:
        if label == shared_vehicle:
            continue
        mine = of_sample == label
        suffix = _series_suffix(by, label)
        for level in np.unique(doses[mine & (doses > 0.0)]):
            columns[dose_group_column(axis.column, level) + suffix] = (
                mine & (doses == level)
            ).astype(np.float64)
    return columns


# One cell type: what it compares, its contrasts, and its fit.


@dataclass(frozen=True)
class _Comparison:
    """The dose groups a cell type compares, and its tests as contrasts of them."""

    doses: npt.NDArray[np.float64]  # the vehicle first, then the treated doses
    samples: npt.NDArray[np.float64]  # the samples of each
    indicators: list[str]  # the names of the treated doses' indicator columns
    # Each contrast's weights on the treated doses, by name: each dose against the
    # vehicle, named after its indicator; the spline's coefficients; the linear
    # trend.
    contrasts: dict[str, npt.NDArray[np.float64]]
    tests: dict[str, list[str]]  # each test run, in the order of TESTS: its contrasts
    not_run: dict[str, str]  # each test of the design not run here: why
    # Each multiple contrast test run here, in the order of CONTRAST_TESTS.
    contrast_tests: dict[str, "_ContrastSet"]
    # What the names of the fit's contrasts and tests of this series end with, in a
    # fit of several series; "" for one series.
    suffix: str = ""


@dataclass(frozen=True)
class _ContrastSet:
    """The contrasts of a multiple contrast test in one cell type: their names, their
    weights on the treated doses' differences from the vehicle, ``(n_doses,
    n_contrasts)``, and what the record keeps besides the weights: for the MCP step,
    the dimensions its contrasts span and the shapes it left out."""

    names: tuple[str, ...]
    weights: npt.NDArray[np.float64]
    extras: dict[str, Any]


def _comparison(
    rows: Table,
    axis: DoseAxis,
    splines: _Splines,
    by_default: bool,
    named: Sequence[str],
    shapes: CandidateShapes | None,
    gate: str,
    suffix: str = "",
) -> _Comparison:
    """The dose groups that a cell type compares, from its rows of the check's doses
    table, and its tests as contrasts of the treated doses against the vehicle; of
    two tests of the same hypothesis, the gate's test runs. ``suffix`` ends the names
    of a series' contrasts and tests in a fit of several series, such as
    ``_genotype_KO``.

    Each test's contrasts span its hypothesis: every dose equal to the vehicle, or a
    set of the spline's coefficients equal to zero, as linear functions of the
    doses' differences from the vehicle.
    """
    doses = np.asarray(rows["dose"], dtype=np.float64)
    compared = (doses == 0.0) | np.asarray(rows["estimable"], dtype=bool)
    levels = doses[compared]
    samples = np.asarray(rows["n_samples_used"], dtype=np.float64)[compared]
    names = _indicator_names(axis, levels[1:], suffix)
    contrasts = dict(zip(names, np.eye(len(names)), strict=True))
    tests: dict[str, list[str]] = {}
    not_run: dict[str, str] = {}
    wanted = splines.tests
    if SPLINE in wanted or NONLINEARITY in wanted:
        assert splines.basis is not None  # the design supports both tests
        spline = _spline_weights(axis, splines.basis, levels, samples)
        if spline is None:
            reason = _no_spline_reason(axis, splines.basis, levels)
            not_run |= {
                test: reason for test in (SPLINE, NONLINEARITY) if test in wanted
            }
        else:
            # The spline's coefficients after the intercept, named after the
            # columns of the axis they weigh, such as "spline_dose_s1".
            columns = axis.design_columns({axis.column: levels[:1]}, splines.basis)
            labels = [_SPLINE_PREFIX + column + suffix for column in columns]
            contrasts |= dict(zip(labels, spline[1:, 1:], strict=True))
            if SPLINE in wanted:
                tests[SPLINE] = labels
            if NONLINEARITY in wanted:
                # The restricted cubic columns after the first.
                first = 2 if axis.vehicle == "own_group" else 1
                tests[NONLINEARITY] = labels[first:]
    if LINEAR_TREND in wanted:
        assert splines.slope_basis is not None  # the design supports the trend
        line = _spline_weights(axis, splines.slope_basis, levels, samples)
        if line is None:
            not_run[LINEAR_TREND] = (
                "with the vehicle in a group of its own, the linear trend runs along "
                "the treated doses, and this cell type compares one, "
                f"{dose_text(levels[1:], axis.unit)}"
            )
        else:
            contrasts[LINEAR_TREND + suffix] = line[-1, 1:]
            tests[LINEAR_TREND] = [LINEAR_TREND + suffix]
    if AVERAGE_CHANGE in wanted:
        if levels.size < 3:
            not_run[AVERAGE_CHANGE] = (
                "the average change runs along the treated doses, and this cell type "
                f"compares one, {dose_text(levels[1:], axis.unit)}"
            )
        else:
            contrasts[AVERAGE_CHANGE + suffix] = _average_change_weights(
                axis.positions(levels[1:])
            )
            tests[AVERAGE_CHANGE] = [AVERAGE_CHANGE + suffix]
    if DOSE_GROUPS in wanted:
        tests[DOSE_GROUPS] = names
    if by_default:
        _leave_out_repeats(tests, contrasts, not_run, gate)
    sets: dict[str, _ContrastSet] = {}
    for test in named:
        found = _contrast_set(test, levels, samples, shapes)
        if isinstance(found, str):
            not_run[test] = found
        else:
            sets[test] = found
    ordered = {test: tests[test] for test in TESTS if test in tests}
    reasons = {test: not_run[test] for test in _ALL_TESTS if test in not_run}
    return _Comparison(
        levels, samples, names, contrasts, ordered, reasons, sets, suffix
    )


def _indicator_names(
    axis: DoseAxis, treated: npt.NDArray[np.float64], suffix: str = ""
) -> list[str]:
    """The names of the indicator columns of treated doses: of one series, such as
    ``dose_0.1``, or with a series' suffix, such as ``dose_0.1_genotype_KO``."""
    return [dose_group_column(axis.column, dose) + suffix for dose in treated]


def _series_suffix(by: str, label: str) -> str:
    """What the names of a series' contrasts and tests end with in a fit of several
    series, such as ``_genotype_KO``."""
    return f"_{by}_{label}"


def _contrast_set(
    test: str,
    doses: npt.NDArray[np.float64],
    samples: npt.NDArray[np.float64],
    shapes: CandidateShapes | None,
) -> "_ContrastSet | str":
    """The contrasts of a multiple contrast test on a cell type's treated doses, from
    the doses it compares and their samples, or why the test does not run there.

    Dunnett's contrasts are the doses themselves; Williams-type contrasts weigh the
    top doses by their samples (Bretz 2006).
    """
    groups = [_VEHICLE, *(dose_label(dose) for dose in doses[1:])]
    if test == MCP:
        assert shapes is not None  # dose_response places them when mcp is named
        return _mcp_contrast_set(doses, samples, shapes, groups)
    contrasts = (
        dunnett_contrasts(groups)
        if test == DUNNETT
        else williams_contrasts(
            dict(zip(groups, (int(n) for n in samples), strict=True))
        )
    )
    return _ContrastSet(contrasts.names, np.ascontiguousarray(contrasts.matrix[1:]), {})


def _mcp_contrast_set(
    doses: npt.NDArray[np.float64],
    samples: npt.NDArray[np.float64],
    shapes: CandidateShapes,
    groups: list[str],
) -> "_ContrastSet | str":
    """The MCP step's contrasts on a cell type's treated doses, or why it does not run
    there: the optimal contrasts of the candidate shapes that change at its doses,
    for groups of its samples, c proportional to n_k (mu_k - the size-weighted mean
    of mu), with the vehicle's weight dropped and each scaled to unit length, as
    DoseFinding's placebo-adjusted contrasts (Pinheiro et al. 2014)."""
    if doses.size < 3:
        return (
            "the MCP step compares candidate shapes along the treated doses, and "
            f"this cell type compares one, {groups[1]}"
        )
    means = shapes.means(doses)
    flat = np.abs(means[:, 1:]).max(axis=1) < _FLAT
    if flat.all():
        return (
            "no candidate shape changes at the doses this cell type compares, "
            f"{listing(groups[1:])}"
        )
    contrasts = optimal_contrasts(
        {
            name: values
            for name, values, gone in zip(shapes.names, means, flat, strict=True)
            if not gone
        },
        np.diag(1.0 / samples),
        groups=groups,
    )
    weights = contrasts.matrix[1:] / np.linalg.norm(contrasts.matrix[1:], axis=0)
    left_out = {
        name: "it does not change at the doses this cell type compares"
        for name, gone in zip(shapes.names, flat, strict=True)
        if gone
    }
    return _ContrastSet(
        contrasts.names,
        weights,
        {"dimensions": len(column_space(weights).kept), "shapes_left_out": left_out},
    )


def _weights_record(
    names: Sequence[str], weights: npt.NDArray[np.float64]
) -> dict[str, list[float]]:
    """Each contrast's weights on the treated doses, by name, for the record."""
    return {name: weights[:, j].tolist() for j, name in enumerate(names)}


def _leave_out_repeats(
    tests: dict[str, list[str]],
    contrasts: Mapping[str, npt.NDArray[np.float64]],
    not_run: dict[str, str],
    gate: str,
) -> None:
    """Leave out each test of the same hypothesis as one before it in ``_PRIORITY``,
    the gate's test first, with the reason: with few dose groups, the spline can pass
    through every group's mean, or be the straight line itself."""
    kept: list[str] = []
    for test in sorted(_PRIORITY, key=lambda name: name != gate):
        if test not in tests:
            continue
        rows = np.array([contrasts[name] for name in tests[test]])
        same = next(
            (
                other
                for other in kept
                if _same_hypothesis(
                    np.array([contrasts[name] for name in tests[other]]), rows
                )
            ),
            None,
        )
        if same is None:
            kept.append(test)
            continue
        del tests[test]
        not_run[test] = (
            f"it tests the same hypothesis as {same} in this cell type, which runs "
            "in its place"
        )


def _spline_weights(
    axis: DoseAxis,
    basis: NaturalSplineBasis,
    doses: npt.NDArray[np.float64],
    samples: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64] | None:
    """The weights A = (Z'NZ)^-1 Z'N that give the spline's coefficients, the
    intercept first, from the means of the dose groups at ``doses`` with ``samples``
    each; None when these dose groups cannot estimate the spline."""
    columns = axis.design_columns({axis.column: doses}, basis)
    z = np.column_stack([np.ones(doses.size), *columns.values()])
    if column_space(z).aliased:
        return None
    root = np.sqrt(samples)
    q, r = np.linalg.qr(z * root[:, None])
    weights: npt.NDArray[np.float64] = np.linalg.solve(r, q.T * root)
    return weights


def _average_change_weights(
    positions: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """The weights on the treated doses' differences from the vehicle that give their
    average along the axis: the trapezoidal rule's area between the changes and 0, at
    the m >= 2 positions u_1 < ... < u_m, divided by the length L = u_m - u_1. A dose's
    weight is half the length to its neighbours over L, (u_(k+1) - u_(k-1)) / (2L), and
    (u_2 - u_1) / (2L) and (u_m - u_(m-1)) / (2L) at the ends; the weights sum to 1."""
    gaps = np.diff(positions)
    weights = np.zeros(positions.size)
    weights[:-1] += gaps / 2.0
    weights[1:] += gaps / 2.0
    average: npt.NDArray[np.float64] = weights / (positions[-1] - positions[0])
    return average


def _no_spline_reason(
    axis: DoseAxis,
    basis: NaturalSplineBasis | None,
    doses: npt.NDArray[np.float64],
) -> str:
    """Why the dose groups of a cell type cannot estimate the spline."""
    if basis is None:
        return (
            "a spline needs two doses on the axis, and the design has fewer (the "
            "vehicle is a group of its own)"
        )
    width = basis.df + (2 if axis.vehicle == "own_group" else 1)
    text = dose_text(doses, axis.unit)
    if doses.size < width:
        return (
            f"a spline of {basis.df} column{'' if basis.df == 1 else 's'} needs "
            f"{width} dose groups, the vehicle included, and this cell type compares "
            f"{doses.size}, {text}"
        )
    return (
        f"the spline's columns are linearly dependent at the doses this cell type "
        f"compares, {text}"
    )


def _same_hypothesis(
    first: npt.NDArray[np.float64], second: npt.NDArray[np.float64]
) -> bool:
    """Whether two tests' contrasts span the same space, so that they test the same
    hypothesis and give the same F-statistic."""
    rank = len(column_space(first.T).kept)
    return (
        rank
        == len(column_space(second.T).kept)
        == len(column_space(np.vstack([first, second]).T).kept)
    )


@dataclass(frozen=True)
class _CellTypeFit:
    """What happened in one cell type: its status in the check and, when it supports
    tests, what it compares, its fit and the tables of its tests."""

    group: str
    status: str  # the check's
    reason: str  # why it was not tested: the check's reason or the analysis's
    comparison: _Comparison | None = None
    # The analysis's result, with tables, the moderated fit of scores, or for a
    # series of a screen its moderated contrasts while its steps run, then _REFITTED.
    result: "DifferentialExpressionResult | ModeratedFit | _Refitted | None" = None
    tables: dict[str, Table] = field(default_factory=dict)
    # The fit as the multiple contrast tests and the curves read it, built when they
    # need it.
    stage: "_FirstStage | None" = None
    # The record of a tested cell type's fit: its entry, its contrasts' weights, the
    # summary's numbers and the analysis settings; empty when it was not tested.
    record: dict[str, Any] = field(default_factory=dict)
    # The series, with by; None for one series.
    series: str | None = None


class _FirstStage(NamedTuple):
    """A tested cell type's fit of its dose groups, as its multiple contrast tests
    and curves read it."""

    features: Table  # feature_id and symbol, or the scores' gene_set or source
    doses: FloatArray  # the dose of each sample fitted
    values: FloatArray  # the values fitted, samples x features
    moderated: Any  # its moderated tests, a ModeratedFit, or dream's


def _first_stage(fit: GroupFit, axis: DoseAxis) -> _FirstStage:
    """The first stage of a cube's cell type, from its fit computed again."""
    return _FirstStage(
        fit.features,
        np.asarray(fit.samples[axis.column], dtype=np.float64),
        np.asarray(fit.log2_cpm, dtype=np.float64),
        fit.moderated,
    )


def _fit_cell_type(
    cube: Cube,
    model: Design,
    group: str,
    comparisons: Sequence[_Comparison],
    analysis: Callable[..., DifferentialExpressionResult],
    *,
    min_cells: Any,
    min_counts: Any,
    options: Mapping[str, Any],
    extra_contrasts: Mapping[str, npt.NDArray[np.float64]],
    interactions: "_Interactions | None" = None,
    series: Sequence[str | None] = (None,),
) -> tuple[list[_CellTypeFit], dict[str, Table]]:
    """Fit a cell type's dose groups and run its tests, as contrasts of one fit: those
    of each series it compares (one without by, labelled by ``series``), the tests of
    whether the series respond alike, and the contrasts that its curves need besides.
    Returns the fit of each series and the tables of the tests of the series'
    differences.

    The check and the fit choose a cell type's samples alike, so the fit compares
    the dose groups the check counted; a contrast the fit could not estimate would
    make ``result.table`` raise, with the reason.
    """
    contrasts: dict[str, npt.NDArray[np.float64]] = {}
    f_tests: dict[str, list[str]] = {}
    for comparison in comparisons:
        found, tests = _contrasts(model, comparison)
        contrasts |= found
        f_tests |= tests
    contrasts |= extra_contrasts
    if interactions is not None:
        contrasts |= interactions.contrasts
        f_tests |= interactions.f_tests
    result = analysis(
        cube,
        model,
        groups=[group],
        contrasts=contrasts,
        f_tests=f_tests or None,
        min_cells=min_cells,
        min_counts=min_counts,
        adjust_across_groups=False,
        **options,
    )
    (entry,) = result.provenance["groups"]
    if entry["status"] != FITTED:
        return [
            _CellTypeFit(group, INFERENTIAL, entry["reason"], comparison, series=label)
            for comparison, label in zip(comparisons, series, strict=True)
        ], {}
    record = {
        "fit": entry,
        "contrasts": result.provenance["design"]["contrasts"],
        "summary": {name: float(result.summary[name][0]) for name in _FIT_NUMBERS},
        "analysis": result.settings,
    }
    fits = []
    for comparison, label in zip(comparisons, series, strict=True):
        tables = {
            test: _test_table(result.table(group, test + comparison.suffix))
            for test in comparison.tests
        }
        tables[EACH_DOSE] = _each_dose_table(
            [result.table(group, name) for name in comparison.indicators],
            comparison.doses[1:],
        )
        fits.append(
            _CellTypeFit(
                group, INFERENTIAL, "", comparison, result, tables, None, record, label
            )
        )
    found_interactions = (
        {}
        if interactions is None
        else {
            name: _test_table(result.table(group, name)) for name in interactions.tests
        }
    )
    return fits, found_interactions


def _test_table(table: Table) -> Table:
    """The table of a test from the fit's table of it: a contrast's table for a test
    of one contrast, or an F-test's without the coefficients of its contrasts."""
    if "f_statistic" not in table:
        return table
    return table.select(
        [c for c in table.columns if not c.startswith("log2_fold_change_")]
    )


def _fit_scores(
    scores: SampleScores,
    model: Design,
    samples: Table,
    comparison: _Comparison,
    options: Mapping[str, Any],
    extra_contrasts: Mapping[str, npt.NDArray[np.float64]],
) -> _CellTypeFit:
    """Fit the values of samples of a group to its dose groups as limma fits scores,
    and run its tests, as contrasts of the fit, with the contrasts its curves need
    besides.

    ``samples`` are the group's rows of the check's sample table, whose used samples
    are fitted: the columns of the model of the dose groups that R's ``qr()`` keeps
    on their rows, without weights, moderated across the values.

    A value whose residuals are rounding errors, as those of a score that does not
    vary within its dose groups, is fitted as missing, with the reason in the
    record: limma would test its rounding noise, and its variance near 0 would pull
    the prior of every other value towards 0.
    """
    group = str(samples["group_id"][0])
    sample_ids, values, doses = _used_scores(scores, samples)
    row_of_design = {
        sample: row for row, sample in enumerate(model.samples["sample_id"])
    }
    x = model.matrix[[row_of_design[sample] for sample in sample_ids]]
    aliasing = _aliasing(x)
    kept = list(aliasing.kept)
    contrasts, f_tests = _contrasts(model, comparison)
    contrasts |= extra_contrasts
    names = tuple(contrasts)
    matrix = np.column_stack([contrasts[name] for name in names])
    trend, robust = options.get("trend", False), options.get("robust", False)
    tested = Contrasts(matrix[kept], names, tuple(model.columns[j] for j in kept))
    moderated = fit_scores(values, x[:, kept], tested, trend=trend, robust=robust)
    largest = np.abs(np.where(np.isnan(values), 0.0, values)).max(axis=0)
    flat = moderated.fit.sigma <= _ROUNDING * largest
    if flat.any():
        if np.all(flat | np.isnan(moderated.fit.sigma)):
            return _CellTypeFit(
                group,
                INFERENTIAL,
                f"no {scores.kind.one} varies beyond what the model of the dose groups "
                "fits: their residuals are rounding errors, so none can be tested",
                comparison,
            )
        values = np.where(flat, np.nan, values)
        moderated = fit_scores(values, x[:, kept], tested, trend=trend, robust=robust)
    ids = Table({scores.id_column: scores.ids})
    tables: dict[str, Table] = {}
    f_test_df1: dict[str, int] = {}
    for test in comparison.tests:
        if test in ONE_CONTRAST_TESTS:
            tables[test] = contrast_table(
                scores.id_column, scores.ids, moderated, names.index(test)
            )
            continue
        members = f_tests[test]
        found = _limma_f_test(moderated, [names.index(name) for name in members])
        f_test_df1[test] = found.df1
        tables[test] = ids.with_columns(
            {
                "average": moderated.fit.mean_expression,
                "f_statistic": found.f_statistic,
                "df": found.df2,
                "p_value": found.p_value,
                "adjusted_p_value": adjust_p_values(found.p_value, "bh"),
                "standardized_f_statistic": found.standardized_f_statistic,
            }
        )
    tables[EACH_DOSE] = _each_dose_table(
        [
            contrast_table(scores.id_column, scores.ids, moderated, names.index(i))
            for i in comparison.indicators
        ],
        comparison.doses[1:],
    )
    record = {
        "fit": {
            "group_id": group,
            "status": FITTED,
            "reason": "",
            "samples": sample_ids,
            "left_out": {
                sample: reason
                for sample, reason in zip(
                    samples["sample_id"].tolist(),
                    samples["reason"].tolist(),
                    strict=True,
                )
                if reason
            },
            "aliased_columns": [model.columns[j] for j in aliasing.aliased],
            "n_features_tested": int(values.shape[1]),
            "scores_not_tested": {
                name: "its residuals are rounding errors: it does not vary beyond "
                "what the model of the dose groups fits, so its tests would be "
                "rounding noise"
                for name in scores.ids[flat].tolist()
            },
            "f_test_df1": f_test_df1,
        },
        "contrasts": {name: contrasts[name].tolist() for name in names},
        # The summary's numbers; the prior df can be infinite, which JSON cannot hold.
        "summary": {
            "n_features_tested": float(values.shape[1]),
            "df_residual": float(len(sample_ids) - len(kept)),
            "df_prior": float(np.median(moderated.df_prior)),
        },
        # The settings the fit has checked, as the result records an analysis's.
        "analysis": {
            "trend": trend
            if isinstance(trend, bool | np.bool_)
            else np.asarray(trend, dtype=np.float64).tolist(),
            "robust": bool(robust),
        },
    }
    stage = _FirstStage(ids, doses, values, moderated)
    return _CellTypeFit(
        group, INFERENTIAL, "", comparison, moderated, tables, stage, record
    )


def _used_scores(
    scores: SampleScores, samples: Table
) -> tuple[list[str], FloatArray, FloatArray]:
    """The samples a cell type of scores uses, by its rows of the check's sample
    table, with their scores, samples x scores, and their doses."""
    used = np.asarray(samples["used"], dtype=bool)
    sample_ids = samples["sample_id"][used].tolist()
    row_of = {sample: row for row, sample in enumerate(scores.sample_ids)}
    values = scores.values[[row_of[sample] for sample in sample_ids]]
    return sample_ids, values, np.asarray(samples["dose"], dtype=np.float64)[used]


def _one_sided(table: Table, direction: str) -> Table:
    """A table of a t-test with its p-values in one direction: for the two-sided p
    of t, P(T >= t) is p / 2 when t >= 0 and 1 - p / 2 when t < 0, on any
    distribution symmetric about 0, and P(T <= t) the mirror image; adjusted again
    within the cell type."""
    t = np.asarray(table["t"], dtype=np.float64)
    p = np.asarray(table["p_value"], dtype=np.float64)
    toward = t >= 0.0 if direction == UP else t <= 0.0
    one_sided = np.where(toward, p / 2.0, 1.0 - p / 2.0)
    return table.with_columns(
        {"p_value": one_sided, "adjusted_p_value": adjust_p_values(one_sided, "bh")}
    )


def _run_contrast_tests(
    fit: _CellTypeFit, seed: int, n_threads: Any, direction: str | None
) -> None:
    """Run the multiple contrast tests of a fitted cell type and add their tables.

    Each gene's dose-group estimates and their moderated covariance come from the
    cell type's first stage; the multivariate t takes one df per gene, the smallest
    of its doses' under dream; with a direction, each test is one-sided. Each test
    draws its random numbers from ``numpy.random.default_rng([seed, crc32 of the cell
    type's name, its position in CONTRAST_TESTS])``, with the CRC-32 of the series'
    name before the position for a series crossed with dose, so that its p-values
    depend neither on the other cell types or series nor on the order of the run.
    """
    comparison, stage = fit.comparison, fit.stage
    assert comparison is not None and stage is not None
    estimates = _dose_group_estimates(stage.moderated, comparison.indicators)
    df = estimates.df_total
    if df.ndim == 2:
        df = df.min(axis=1)
    covariances = estimates.covariance * estimates.posterior_variance[:, None, None]
    each = fit.tables[EACH_DOSE]
    genes = each.take(np.arange(estimates.theta.shape[0]))
    # The features' columns, those before the dose; a cube's mean log-CPM, or the
    # scores' mean.
    columns = [name for name in _ID_COLUMNS if name in each]
    average = "average_log2_cpm" if "average_log2_cpm" in each else "average"
    for position, test in enumerate(CONTRAST_TESTS):
        found = comparison.contrast_tests.get(test)
        if found is None:
            continue
        generator = np.random.default_rng(
            [*_stream_words(seed, fit.group, fit.series), position]
        )
        outcome = multiple_contrast_test(
            estimates.theta,
            covariances,
            dict(zip(found.names, found.weights.T, strict=True)),
            df=df,
            alternative=_ALTERNATIVES[direction],
            rng=generator,
            n_threads=n_threads,
        )
        table = outcome.table()
        fit.tables[test] = Table(
            {
                **{name: genes[name] for name in columns},
                average: genes[average],
                "contrast": table["contrast"],
                "t": table["t"],
                "df": outcome.df,
                "p_value": table["p_value"],
                "p_value_error": table["p_value_error"],
                "adjusted_p_value": table["adjusted_p_value"],
            }
        )


def _stream_words(seed: int, group: str, series: str | None) -> list[int]:
    """The words that begin the seed sequence of a cell type's random numbers: the
    seed and the CRC-32 of the cell type's name, and of the series' with by."""
    words = [seed, zlib.crc32(group.encode("utf-8"))]
    if series is not None:
        words.append(zlib.crc32(series.encode("utf-8")))
    return words


def _run_gate(fit: _CellTypeFit, gate: Mapping[str, Any], method: str) -> None:
    """Add the gate's calls to a fitted cell type, where the gate's test ran.

    The gate's p-values are those of its test, or, with a fold change, the smallest
    of each gene's TREAT p-values of the doses times the doses, capped at 1; then
    Benjamini-Hochberg over the cell type's genes, and a gene passes at an adjusted
    p-value at most the gate's FDR.
    """
    test = gate["test"]
    if test == EACH_DOSE:
        comparison, result = fit.comparison, fit.result
        # A cube's: dose_response refuses a fold change for scores, and the fit of a
        # screen's series is its moderated contrasts.
        assert comparison is not None
        if isinstance(result, ModeratedFit):
            contrast_fit = result.fit
        else:
            assert isinstance(result, DifferentialExpressionResult)
            # The analysis's result keeps the cell type it fitted last, so the fit
            # that the multiple contrast tests computed, when they ran, serves here
            # again.
            contrast_fit = result.fit(fit.group).moderated.fit
        per_dose = _treat_p_values(
            contrast_fit,
            comparison.indicators,
            gate["fold_change"],
            method,
            fit.record["analysis"]["robust"],
        )
        p_values = _smallest_times_doses(per_dose)
        genes = fit.tables[EACH_DOSE].take(np.arange(per_dose.shape[0]))
    elif test in fit.tables:
        genes = fit.tables[test]
        p_values = np.asarray(genes["p_value"], dtype=np.float64)
    else:
        return  # the test did not run here; tests_not_run says why
    adjusted = np.asarray(adjust_p_values(p_values, "bh"), dtype=np.float64)
    columns = [name for name in _ID_COLUMNS if name in genes]
    fit.tables[GATE] = Table(
        {
            **{name: genes[name] for name in columns},
            "p_value": p_values,
            "adjusted_p_value": adjusted,
            "passes_gate": adjusted <= gate["fdr"],
        }
    )


def _treat_p_values(
    contrast_fit: LinearModelFit,
    names: Sequence[str],
    fold_change: float,
    method: str,
    robust: bool,
) -> FloatArray:
    """Each dose's TREAT p-value against a fold change, ``(n_genes, n_doses)``: the
    tests of |theta_k| <= log2(fold change) (McCarthy and Smyth 2009), on the
    variances moderated as the cell type's fit moderates them, from its fit of the
    contrasts ``names``."""
    tested = treat(
        contrast_fit,
        fc=fold_change,
        trend=method == "limma_trend",
        robust=robust,
    )
    columns = [contrast_fit.coefficient_names.index(name) for name in names]
    return np.asarray(tested.p_value[:, columns], dtype=np.float64)


def _smallest_times_doses(per_dose: FloatArray) -> FloatArray:
    """Each gene's smallest p-value of its doses times the doses compared, capped at
    1 (Bonferroni), so that a gene counts once; NaN where every dose is NaN."""
    present = ~np.isnan(per_dose)
    smallest = np.min(np.where(present, per_dose, np.inf), axis=1)
    combined = np.minimum(1.0, per_dose.shape[1] * smallest)
    return np.where(present.any(axis=1), combined, np.nan)


def _contrasts(
    model: Design, comparison: _Comparison
) -> tuple[dict[str, npt.NDArray[np.float64]], dict[str, list[str]]]:
    """A cell type's contrasts on the columns of the model of the dose groups, by
    name, and its F-tests, the tests of more than one contrast."""
    f_tests = {
        test + comparison.suffix: members
        for test, members in comparison.tests.items()
        if test not in ONE_CONTRAST_TESTS
    }
    return _placed(model, comparison.indicators, comparison.contrasts), f_tests


def _placed(
    model: Design, indicators: Sequence[str], weights: Mapping[str, Any]
) -> dict[str, npt.NDArray[np.float64]]:
    """Contrasts on the columns of the model of the dose groups, by name, from their
    weights on the indicators of some treated doses."""
    columns = list(model.columns)
    # The design names a column as its formula does, quoting a name such as
    # "dose_1e-09" in backticks.
    positions = [columns.index(quote_name(name)) for name in indicators]
    contrasts = {}
    for name, found in weights.items():
        vector = np.zeros(len(columns))
        vector[positions] = found
        contrasts[name] = vector
    return contrasts


def _as_contrasts(
    model: Design, vectors: Mapping[str, npt.NDArray[np.float64]]
) -> Contrasts:
    """Contrasts of the model's columns, by name, as one ``Contrasts``."""
    return Contrasts(
        np.column_stack(list(vectors.values())), tuple(vectors), tuple(model.columns)
    )


def _indicator_columns(axis: DoseAxis, levels: npt.NDArray[np.float64]) -> list[str]:
    """The columns of the model of the dose groups that indicate a treated dose, as
    the design names them."""
    return [
        quote_name(dose_group_column(axis.column, level))
        for level in levels[levels > 0]
    ]


# Series crossed with dose: the tests of each series and the interaction tests.


@dataclass(frozen=True)
class _Interactions:
    """The tests of whether a cell type's series respond alike, as contrasts of its one
    fit: each contrast's weights on the model's columns, by name; each test by the
    name of its table, such as ``"spline_interaction"``, with its contrasts; and the
    F-tests among them, by name."""

    contrasts: dict[str, npt.NDArray[np.float64]]
    tests: dict[str, list[str]]
    f_tests: dict[str, list[str]]


@dataclass
class _InteractionFit:
    """The tests of whether a cell type's series respond alike: their contrasts, their
    tables once fitted, and why those that did not run did not."""

    group: str
    interactions: _Interactions | None
    not_run: dict[str, str]
    tables: dict[str, Table] = field(default_factory=dict)
    # The fit's record, shared with its series, for the F-tests' numerator df.
    record: dict[str, Any] = field(default_factory=dict)


def _interactions(
    model: Design | None,
    axis: DoseAxis,
    splines: _Splines,
    by: str,
    labels: Sequence[str],
    comparisons: Mapping[str, _Comparison],
) -> tuple[_Interactions | None, dict[str, str]]:
    """The interaction tests of a cell type, whether its series respond alike, from
    the comparison of each series it tests, and why the tests that do not run there
    do not.

    For a test whose contrast rows C weigh the doses' differences from the vehicle,
    theta_s of series s, the series respond alike when C theta_s = C theta_1 for every
    series after the first: the contrasts C (theta_s - theta_1). C is one matrix for
    every series, the test's contrasts of the doses with each dose's samples pooled
    over the series, so that two series of the same means give contrasts of 0
    whatever samples each keeps. The series must compare the same doses, so that each
    contrast weighs the same doses in every series.
    """
    names = [test + INTERACTION_SUFFIX for test in splines.tests]
    untested = [label for label in labels if label not in comparisons]
    if untested:
        why = (
            f"the {by} {quoted(untested)} {'is' if len(untested) == 1 else 'are'} "
            "not tested, and the series are compared where every series is; compare "
            "the others with a design of their samples"
        )
        return None, dict.fromkeys(names, why)
    found = [comparisons[label] for label in labels]
    first = found[0]
    if any(not np.array_equal(c.doses, first.doses) for c in found[1:]):
        each = "; ".join(
            f"{label}, {dose_text(c.doses, axis.unit)}"
            for label, c in zip(labels, found, strict=True)
        )
        why = (
            f"the series compare different doses ({each}), and their responses are "
            "compared over the same doses; leave the doses that a series lacks out "
            "of the design's samples"
        )
        return None, dict.fromkeys(names, why)
    pooled = _comparison(
        Table(
            {
                "dose": first.doses,
                "estimable": np.ones(first.doses.size, dtype=bool),
                "n_samples_used": np.sum([c.samples for c in found], axis=0),
            }
        ),
        axis,
        splines,
        False,
        (),
        None,
        "",
    )
    assert model is not None  # built when a series supports tests
    columns = list(model.columns)
    positions = [
        [columns.index(quote_name(name)) for name in c.indicators] for c in found
    ]
    contrasts: dict[str, npt.NDArray[np.float64]] = {}
    tests: dict[str, list[str]] = {}
    f_tests: dict[str, list[str]] = {}
    for test in first.tests:
        name = test + INTERACTION_SUFFIX
        members = []
        for s in range(1, len(labels)):
            for row in pooled.tests[test]:
                vector = np.zeros(len(columns))
                vector[positions[s]] += pooled.contrasts[row]
                vector[positions[0]] -= pooled.contrasts[row]
                member = f"{row} ({labels[s]} - {labels[0]})"
                contrasts[member] = vector
                members.append(member)
        if test in ONE_CONTRAST_TESTS and len(members) == 1:
            # One contrast is a t-test, whose table is the contrast's.
            contrasts[name] = contrasts.pop(members[0])
            members = [name]
        else:
            f_tests[name] = members
        tests[name] = members
    not_run = {
        test + INTERACTION_SUFFIX: reason
        for test, reason in first.not_run.items()
        if test in TESTS
    }
    return _Interactions(contrasts, tests, f_tests), not_run


def _crossed_fits(
    cube: Cube,
    report: DoseDesignReport,
    model: Design | None,
    axis: DoseAxis,
    splines: _Splines,
    by_default: bool,
    named: Sequence[str],
    shapes: CandidateShapes | None,
    gate: dict[str, Any],
    side: str | None,
    seed: int,
    analysis: Callable[..., DifferentialExpressionResult],
    method: str,
    options: Mapping[str, Any],
    clock: RunTimes,
    *,
    min_cells: Any,
    min_counts: Any,
) -> tuple[list[_CellTypeFit], list[_InteractionFit]]:
    """The fits of every cell type and series of a design crossed with ``by``, in the
    order of the check's summary, and the interaction tests of each cell type: one
    fit per cell type of the series it tests, each series' tests, multiple contrast
    tests and gate on that fit.

    Series that share a vehicle, the compounds of a screen, run no interaction
    tests: their cell type's one fit is computed with the dose groups swept out,
    and each series' contrasts are read from it in turn, then dropped once the
    series' steps are done."""
    by, vehicle = report.settings["by"], report.settings["shared_vehicle"]
    summary, doses = report.summary, report.doses
    names = [test + INTERACTION_SUFFIX for test in splines.tests]
    fits: list[_CellTypeFit] = []
    interaction_fits: list[_InteractionFit] = []
    for group in dict.fromkeys(summary["group_id"].tolist()):
        mine = summary.filter(summary["group_id"] == group)
        labels = mine["series"].tolist()
        comparisons = {
            label: _comparison(
                doses.filter((doses["group_id"] == group) & (doses["series"] == label)),
                axis,
                splines,
                by_default,
                named,
                shapes,
                gate["test"],
                _series_suffix(by, label),
            )
            for label, status in zip(labels, mine["status"].tolist(), strict=True)
            if status == INFERENTIAL
        }
        found: list[_CellTypeFit] = []
        tables: dict[str, Table] = {}
        record: dict[str, Any] = {}
        if vehicle is not None:
            interactions, not_run = None, dict.fromkeys(names, _NO_INTERACTIONS)
            if comparisons:
                assert model is not None  # built when a series supports tests
                settings = analysis_settings(
                    method,
                    {**options, "min_cells": min_cells, "min_counts": min_counts},
                )
                vectors: dict[str, npt.NDArray[np.float64]] = {}
                for comparison in comparisons.values():
                    vectors |= _contrasts(model, comparison)[0]
                with clock.stage("linear_model", group):
                    fitted, screen, used = _fit_screen(
                        cube,
                        model,
                        group,
                        _as_contrasts(model, vectors),
                        method,
                        settings,
                        axis,
                        by,
                        vehicle,
                    )
                if screen is None:
                    found = [
                        _CellTypeFit(group, INFERENTIAL, fitted.reason, c, series=label)
                        for label, c in comparisons.items()
                    ]
                else:
                    record = {"fit": screen.entry}
                    found = [
                        _screen_series(
                            screen,
                            used,
                            model,
                            comparison,
                            label,
                            settings,
                            (gate, side, seed, method),
                            clock,
                        )
                        for label, comparison in comparisons.items()
                    ]
        else:
            interactions, not_run = _interactions(
                model, axis, splines, by, labels, comparisons
            )
            if comparisons:
                assert model is not None  # built when a series supports tests
                with clock.stage("linear_model", group):
                    found, tables = _fit_cell_type(
                        cube,
                        model,
                        group,
                        list(comparisons.values()),
                        analysis,
                        min_cells=min_cells,
                        min_counts=min_counts,
                        options=options,
                        extra_contrasts={},
                        interactions=interactions,
                        series=list(comparisons),
                    )
            result = found[0].result if found else None
            if found and result is None:
                # The analysis could not fit the cell type: no series, no interaction.
                interactions, not_run = None, dict.fromkeys(names, found[0].reason)
            elif found:
                assert isinstance(result, DifferentialExpressionResult)  # a cube's fit
                record = found[0].record
                stage = None
                # The first stage, computed once for the series' contrast tests.
                if any(
                    fit.comparison is not None and fit.comparison.contrast_tests
                    for fit in found
                ):
                    with clock.stage("linear_model", group):
                        stage = _first_stage(result.fit(group), axis)
                found = [
                    _series_tests(
                        fit,
                        stage,
                        gate,
                        side,
                        seed,
                        method,
                        options.get("n_threads"),
                        clock,
                    )
                    for fit in found
                ]
        fitted_series = {fit.series: fit for fit in found}
        fits += [
            fitted_series.get(label)
            or _CellTypeFit(group, status, reason, series=label)
            for label, status, reason in zip(
                labels,
                mine["status"].tolist(),
                mine["reason"].tolist(),
                strict=True,
            )
        ]
        interaction_fits.append(
            _InteractionFit(group, interactions, not_run, tables, record)
        )
    return fits, interaction_fits


def _series_tests(
    fit: _CellTypeFit,
    stage: _FirstStage | None,
    gate: Mapping[str, Any],
    side: str | None,
    seed: int,
    method: str,
    n_threads: Any,
    clock: RunTimes,
) -> _CellTypeFit:
    """The steps after a series' fit, in order: its tests of one direction, its
    multiple contrast tests and its gate, which reads the tests in their direction
    and, with a fold change, computes the fit again. ``stage`` is the cell type's
    first stage when it was computed for the contrast tests or the curves, and None
    keeps the fit's own: none for a cube's fit, the values for scores."""
    if stage is not None:
        fit = replace(fit, stage=stage)
    assert fit.comparison is not None  # a fitted series compares dose groups
    if side is not None:
        for test in ONE_CONTRAST_TESTS:
            if test in fit.tables:
                fit.tables[test] = _one_sided(fit.tables[test], side)
    if fit.comparison.contrast_tests:
        with clock.stage("multiple_contrast_tests", fit.group):
            _run_contrast_tests(fit, seed, n_threads, side)
    with clock.stage("gate", fit.group):
        _run_gate(fit, gate, method)
    return fit


# Compound screens: series that share one vehicle.

_NO_INTERACTIONS = (
    "the series share one vehicle, as the compounds of a screen do, and comparing "
    "each with the first answers no question of a screen; each series' tests compare "
    "it with the vehicle"
)


class _Refitted:
    """The fit of a tested series of a screen, which a result does not keep: its
    contrasts of the cell type's one fit are computed again on demand."""


_REFITTED = _Refitted()


def _fit_screen(
    cube: Cube,
    model: Design,
    group: str,
    contrasts: Contrasts,
    method: str,
    settings: Mapping[str, Any],
    axis: DoseAxis,
    by: str,
    vehicle: str,
) -> tuple[Any, ScreenFit | None, FloatArray]:
    """A screen's one fit in a cell type, of the model of every series' dose groups,
    given contrasts of the series it tests, from which the fit reads which
    indicators it can drop: a dose group that keeps no sample there; with the doses
    of the samples it used. The run and :meth:`DoseResponseResult.curve` both fit a
    cell type of a screen here."""
    cube_rows, order = cube_samples(cube, model)
    inputs = GroupInputs(method, cube, order, cube_rows, contrasts, settings)
    record, screen = fit_screen_group(
        inputs,
        model,
        group_positions(cube, group)[0],
        [quote_name(name) for name in _treated_indicators(model, axis, by, vehicle)],
    )
    doses = np.asarray(model.samples[axis.column], dtype=np.float64)[order]
    return record, screen, doses[record.used]


def _screen_series(
    screen: ScreenFit,
    doses: FloatArray,
    model: Design,
    comparison: _Comparison,
    label: str,
    settings: Mapping[str, Any],
    steps: tuple[dict[str, Any], str | None, int, str],
    clock: RunTimes,
) -> _CellTypeFit:
    """One series of a screen in a cell type: its contrasts of the cell type's fit,
    moderated as limma moderates the dense fit's, its tables, and the steps that
    follow; the contrasts' fit is dropped once the steps are done. ``doses`` are
    those of the samples the fit used."""
    gate, side, seed, method = steps
    group = screen.record.group_id
    vectors, f_tests = _contrasts(model, comparison)
    # The check and the fit read the same estimability, so the series that the check
    # calls inferential has every contrast estimable in the fit.
    assert not set(vectors) & set(screen.record.not_estimable)
    with clock.stage("linear_model", group):
        moderated, tables, df1 = screen_series_fit(
            screen, _as_contrasts(model, vectors), f_tests
        )
    found = {
        test: _test_table(tables[test + comparison.suffix]) for test in comparison.tests
    }
    found[EACH_DOSE] = _each_dose_table(
        [tables[name] for name in comparison.indicators], comparison.doses[1:]
    )
    record = {
        "fit": {"f_test_df1": df1},
        # The weights of each contrast on the series' treated doses.
        "contrasts": {
            name: comparison.contrasts[name].tolist() for name in comparison.contrasts
        },
        "summary": {
            "n_features_tested": float(screen.entry["n_features_tested"]),
            "df_residual": float(screen.fit.df_residual[0]),
            "df_prior": float(np.median(moderated.df_prior)),
        },
        "analysis": dict(settings),
    }
    stage = None
    if comparison.contrast_tests:
        stage = _FirstStage(screen.identity, doses, screen.values, moderated)
    fit = _CellTypeFit(
        group, INFERENTIAL, "", comparison, moderated, found, None, record, label
    )
    fit = _series_tests(
        fit, stage, gate, side, seed, method, settings.get("n_threads"), clock
    )
    return replace(fit, result=_REFITTED, stage=None)


# Curves of named models.


def _cell_type_curves(
    data: Cube | SampleScores,
    design: Design,
    model: Design | None,
    report: DoseDesignReport,
    fit: "_CellTypeFit",
    axis: DoseAxis,
    model_set: str,
    variance: str,
    analysis: Callable[..., DifferentialExpressionResult],
    options: Mapping[str, Any],
) -> tuple[tuple[Table, DoseCurveFits] | None, dict[str, Any]]:
    """A cell type's genes and curves, with their record; no curves, with the reason
    in the record, when the cell type has none."""
    record: dict[str, Any] = {
        "variance": None,
        "data": "",
        "models": [],
        "models_not_fitted": {},
        "turns_unchecked": "",
        "n_genes": 0,
        "left_out": {},
        "reason": "",
    }
    if fit.status == INFERENTIAL and fit.result is None:
        record["reason"] = f"its fit stopped: {fit.reason}"
        return None, record
    if fit.status not in (INFERENTIAL, DESCRIPTIVE):
        record["reason"] = f"the cell type was {fit.status}: {fit.reason}"
        return None, record
    if fit.status == DESCRIPTIVE and design.terms:
        record["reason"] = (
            "a cell type that supports only description is fitted under constant "
            "variance, against dose alone, and the design has other terms, "
            f"{quoted(list(design.terms))}"
        )
        return None, record
    found = _curve_data(
        data, design, model, report, fit, axis, variance, analysis, options
    )
    if isinstance(found, str):
        record["reason"] = found
        return None, record
    curve_data, genes, source = found
    reason = _no_model_fits(model_set, curve_data.doses.size)
    if reason:
        doses = dose_text(curve_data.doses, axis.unit)
        record["reason"] = f"{reason}; its doses are {doses}"
        return None, record
    # Scores with a missing value under constant variance, or whose dose groups the
    # samples they have cannot estimate, have no curve.
    complete = _complete(curve_data)
    column = _id_column(genes)
    if not complete.all():
        incomplete = "its data are incomplete: " + (
            "a sample has no value"
            if curve_data.variance == CONSTANT
            else "the samples it has cannot estimate every dose group"
        )
        # Values fitted as missing, whose residuals were rounding errors, say so.
        untested = fit.record.get("fit", {}).get("scores_not_tested", {})
        record["left_out"] = {
            name: untested.get(name, incomplete)
            for name in genes[column][~complete].tolist()
        }
        if not complete.any():
            record["reason"] = f"no {_NOUNS[column]} has complete data"
            return None, record
        curve_data = _subset(curve_data, complete)
        genes = genes.filter(complete)
    fits = _fit_means(curve_data, model_set, n_threads=options.get("n_threads"))
    if fit.status == DESCRIPTIVE:
        # Without replicates at its doses, a cell type gets no lack-of-fit test (R2).
        fits = replace(
            fits, lack_of_fit_p_value=read_only(np.full(fits.aicc.shape, np.nan))
        )
    record |= {
        "variance": fits.variance,
        "data": source,
        "models": list(fits.models),
        "models_not_fitted": dict(fits.models_not_fitted),
        "turns_unchecked": _unchecked_turns(model_set, curve_data.doses.size),
        "n_genes": int(fits.means.shape[0]),
    }
    kept = [name for name in _ID_COLUMNS if name in genes]
    return (genes.select(kept), fits), record


def _cell_type_benchmark_doses(
    found: tuple[Table, DoseCurveFits],
    fit: "_CellTypeFit",
    responses: list[BenchmarkResponse],
    selection: str | None,
    averaging: str | None,
    n_resamples: int | None,
    seed: int,
    n_threads: int | None,
) -> BenchmarkDoses:
    """A cell type's BMDs, with the genes' ids: of each gene's best curve or BMDS's
    choice with profile bounds, or of its averaged curve with bootstrap bounds for
    the genes that pass the gate, none where the gate's test did not run; without
    bounds where the cell type supports only description."""
    genes, curve_fits = found
    inferential = fit.status == INFERENTIAL
    bootstrap = averaging is not None and inferential
    if averaging is not None:
        model = AVERAGE
    else:
        model = BEST if selection is None else selection
    bounded = None
    if bootstrap:
        gate = fit.tables.get(GATE)
        bounded = (
            np.zeros(0, dtype=np.int64)
            if gate is None
            else np.flatnonzero(_gate_calls(genes, gate))
        )
    doses = _benchmark_doses(
        curve_fits,
        responses,
        model,
        inferential,
        n_resamples if bootstrap else None,
        _cell_type_seed(seed, fit.group) if bootstrap else None,
        bounded,
        n_threads,
    )
    ids = np.asarray(genes[genes.columns[0]].tolist(), dtype=object)
    return replace(doses, feature_ids=read_only(ids))


def _gate_calls(genes: Table, gate: Table) -> np.ndarray:
    """The gate's call of each of a cell type's genes or scores, ``passes_gate``,
    matched by id."""
    column = genes.columns[0]
    row_of = {gene: i for i, gene in enumerate(gate[column].tolist())}
    calls = np.asarray(gate["passes_gate"], dtype=bool)
    return calls[[row_of[gene] for gene in genes[column].tolist()]]


def _cell_type_seed(seed: int, group: str) -> int:
    """A cell type's seed of the bootstrap of curves, drawn from the run's seed and
    the cell type's name: gene g of its curves draws from
    ``numpy.random.default_rng([seed, g])``, as the potency functions draw with
    ``rng=seed``."""
    stream = np.random.default_rng(
        [seed, zlib.crc32(group.encode("utf-8")), _BOOTSTRAP_STREAM]
    )
    return int(stream.integers(0, 2**63))


def _complete(data: _CurveData) -> np.ndarray:
    """The features whose curve data are finite: every mean, the variance that scales
    their covariance where their samples leave residual degrees of freedom (a cell
    type without replicates has none, for every gene) and, under constant variance,
    every within-group sum of squares."""
    complete = np.isfinite(data.means).all(axis=1)
    complete &= np.isfinite(data.covariance_scale) | (data.df == 0)
    if data.within is not None:
        complete &= np.isfinite(data.within).all(axis=1)
    return complete


def _subset(data: _CurveData, rows: np.ndarray) -> _CurveData:
    """The curve data of some features."""
    return replace(
        data,
        means=np.ascontiguousarray(data.means[rows]),
        covariance=np.ascontiguousarray(data.covariance[rows]),
        covariance_scale=np.ascontiguousarray(data.covariance_scale[rows]),
        df=np.ascontiguousarray(data.df[rows]),
        within=None if data.within is None else np.ascontiguousarray(data.within[rows]),
    )


def _curve_data(
    data: Cube | SampleScores,
    design: Design,
    model: Design | None,
    report: DoseDesignReport,
    fit: "_CellTypeFit",
    axis: DoseAxis,
    variance: str,
    analysis: Callable[..., DifferentialExpressionResult],
    options: Mapping[str, Any],
) -> tuple[_CurveData, Table, str] | str:
    """The data that a cell type's curves are fitted to, its genes and where the data
    come from: the values of its fit under constant variance, the dose-group
    estimates of its fit otherwise, or for a cell type that supports only
    description the values a fit would compute, or the scores of its samples; or
    why it has none."""
    if fit.status == INFERENTIAL:
        assert fit.stage is not None and fit.comparison is not None
        found = fit.stage
        if variance == CONSTANT:
            noun = _NOUNS[_id_column(found.features)]
            return (
                _constant_variance_data(found.doses, found.values),
                found.features,
                f"each {noun}'s values in the fit, against the samples' doses",
            )
        comparison = fit.comparison
        estimates = _dose_group_estimates(
            found.moderated, [VEHICLE_MEAN, *comparison.indicators]
        )
        moderated = found.moderated
        weighted = variance == "weighted"
        curve_data = _means_of_estimates(
            estimates.theta,
            estimates.covariance,
            comparison.doses,
            comparison.samples,
            moderated.fit.sigma**2 if weighted else estimates.posterior_variance,
            moderated.fit.df_residual + (0.0 if weighted else moderated.df_prior),
            variance,
        )
        return (
            curve_data,
            found.features,
            "the dose-group means of the cell type's fit and their covariance, "
            f"with the {'residual' if weighted else 'moderated'} variance",
        )
    if isinstance(data, SampleScores):
        # Values of samples whose group supports only description: the values of its
        # samples, under constant variance.
        _, held, doses = _used_scores(data, report.samples.filter(group_id=fit.group))
        return (
            _constant_variance_data(doses, held),
            Table({data.id_column: data.ids}),
            f"each {data.kind.noun}'s values of the samples, without lack-of-fit tests",
        )
    assert model is not None  # built when a cell type supports description
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(analysis).parameters.items()
        if name in _VALUE_OPTIONS
    }
    values = _descriptive_values(
        data,
        model,
        report.samples.filter(group_id=fit.group),
        group_positions(data, fit.group)[0],
        _analysis_name(analysis, design),
        options,
        defaults,
    )
    if isinstance(values, str):
        return values
    doses, matrix, rows = values
    return (
        _constant_variance_data(doses, matrix),
        data.features.take(rows),
        "each gene's values, as a fit would compute them, against the samples' "
        "doses, without lack-of-fit tests",
    )


def _each_dose_table(tables: list[Table], doses: FloatArray) -> Table:
    """The table of each treated dose against the vehicle: the tables of the
    indicators of the treated doses, stacked in dose order, with each row's dose
    after the feature's columns."""
    first = tables[0]
    genes = [name for name in _ID_COLUMNS if name in first]
    # The genes' columns repeated by position, which keeps them as they were checked;
    # the statistics stacked, and each row's dose.
    stacked = first.take(np.tile(np.arange(len(first)), len(tables))).with_columns(
        {
            **{
                name: np.concatenate([table[name] for table in tables])
                for name in first.columns
                if name not in genes
            },
            "dose": np.repeat(doses, len(first)),
        }
    )
    order = [*genes, "dose", *(name for name in first.columns if name not in genes)]
    return stacked.select(order)


def _adjust_across_groups(
    fits: Sequence["_CellTypeFit | _InteractionFit"], tests: Sequence[str]
) -> None:
    """Add to each table of a test the Benjamini-Hochberg adjustment of its p-values
    over every cell type that ran it, after its ``adjusted_p_value``."""
    for test in tests:
        running = [fit for fit in fits if test in fit.tables]
        if not running:
            continue
        adjusted = adjust_p_values(
            np.concatenate([fit.tables[test]["p_value"] for fit in running]), "bh"
        )
        start = 0
        for fit in running:
            table = fit.tables[test]
            stop = start + len(table)
            names = list(table.columns)
            at = names.index("adjusted_p_value") + 1
            fit.tables[test] = table.with_columns(
                {_ACROSS_GROUPS: adjusted[start:stop]}
            ).select([*names[:at], _ACROSS_GROUPS, *names[at:]])
            start = stop


# The data that the curves of each cell type are fitted to.

VEHICLE_MEAN = "vehicle_mean"
"""The contrast of the vehicle's mean that a cell type's fit adds for curves of
weighted or moderated variance."""


def _vehicle_mean_weights(
    model: Design, sample_ids: Sequence[str], indicators: Sequence[str]
) -> FloatArray:
    """The contrast of the vehicle's mean at the samples' average of the design's
    other terms, on the columns of the model of the dose groups: 1 on the intercept,
    the average of each other term's column over the cell type's samples, and 0 on
    the indicators of the treated doses. Under ``"~ 1"`` it is the intercept."""
    row_of = {sample: row for row, sample in enumerate(model.samples["sample_id"])}
    rows = np.array([row_of[sample] for sample in sample_ids], dtype=np.intp)
    averages = model.matrix[rows].mean(axis=0)
    columns = list(model.columns)
    weights = np.where(
        [column not in indicators for column in columns], averages, 0.0
    ).astype(np.float64)
    return weights


def _means_of_estimates(
    estimates: FloatArray,
    covariance: FloatArray,
    doses: FloatArray,
    n_samples: FloatArray,
    scale: FloatArray,
    df: FloatArray,
    variance: str,
) -> _CurveData:
    """The dose-group means and their unscaled covariance from the vehicle's mean
    and the doses' differences from it, ``(n_genes, K)``, with their covariance."""
    k = doses.size
    to_means = np.eye(k)
    to_means[:, 0] = 1.0
    means = estimates @ to_means.T
    unscaled = np.einsum("ab,gbc,dc->gad", to_means, covariance, to_means)
    return _CurveData(
        variance,
        doses,
        n_samples,
        np.ascontiguousarray(means),
        np.ascontiguousarray(unscaled),
        np.ascontiguousarray(scale, dtype=np.float64),
        np.ascontiguousarray(df, dtype=np.float64),
        None,
    )


def _descriptive_values(
    cube: Cube,
    model: Design,
    samples: Table,
    g: int,
    method: str,
    options: Mapping[str, Any],
    defaults: Mapping[str, Any],
) -> tuple[FloatArray, FloatArray, np.ndarray] | str:
    """The doses and values of a cell type that supports only description, samples x
    genes, with the cube rows of the genes; or why there are none.

    ``samples`` are the cell type's rows of the check's sample table, and
    ``defaults`` the analysis's defaults of the options that change values."""
    sample_ids, doses, counts = used_samples(cube, samples, g)
    row_of = {sample: row for row, sample in enumerate(model.samples["sample_id"])}
    design_rows = np.array([row_of[sample] for sample in sample_ids], dtype=np.intp)
    x = model.matrix[design_rows]
    x_kept = np.ascontiguousarray(x[:, list(column_space(x).kept)])
    settings = {name: options.get(name, value) for name, value in defaults.items()}
    keep = expressed_features(
        counts,
        x_kept,
        model.samples,
        design_rows,
        filter_setting(settings["expression_filter"]),
    )
    if not keep.any():
        return "no gene passed the expression filter"
    y = np.ascontiguousarray(counts[:, keep])
    if not np.all(library_sizes(y) > 0.0):
        return "a sample has no counts in the genes that passed the expression filter"
    factors = tmm_factors(y) if settings["normalization"] == "tmm" else None
    if method == "limma_voom":
        values = voom_log_cpm(y, effective_library_sizes(y, None, factors))
    else:
        values = log2_cpm(y, norm_factors=factors, prior_count=settings["prior_count"])
    return doses, np.asarray(values), np.flatnonzero(keep)


def used_samples(
    cube: Cube, samples: Table, group: str | int
) -> tuple[list[str], FloatArray, FloatArray]:
    """The ids, doses and counts, samples x genes, of the samples of a cell type that
    the check used, in the cube's order; ``samples`` are the cell type's rows of the
    check's sample table. The rule sets and the dose-response records read them."""
    used = np.asarray(samples["used"], dtype=bool)
    sample_ids = samples["sample_id"][used].tolist()
    position = {sample: i for i, sample in enumerate(cube.samples["sample_id"])}
    cube_rows = np.array([position[sample] for sample in sample_ids], dtype=np.intp)
    order = np.argsort(cube_rows, kind="stable")
    counts = np.asarray(cube.layer(COUNTS_LAYER, group)[cube_rows[order]])
    return (
        [sample_ids[i] for i in order],
        np.asarray(samples["dose"], dtype=np.float64)[used][order],
        np.asarray(counts, dtype=np.float64),
    )


# The result.


def _result(
    source: Cube | SampleScores,
    design: Design,
    report: DoseDesignReport,
    model: Design | None,
    splines: _Splines,
    fits: list[_CellTypeFit],
    given: list[str] | None,
    spline_df: int | None,
    method: str,
    shapes: CandidateShapes | None,
    seed: int | None,
    named: Sequence[str],
    gate: dict[str, Any],
    curve_parts: tuple[
        str | None,
        str,
        str | None,
        int | None,
        dict[str, tuple[Table, DoseCurveFits]],
        dict[str, Any],
    ],
    direction: str | None,
    benchmark_parts: tuple[
        list[BenchmarkResponse] | None,
        tuple[str, ...] | None,
        dict[str, BenchmarkDoses],
    ],
    rule_parts: tuple[
        RuleSet | None, str | None, dict[str, Table], dict[str, dict[str, Any]]
    ],
    interaction_fits: list[_InteractionFit],
    clock: RunTimes,
) -> DoseResponseResult:
    model_set, variance, averaging, n_resamples, curves, curve_records = curve_parts
    responses, flag_sets, doses_of = benchmark_parts
    rule_set, selection, rule_tables, rule_records = rule_parts
    check = report.settings
    by, vehicle = check["by"], check["shared_vehicle"]
    analysis = next((fit.record["analysis"] for fit in fits if fit.record), None)
    cube: dict[str, Any] | None
    if isinstance(source, Cube):
        cube, scores, layer = cube_record(source), None, COUNTS_LAYER
    else:
        cube, scores, layer = source.cube, source.record, None
    model_record = None
    if model is not None and vehicle is not None:
        # A screen's indicators follow from each sample's series and dose, which the
        # record holds in place of hundreds of indicator columns.
        columns = design.columns
        record = design_record(
            design, Contrasts(np.empty((len(columns), 0)), (), columns)
        )
        record["samples"] |= {
            name: design.samples[name].tolist()
            for name in (by, check["dose"]["column"])
        }
        model_record = {
            "formula": model.formula,
            "columns": list(model.columns),
            "levels": record["levels"],
            "samples": record["samples"],
        }
    elif model is not None:
        columns = model.columns
        record = (mixed_design_record if method == "dream_voom" else design_record)(
            model, Contrasts(np.empty((len(columns), 0)), (), columns)
        )
        model_record = {k: value for k, value in record.items() if k != "contrasts"}
    settings = {
        "dose": check["dose"],
        "by": by,
        "shared_vehicle": vehicle,
        "spline_basis": None if splines.basis is None else splines.basis.to_dict(),
        "tests": given,
        "spline_df": spline_df,
        "candidates": None if shapes is None else shapes.to_dict(),
        "seed": seed,
        "gate": gate,
        "direction": direction,
        "models": model_set,
        "variance": variance,
        "bmr": None if responses is None else [bmr.to_dict() for bmr in responses],
        "flags": None if flag_sets is None else list(flag_sets),
        "selection": selection,
        "averaging": averaging,
        "n_resamples": n_resamples,
        "rules": None if rule_set is None else rule_set.name,
        "analysis": method,
        "batch": check["batch"],
        "groups": check["groups"],
        "min_cells": check["min_cells"],
        "min_counts": check["min_counts"],
    }
    provenance = {
        "method": method,
        "versions": software_versions(),
        "cube": cube,
        "scores": scores,
        "layer": layer,
        "design": model_record,
        "settings": settings,
        "analysis_settings": analysis,
        "gate_adjustment": _gate_adjustment(gate, scores),
        "tests": [*splines.tests, *named],
        "curves": (
            fitter_settings(MODELS)
            if rule_set is not None
            else None
            if model_set is None
            else fitter_settings(model_set)
        ),
        "benchmark_doses": (
            search_settings() if responses is not None or rule_set is not None else None
        ),
        "groups": [
            _group_record(fit, vehicle is not None)
            | ({} if by is None else {"series": fit.series})
            | {
                "curves": curve_records.get(fit.group),
                "benchmark_doses": _benchmark_record(doses_of.get(fit.group)),
                "rule_set": rule_records.get(fit.group),
                "run_time": clock.group_record(fit.group),
            }
            for fit in fits
        ],
        "environment": computing_environment(),
    }
    if by is not None:
        provenance["interactions"] = [_interaction_record(f) for f in interaction_fits]
    if vehicle is not None:
        provenance["screen_fits"] = [
            found.record["fit"] for found in interaction_fits if found.record
        ]
    # The tables and fits below take microseconds; the cube's digests are in.
    provenance["run_time"] = clock.record()
    tables: dict[TableKey, Table]
    if by is None:
        tables = {
            (fit.group, name): table
            for fit in fits
            for name, table in fit.tables.items()
        }
    else:
        tables = {
            (fit.group, name, fit.series): table
            for fit in fits
            for name, table in fit.tables.items()
        }
        tables |= {
            (found.group, name, None): table
            for found in interaction_fits
            for name, table in found.tables.items()
        }
    tables |= {(group, RULE_SET): table for group, table in rule_tables.items()}
    summary = _summary(fits, report)
    if rule_set is not None:
        summary = summary.with_columns(_rule_set_summary(fits, rule_records))
    kept = {
        fit.group: fit.result
        if isinstance(fit.result, ModeratedFit)
        else _without_tables(fit.result)
        for fit in fits
        if isinstance(fit.result, DifferentialExpressionResult | ModeratedFit)
    }
    return DoseResponseResult(
        summary,
        tables,
        kept,
        report,
        provenance,
        curves=curves,
        benchmark_doses=doses_of,
        cube=source if isinstance(source, Cube) else None,
        design=design if isinstance(source, Cube) else None,
    )


def _restore_result(
    summary: Table,
    tables: Mapping[TableKey, Table],
    fits: Mapping[str, DifferentialExpressionResult | ModeratedFit],
    design_report: DoseDesignReport,
    provenance: Mapping[str, Any],
    curves: Mapping[str, tuple[Table, DoseCurveFits]],
    benchmark_doses: Mapping[str, BenchmarkDoses],
    cube: Cube | None,
    design: Design | None,
) -> DoseResponseResult:
    return DoseResponseResult(
        summary,
        tables,
        fits,
        design_report,
        provenance,
        curves=curves,
        benchmark_doses=benchmark_doses,
        cube=cube,
        design=design,
    )


def _without_tables(
    result: DifferentialExpressionResult,
) -> DifferentialExpressionResult:
    """A cell type's result of the analysis without its tables, which the dose
    tables replace, and without the record of the cube, which the dose result keeps
    once; its fit can still be computed again."""
    record = result.provenance
    del record["cube"]
    return DifferentialExpressionResult(
        result.method,
        result.contrasts,
        result.summary,
        result.samples,
        {},
        record,
        cube=result.cube,
        design=result.design,
    )


def _group_record(fit: _CellTypeFit, screen: bool = False) -> dict[str, Any]:
    """The record of a cell type: what it compares, what it ran and its fit; for a
    series of a screen, its contrasts' weights on its treated doses, its cell type's
    fit being recorded once, in the provenance's ``screen_fits``."""
    comparison, result = fit.comparison, fit.result
    tested = result is not None
    entry: dict[str, Any] = {
        "group_id": fit.group,
        "status": fit.status,
        "tested": tested,
        "reason": fit.reason,
        "doses": [] if comparison is None else comparison.doses.tolist(),
        "samples": [] if comparison is None else comparison.samples.tolist(),
        "tests": {},
        "tests_not_run": {},
        "f_test_df1": {},
        "contrasts": {},
        "contrast_tests": {},
        "fit": None,
    }
    if result is not None:
        assert comparison is not None  # a tested cell type compares dose groups
        entry["tests"] = {test: list(names) for test, names in comparison.tests.items()}
        entry["tests_not_run"] = dict(comparison.not_run)
        group, contrasts = fit.record["fit"], fit.record["contrasts"]
        single = {test: 1 for test in ONE_CONTRAST_TESTS if test in fit.tables}
        # The fit names a series' F-tests with its suffix.
        found = group["f_test_df1"]
        suffix = comparison.suffix
        df1 = {
            test: found[test + suffix] for test in TESTS if test + suffix in found
        } | single
        entry["f_test_df1"] = {test: df1[test] for test in TESTS if test in df1}
        entry["contrasts"] = contrasts
        entry["contrast_tests"] = {
            test: {
                "contrasts": _weights_record(found.names, found.weights),
                **found.extras,
            }
            for test, found in comparison.contrast_tests.items()
        }
        entry["fit"] = None if screen else group
    return entry


def _interaction_record(found: _InteractionFit) -> dict[str, Any]:
    """The record of a cell type's interaction tests: their contrasts, those that did
    not run with the reason, and the numerator df of each that ran."""
    tests = {} if found.interactions is None else found.interactions.tests
    ran = {name: names for name, names in tests.items() if name in found.tables}
    df1 = found.record["fit"]["f_test_df1"] if found.record else {}
    return {
        "group_id": found.group,
        "tests": ran,
        "tests_not_run": {
            name: reason
            for name, reason in found.not_run.items()
            if name not in found.tables
        },
        "f_test_df1": {name: df1.get(name, 1) for name in ran},
    }


def _summary(fits: list[_CellTypeFit], report: DoseDesignReport) -> Table:
    summary = report.summary
    by = report.settings["by"]
    tested = [fit.result for fit in fits]

    def of_fit(column: str) -> FloatArray:
        return np.array(
            [
                np.nan if fit.result is None else fit.record["summary"][column]
                for fit in fits
            ],
            dtype=np.float64,
        )

    return Table(
        {
            "group_id": summary["group_id"],
            **({} if by is None else {"series": summary["series"]}),
            "status": summary["status"],
            "tested": np.array([r is not None for r in tested], dtype=bool),
            "reason": text_column([fit.reason for fit in fits]),
            "n_dose_groups_tested": np.array(
                [
                    0
                    if r is None or fit.comparison is None
                    else fit.comparison.doses.size
                    for fit, r in zip(fits, tested, strict=True)
                ],
                dtype=np.int64,
            ),
            "n_samples_used": summary["n_samples_used"],
            "n_features_tested": np.array(
                [
                    0
                    if fit.result is None
                    else int(fit.record["summary"]["n_features_tested"])
                    for fit in fits
                ],
                dtype=np.int64,
            ),
            "df_residual": of_fit("df_residual"),
            "df_prior": of_fit("df_prior"),
            "tests_not_run": text_column(
                [
                    ", ".join(fit.comparison.not_run)
                    if r is not None and fit.comparison is not None
                    else ""
                    for fit, r in zip(fits, tested, strict=True)
                ]
            ),
            "n_genes_passing_gate": np.array(
                [
                    float(np.count_nonzero(fit.tables[GATE]["passes_gate"]))
                    if GATE in fit.tables
                    else np.nan
                    for fit in fits
                ],
                dtype=np.float64,
            ),
        }
    )


# Curves.


def _dose_group_estimates(moderated: Any, names: Sequence[str]) -> _Estimates:
    """The estimates of a cell type's dose groups against the vehicle, gene by gene,
    from the moderated tests of its fit.

    ``names`` are the contrasts of the dose groups, as the fit names them. Their
    unscaled covariance is each gene's own under voom's weights or for a score with
    missing values, the one shared by every gene without weights or with sample
    weights, and, with limma's standard errors (``contrast_standard_errors="limma"``),
    each gene's unscaled standard errors with the correlation of the design without
    weights, as limma's ``contrasts.fit`` combines them. Under dream, each gene's
    covariance of the contrasts over the variance it moderates (dream's sigma^2), so
    that times the posterior variance it is the covariance of the moderated t-tests.
    """
    if isinstance(moderated, ModeratedFixedEffectTests):
        tests = moderated.tests
        columns = [tests.contrast_names.index(name) for name in names]
        scale = moderated.residual_variance_at_mean_weight[:, None, None]
        return _Estimates(
            np.asarray(tests.estimate[:, columns], dtype=np.float64),
            np.asarray(tests.covariance[:, columns][:, :, columns] / scale),
            np.asarray(moderated.posterior_variance, dtype=np.float64),
            np.asarray(moderated.df_total[:, columns], dtype=np.float64),
        )
    model = moderated.fit
    index = [model.coefficient_names.index(name) for name in names]
    theta = model.coefficients[:, index]
    n_genes = theta.shape[0]
    per_feature = model.cov_coefficients_per_feature
    shared = model.cov_coefficients[np.ix_(index, index)]
    if per_feature is not None:
        covariance = per_feature[:, index][:, :, index]
    elif model.exact_standard_errors:
        covariance = np.broadcast_to(shared, (n_genes, *shared.shape))
    else:
        scale = np.sqrt(np.diag(shared))
        correlation = shared / np.outer(scale, scale)
        unscaled = model.stdev_unscaled[:, index]
        covariance = unscaled[:, :, None] * correlation * unscaled[:, None, :]
    return _Estimates(
        np.asarray(theta, dtype=np.float64),
        np.asarray(covariance, dtype=np.float64),
        np.asarray(moderated.posterior_variance, dtype=np.float64),
        np.asarray(moderated.df_total, dtype=np.float64),
    )


def _curve_grid(axis: DoseAxis, doses: npt.NDArray[np.float64]) -> FloatArray:
    """The doses of a curve by default: evenly spaced along the axis over the doses a
    cell type compares, from the lowest treated dose, or from the vehicle when it
    sits on the axis, to the highest."""
    low = float(doses[1]) if axis.vehicle == "own_group" else 0.0
    high = float(doses[-1])
    ends = axis.positions(np.array([low, high]))
    grid = axis.doses(np.linspace(ends[0], ends[1], _CURVE_POINTS))
    # The ends exactly, which reading positions back as doses can round.
    grid[0], grid[-1] = low, high
    return grid


def _curve_doses(
    at: Any, axis: DoseAxis, doses: npt.NDArray[np.float64], group: str
) -> npt.NDArray[np.float64]:
    """The doses of a curve, checked to lie within the doses a cell type compares:
    the vehicle's 0, and the treated doses' range, from 0 when the vehicle sits on
    the axis."""
    values = checked_doses(np.atleast_1d(np.asarray(at)), "at")
    low, high = float(doses[1]), float(doses[-1])
    inside = values <= high * (1.0 + SAME_DOSE)
    if axis.vehicle == "own_group":
        inside &= (values == 0.0) | (values >= low * (1.0 - SAME_DOSE))
    if not inside.all():
        span = (
            f"0, the vehicle, and {low:g} to {high:g} {axis.unit}"
            if axis.vehicle == "own_group"
            else f"0 to {high:g} {axis.unit}"
        )
        raise ValueError(
            f"at holds {dose_text(np.unique(values[~inside]), axis.unit)}, outside the "
            f"doses that {group!r} compares, {span}; curve() does not extrapolate"
        )
    return values


def _model_curve_doses(
    at: Any, axis: DoseAxis, doses: npt.NDArray[np.float64], group: str
) -> npt.NDArray[np.float64]:
    """The doses of a model's curve, checked to lie from 0 to the highest dose the
    cell type compares: every model is fitted with the vehicle at dose 0, whether or
    not the vehicle sits on the axis."""
    values = checked_doses(np.atleast_1d(np.asarray(at)), "at")
    high = float(doses[-1])
    beyond = values > high * (1.0 + SAME_DOSE)
    if beyond.any():
        raise ValueError(
            f"at holds {dose_text(np.unique(values[beyond]), axis.unit)}, beyond the "
            f"doses that {group!r} compares, 0 to {high:g} {axis.unit}; curve() does "
            "not extrapolate"
        )
    return values


def gene_rows(
    genes: Any, features: Table, group: str, verb: str = "tested"
) -> npt.NDArray[np.intp]:
    """The rows of the genes asked for among those tested, or fitted with curves
    (``verb``), by feature id or, when the features have one, symbol, in the order
    given; for scores, the gene sets or sources by name."""
    column = _id_column(features)
    noun = _NOUNS[column]
    ids = features[column].tolist()
    if genes is None:
        return np.arange(len(ids))
    one, many = (
        ("feature id or symbol", "feature ids or symbols")
        if column == "feature_id"
        else (f"{noun}'s name", f"names of {noun}s")
    )
    named = [genes] if isinstance(genes, str) else genes
    if isinstance(named, Mapping) or not isinstance(named, Sequence | np.ndarray):
        raise TypeError(
            f"genes must be a {one}, or a list of them, or None for every {noun} "
            f"tested, got {type(genes).__name__}"
        )
    by_id = {feature: row for row, feature in enumerate(ids)}
    by_symbol: dict[Any, list[int]] = {}
    if "symbol" in features:
        for row, symbol in enumerate(features["symbol"].tolist()):
            by_symbol.setdefault(symbol, []).append(row)
    rows = []
    for gene in list(named):
        if not isinstance(gene, str):
            raise TypeError(
                f"genes must be {many} (str), got {type(gene).__name__} {gene!r}"
            )
        found = [by_id[gene]] if gene in by_id else by_symbol.get(gene, [])
        if len(found) > 1:
            raise ValueError(
                f"the symbol {gene!r} names {len(found)} genes {verb} in {group!r}, "
                f"{quoted([ids[row] for row in found])}; give their feature ids"
            )
        if not found:
            if column == "feature_id":
                kind = "feature id or symbol" if "symbol" in features else "feature id"
                hint = (
                    f": no gene {verb} there has this {kind}; it is not in the cube, or "
                    "did not pass the expression filter there"
                )
            else:
                hint = (
                    f"; the {noun}s {verb} there are {quoted(ids)}"
                    f"{close_matches(gene, ids)}"
                )
            raise KeyError(f"{noun} {gene!r} was not {verb} in {group!r}{hint}")
        rows.append(found[0])
    return np.array(rows, dtype=np.intp)


def _id_column(table: Table) -> str:
    """The column that names a table's rows: feature_id, gene_set or source."""
    return next(name for name in _NOUNS if name in table)


# Printouts.


def axis_text(axis: DoseAxis, basis: Mapping[str, Any] | None) -> str:
    """The axis and the spline's knots, in doses, for the printout and the records."""
    scale = "log10" if axis.scale == "log10" else "linear"
    vehicle = (
        "the vehicle in a group of its own"
        if axis.vehicle == "own_group"
        else "the vehicle on the axis"
        + (f" at an offset of {axis.offset:g}" if axis.offset is not None else "")
    )
    text = f"{axis.unit} ({axis.metric}) on a {scale} axis, {vehicle}"
    if basis is None:
        return text + "; no spline (one dose on the axis)"
    spline = NaturalSplineBasis(**basis)
    # A knot at the vehicle on the axis comes back as 0 up to rounding.
    knots = np.maximum(axis.doses(np.array(spline.knots, dtype=np.float64)), 0.0)
    bounds = np.maximum(
        axis.doses(np.array(spline.boundary_knots, dtype=np.float64)), 0.0
    )
    interior = (
        f"knots at {listing([f'{k:.3g}' for k in knots])} {axis.unit}, "
        if knots.size
        else ""
    )
    return (
        f"{text}; spline of {spline.df} column{'' if spline.df == 1 else 's'}, "
        f"{interior}boundary knots at {bounds[0]:.3g} and {bounds[1]:.3g} {axis.unit}"
    )


def gate_text(gate: Mapping[str, Any], scores: Mapping[str, Any] | None = None) -> str:
    """The gate in words, as printouts give it: its test, its adjustments for
    multiple testing and its level. ``scores`` is the result's record of its values
    of samples, None for a cube's genes."""
    if gate["fold_change"] is None:
        test = f"{gate['test']} test"
    else:
        test = f"TREAT beyond {gate['fold_change']:g}-fold at each dose"
    return f"{test}, {_gate_adjustment(gate, scores)}, at {100.0 * gate['fdr']:g}% FDR"


def _gate_adjustment(gate: Mapping[str, Any], scores: Mapping[str, Any] | None) -> str:
    """The gate's adjustments for multiple testing, in words: Benjamini-Hochberg over
    the genes or scores within each cell type, or over the cell types that are the
    rows of a composition."""
    rows = (
        "over the cell types" if tests_cell_types(scores) else "within each cell type"
    )
    within = f"Benjamini-Hochberg {rows}"
    if gate["fold_change"] is None:
        return within
    return f"Bonferroni over the cell type's doses, {within}"


def _left_out_text(left_out: Mapping[str, str]) -> str:
    """The cell types a composition left out, grouped by the reason, for printouts."""
    by_reason: dict[str, list[str]] = {}
    for name, reason in left_out.items():
        by_reason.setdefault(reason, []).append(name)
    return "; ".join(
        f"{quoted(names)}, {reason}" for reason, names in by_reason.items()
    )


def _slope_unit(axis: DoseAxis) -> str:
    """The unit of the linear trend's slope, for the printout: per unit of the axis's
    position."""
    if axis.scale == "linear":
        return f"per {axis.unit}"
    if axis.offset is None:
        return "per log10 unit of dose"
    return f"per log10 unit of dose plus {axis.offset:g} {axis.unit}"


# NTP's and ETAP's rule sets.

# The third word of each cell type's seed sequence for Williams' trend test, a stream
# of its own beside those of the multiple contrast tests (0 to 2) and of
# permutation_check (1000).
_WILLIAMS_STREAM = 2000
# The third word of the seed sequence from which each cell type's seed of the
# bootstrap of curves is drawn.
_BOOTSTRAP_STREAM = 3000
# The curves need a spare dose group for the smallest model, the line.
_CURVE_GROUPS = 3


def _rule_set_setting(
    rules: Any,
    models: Any,
    variance: Any,
    bmr: Any,
    flags: Any,
    selection: Any,
    averaging: Any,
    design: Any,
    scored: bool,
) -> RuleSet | None:
    """The rule set named, refused with the options it sets, with scores and with a
    design it does not fit."""
    reject_masked(rules, "rules")
    if rules is None:
        return None
    name = checked_choice(rules, "rules", RULE_SETS)
    if scored:
        raise ValueError(
            f"rules={name!r} reads each cell type's counts, as BMDExpress reads a "
            "platform's, and pathway scores and activities have none; run the rule "
            "set on the cube"
        )
    set_here = {
        "models": models is not None,
        "variance": variance != CONSTANT,
        "bmr": bmr is not None,
        "flags": flags is not None,
        "selection": selection is not None,
        "averaging": averaging is not None,
    }
    given = [option for option, present in set_here.items() if present]
    if given:
        raise ValueError(
            f"rules={name!r} sets the curves (the 'bmdexpress' models under constant "
            "variance), the BMR, the model choice and the checks of each benchmark "
            f"dose as its document does, so {quoted(given)} cannot be given with it; "
            "leave them out"
        )
    if isinstance(design, Design) and (design.terms or design.random):
        others = [*design.terms, *(str(effect) for effect in design.random)]
        raise ValueError(
            f"rules={name!r} fits dose alone to independent animals, as BMDExpress "
            f"does, and the design has other terms, {quoted(others)}; analyse each "
            "data set apart, such as one sex at a time, with Design(samples, '~ 1')"
        )
    return BY_NAME[name]


def _cell_type_rule_set(
    cube: Cube,
    report: DoseDesignReport,
    fit: "_CellTypeFit",
    rule_set: RuleSet,
    seed: int,
    n_threads: Any,
) -> tuple[
    Table | None,
    tuple[Table, DoseCurveFits, BenchmarkDoses] | None,
    dict[str, Any],
]:
    """A cell type's rule set: its table of genes; the genes that pass its prefilter
    with their curves and benchmark doses, None without such genes; and its record,
    whose counts are None for the steps that did not run."""
    record: dict[str, Any] = {
        "status": "",
        "n_samples": 0,
        "doses": [],
        "dose_levels_left_out": [],
        "n_genes": 0,
        "n_genes_passing_anova": None,
        "n_genes_passing_williams": None,
        "n_genes_passing_prefilter": None,
        "n_genes_with_a_model": None,
        "n_genes_accepted": None,
        "seed": None,
    }
    if fit.status != INFERENTIAL or fit.result is None:
        record["status"] = f"not analysed: the cell type was {fit.status}: {fit.reason}"
        return None, None, record
    samples = report.samples.filter(group_id=fit.group)
    ids, doses, counts = used_samples(cube, samples, fit.group)
    if rule_set.name == ETAP_2024:
        keep, short = etap_dose_levels(doses)
        ids, doses, counts = (
            [i for i, k in zip(ids, keep) if k],
            doses[keep],
            counts[keep],
        )
        record["dose_levels_left_out"] = short.tolist()
        vehicle = int(np.count_nonzero(doses == 0.0))
        if vehicle < ETAP_VEHICLE_SAMPLES:
            record["status"] = (
                f"not modelled: {vehicle} passing vehicle sample"
                f"{'' if vehicle == 1 else 's'}, ETAP needs {ETAP_VEHICLE_SAMPLES}"
            )
            return None, None, record
    levels = np.unique(doses)
    if levels.size < _CURVE_GROUPS:
        record["status"] = (
            f"not modelled: {levels.size} dose group{'' if levels.size == 1 else 's'}, "
            f"and the curves need {_CURVE_GROUPS}"
        )
        return None, None, record
    labels = np.searchsorted(levels, doses)
    record |= {"n_samples": int(doses.size), "doses": levels.tolist()}
    kept = genes_kept_by_etap(counts)
    genes = cube.features.take(np.flatnonzero(kept))
    record["n_genes"] = int(kept.sum())
    if not kept.any():
        record["status"] = (
            f"not analysed: no gene has a mean count of at least {MEAN_COUNT:g}"
        )
        return _rule_table(genes, rule_set, {}), None, record
    empty = [i for i, total in zip(ids, counts[:, kept].sum(axis=1)) if total == 0]
    if empty:
        one = len(empty) == 1
        record["status"] = (
            f"not analysed: {'sample' if one else 'samples'} {listing(empty)} "
            f"{'has' if one else 'have'} no counts in the {record['n_genes']:,} genes "
            f"with a mean count of at least {MEAN_COUNT:g}; leave "
            f"{'it' if one else 'them'} out, as ETAP's checks of sample quality would, "
            "with min_counts"
        )
        return None, None, record
    values = log2_cpm_by_etap(counts[:, kept])
    _, anova_p, adjusted = anova_premodelling_test(values, labels, levels.size)
    steps: dict[str, np.ndarray] = {
        "anova_p_value": anova_p,
        "anova_adjusted_p_value": adjusted,
    }
    passing = passes_anova_premodelling_test(adjusted)
    record["n_genes_passing_anova"] = int(passing.sum())
    if not passing.any():
        record["status"] = "inactive: no gene passes the ANOVA pre-modelling test"
        return _rule_table(genes, rule_set, steps), None, record
    generator = np.random.default_rng(
        [seed, zlib.crc32(fit.group.encode("utf-8")), _WILLIAMS_STREAM]
    )
    trend = williams_trend_test(
        doses, values, n_permutations=N_PERMUTATIONS, rng=generator, n_threads=n_threads
    )
    changes = largest_log2_fold_changes(values, labels, levels.size)
    prefiltered = passes_prefilter(trend.p_value, changes)
    steps |= {
        "williams_trend_p_value": trend.p_value,
        "direction": trend.direction,
        "max_log2_fold_change": changes,
        "passes_prefilter": prefiltered,
    }
    record |= {
        "status": "analysed",
        "seed": trend.seed,
        "n_genes_passing_williams": int(np.count_nonzero(trend.p_value < WILLIAMS_P)),
        "n_genes_passing_prefilter": int(prefiltered.sum()),
        "n_genes_with_a_model": 0,
        "n_genes_accepted": 0,
    }
    if not prefiltered.any():
        return _rule_table(genes, rule_set, steps), None, record
    chosen_genes = np.flatnonzero(prefiltered)
    picked = genes.take(chosen_genes)
    curves = fit_dose_curves(
        doses, values[:, chosen_genes], models=MODELS, n_threads=n_threads
    )
    found = replace(
        benchmark_doses(
            curves,
            BenchmarkResponse.sd(rule_set.bmr_sd),
            model=rule_set.name,
            n_threads=n_threads,
        ),
        feature_ids=read_only(np.asarray(picked["feature_id"].tolist(), dtype=object)),
    )
    accepted = found.accepted(rule_set.name)[0]
    modelled = {
        "model": found.gene_models,
        "model_choice": found.model_choice,
        "fit_p_value": found.fit_p_value,
        "bmd": found.bmd[0],
        "bmdl": found.bmdl[0],
        "bmdu": found.bmdu[0],
        "bmd_status": found.status[0],
        "failed_checks": np.array(
            found.table(flags=rule_set.name)[f"flags_{rule_set.name}"][
                : chosen_genes.size
            ].tolist(),
            dtype=object,
        ),
        "accepted": accepted,
    }
    if rule_set.name == ETAP_2024:
        # ETAP's wording of its BMR, a multiple of the vehicle replicates' SD, read
        # on each gene's chosen model, without bounds.
        modelled["bmd_vehicle_sd"] = _bmds_at_changes(
            curves, found.gene_models, rule_set.bmr_sd * curves.within_group_sd[:, 0]
        )
    for name, column in modelled.items():
        full = np.full(len(genes), _RULE_COLUMN_EMPTY[name], dtype=column.dtype)
        full[chosen_genes] = column
        steps[name] = full
    record |= {
        "n_genes_with_a_model": int(np.count_nonzero(found.gene_models != "")),
        "n_genes_accepted": int(np.count_nonzero(accepted)),
    }
    names = [name for name in ("feature_id", "symbol") if name in picked]
    return (
        _rule_table(genes, rule_set, steps),
        (picked.select(names), curves, found),
        record,
    )


# The rule table's columns of the steps, in order, each with its value for a gene the
# step did not reach.
_RULE_COLUMN_EMPTY: dict[str, Any] = {
    "anova_p_value": np.nan,
    "anova_adjusted_p_value": np.nan,
    "williams_trend_p_value": np.nan,
    "direction": "",
    "max_log2_fold_change": np.nan,
    "passes_prefilter": False,
    "model": "",
    "model_choice": "",
    "fit_p_value": np.nan,
    "bmd": np.nan,
    "bmdl": np.nan,
    "bmdu": np.nan,
    "bmd_status": "",
    "bmd_vehicle_sd": np.nan,
    "failed_checks": "",
    "accepted": False,
}


def _rule_table(
    genes: Table, rule_set: RuleSet, steps: Mapping[str, np.ndarray]
) -> Table:
    """The rule table of a cell type's genes: their ids and symbols, then each step's
    column, from ``steps`` where the step ran and empty where it did not; ETAP's has
    ``bmd_vehicle_sd``."""
    columns: dict[str, Any] = {
        name: genes[name] for name in ("feature_id", "symbol") if name in genes
    }
    for name, empty in _RULE_COLUMN_EMPTY.items():
        if name == "bmd_vehicle_sd" and rule_set.name != ETAP_2024:
            continue
        found = steps.get(name)
        if isinstance(empty, str):
            texts = [empty] * len(genes) if found is None else found.tolist()
            columns[name] = text_column(texts)
        else:
            columns[name] = np.full(len(genes), empty) if found is None else found
    return Table(columns)


def _rule_set_summary(
    fits: list["_CellTypeFit"], records: Mapping[str, Mapping[str, Any]]
) -> dict[str, np.ndarray]:
    """The summary's columns of the rule set, one row per cell type checked, the
    counts NaN where their step did not run."""
    entries = [records[fit.group] for fit in fits]

    def counts(key: str) -> FloatArray:
        return np.array(
            [np.nan if entry[key] is None else entry[key] for entry in entries],
            dtype=np.float64,
        )

    return {
        "rule_set_status": text_column([entry["status"] for entry in entries]),
        "n_genes_passing_anova": counts("n_genes_passing_anova"),
        "n_genes_passing_prefilter": counts("n_genes_passing_prefilter"),
        "n_genes_accepted": counts("n_genes_accepted"),
    }


def _unmet_minimums(report: DoseDesignReport, group: str) -> list[tuple[str, str]]:
    """ETAP's design minimums that a cell type, or the study, does not meet: each
    minimum's name and what was observed."""
    minimums = report.minimums
    assert minimums is not None  # checked with the rule set
    return [
        (str(minimums["minimum"][i]), str(minimums["observed"][i]))
        for i, (where, met) in enumerate(
            zip(minimums["group_id"].tolist(), minimums["met"].tolist(), strict=True)
        )
        if (where is None or where == group) and not met
    ]


def _rule_outcomes(
    record: Mapping[str, Any], report: DoseDesignReport, group: str, name: str
) -> dict[str, str]:
    """What each step of a rule set found in a cell type, by setting."""
    found: dict[str, str] = {}
    if name == ETAP_2024:
        unmet = _unmet_minimums(report, group)
        status = report.rules_status(group)
        found["design minimums"] = (
            f"{status}: " + "; ".join(f"{m} ({observed})" for m, observed in unmet)
            if unmet
            else status
        )
    left_out = record["dose_levels_left_out"]
    left_out_text = (
        f"dose levels left out: {listing([f'{d:g}' for d in left_out])}"
        if left_out
        else ""
    )
    if not record["n_samples"]:
        found["data set"] = "; ".join(t for t in (record["status"], left_out_text) if t)
        return found
    found["data set"] = "; ".join(
        t
        for t in (
            f"{record['n_samples']} samples in {len(record['doses'])} dose groups",
            left_out_text,
        )
        if t
    )
    found["values"] = f"{record['n_genes']:,} genes"
    anova = record["n_genes_passing_anova"]
    found["ANOVA pre-modelling test"] = (
        f"passed: {anova:,} gene{'' if anova == 1 else 's'} at FDR < {ANOVA_FDR:g}"
        if anova
        else record["status"]
    )
    if record["status"] != "analysed":
        return found
    prefiltered = record["n_genes_passing_prefilter"]
    found["Williams' trend test"] = (
        f"{record['n_genes_passing_williams']:,} genes at p < {WILLIAMS_P:g}"
    )
    found["fold change"] = f"{prefiltered:,} genes pass both"
    found["model choice"] = (
        f"{record['n_genes_with_a_model']:,} of {prefiltered:,} genes have a model"
    )
    found["acceptance"] = f"{record['n_genes_accepted']:,} of {prefiltered:,} accepted"
    return found
