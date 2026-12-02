"""Differential expression between samples, one group (cell type) of a cube at a time.

:func:`~cytepool.limma_voom` and :func:`~cytepool.limma_trend` run limma-voom (Law et
al. 2014) and limma-trend, the limma workflows for RNA-seq counts (Ritchie et al.
2015), on the pseudobulk counts of each group of a cube, and
:func:`~cytepool.dream_voom` runs variancePartition's dream (Hoffman and Roussos 2021),
which adds random effects to limma-voom's models, for designs such as several samples
of each donor. Each tests the named contrasts of a :class:`~cytepool.Design`, and any
sets of them at once by moderated F-tests (``f_tests``), and returns a
:class:`~cytepool.DifferentialExpressionResult`: for every group and contrast or
F-test, a table of the tested features with ``topTable``'s statistics, together
with a summary, the samples of every fit and a provenance record. The functions list
their steps;
https://docs.nygen.io/CytePool/statistics/limma-voom explains limma-voom and
limma-trend, and https://docs.nygen.io/CytePool/statistics/mixed-models#dream explains
dream.

Samples:
    The design's sample table must have a ``sample_id`` column. Its samples are matched
    to the cube's by ``sample_id``, never by position, and they may be a subset of the
    cube's samples; the order of the design's rows does not matter, as every group is
    fitted with its samples in the cube's order. In each group, a sample is left out
    of the fit when it has fewer than ``min_cells`` cells (when the cube records cell
    numbers), no counts, or fewer than ``min_counts`` counts in all (its total over
    every feature of the cube), and the result records why; a sample with exactly
    ``min_cells`` cells or ``min_counts`` counts is kept, as decoupler's
    ``filter_samples`` keeps it.

The design of a group:
    The design matrix of a group is the rows of the full design matrix for the
    samples left in it, so every column keeps its meaning: factor levels, reference
    levels and covariate values are those of the full design. Where those rows are
    rank deficient, as when every sample of one donor is left out, the group is
    fitted on the columns that R's ``qr()`` keeps, as limma's ``lmFit`` does, and a
    contrast is tested when the group's samples can estimate it (Searle 1971), which
    :meth:`Design.check <cytepool.Design.check>` decides by the same rule; a contrast
    that is not estimable is reported, with the relations it violates, and not
    computed. https://docs.nygen.io/CytePool/statistics/linear-models#estimable-contrasts
    explains the rule.

Groups that are not fitted:
    A group is not fitted, and its status in the summary says why, when no sample is
    left, the design leaves no residual degrees of freedom, no contrast is estimable,
    for dream the random effects cannot be estimated from the group's samples, no
    feature passes the expression filter (or, for voom, fewer than two), a sample has
    no counts in the features that pass, or voom, the sample quality weights or the
    moderation fail on its data. A run never stops for one group.

Sample weights:
    Both kinds are off by default, and only one of them may be given
    (https://docs.nygen.io/CytePool/statistics/limma-voom#limma-voom-defaults says
    why). The sample table and the record of each fitted group hold the weights of
    its fit.

    - ``quality_weights``: sample quality weights (Ritchie et al. 2006; Liu et al.
      2015). limma-voom runs limma's ``voomWithQualityWeights``
      (:func:`~cytepool.stats.voom.voom_with_quality_weights`), gene by gene by
      default, as limma does; it records the final weights, as
      ``voomWithQualityWeights`` estimates them twice and its first estimate only
      weights the fit of voom's second trend. limma-trend estimates them from the log2
      counts per million as limma's ``arrayWeights`` does
      (:func:`~cytepool.stats.sample_weights.sample_quality_weights`), by REML by
      default, the method that ``arrayWeights`` chooses for such data, and passes
      them to ``lmFit`` as sample weights. Where the weights cannot be estimated, as
      with fewer than two residual degrees of freedom, they are one, as limma's are,
      with a warning that names the group and that its record keeps; where the
      estimate fails, as when a sample carries no information about its variance and
      ``prior_n`` is 0, the group is not fitted.
    - ``prior_weights="n_cells"``: each sample's number of cells in the group, as
      prior weights, as dreamlet weights its fits (Hoffman et al. 2026). limma-voom
      passes them to ``voom`` as ``weights``: they weight the least-squares fits from
      which voom's trend is estimated, and the precision weights are the trend's times
      them, as edgeR's ``voomLmFit(prior.weights = ...)`` forms them. limma-trend
      passes them to ``lmFit`` as sample weights. Only their ratios within a group
      matter: weights that are all ten times larger give the same results.

P-values adjusted across groups:
    ``adjusted_p_value`` adjusts the p-values of one group and contrast, as limma's
    ``topTable`` does. With ``adjust_across_groups``, the column
    ``adjusted_p_value_across_groups`` adjusts each contrast's p-values by
    Benjamini-Hochberg over every test of that contrast in the analysis: every
    feature tested in every group that was fitted and can estimate the contrast,
    stacked into one family. Each contrast, and each F-test, is a family of its own,
    and groups left out of ``groups`` are not in it.

Differences from limma:
    https://docs.nygen.io/CytePool/statistics/linear-models#estimable-contrasts says
    what limma's ``contrasts.fit`` does with a group whose design lost rank, and
    https://docs.nygen.io/CytePool/statistics/linear-models#contrasts why the standard
    errors of contrasts are exact by default (``contrast_standard_errors``), which
    makes the F-tests of limma-voom exact too
    (https://docs.nygen.io/CytePool/statistics/empirical-bayes#moderated-f-statistics);
    ``validation/differential_expression.py`` reports each difference.

Memory:
    One group is in memory at a time: its counts layer, read from the cube when the
    group is fitted, and the fit of its features. A cube opened with
    :func:`~cytepool.read_cube` therefore stays on disk except for the group
    being fitted. Results hold one table per group and contrast, and a record that
    identifies the cube by its fingerprint, which costs no read for a cube file
    ("Provenance" in :func:`~cytepool.limma_voom`).

References:
    Law CW, Chen Y, Shi W, Smyth GK (2014). voom: precision weights unlock linear model
    analysis tools for RNA-seq read counts. Genome Biology 15, R29.
    doi:10.1186/gb-2014-15-2-r29

    Ritchie ME, Phipson B, Wu D, Hu Y, Law CW, Shi W, Smyth GK (2015). limma powers
    differential expression analyses for RNA-sequencing and microarray studies. Nucleic
    Acids Research 43, e47. doi:10.1093/nar/gkv007

    Chen Y, Lun ATL, Smyth GK (2016). From reads to genes to pathways: differential
    expression analysis of RNA-Seq experiments using Rsubread and the edgeR
    quasi-likelihood pipeline. F1000Research 5, 1438. doi:10.12688/f1000research.8987.2

    Phipson B, Lee S, Majewski IJ, Alexander WS, Smyth GK (2016). Robust hyperparameter
    estimation protects against hypervariable genes and improves power to detect
    differential expression. Annals of Applied Statistics 10, 946-963.
    doi:10.1214/16-AOAS920

    Searle SR (1971). Linear Models. Wiley, New York.

    Ritchie ME, Diyagama D, Neilson J, van Laar R, Dobrovic A, Holloway A, Smyth GK
    (2006). Empirical array quality weights in the analysis of microarray data. BMC
    Bioinformatics 7, 261. doi:10.1186/1471-2105-7-261

    Liu R, Holik AZ, Su S, Jansz N, Chen K, Leong HS, Blewitt ME, Asselin-Labat ML,
    Smyth GK, Ritchie ME (2015). Why weight? Modelling sample and observational level
    variability improves power in RNA-seq analyses. Nucleic Acids Research 43, e97.
    doi:10.1093/nar/gkv412

    Hoffman GE, Lee D, Bendl J, Prashant NM, Hong A, Casey C, Alvia M, Shao Z,
    Argyriou S, Therrien K, Venkatesh S, Voloudakis G, Haroutunian V, Fullard JF,
    Roussos P (2026). Efficient differential expression analysis of large-scale
    single-cell transcriptomics data using Dreamlet. Nature Communications 17, 9597.
    doi:10.1038/s41467-026-75680-8

    Hoffman GE, Roussos P (2021). Dream: powerful differential expression analysis for
    repeated measures designs. Bioinformatics 37, 192-201.
    doi:10.1093/bioinformatics/btaa687

    Smyth GK (2004). Linear models and empirical Bayes methods for assessing
    differential expression in microarray experiments. Statistical Applications in
    Genetics and Molecular Biology 3, article 3. doi:10.2202/1544-6115.1027

    Robinson MD, Oshlack A (2010). A scaling normalization method for differential
    expression analysis of RNA-seq data. Genome Biology 11, R25.
    doi:10.1186/gb-2010-11-3-r25

    Benjamini Y, Hochberg Y (1995). Controlling the false discovery rate: a practical
    and powerful approach to multiple testing. Journal of the Royal Statistical
    Society B 57, 289-300. doi:10.1111/j.2517-6161.1995.tb02031.x

    Satterthwaite FE (1946). An approximate distribution of estimates of variance
    components. Biometrics Bulletin 2, 110-114. doi:10.2307/3002019

    Kenward MG, Roger JH (1997). Small sample inference for fixed effects from
    restricted maximum likelihood. Biometrics 53, 983-997. doi:10.2307/2533558
"""

import inspect
import json
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, cast

import numpy as np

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
from ._group_fits import (
    COUNTS_LAYER,
    FITTED,
    GroupInputs,
    GroupRecord,
    check_sample_groups,
    filter_setting,
    group_positions,
    min_cells_setting,
    min_counts_setting,
    normalization_setting,
    prepare_group,
    prior_weight_setting,
    sample_table,
    span_setting,
    threads_setting,
)
from ._jit import thread_limit
from ._summation import observed_means
from ._masked_arrays import read_only, reject_masked
from ._messages import PACKAGE_DIRECTORY, fitted_lines, listing, quoted
from ._options import (
    checked_choice,
    checked_flag,
    non_negative_number,
    positive_finite_number,
    positive_integer,
    real_number,
)
from .cube import Cube
from .design import Contrasts, Design, make_contrasts
from .design._design_matrices import is_random_intercept, refuse_random_effects
from .normalization import log2_cpm
from .stats._fixed_effect_inference import (
    InferenceParts,
    chosen_parts,
    contrast_tests,
    kenward_roger_parts,
    satterthwaite_parts,
)
from .stats._mean_variance_trend import scaled_prior_weights, trend_span, voom_inputs
from .stats._mixed_model_designs import random_intercepts
from .stats._moderation import moderated_f_tests, standardized_f_statistics
from .stats.dream import _dream_weights, _moderated_tests
from .stats.empirical_bayes import ModeratedFit, moderated_statistics
from .stats._swept_least_squares import SweptFit, group_covariance, swept_fit
from .stats.linear_models import LinearModelFit, contrasts_fit, fit_linear_model
from .stats.mixed_models import FixedEffectTests, MixedModelFit
from .stats.mixed_models import _fit as _fit_mixed_model
from .stats.multiple_testing import adjust_p_values
from .stats.sample_weights import (
    _estimate,
    _SingularInformation,
    _variance_model,
    _weights_of,
)
from .stats.voom import VoomResult, _quality_weighted_voom, voom
from .table import Table

__all__ = [
    "DifferentialExpressionResult",
    "GroupFit",
    "dream_voom",
    "limma_trend",
    "limma_voom",
]

_ACROSS_GROUPS = "adjusted_p_value_across_groups"
# The settings of sample quality weights: limma's defaults (arrayWeights and
# voomWithQualityWeights), and the method by default. voomWithQualityWeights
# estimates the weights gene by gene; arrayWeights' "auto" chooses REML for values
# without prior weights or missing values, such as the log2 CPM of limma-trend.
_QUALITY_DEFAULTS = {"prior_n": 10.0, "max_iterations": 50, "tolerance": 1e-5}
_QUALITY_METHODS = {"limma_voom": "gene_by_gene", "limma_trend": "reml"}
# limma's defaults that the workflow keeps, recorded in the provenance.
_FIXED_SETTINGS = {
    "proportion": 0.01,
    "stdev_coef_lim": [0.1, 4.0],
    "winsor_tail_p": [0.05, 0.1],
    "p_value_adjustment": "BH",
}
# dream's fits, recorded in the provenance: maximum likelihood for the weights, as
# variancePartition's voomWithDreamWeights fits, and REML for the tests (dream's REML =
# TRUE).
_DREAM_SETTINGS = {"weights_fit": "ml", "fit": "reml"}
_DF_METHODS = ("adaptive", "satterthwaite", "kenward_roger")
# dream's ddf = "adaptive" uses Kenward-Roger's method for fewer samples than this.
# variancePartition 1.36.2 documents "<= 20 samples", but gives Kenward-Roger's
# degrees of freedom for 19 samples and Satterthwaite's for 20 (found by probing).
_KENWARD_ROGER_SAMPLES = 20
# dream tests a feature by Satterthwaite's method when Kenward-Roger's adjusted
# covariance matrix of the coefficients is not positive definite or has a condition
# number above this (variancePartition's NEWS for 1.31.16; the bound found by probing).
_CONDITION_LIMIT = 1e6
_METHODS = ("limma_voom", "limma_trend", "dream_voom")
# The settings that the provenance records besides those of the call.
_RECORDED_ONLY = (*_FIXED_SETTINGS, *_DREAM_SETTINGS)


@dataclass(frozen=True, eq=False, repr=False)
class GroupFit:
    """The fit of one group of a differential-expression result.

    :meth:`DifferentialExpressionResult.fit` computes it again from the cube and
    design the result keeps, with the settings it records: the values, weights and
    moderated statistics from which the group's tables come, which figures such as
    :func:`~cytepool.plotting.plot_mean_variance` and
    :func:`~cytepool.plotting.plot_residual_variances` draw. Rows of the arrays are
    the samples fitted, in the order of ``samples``, and columns the features
    tested, in the order of ``features``. The arrays are read-only.

    Attributes:
        group: The group's id.
        samples: The samples fitted, in the order of the fit: the rows of the
            design's sample table, with ``n_cells`` (when the cube records cell
            numbers), ``library_size`` (over the features tested), ``norm_factor``,
            and ``prior_weight`` or ``quality_weight`` when the fit used them.
            These columns take the place of design columns of the same names.
        features: The features tested, the rows of the cube's feature table.
        log2_cpm: ``(n_samples, n_features)`` the values fitted: voom's log2 counts
            per million (limma-voom and dream), or those of limma-trend, with its
            prior count.
        weights: voom's precision weights, ``(n_samples, n_features)``; for
            limma-trend, the sample weights of the fit, ``(n_samples,)``, or None
            without them.
        voom: The :class:`~cytepool.stats.voom.VoomResult` of limma-voom and dream,
            with the mean-variance trend; None for limma-trend.
        moderated: The moderated tests of the group's estimable contrasts: a
            :class:`~cytepool.stats.empirical_bayes.ModeratedFit` for limma, whose
            ``fit`` holds the linear model after ``contrasts_fit``, or a
            :class:`~cytepool.stats.dream.ModeratedFixedEffectTests` for dream.
    """

    group: str
    samples: Table
    features: Table
    log2_cpm: np.ndarray
    weights: np.ndarray | None
    voom: VoomResult | None
    moderated: Any

    def __repr__(self) -> str:
        n_samples, n_features = np.shape(self.log2_cpm)
        return (
            f"GroupFit(group={self.group!r}, n_samples={n_samples}, "
            f"n_features={n_features})"
        )


class DifferentialExpressionResult:
    """Differential expression of every group of a cube, from limma or dream.

    Tables hold, for every group and estimable contrast, one row per tested feature,
    in the cube's feature order (``topTable(sort.by = "none")``):

    - ``feature_id`` and, when the cube's feature table has one, ``symbol``;
    - ``log2_fold_change``: the contrast's estimate (limma's ``logFC``);
    - ``standard_error``: its moderated standard error, the contrast's unscaled
      standard deviation times the feature's posterior standard deviation (limma's
      ``stdev.unscaled * sqrt(s2.post)``), so that ``t`` is
      ``log2_fold_change / standard_error``; it is what a meta-analysis of studies
      reads (:func:`~cytepool.meta_analysis`);
    - ``average_log2_cpm``: the mean log2 count per million over the group's samples
      (``AveExpr``);
    - ``t`` and ``p_value``: the moderated t-statistic and its two-sided p-value;
    - ``adjusted_p_value``: Benjamini-Hochberg over the group's tested features
      (``adj.P.Val``);
    - ``adjusted_p_value_across_groups``, with ``adjust_across_groups`` only:
      Benjamini-Hochberg over the tested features of every group that tests the
      contrast;
    - ``log_odds``: the log-odds that the feature is differentially expressed
      (limma's B-statistic, ``B``).

    Tables from :func:`dream_voom` also give ``df``, the degrees of freedom of each
    test (Satterthwaite's or Kenward-Roger's plus the prior's, ``df.total``),
    after ``t``, and ``z_statistic``, the z-statistic with the test's p-value
    (``topTable``'s ``z.std``), after ``log_odds``; a feature whose mixed model has
    no minimum has NaN statistics.

    An F-test (``f_tests``) tests several contrasts at once. Its table, keyed by
    (group id, F-test name), has the same columns in all three methods, one row per
    tested feature in the cube's feature order:

    - ``feature_id`` and, when the cube's feature table has one, ``symbol``;
    - ``log2_fold_change_<contrast>`` for each of its contrasts, in the order given,
      as in the contrasts' own tables; for the columns of a spline these are the
      coefficients of the columns, which mean nothing one by one and change with
      the basis;
    - ``average_log2_cpm``;
    - ``f_statistic``: the moderated F-statistic (``topTable``'s ``F``);
    - ``df``: its denominator degrees of freedom; the numerator degrees of freedom,
      the number of linearly independent contrasts, are in the group's entry of
      ``provenance["groups"]`` (``f_test_df1``, by F-test name);
    - ``p_value``, ``adjusted_p_value`` (Benjamini-Hochberg over the group's tested
      features) and, with ``adjust_across_groups``,
      ``adjusted_p_value_across_groups``;
    - ``standardized_f_statistic``: the F-statistic on infinite denominator degrees
      of freedom with the same p-value (variancePartition's ``F.std``), so that
      F-tests on different degrees of freedom compare.

    The summary has one row per group: ``group_id``; ``status``, ``"fitted"`` or why
    the group was not fitted (``"no_samples"``, ``"no_residual_df"``,
    ``"no_estimable_contrast"``, ``"random_effects_not_estimable"``,
    ``"no_features"``, ``"too_few_features"``, ``"empty_library"`` or
    ``"failed"``); ``reason``, the explanation (empty when fitted);
    ``n_samples_used`` and ``n_samples_left_out``; ``n_features_tested``;
    ``df_residual``, for dream the median over the features of their approximate
    residual degrees of freedom (in a group not fitted, the residual degrees of
    freedom of the fixed effects, as for limma); ``df_prior``, the prior degrees of
    freedom (their median over features with robust moderation, where each feature
    has its own); for dream, ``df_method``, the degrees of freedom of the group's
    tests (``"satterthwaite"`` or ``"kenward_roger"``; empty where the group was not
    fitted); and ``not_estimable``, the contrasts (and F-tests) the group's samples
    cannot estimate, separated by ``", "``. Numbers are NaN, or 0, where a group was
    not fitted that far.

    The sample table has one row per group and design sample, in the cube's sample
    order: ``group_id``, ``sample_id``, ``n_cells`` (when the cube records cell
    numbers), ``used`` (in the group's design), ``reason`` (why a sample was left out;
    empty when used), and the ``library_size`` (over the tested features) and
    ``norm_factor`` that entered the fit; with ``prior_weights``, the
    ``prior_weight`` of each sample, and with ``quality_weights``, its
    ``quality_weight``. Numbers that did not enter a fit are NaN: those of samples
    left out, and of groups not fitted.

    Built by :func:`limma_voom`, :func:`limma_trend` and :func:`dream_voom`, from the
    contrasts, tables and record they computed, and the cube and design they
    analysed, which the result keeps (``cube`` and ``design``, the objects given, not
    copies) so that :meth:`fit` can compute a group's fit again. A pickled result
    carries them: a cube read from a cube file refers to its file, and a cube in
    memory carries its arrays. Immutable.

    Raises:
        TypeError: If ``method`` is not a string, ``contrasts`` not a ``Contrasts``,
            ``summary`` or ``samples`` not a ``Table``, ``tables`` not a mapping of
            (group id, contrast name) to ``Table``, ``provenance`` not a mapping
            that JSON can write, ``cube`` not a Cube or ``design`` not a Design.
        ValueError: If ``method`` is not ``"limma_voom"``, ``"limma_trend"`` or
            ``"dream_voom"``, ``provenance`` holds a NaN or an infinity, or only one
            of ``cube`` and ``design`` is given.
    """

    __slots__ = (
        "_method",
        "_contrasts",
        "_summary",
        "_samples",
        "_tables",
        "_record",
        "_cube",
        "_design",
        "_last_fit",
    )

    _method: str
    _contrasts: Contrasts
    _summary: Table
    _samples: Table
    _tables: Mapping[tuple[str, str], Table]
    _record: str
    _cube: Cube | None
    _design: Design | None
    _last_fit: GroupFit | None  # the group fitted last by fit(), kept

    def __init__(
        self,
        method: str,
        contrasts: Contrasts,
        summary: Table,
        samples: Table,
        tables: Mapping[tuple[str, str], Table],
        provenance: Mapping[str, Any],
        *,
        cube: Cube | None = None,
        design: Design | None = None,
    ) -> None:
        if not isinstance(method, str):
            raise TypeError(f"method must be a string, got {type(method).__name__}")
        if method not in _METHODS:
            raise ValueError(
                "method must be 'limma_voom', 'limma_trend' or 'dream_voom', got "
                f"{method!r}"
            )
        if not isinstance(contrasts, Contrasts):
            raise TypeError(
                f"contrasts must be a Contrasts, got {type(contrasts).__name__}"
            )
        for name, table in (("summary", summary), ("samples", samples)):
            if not isinstance(table, Table):
                raise TypeError(f"{name} must be a Table, got {type(table).__name__}")
        if not isinstance(tables, Mapping):
            raise TypeError(
                f"tables must be a mapping of (group id, contrast name) to Table, got "
                f"{type(tables).__name__}"
            )
        for key, table in tables.items():
            pair = isinstance(key, tuple) and len(key) == 2
            if not (pair and all(isinstance(part, str) for part in key)):
                raise TypeError(
                    "tables must be keyed by (group id, contrast name), got the key "
                    f"{key!r}"
                )
            if not isinstance(table, Table):
                raise TypeError(
                    f"tables[{key!r}] must be a Table, got {type(table).__name__}"
                )
        if not isinstance(provenance, Mapping):
            raise TypeError(
                f"provenance must be a mapping, got {type(provenance).__name__}"
            )
        if cube is not None and not isinstance(cube, Cube):
            raise TypeError(f"cube must be a Cube or None, got {type(cube).__name__}")
        if design is not None and not isinstance(design, Design):
            raise TypeError(
                f"design must be a Design or None, got {type(design).__name__}"
            )
        if (cube is None) != (design is None):
            raise ValueError(
                "give both the cube and the design that the result analysed, or "
                "neither: fit() needs both to compute a group's fit again"
            )
        state = {
            "_method": method,
            "_contrasts": contrasts,
            "_summary": summary,
            "_samples": samples,
            "_tables": MappingProxyType(dict(tables)),
            # JSON holds no arrays: json.dumps raises TypeError for one.
            "_record": json.dumps(provenance, allow_nan=False),
            "_cube": cube,
            "_design": design,
            "_last_fit": None,
        }
        for name, value in state.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("DifferentialExpressionResult is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("DifferentialExpressionResult is immutable")

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (
            _restore_result,
            (
                self._method,
                self._contrasts,
                self._summary,
                self._samples,
                dict(self._tables),
                json.loads(self._record),
                self._cube,
                self._design,
            ),
        )

    @property
    def cube(self) -> Cube | None:
        """The cube analysed, as given to the analysis; None for a result built
        without it."""
        return self._cube

    @property
    def design(self) -> Design | None:
        """The design analysed, as given to the analysis; None for a result built
        without it."""
        return self._design

    @property
    def method(self) -> str:
        """``"limma_voom"``, ``"limma_trend"`` or ``"dream_voom"``."""
        return self._method

    @property
    def groups(self) -> tuple[str, ...]:
        """The ids of the groups analysed, in order."""
        return tuple(self._summary["group_id"].tolist())

    @property
    def contrasts(self) -> Contrasts:
        """The contrasts tested, over the columns of the full design."""
        return self._contrasts

    @property
    def summary(self) -> Table:
        """The status, samples, features and degrees of freedom of every group."""
        return self._summary

    @property
    def samples(self) -> Table:
        """Every design sample of every group, used in its fit or left out, and why."""
        return self._samples

    @property
    def tables(self) -> Mapping[tuple[str, str], Table]:
        """The table of every group and contrast, or F-test, that was tested, by
        (group, contrast) or (group, F-test)."""
        return self._tables

    @property
    def f_tests(self) -> dict[str, tuple[str, ...]]:
        """The F-tests, each with the contrasts it tests at once, as a new dict;
        empty without F-tests."""
        tests = json.loads(self._record)["settings"].get("f_tests") or {}
        return {name: tuple(members) for name, members in tests.items()}

    @property
    def settings(self) -> dict[str, Any]:
        """The settings of the analysis, as a new dict (also in the provenance)."""
        settings: dict[str, Any] = json.loads(self._record)["settings"]
        return settings

    @property
    def provenance(self) -> dict[str, Any]:
        """A JSON-serialisable record of what produced every number, as a new dict.

        It holds the method; the CytePool, numpy, numba and Python versions; the
        cube (``"cube"``): its fingerprint, the digests it is built from and its own
        provenance; the layer read; the design (formula, columns, levels, the values
        of its variables for every sample, and the weights of every contrast; for
        dream also its random effects, ``"random"``, and the values of the variables
        they group by); the settings; and, for every group, its status, the samples
        that entered its design, in the order they were fitted, those left out with
        the reason, the design columns its samples cannot separate, the contrasts it
        cannot estimate with the reason, the number of features tested, for
        limma-voom and dream the span of its trend (``voom_span``, null where voom
        did not run), for dream the number of features whose mixed model has no
        minimum (``features_not_fitted``) and of those whose REML fit stopped
        without converging (``features_not_converged``; their tests use the
        estimates where it stopped), the degrees of freedom of its tests
        (``df_method``) and the number of features whose Kenward-Roger tests fell
        back to Satterthwaite's (``features_satterthwaite_fallback``), the
        numerator degrees of freedom of each F-test it ran (``f_test_df1``), the
        sample weights its fit used, in the order of its samples
        (``prior_weights`` with ``prior_weights``, ``quality_weights`` with
        ``quality_weights``; null where the group was not fitted), and the warnings
        that the estimation of its sample quality weights gave (``warnings``, such as
        weights that could not be estimated and are one). Each number of a table
        comes from the profiles of its group and of those samples in the cube with
        that fingerprint: the counts of every feature of these profiles enter its
        filter, normalization and trend. The fingerprint, and the digest of the
        group's counts, say whether a cube at hand holds those profiles
        (``Cube.verify_fingerprint``).
        """
        record: dict[str, Any] = json.loads(self._record)
        return record

    def table(self, group: str | None = None, contrast: str | None = None) -> Table:
        """Return the table of one group and contrast, or F-test.

        Args:
            group: A group id; it may be left out when the result has one group.
            contrast: A contrast name, or the name of an F-test; it may be left out
                when the result tests one contrast and no F-test.

        Raises:
            ValueError: If a key is left out and the result has several.
            KeyError: If the group, contrast or F-test was not analysed, or the
                group was not fitted or cannot estimate the contrast or every
                contrast of the F-test; the message says why.
        """
        group = only_key(group, list(self.groups), "group", "groups")
        contrast = only_key(
            contrast,
            [*self._contrasts.names, *self.f_tests],
            "contrast",
            "contrasts and F-tests" if self.f_tests else "contrasts",
        )
        found = self._tables.get((group, contrast))
        if found is not None:
            return found
        record = {entry["group_id"]: entry for entry in self.provenance["groups"]}
        if group not in record:
            raise KeyError(
                f"no group {group!r} was analysed; groups are: "
                f"{listing(list(record)) or '(none)'}"
            )
        f_tests = list(self.f_tests)
        if contrast not in self._contrasts.names and contrast not in f_tests:
            kind = "contrast or F-test" if f_tests else "contrast"
            raise KeyError(
                f"no {kind} {contrast!r} was tested; contrasts are: "
                f"{listing(list(self._contrasts.names))}"
                + (f"; F-tests are: {listing(f_tests)}" if f_tests else "")
            )
        entry = record[group]
        if entry["status"] != FITTED:
            raise KeyError(
                f"group {group!r} was not fitted ({entry['status']}): {entry['reason']}"
            )
        kind = "F-test" if contrast in f_tests else "contrast"
        raise KeyError(
            f"{kind} {contrast!r} was not tested in group {group!r}: "
            f"{entry['not_estimable'][contrast]}"
        )

    def fit(self, group: str | None = None) -> GroupFit:
        """Compute the fit of one group again: its values, weights and moderated tests.

        The fit is computed from the cube and design the result keeps, with the
        settings it records, by the steps that computed its tables, so that it is
        what the analysis computed, bit for bit, on the same machine. It takes the
        time of the analysis of one group; the result keeps the group fitted last,
        so a second call for it costs nothing. The values it holds take memory as
        the counts of the group do.

        Args:
            group: A group id; it may be left out when the result has one group.

        Returns:
            The samples fitted, the features tested, the values and weights fitted,
            the voom result (limma-voom and dream) and the moderated tests.

        Raises:
            ValueError: If the result keeps no cube and design (it was built by hand
                without them), ``group`` is left out and the result has several
                groups, or the group's fit no longer gives what the result
                records (a lazy cube whose source changed).
            TypeError: If ``group`` is not a string.
            KeyError: If the group was not analysed or not fitted.
        """
        if self._cube is None or self._design is None:
            raise ValueError(
                "this result keeps no cube and design, so its fits cannot be computed "
                "again: it was built without them. limma_voom, limma_trend and "
                "dream_voom keep both; DifferentialExpressionResult takes them as cube "
                "and design"
            )
        name = only_key(group, list(self.groups), "group", "groups")
        if not isinstance(name, str):
            reject_masked(name, "group")
            raise TypeError(
                f"group must be a group id (str), got {type(name).__name__}"
            )
        record = {entry["group_id"]: entry for entry in self.provenance["groups"]}
        if name not in record:
            raise KeyError(
                f"no group {name!r} was analysed; groups are: "
                f"{listing(list(record)) or '(none)'}"
            )
        entry = record[name]
        if entry["status"] != FITTED:
            raise KeyError(
                f"group {name!r} was not fitted ({entry['status']}): {entry['reason']}"
            )
        kept = self._last_fit
        if kept is not None and kept.group == name:
            return kept
        found = _group_fit(
            self._method,
            self._cube,
            self._design,
            self._contrasts,
            self.settings,
            name,
            entry,
        )
        object.__setattr__(self, "_last_fit", found)
        return found

    def __repr__(self) -> str:
        statuses = self._summary["status"].tolist()
        fitted = statuses.count(FITTED)
        header = (
            f"DifferentialExpressionResult ({self._method}): {len(statuses):,} "
            f"group{'' if len(statuses) == 1 else 's'}, {fitted:,} fitted; "
            f"{len(self._contrasts):,} contrast"
            f"{'' if len(self._contrasts) == 1 else 's'}: "
            + ", ".join(self._contrasts.names)
        )
        f_tests = list(self.f_tests)
        if f_tests:
            header += (
                f"; {len(f_tests):,} F-test{'' if len(f_tests) == 1 else 's'}: "
                + ", ".join(f_tests)
            )
        lines = [header]
        for row in range(len(statuses)):
            group = self._summary["group_id"][row]
            if statuses[row] != FITTED:
                lines.append(f"  {group}: not fitted ({statuses[row]})")
                continue
            used = int(self._summary["n_samples_used"][row])
            tested = int(self._summary["n_features_tested"][row])
            text = f"  {group}: {used:,} samples, {tested:,} features"
            missing = self._summary["not_estimable"][row]
            if missing:
                text += f"; not estimable: {missing}"
            lines.append(text)
        return fitted_lines("\n".join(lines))


def limma_voom(
    cube: Cube,
    design: Design,
    *,
    groups: str | Sequence[str] | None = None,
    contrasts: Mapping[str, Any] | Sequence[str] | str | None = None,
    f_tests: Mapping[str, Sequence[str]] | None = None,
    min_cells: int = 10,
    min_counts: float = 0,
    expression_filter: bool | Mapping[str, Any] = True,
    normalization: Literal["tmm"] | None = "tmm",
    span: float | None = None,
    prior_weights: Literal["n_cells"] | None = None,
    quality_weights: bool | Mapping[str, Any] | None = False,
    robust: bool = False,
    contrast_standard_errors: Literal["exact", "limma"] = "exact",
    adjust_across_groups: bool = False,
    n_threads: int | None = None,
) -> DifferentialExpressionResult:
    """Test contrasts in every group of a cube by limma-voom.

    The steps of the limma and edgeR User's Guides for RNA-seq, in each group (Law
    et al. 2014; Ritchie et al. 2015), with the R functions they match:

    1. Leave out the samples with fewer than ``min_cells`` cells, no counts, or
       fewer than ``min_counts`` counts; the design matrix is the rows of the rest
       (the module documentation gives the rules for samples and for designs that
       lose rank).
    2. Filter the features by expression with that design matrix, as edgeR's
       ``filterByExpr(y, design)`` does with its defaults (Chen, Lun and Smyth
       2016), and take the library sizes over the features kept
       (``y[keep, , keep.lib.sizes = FALSE]``).
    3. Normalization factors by TMM, edgeR's ``calcNormFactors`` (Robinson and
       Oshlack 2010).
    4. ``voom`` on the library sizes times the normalization factors, whose LOWESS
       span is chosen from the number of features tested by limma's
       ``chooseLowessSpan`` rule (:func:`~cytepool.stats.smoothing.choose_lowess_span`),
       as limma's ``voom`` chooses it by default since limma 3.66, then ``lmFit``
       with its weights; sample weights, when asked, enter here (the module
       documentation gives the rules).
    5. ``contrasts.fit``, ``eBayes`` (Smyth 2004), robustly when asked (Phipson et
       al. 2016), and ``topTable(sort.by = "none")``, whose Benjamini-Hochberg
       adjustment (Benjamini and Hochberg 1995) runs over the tested features of one
       group and contrast.

    The record of each group gives the span its trend used, as ``voom_span``. The
    defaults are those of limma's workflow, but for ``min_cells``, which leaves out
    samples of fewer than 10 cells, and for ``contrast_standard_errors``, which
    computes the standard errors of contrasts exactly. The options for pseudobulk
    data are off by default: a minimum total count per sample (``min_counts``),
    sample quality weights (``quality_weights``), prior weights from the number of
    cells of each profile (``prior_weights="n_cells"``), and p-values adjusted across
    groups as well as within each (``adjust_across_groups``).
    https://docs.nygen.io/CytePool/statistics/limma-voom explains the method and
    when to choose each option.

    F-tests:
        ``f_tests`` names sets of contrasts to test at once, such as each dose
        against the vehicle, or the columns of a spline of dose: each is tested by
        limma's moderated F-statistic (Smyth 2004), which ``topTable(coef = ...)``
        gives for several contrasts, in every group that can estimate all its
        contrasts. The F-statistic is read from the group's moderated contrasts,
        so it needs no second fit; by default it uses each feature's own
        correlation of the contrasts, the exact F-statistic under voom's weights,
        and with ``contrast_standard_errors="limma"`` limma's, from the design
        without weights. :class:`DifferentialExpressionResult` lists the columns
        of its table, and
        https://docs.nygen.io/CytePool/statistics/limma-voom#limma-f-tests explains
        the tests.

    Provenance:
        The result records the cube's fingerprint, the digests it is built from and
        the cube's provenance (``Cube.fingerprint``, ``Cube.digests``,
        ``Cube.provenance``), computed after the fits. For a cube opened with
        :func:`~cytepool.read_cube` this reads nothing: the file stores the
        digests, and each group the fits read whole is checked against its digest.
        A cube in memory hashes its layers once (see "Cost" in
        :meth:`Cube.fingerprint <cytepool.Cube.fingerprint>`). A lazy cube derived
        from a cube file with ``select``, ``regroup`` or ``collapse_samples`` reads,
        once, the groups whose values its operations changed and that the fits did
        not read whole: those of its other layers, and those of groups not analysed.
        A lazy layer of another array-like, which can change, is read whole once
        more.

    Args:
        cube: A cube with a ``counts`` layer, such as one from
            :func:`~cytepool.from_cells` or :func:`~cytepool.read_cube`.
        design: A :class:`~cytepool.Design` whose sample table has a
            ``sample_id`` column with cube sample ids; its rows may be some of the
            cube's samples, in any order. A design with random effects is refused:
            these fits have fixed effects only, and :func:`dream_voom` fits random
            intercepts.
        groups: A group id or a list of them; all groups by default.
        contrasts: The contrasts to test, as accepted by
            :func:`~cytepool.design.make_contrasts` and matched to the design's
            columns by name, such as ``{"stim_vs_ctrl": "conditionstim"}``. By
            default, the design's named contrasts.
        f_tests: A mapping of an F-test's name to the names of the contrasts it
            tests at once, among those tested; None for none. A name must differ
            from every contrast's. ``f_tests={"dose": ["dose_s1", "dose_s2",
            "dose_s3"]}`` with ``contrasts=["dose_s1", "dose_s2", "dose_s3"]`` tests
            three columns of the design together, as a contrast named after a
            design column tests that column.
        min_cells: The fewest cells a sample needs in a group to enter its fit.
            Ignored when the cube does not record cell numbers (bulk data), where
            only samples without counts are left out.
        min_counts: The fewest counts a sample needs in a group, summed over every
            feature of the cube (its library size before the expression filter),
            to enter its fit; at least 0. The default, 0, leaves out only samples
            without counts.
        expression_filter: True for edgeR's ``filterByExpr`` with its defaults
            (``min_count=10``, ``min_total_count=15``, ``large_n=10``,
            ``min_prop=0.7``), using the group's design, as the edgeR and limma
            User's Guides do; a mapping with some of these settings to change them
            (see :func:`~cytepool.normalization.filter_by_expression`); or False to
            test every feature. The mapping may also name, as ``"sample_groups"``,
            a column of the design's samples, such as ``{"sample_groups":
            "condition"}``, whose values group the samples for the filter in place
            of the design (``filterByExpr(y, group = ...)``): analyses of the same
            samples with different designs, such as :func:`limma_voom` with
            ``~ donor + condition`` and :func:`dream_voom` with a random donor
            intercept, then test the same features.
        normalization: ``"tmm"`` for edgeR's TMM normalization factors, the
            default of ``calcNormFactors``, or None for library sizes alone.
        span: The LOWESS span of voom's trend, in (0, 1], for every group; None
            chooses it in each group from the number of features tested, as
            :func:`~cytepool.stats.voom.voom` does.
        prior_weights: ``"n_cells"`` to give each sample its number of cells in
            the group as a prior weight, which voom's precision weights multiply,
            or None for none. Needs a cube that records cell numbers.
        quality_weights: True to estimate sample quality weights in each group and
            multiply them into voom's precision weights, as limma's
            ``voomWithQualityWeights`` does, with its settings
            (``method="gene_by_gene"``, ``prior_n=10``, ``max_iterations=50``,
            ``tolerance=1e-5``; see
            :func:`~cytepool.stats.voom.voom_with_quality_weights`); a mapping with
            some of these settings to change them, such as ``{"method": "reml"}``;
            or False (or None) for none. Give at most one of ``prior_weights`` and
            ``quality_weights``.
        robust: Whether to estimate the prior of the moderation robustly, as
            ``eBayes(robust = TRUE)`` does, which protects against hypervariable
            features.
        contrast_standard_errors: ``"exact"`` computes the standard error of every
            contrast from each feature's own weighted fit; ``"limma"`` reproduces
            the approximation of limma's ``contrasts.fit``. They differ only for
            contrasts that combine correlated coefficients (see
            :func:`~cytepool.stats.linear_models.contrasts_fit`). The option also
            sets the correlation of the contrasts in the F-tests, each feature's
            own or limma's from the design without weights, and under voom's
            weights these differ for any F-test of several contrasts.
        adjust_across_groups: Whether to add the column
            ``adjusted_p_value_across_groups`` to every table: each contrast's and
            F-test's p-values adjusted by Benjamini-Hochberg over every group that
            tests it, besides ``adjusted_p_value``, which adjusts them within the
            group.
        n_threads: The most threads for the weighted least-squares fits of the
            features, which run in parallel (numba's threads; see
            ``numba.set_num_threads`` and
            :func:`~cytepool.stats.linear_models.fit_linear_model`), at least 1;
            None keeps numba's setting. The results do not depend on it. With 1, no
            parallel region runs, so that forked processes and several Python
            threads can fit at once.

    Returns:
        The tables of every group and estimable contrast, and of every F-test, a
        summary of every group, the samples used and left out, the settings and a
        provenance record.

    Warns:
        RuntimeWarning: If sample quality weights cannot be estimated in a group,
            such as with fewer than two residual degrees of freedom (they are then
            one), or their REML stops without converging; the message names the
            group, and its record keeps it.

    Raises:
        TypeError: If ``cube`` is not a Cube, ``design`` not a Design, an option has
            the wrong type, or ``contrasts``, ``f_tests``, ``groups``,
            ``min_cells``, ``expression_filter``, ``quality_weights`` or
            ``n_threads`` is or holds a numpy masked array.
        ValueError: If the design has random effects or no ``sample_id`` column,
            names samples the cube does not have or names a sample twice, if there
            are no contrasts to test, an option is invalid, an F-test names a
            contrast that is not tested or shares a contrast's name,
            ``prior_weights`` and ``quality_weights`` are both given,
            ``prior_weights`` is ``"n_cells"`` and the cube does not record cell
            numbers, or the column of ``"sample_groups"`` is missing for a sample.
        KeyError: If a group is not in the cube, or the design's samples have no
            column of ``"sample_groups"``.
    """
    options = {
        name: value
        for name, value in locals().items()
        if name not in ("cube", "design", "groups", "contrasts")
    }
    return _analyse(
        "limma_voom",
        cube,
        design,
        groups=groups,
        contrasts=contrasts,
        settings=analysis_settings("limma_voom", options),
    )


def limma_trend(
    cube: Cube,
    design: Design,
    *,
    groups: str | Sequence[str] | None = None,
    contrasts: Mapping[str, Any] | Sequence[str] | str | None = None,
    f_tests: Mapping[str, Sequence[str]] | None = None,
    min_cells: int = 10,
    min_counts: float = 0,
    expression_filter: bool | Mapping[str, Any] = True,
    normalization: Literal["tmm"] | None = "tmm",
    prior_count: float = 3.0,
    prior_weights: Literal["n_cells"] | None = None,
    quality_weights: bool | Mapping[str, Any] | None = False,
    robust: bool = False,
    adjust_across_groups: bool = False,
) -> DifferentialExpressionResult:
    """Test contrasts in every group of a cube by limma-trend.

    The steps of :func:`limma_voom`, but in step 4 the counts become log2 counts per
    million with a prior count, as edgeR's ``cpm(y, log = TRUE, prior.count = 3)``
    computes them for limma-trend in the limma User's Guide, and every feature is
    fitted without observation weights; in step 5 the prior variance of the
    empirical Bayes moderation follows the mean log2 CPM of the features
    (``eBayes(trend = TRUE)``). The options for pseudobulk data are those of
    :func:`limma_voom`; sample weights (prior or quality weights) enter ``lmFit`` as
    sample weights, and the standard errors of contrasts are exact, as limma's are
    then. F-tests run as in :func:`limma_voom`, on one correlation of the contrasts
    shared by every feature, as limma's are then. The result records the cube's
    fingerprint and digests, at the cost "Provenance" in :func:`limma_voom` gives.
    https://docs.nygen.io/CytePool/statistics/limma-voom#limma-trend says when to
    choose limma-trend over limma-voom.

    Args:
        cube: A cube with a ``counts`` layer.
        design: A :class:`~cytepool.Design` matched to the cube by
            ``sample_id``, as for :func:`limma_voom`.
        groups: A group id or a list of them; all groups by default.
        contrasts: The contrasts to test; by default the design's named contrasts.
        f_tests: A mapping of an F-test's name to the names of the contrasts it
            tests at once, among those tested, as for :func:`limma_voom`; None for
            none.
        min_cells: The fewest cells a sample needs in a group to enter its fit;
            ignored for cubes without cell numbers.
        min_counts: The fewest counts a sample needs in a group, over every
            feature of the cube, to enter its fit; 0 by default.
        expression_filter: True for edgeR's ``filterByExpr`` defaults with the
            group's design, a mapping of changed settings or of the column of
            ``"sample_groups"``, as for :func:`limma_voom`, or False.
        normalization: ``"tmm"`` for TMM normalization factors, or None.
        prior_count: The average count added to every observation before taking
            logs, scaled by library size as edgeR does; positive. 3 by default, as
            in the limma User's Guide.
        prior_weights: ``"n_cells"`` to weight each sample by its number of cells
            in the group, or None for none. Needs a cube that records cell
            numbers.
        quality_weights: True to estimate sample quality weights from the log2
            counts per million of each group, as limma's ``arrayWeights`` does,
            with its settings for such data (``method="reml"``, ``prior_n=10``,
            ``max_iterations=50``, ``tolerance=1e-5``; see
            :func:`~cytepool.stats.sample_weights.sample_quality_weights`); a
            mapping with some of these settings to change them, such as
            ``{"method": "gene_by_gene"}``; or False (or None) for none. Give at
            most one of ``prior_weights`` and ``quality_weights``.
        robust: Whether to estimate the prior of the moderation robustly.
        adjust_across_groups: Whether to add the column
            ``adjusted_p_value_across_groups``, as for :func:`limma_voom`.

    Returns:
        The tables of every group and estimable contrast, and of every F-test, a
        summary of every group, the samples used and left out, the settings and a
        provenance record.

    Warns:
        RuntimeWarning: As for :func:`limma_voom`.

    Raises:
        TypeError: If ``cube`` is not a Cube, ``design`` not a Design, an option has
            the wrong type, or ``contrasts``, ``f_tests``, ``groups``,
            ``min_cells``, ``expression_filter`` or ``quality_weights`` is or holds
            a numpy masked array.
        ValueError: As for :func:`limma_voom`, or if ``prior_count`` is not
            positive.
        KeyError: If a group is not in the cube.
    """
    options = {
        name: value
        for name, value in locals().items()
        if name not in ("cube", "design", "groups", "contrasts")
    }
    return _analyse(
        "limma_trend",
        cube,
        design,
        groups=groups,
        contrasts=contrasts,
        settings=analysis_settings("limma_trend", options),
    )


def analysis_settings(method: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """The settings that ``limma_voom`` or ``limma_trend`` checks and its result
    records, from its keyword options other than ``groups`` and ``contrasts``; those
    left out take the function's defaults, and limma's defaults that the workflow
    keeps join them.

    Raises:
        TypeError, ValueError: As the analysis raises for these options.
    """
    function = limma_voom if method == "limma_voom" else limma_trend
    given = {
        name: parameter.default
        for name, parameter in inspect.signature(function).parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
        and name not in ("groups", "contrasts")
    } | dict(options)
    if method == "limma_voom":
        standard_errors = checked_choice(
            given["contrast_standard_errors"],
            "contrast_standard_errors",
            ("exact", "limma"),
        )
        values = {"span": span_setting(given["span"])}
    else:
        count = real_number(given["prior_count"], "prior_count", finite=True)
        if not count > 0.0:
            raise ValueError(
                "prior_count must be positive, so that zero counts have finite logs; "
                f"got {count}"
            )
        values = {"prior_count": count}
    settings = {
        "min_cells": min_cells_setting(given["min_cells"]),
        "min_counts": min_counts_setting(given["min_counts"]),
        "expression_filter": filter_setting(given["expression_filter"]),
        "normalization": normalization_setting(given["normalization"]),
        **values,
        **_sample_weight_settings(
            given["prior_weights"], given["quality_weights"], method
        ),
        "f_tests": _f_test_setting(given["f_tests"]),
        "robust": checked_flag(given["robust"], "robust"),
    }
    if method == "limma_voom":
        settings["contrast_standard_errors"] = standard_errors
    settings["adjust_across_groups"] = checked_flag(
        given["adjust_across_groups"], "adjust_across_groups"
    )
    if method == "limma_voom":
        settings["n_threads"] = threads_setting(given["n_threads"])
    return {**settings, **_FIXED_SETTINGS}


def dream_voom(
    cube: Cube,
    design: Design,
    *,
    groups: str | Sequence[str] | None = None,
    contrasts: Mapping[str, Any] | Sequence[str] | str | None = None,
    f_tests: Mapping[str, Sequence[str]] | None = None,
    min_cells: int = 10,
    min_counts: float = 0,
    expression_filter: bool | Mapping[str, Any] = True,
    normalization: Literal["tmm"] | None = "tmm",
    span: float | None = None,
    prior_weights: Literal["n_cells"] | None = None,
    df_method: Literal["adaptive", "satterthwaite", "kenward_roger"] = "adaptive",
    kenward_roger_weights: Literal["average", "precision"] = "average",
    robust: bool = False,
    trend: bool = False,
    adjust_across_groups: bool = False,
    n_threads: int | None = None,
) -> DifferentialExpressionResult:
    """Test contrasts in every group of a cube by dream, with random effects.

    variancePartition's dream workflow for repeated measures (Hoffman and Roussos
    2021), such as several samples of each donor: as :func:`limma_voom`, but the
    design's random intercepts, such as ``(1 | donor)``, enter every fit. For each
    group, the samples are left out, the features filtered and the counts normalized
    as for ``limma_voom``; voom's precision weights come from the mean-variance trend
    of mixed models fitted by maximum likelihood (``voomWithDreamWeights``,
    :func:`~cytepool.stats.dream.voom_with_dream_weights`); every feature's mixed
    model is fitted by REML with those weights (``dream``,
    :func:`~cytepool.stats.mixed_models.fit_mixed_model`); its estimable contrasts
    are tested (:func:`~cytepool.stats.mixed_models.fixed_effect_tests`) with the
    degrees of freedom of ``df_method``; and the tests are moderated by empirical
    Bayes as variancePartition's ``eBayes`` moderates them
    (:func:`~cytepool.stats.dream.moderated_fixed_effect_tests`).
    https://docs.nygen.io/CytePool/statistics/mixed-models#dream explains the steps,
    :mod:`cytepool.stats.dream` gives how they match variancePartition, and
    https://docs.nygen.io/CytePool/statistics/mixed-models#mixed-models-limits how they
    differ from it.

    Every group's mixed model uses the random effects of the samples left in it: the
    levels of a grouping factor without samples there drop out, and a group whose
    samples cannot estimate a random effect, such as one donor left, or one sample
    per donor, is not fitted (status ``"random_effects_not_estimable"``). A feature
    whose mixed model has no minimum, which the fixed and random effects reproduce,
    is tested with NaN statistics; its group's record counts them.

    Degrees of freedom:
        As dream's ``ddf``, by default (``"adaptive"``) Kenward-Roger's method
        in a group with fewer than 20 samples and Satterthwaite's otherwise, as
        dream chooses them (:mod:`cytepool.stats.dream` compares its help page).
        By default (``kenward_roger_weights="average"``), Kenward-Roger's
        adjustment is computed as dream computes it with pbkrtest, with every
        observation at its feature's average weight; with voom's weights that
        adjustment can make standard errors smaller than the unadjusted ones,
        which ``"precision"``, the method for the weighted model, never does (see
        :func:`~cytepool.stats.mixed_models.fixed_effect_tests`). As dream does, a
        feature whose adjusted covariance matrix is not positive definite or has a
        condition number above 1e6 is tested by Satterthwaite's method instead;
        the group's record counts such features. The condition number is computed
        exactly, where dream uses R's estimate, so the two can choose differently
        within about 2% of 1e6. It depends on the units of continuous covariates:
        centring and scaling them avoids the fallback.

    F-tests:
        ``f_tests`` names sets of contrasts to test at once, such as every
        difference among three time points: each is tested by dream's moderated
        F-statistic, which ``topTable`` gives for several coefficients (see
        :class:`~cytepool.stats.dream.ModeratedFixedEffectTests`), in every group
        that can estimate all its contrasts, with the table that
        :class:`DifferentialExpressionResult` describes. Its denominator degrees of
        freedom combine those of its contrasts, feature by feature.

    Args:
        cube: A cube with a ``counts`` layer.
        design: A :class:`~cytepool.Design` whose random effects are random
            intercepts, such as ``random="(1 | donor)"``, matched to the cube by
            ``sample_id`` as for :func:`limma_voom`.
        groups: A group id or a list of them; all groups by default.
        contrasts: The contrasts to test, matched to the design's columns by name;
            by default the design's named contrasts.
        f_tests: A mapping of an F-test's name to the names of the contrasts it
            tests at once, among those tested, such as ``{"time": ["t1_vs_t0",
            "t2_vs_t0"]}``; None for none. A name must differ from every contrast's.
        min_cells: The fewest cells a sample needs in a group to enter its fit;
            ignored for cubes without cell numbers.
        min_counts: The fewest counts a sample needs in a group, over every
            feature of the cube, to enter its fit; 0 by default.
        expression_filter: True for edgeR's ``filterByExpr`` defaults with the
            group's fixed effects, a mapping of changed settings or of the column
            of ``"sample_groups"``, as for :func:`limma_voom`, or False.
        normalization: ``"tmm"`` for TMM normalization factors, or None.
        span: The LOWESS span of the trend, in (0, 1], for every group; None
            chooses it in each group from the number of features tested, as
            ``limma_voom`` does. variancePartition's ``voomWithDreamWeights`` uses
            0.5.
        prior_weights: ``"n_cells"`` to give each sample its number of cells in
            the group as a prior weight, as dreamlet weights samples, or None for
            none. Needs a cube that records cell numbers. The weights are divided
            by their mean in each group, as variancePartition divides prior
            weights, which changes no test.
        df_method: ``"adaptive"`` (dream's default, above), ``"satterthwaite"`` or
            ``"kenward_roger"`` (with dream's fallback, above) for every group.
        kenward_roger_weights: ``"average"``, as dream computes Kenward-Roger's
            adjustment, or ``"precision"``, with each observation's own weight;
            see above.
        robust: Whether to estimate the prior of the moderation robustly, as
            ``eBayes(robust = TRUE)`` does.
        trend: Whether the prior variance of the moderation follows the mean log2
            CPM of the features, as ``eBayes(trend = TRUE)`` does; False by
            default, as in variancePartition. The variances moderated keep voom's
            mean-variance trend, which True lets the prior follow
            (https://docs.nygen.io/CytePool/statistics/mixed-models#dream says
            why).
        adjust_across_groups: Whether to add the column
            ``adjusted_p_value_across_groups``, as for :func:`limma_voom`.
        n_threads: The most threads for the mixed model fits of the features (see
            :func:`~cytepool.stats.mixed_models.fit_mixed_model`), at least 1; None
            keeps numba's setting. The results do not depend on it.

    Returns:
        The tables of every group and estimable contrast, and of every F-test, a
        summary of every group, the samples used and left out, the settings and a
        provenance record, as for :func:`limma_voom`; the tables of contrasts also
        give each test's degrees of freedom (``df``) and z-statistic
        (``z_statistic``), and the summary the degrees of freedom of each group's
        tests (``df_method``).

    Raises:
        TypeError: If ``cube`` is not a Cube, ``design`` not a Design, an option has
            the wrong type, or ``contrasts``, ``f_tests``, ``groups``,
            ``min_cells``, ``expression_filter`` or ``n_threads`` is or holds a
            numpy masked array.
        ValueError: If the design has no random effects or one that is not a
            random intercept, has no ``sample_id`` column, names samples the cube
            does not have or names a sample twice, if there are no contrasts to
            test, an option is invalid, an F-test names a contrast that is not
            tested or shares a contrast's name, or ``prior_weights`` is
            ``"n_cells"`` and the cube does not record cell numbers.
        KeyError: If a group is not in the cube.
    """
    return _analyse(
        "dream_voom",
        cube,
        design,
        groups=groups,
        contrasts=contrasts,
        settings={
            "min_cells": min_cells_setting(min_cells),
            "min_counts": min_counts_setting(min_counts),
            "expression_filter": filter_setting(expression_filter),
            "normalization": normalization_setting(normalization),
            "span": span_setting(span),
            "prior_weights": prior_weight_setting(prior_weights),
            "df_method": checked_choice(df_method, "df_method", _DF_METHODS),
            "kenward_roger_weights": checked_choice(
                kenward_roger_weights, "kenward_roger_weights", ("average", "precision")
            ),
            "f_tests": _f_test_setting(f_tests),
            "robust": checked_flag(robust, "robust"),
            "trend": checked_flag(trend, "trend"),
            "adjust_across_groups": checked_flag(
                adjust_across_groups, "adjust_across_groups"
            ),
            "n_threads": threads_setting(n_threads),
        },
    )


# The analysis.


@dataclass
class _GroupFit(GroupRecord):
    """What happened in one group, and its tables; with ``keep``, its fit."""

    df_prior: float = float("nan")
    quality_weights: np.ndarray | None = None
    tables: dict[str, Table] = field(default_factory=dict)
    df_method: str = ""  # dream: the degrees of freedom of the group's tests
    features_satterthwaite_fallback: int = 0  # dream: Kenward-Roger tests not used
    f_test_df1: dict[str, int] = field(default_factory=dict)  # per F-test run
    values: np.ndarray | None = None  # kept: the log2 CPM fitted
    weights: np.ndarray | None = None  # kept: their weights
    voom: VoomResult | None = None  # kept: voom's result
    moderated: Any = None  # kept: the moderated tests


class _FTest(NamedTuple):
    """The statistics of one F-test of a group, feature by feature."""

    f_statistic: np.ndarray
    df1: int
    df2: np.ndarray
    p_value: np.ndarray
    standardized_f_statistic: np.ndarray


def _analyse(
    method: str,
    cube: Cube,
    design: Design,
    *,
    groups: str | Sequence[str] | None,
    contrasts: Any,
    settings: dict[str, Any],
) -> DifferentialExpressionResult:
    reject_masked(groups, "groups")
    if not isinstance(cube, Cube):
        raise TypeError(f"cube must be a Cube, got {type(cube).__name__}")
    if not isinstance(design, Design):
        raise TypeError(
            "design must be a Design whose sample table has a sample_id column with "
            f"the cube's sample ids, got {type(design).__name__}"
        )
    if method == "dream_voom":
        if not design.random:
            raise ValueError(
                "dream_voom fits a mixed model to every feature, but the design has "
                "no random effects; build it with random intercepts such as "
                "random='(1 | donor)', or test a design without random effects with "
                "limma_voom"
            )
        random_intercepts(design)
    else:
        try:
            refuse_random_effects(design, method)
        except ValueError as error:
            if not all(is_random_intercept(effect) for effect in design.random):
                raise
            raise ValueError(
                f"{error} On a cube, dream_voom fits these random intercepts in every "
                "group, as variancePartition's dream does."
            ) from None
    if settings["prior_weights"] == "n_cells" and cube.n_cells is None:
        raise ValueError(
            "prior_weights='n_cells' weights each sample by its number of cells, which "
            "this cube does not record (a cube of bulk samples has none); leave "
            "prior_weights at None"
        )
    check_sample_groups(settings, design.samples)
    cube_rows, order = cube_samples(cube, design)
    tested = _contrasts_to_test(design, contrasts, method)
    if settings.get("f_tests"):
        _check_f_tests(settings["f_tests"], tested)
    positions = group_positions(cube, groups)
    inputs = GroupInputs(method, cube, order, cube_rows, tested, settings)
    fit_group = _fit_dream_group if method == "dream_voom" else _fit_group
    fits = []
    for g in positions:
        fit = fit_group(inputs, design, g)
        for message in fit.warnings:
            warnings.warn(
                f"group {fit.group_id!r}: {message}",
                RuntimeWarning,
                skip_file_prefixes=(PACKAGE_DIRECTORY,),
            )
        fits.append(fit)
    if settings["adjust_across_groups"]:
        _adjust_across_groups(fits, [*tested.names, *(settings.get("f_tests") or {})])
    sample_ids = cube.samples["sample_id"][cube_rows]
    dream = method == "dream_voom"
    return DifferentialExpressionResult(
        method,
        tested,
        _summary_table(fits, dream),
        sample_table(cube, cube_rows, sample_ids, positions, fits, settings),
        {
            (fit.group_id, contrast): table
            for fit in fits
            for contrast, table in fit.tables.items()
        },
        {
            "method": method,
            "versions": software_versions(),
            "cube": cube_record(cube),
            "layer": COUNTS_LAYER,
            "design": (mixed_design_record if dream else design_record)(design, tested),
            "settings": {
                **settings,
                **_FIXED_SETTINGS,
                **(_DREAM_SETTINGS if method == "dream_voom" else {}),
            },
            "groups": [
                _group_record(fit, sample_ids, method, settings) for fit in fits
            ],
        },
        cube=cube,
        design=design,
    )


def _group_fit(
    method: str,
    cube: Cube,
    design: Design,
    contrasts: Contrasts,
    settings: Mapping[str, Any],
    group: str,
    entry: Mapping[str, Any],
) -> GroupFit:
    """The fit of one group computed again, as the analysis computed it."""
    cube_rows, order = cube_samples(cube, design)
    g = group_positions(cube, group)[0]
    inputs = GroupInputs(method, cube, order, cube_rows, contrasts, settings)
    fit_group = _fit_dream_group if method == "dream_voom" else _fit_group
    fit = fit_group(inputs, design, g, keep=True)
    tested = int(fit.tested.size) if fit.status == FITTED else 0
    if fit.status != FITTED or tested != entry["n_features_tested"]:
        raise ValueError(
            f"the fit of group {group!r} no longer gives what the result records "
            f"({fit.status}, {tested} features tested; the result records "
            f"{entry['n_features_tested']}): the cube's values changed since the "
            "analysis, as a lazy cube's source can"
        )
    assert fit.values is not None and fit.moderated is not None
    used = fit.used
    columns: dict[str, Any] = {}
    if cube.n_cells is not None:
        columns["n_cells"] = np.asarray(cube.n_cells)[cube_rows[used], g]
    columns["library_size"] = fit.library_sizes
    columns["norm_factor"] = fit.norm_factors
    if settings["prior_weights"] is not None:
        columns["prior_weight"] = fit.prior_weights
    if settings.get("quality_weights") is not None:
        columns["quality_weight"] = fit.quality_weights
    return GroupFit(
        group=group,
        samples=design.samples.take(order[used]).with_columns(columns),
        features=cube.features.take(fit.tested),
        log2_cpm=fit.values,
        weights=fit.weights,
        voom=fit.voom,
        moderated=fit.moderated,
    )


def _restore_result(
    method: str,
    contrasts: Contrasts,
    summary: Table,
    samples: Table,
    tables: Mapping[tuple[str, str], Table],
    provenance: Mapping[str, Any],
    cube: Cube | None,
    design: Design | None,
) -> DifferentialExpressionResult:
    return DifferentialExpressionResult(
        method,
        contrasts,
        summary,
        samples,
        tables,
        provenance,
        cube=cube,
        design=design,
    )


def _fit_group(
    inputs: GroupInputs, design: Design, g: int, *, keep: bool = False
) -> _GroupFit:
    """Fit one group by limma, or record why it cannot be fitted; with ``keep``,
    the record keeps the values, weights and tests of the fit."""
    cube, settings = inputs.cube, inputs.settings
    fit, data = prepare_group(_GroupFit, inputs, design, g)
    if data is None:
        return fit
    x_kept, columns, kept, estimable = data.x, data.columns, data.kept, data.estimable
    y, sizes, factors, prior = data.counts, data.sizes, data.factors, data.prior
    n_used, n_tested = y.shape
    # Differential expression always has contrasts to test.
    contrasts = cast(Contrasts, inputs.contrasts)
    quality_settings = settings["quality_weights"]

    if inputs.method == "limma_voom":
        with_counts = int(np.count_nonzero(y.any(axis=0)))
        if with_counts < 2:
            return fit.stop(
                "too_few_features",
                "voom fits its mean-variance trend to at least two features with "
                f"counts, and {with_counts} of the {n_tested} features tested "
                f"{'has' if with_counts == 1 else 'have'} counts",
            )
        step = "voom" if quality_settings is None else "voom with quality weights"
        try:
            weighted = _voom_weights(y, x_kept, factors, prior, settings, fit.warnings)
        except _SingularInformation:
            return fit.stop("failed", f"{step}: {_singular(quality_settings)}")
        except ValueError as error:  # the trend cannot give weights for these data
            return fit.stop("failed", f"{step}: {error}")
        fit.voom_span = weighted.span
        quality = weighted.sample_weights
        model = fit_linear_model(
            weighted.log2_cpm,
            x_kept,
            weights=weighted.weights,
            coefficient_names=columns,
            n_threads=settings["n_threads"],
        )
        method = settings["contrast_standard_errors"]
    else:
        values = log2_cpm(y, norm_factors=factors, prior_count=settings["prior_count"])
        quality = None
        if quality_settings is not None:
            try:
                quality = _sample_quality(
                    values, x_kept, quality_settings, fit.warnings
                )
            except _SingularInformation:
                reason = _singular(quality_settings)
                return fit.stop("failed", f"sample quality weights: {reason}")
        # Sample weights, when given, are shared by every feature: one weighted fit
        # serves them all, and the standard errors of contrasts are exact, as
        # limma's are then.
        model = fit_linear_model(
            values,
            x_kept,
            weights=quality if prior is None else prior,
            coefficient_names=columns,
        )
        method = "exact"
    # An estimable contrast is its kept part applied to the fit on the kept columns.
    contrast_fit = contrasts_fit(
        model,
        Contrasts(
            contrasts.matrix[np.ix_(kept, estimable)],
            tuple(contrasts.names[p] for p in estimable),
            columns,
        ),
        method=method,
    )
    try:
        moderated = moderated_statistics(
            contrast_fit,
            trend=inputs.method == "limma_trend",
            robust=settings["robust"],
        )
    except ValueError as error:  # for example, mostly zero variances (robust)
        return fit.stop("failed", f"empirical Bayes moderation: {error}")

    fit.df_residual = float(model.df_residual[0])
    fit.df_prior = float(np.median(moderated.df_prior))
    fit.library_sizes = sizes
    fit.norm_factors = np.ones(n_used) if factors is None else factors
    fit.prior_weights = prior
    fit.quality_weights = quality
    if keep:
        if inputs.method == "limma_voom":
            fit.values, fit.weights, fit.voom = (
                weighted.log2_cpm,
                weighted.weights,
                weighted,
            )
        else:
            sample_weights = quality if prior is None else prior
            fit.values = read_only(values)
            if sample_weights is not None:
                fit.weights = read_only(np.array(sample_weights, dtype=np.float64))
        fit.moderated = moderated
    _add_test_tables(
        fit, _feature_identity(cube, fit.tested), moderated, settings.get("f_tests")
    )
    return fit


def _feature_identity(cube: Cube, tested: np.ndarray) -> Table:
    """The columns that name the features tested in a group's tables:
    ``feature_id``, and ``symbol`` when the cube's feature table has one. Each test
    table adds its columns to this one, so that the names are read once for a group,
    not once for each of a screen's hundreds of tables."""
    features = cube.features
    identity = {"feature_id": features["feature_id"][tested]}
    if "symbol" in features:
        identity["symbol"] = features["symbol"][tested]
    return Table(identity)


def _add_test_tables(
    fit: _GroupFit,
    identity: Table,
    moderated: ModeratedFit,
    f_tests: Mapping[str, Sequence[str]] | None,
) -> None:
    """Add to a group's record the table of each contrast of its moderated fit, as
    limma's ``topTable(sort.by = "none")`` gives it, and of each F-test it can run."""
    contrast_fit = moderated.fit
    adjusted = adjust_p_values(moderated.p_value, "bh", axis=0)
    # The moderated standard errors, as they enter the t-statistics.
    errors = (
        contrast_fit.stdev_unscaled * np.sqrt(moderated.posterior_variance)[:, None]
    )
    names = contrast_fit.coefficient_names
    for column, name in enumerate(names):
        fit.tables[name] = identity.with_columns(
            {
                "log2_fold_change": contrast_fit.coefficients[:, column],
                "standard_error": errors[:, column],
                "average_log2_cpm": contrast_fit.mean_expression,
                "t": moderated.t[:, column],
                "p_value": moderated.p_value[:, column],
                "adjusted_p_value": adjusted[:, column],
                "log_odds": moderated.log_odds[:, column],
            }
        )
    _add_f_tests(
        fit,
        f_tests,
        names,
        identity,
        contrast_fit.coefficients,
        contrast_fit.mean_expression,
        lambda columns: _limma_f_test(moderated, columns),
    )


@dataclass(frozen=True)
class ScreenFit:
    """One cell type of a compound screen fitted in one model: every series' dose
    groups against a shared vehicle, as limma would fit the dense design, computed
    with the dose groups swept out, from which each series' contrasts are read.

    ``values`` are the used samples x genes tested, with ``weights`` (voom's, or
    the samples' prior weights, or None); ``others`` the kept columns of the model
    that do not indicate a dose group, ``design`` every kept column, ``columns`` their
    names and ``kept`` their positions in the model; ``groups`` each sample's dose
    group, by position in ``indicators``, the kept indicators, or -1; ``fit`` the
    swept fit and ``unit`` the same with unit weights, whose covariance limma
    reports. ``entry`` is the record of the group's fit that a result keeps, as
    :func:`limma_voom` records a group, and ``identity`` the table of the tested
    genes' names that each series' tables start from.
    """

    record: "_GroupFit"
    entry: dict[str, Any]
    identity: Table
    values: np.ndarray
    weights: np.ndarray | None
    others: np.ndarray
    design: np.ndarray
    columns: tuple[str, ...]
    kept: list[int]
    groups: np.ndarray
    indicators: tuple[str, ...]
    fit: SweptFit
    unit: SweptFit
    mean_expression: np.ndarray
    trend: bool
    robust: bool


def fit_screen_group(
    inputs: GroupInputs, design: Design, g: int, indicators: Sequence[str]
) -> tuple["_GroupFit", ScreenFit | None]:
    """Fit one group of a compound screen, by limma-voom or limma-trend, or record
    why it cannot be fitted: the samples, filter and normalization of
    :func:`limma_voom`, voom's weights from the ordinary least-squares fit of the
    whole design, then each gene's weighted fit with the dose groups' indicators
    among ``indicators`` swept out (``cytepool.stats._swept_least_squares``), which is
    the dense fit to rounding at O(n q^2) per gene for q other columns. ``inputs``
    carry the contrasts of every series, so that a dose group that keeps no sample
    leaves its indicator out of the fit, as limma's ``lmFit`` drops it, without
    stopping the group."""
    fit, data = prepare_group(_GroupFit, inputs, design, g)
    if data is None:
        return fit, None
    settings = inputs.settings
    y, factors, prior = data.counts, data.factors, data.prior
    weights: np.ndarray | None
    if inputs.method == "limma_voom":
        with_counts = int(np.count_nonzero(y.any(axis=0)))
        if with_counts < 2:
            return fit.stop(
                "too_few_features",
                "voom fits its mean-variance trend to at least two features with "
                f"counts, and {with_counts} of the {y.shape[1]} features tested "
                f"{'has' if with_counts == 1 else 'have'} counts",
            ), None
        try:
            weighted = _voom_weights(y, data.x, factors, prior, settings, fit.warnings)
        except ValueError as error:  # the trend cannot give weights for these data
            return fit.stop("failed", f"voom: {error}"), None
        fit.voom_span = weighted.span
        values, weights = np.asarray(weighted.log2_cpm), np.asarray(weighted.weights)
    else:
        values = np.asarray(
            log2_cpm(y, norm_factors=factors, prior_count=settings["prior_count"])
        )
        weights = prior
    marked = set(indicators)
    swept = [j for j, name in enumerate(data.columns) if name in marked]
    other = [j for j, name in enumerate(data.columns) if name not in marked]
    member = data.x[:, swept]
    groups = np.where(member.any(axis=1), np.argmax(member, axis=1), -1)
    others = np.ascontiguousarray(data.x[:, other])
    found = swept_fit(
        values, weights, others, groups, len(swept), settings.get("n_threads")
    )
    unit = swept_fit(np.zeros((values.shape[0], 1)), None, others, groups, len(swept))
    fit.library_sizes = data.sizes
    fit.norm_factors = np.ones(y.shape[0]) if factors is None else factors
    fit.prior_weights = prior
    sample_ids = inputs.cube.samples["sample_id"][inputs.cube_rows]
    screen = ScreenFit(
        record=fit,
        entry=_group_record(fit, sample_ids, inputs.method, settings),
        identity=_feature_identity(inputs.cube, fit.tested),
        values=values,
        weights=weights,
        others=others,
        design=data.x,
        columns=data.columns,
        kept=data.kept,
        groups=groups.astype(np.int64),
        indicators=tuple(data.columns[j] for j in swept),
        fit=found,
        unit=unit,
        mean_expression=observed_means(values),
        trend=inputs.method == "limma_trend",
        robust=settings["robust"],
    )
    return fit, screen


def screen_series_fit(
    screen: ScreenFit,
    contrasts: Contrasts,
    f_tests: Mapping[str, Sequence[str]] | None = None,
) -> tuple[ModeratedFit, dict[str, Table], dict[str, int]]:
    """The moderated tests of some contrasts of a screen's dose groups, such as one
    series' doses against the shared vehicle, as limma's ``contrasts.fit`` and
    ``eBayes`` give them on the fit of the whole design: each gene's estimates L'theta
    and their covariance from the swept fit, and the moderation of the group's
    residual variances, which every series' contrasts share. Returns the moderated
    fit, the table of each contrast and of each of ``f_tests``, as
    :func:`limma_voom` gives a group's, and the numerator df of each F-test.

    ``contrasts`` weigh the model's columns; their part on the kept columns is
    tested, and it may weigh only the dose groups' indicators.

    Raises:
        ValueError: If a contrast weighs a kept column that does not indicate a
            dose group, or the moderation fails.
    """
    position = {name: j for j, name in enumerate(screen.columns)}
    kept = contrasts.matrix[screen.kept]
    of_group = [position[name] for name in screen.indicators]
    others = np.delete(kept, of_group, axis=0)
    if np.any(others != 0.0):
        raise ValueError(
            "a screen's contrasts weigh only the indicators of its dose groups"
        )
    weights = kept[of_group]
    chosen = np.flatnonzero(np.any(weights != 0.0, axis=1))
    weights = weights[chosen]
    fit, unit = screen.fit, screen.unit
    effects = fit.group_effects[:, chosen]
    covariance = group_covariance(
        fit, screen.weights, screen.others, screen.groups, chosen
    )
    shared = group_covariance(unit, None, screen.others, screen.groups, chosen)[0]
    with np.errstate(invalid="ignore"):
        estimates = effects @ weights
    per_feature = np.einsum("ak,gab,bl->gkl", weights, covariance, weights)
    per_feature = (per_feature + per_feature.transpose(0, 2, 1)) / 2.0
    variances = np.diagonal(per_feature, axis1=1, axis2=2)
    contrast_fit = LinearModelFit(
        coefficients=estimates,
        stdev_unscaled=np.sqrt(np.maximum(variances, 0.0)),
        sigma=fit.sigma,
        df_residual=fit.df_residual,
        cov_coefficients=(
            weights.T @ shared @ weights + (weights.T @ shared @ weights).T
        )
        / 2.0,
        mean_expression=screen.mean_expression,
        coefficient_names=contrasts.names,
        design=screen.design,
        cov_coefficients_per_feature=per_feature,
        contrasts=kept,
    )
    moderated = moderated_statistics(
        contrast_fit, trend=screen.trend, robust=screen.robust
    )
    record = _GroupFit(screen.record.group_id, screen.record.used, [])
    _add_test_tables(record, screen.identity, moderated, f_tests)
    return moderated, record.tables, record.f_test_df1


def _fit_dream_group(
    inputs: GroupInputs, design: Design, g: int, *, keep: bool = False
) -> _GroupFit:
    """Fit one group by dream, or record why it cannot be fitted; with ``keep``,
    the record keeps the values, weights and tests of the fit."""
    cube, settings = inputs.cube, inputs.settings
    fit, data = prepare_group(_GroupFit, inputs, design, g, mixed=True)
    if data is None or data.mixed is None:
        return fit
    y = data.counts
    n_used, n_tested = y.shape
    with_counts = int(np.count_nonzero(y.any(axis=0)))
    if with_counts < 2:
        return fit.stop(
            "too_few_features",
            "the mean-variance trend of the precision weights needs at least two "
            f"features with counts, and {with_counts} of the {n_tested} features "
            f"tested {'has' if with_counts == 1 else 'have'} counts",
        )
    sizes = np.array(effective_library_sizes(y, None, data.factors))
    fraction = trend_span(settings["span"], n_tested)
    prior = None if data.prior is None else scaled_prior_weights(data.prior, y.shape)
    with thread_limit(settings["n_threads"]):
        try:
            weighted = _dream_weights(y, sizes, fraction, data.mixed, prior, True)
        except ValueError as error:  # the trend cannot give weights for these data
            return fit.stop("failed", f"voom with dream weights: {error}")
        model = _fit_mixed_model(weighted.log2_cpm, weighted.weights, False, data.mixed)
    fit.voom_span = weighted.span
    fitted = np.isfinite(model.residual_variance)
    # Differential expression always has contrasts to test.
    contrasts = cast(Contrasts, inputs.contrasts)
    names = tuple(contrasts.names[p] for p in data.estimable)
    # An estimable contrast is its kept part applied to the fit on the kept columns,
    # which are the model's coefficients.
    matrix = contrasts.matrix[np.ix_(data.kept, data.estimable)]
    use_kenward_roger = settings["df_method"] == "kenward_roger" or (
        settings["df_method"] == "adaptive" and n_used < _KENWARD_ROGER_SAMPLES
    )
    average = settings["kenward_roger_weights"] == "average"
    with thread_limit(settings["n_threads"]):
        parts = _dream_parts(model, use_kenward_roger, average, fitted, fit)
    tests = _contrast_tests(model, matrix, names, parts, average)
    try:
        moderated = _moderated_tests(
            tests, parts, robust=settings["robust"], trend=settings["trend"]
        )
    except ValueError as error:  # for example, no feature has a fit
        return fit.stop("failed", f"empirical Bayes moderation: {error}")
    adjusted = adjust_p_values(moderated.p_value, "bh", axis=0)

    fit.features_not_fitted = int(np.count_nonzero(~fitted))
    fit.features_not_converged = int(np.count_nonzero(fitted & ~model.converged))
    fit.df_residual = float(np.median(model.df_residual[fitted]))
    fit.df_prior = float(np.median(moderated.df_prior))
    fit.library_sizes = data.sizes
    fit.norm_factors = np.ones(n_used) if data.factors is None else data.factors
    fit.prior_weights = data.prior
    if keep:
        fit.values, fit.weights = weighted.log2_cpm, weighted.weights
        fit.voom, fit.moderated = weighted, moderated
    identity = _feature_identity(cube, fit.tested)
    for column, name in enumerate(names):
        fit.tables[name] = identity.with_columns(
            {
                "log2_fold_change": tests.estimate[:, column],
                "average_log2_cpm": model.mean_expression,
                "t": moderated.t[:, column],
                "df": moderated.df_total[:, column],
                "p_value": moderated.p_value[:, column],
                "adjusted_p_value": adjusted[:, column],
                "log_odds": moderated.log_odds[:, column],
                "z_statistic": moderated.z[:, column],
            }
        )

    def f_test(columns: list[int]) -> _FTest:
        # dream's F-test of these contrasts, from their own moderated tests.
        subset = _contrast_tests(
            model, matrix[:, columns], tuple(names[c] for c in columns), parts, average
        )
        found = _moderated_tests(
            subset, parts, robust=settings["robust"], trend=settings["trend"]
        )
        return _FTest(
            found.f_statistic,
            found.f_df1,
            found.f_df2,
            found.f_p_value,
            found.standardized_f_statistic,
        )

    _add_f_tests(
        fit,
        settings.get("f_tests"),
        names,
        identity,
        tests.estimate,
        model.mean_expression,
        f_test,
    )
    return fit


def _dream_parts(
    model: MixedModelFit,
    kenward_roger: bool,
    average_weight: bool,
    fitted: np.ndarray,
    fit: _GroupFit,
) -> InferenceParts:
    """The parts of the group's tests, with dream's choice of degrees of freedom.

    With Kenward-Roger's method, a feature whose adjusted covariance matrix is
    not positive definite or has a condition number above 1e6 takes Satterthwaite's
    parts, as dream does; ``fit`` records the method and how many features did.
    Call it within ``thread_limit``.
    """
    satterthwaite = satterthwaite_parts(model)
    if not kenward_roger:
        fit.df_method = "satterthwaite"
        return satterthwaite
    adjusted = kenward_roger_parts(model, average_weight)
    usable = np.all(np.isfinite(adjusted.covariance), axis=(1, 2))
    condition = np.full(usable.size, np.inf)
    if usable.any():
        values = np.linalg.eigvalsh(adjusted.covariance[usable])
        with np.errstate(divide="ignore", invalid="ignore"):
            condition[usable] = np.where(
                values[:, 0] > 0.0, values[:, -1] / values[:, 0], np.inf
            )
    fallback = fitted & ~(condition <= _CONDITION_LIMIT)
    fit.df_method = "kenward_roger"
    fit.features_satterthwaite_fallback = int(np.count_nonzero(fallback))
    return chosen_parts(adjusted, satterthwaite, fallback)


def _contrast_tests(
    model: MixedModelFit,
    matrix: np.ndarray,
    names: tuple[str, ...],
    parts: InferenceParts,
    average_weight: bool,
) -> FixedEffectTests:
    """The t-tests of the contrasts in the columns of ``matrix``, from ``parts``."""
    estimate, standard_error, t, df, p_value = contrast_tests(
        model.coefficients, parts, matrix
    )
    covariance = np.einsum("jc,gjk,kd->gcd", matrix, parts.covariance, matrix)
    kenward_roger = parts.method == "kenward_roger"
    return FixedEffectTests(
        fit=model,
        contrasts=matrix,
        contrast_names=names,
        df_method=parts.method,
        kenward_roger_weights=(
            ("average" if average_weight else "precision") if kenward_roger else None
        ),
        estimate=estimate,
        standard_error=standard_error,
        t=t,
        df=df,
        p_value=p_value,
        covariance=(covariance + np.swapaxes(covariance, 1, 2)) / 2.0,
    )


def _limma_f_test(moderated: ModeratedFit, columns: list[int]) -> _FTest:
    """limma's moderated F-test of some contrasts of a group's moderated fit: the
    F-statistic of those columns of its t-statistics, on the posterior variances
    that every contrast shares, so that nothing is fitted or moderated again."""
    fit = moderated.fit
    per_feature = fit.cov_coefficients_per_feature
    f_value, df1, df2, p_value = moderated_f_tests(
        moderated.t[:, columns],
        fit.cov_coefficients[np.ix_(columns, columns)],
        None if per_feature is None else per_feature[:, columns][:, :, columns],
        moderated.df_prior,
        fit.df_residual,
    )
    standardized = standardized_f_statistics(f_value, df1, df2, p_value)
    return _FTest(f_value, df1, df2, p_value, standardized)


def _add_f_tests(
    fit: _GroupFit,
    f_tests: Mapping[str, Sequence[str]] | None,
    names: Sequence[str],
    identity: Table,
    estimates: np.ndarray,
    mean_expression: np.ndarray,
    f_test: Callable[[list[int]], _FTest],
) -> None:
    """Add to a group's record the table of every F-test it can run, and why it
    cannot run the others.

    A group runs an F-test when it estimates all its contrasts: ``names`` are those
    it estimates, in the columns of ``estimates``, and ``f_test`` computes the
    method's F-test of the columns given.
    """
    for name, members in (f_tests or {}).items():
        missing = [member for member in members if member not in names]
        if missing:
            fit.not_estimable[name] = (
                "the samples of this group cannot estimate its contrast"
                f"{'' if len(missing) == 1 else 's'} {quoted(missing)}"
            )
            continue
        columns = [names.index(member) for member in members]
        test = f_test(columns)
        fit.f_test_df1[name] = test.df1
        fit.tables[name] = identity.with_columns(
            {
                **{
                    f"log2_fold_change_{member}": estimates[:, column]
                    for member, column in zip(members, columns, strict=True)
                },
                "average_log2_cpm": mean_expression,
                "f_statistic": test.f_statistic,
                "df": test.df2,
                "p_value": test.p_value,
                "adjusted_p_value": adjust_p_values(test.p_value, "bh"),
                "standardized_f_statistic": test.standardized_f_statistic,
            }
        )


def _voom_weights(
    y: np.ndarray,
    x: np.ndarray,
    factors: np.ndarray | None,
    prior: np.ndarray | None,
    settings: Mapping[str, Any],
    notes: list[str],
) -> VoomResult:
    """voom, with prior weights or sample quality weights when asked.

    The warnings of the quality weights are appended to ``notes``; voom alone gives
    none here, as the group has residual degrees of freedom and positive weights.
    """
    quality = settings["quality_weights"]
    if quality is None:
        # voom's weights times the prior weights, as edgeR's
        # voomLmFit(prior.weights = ...) forms them (found by probing).
        return voom(y, x, norm_factors=factors, span=settings["span"], weights=prior)
    counts, sizes, fraction = voom_inputs(
        y, x, None, factors, settings["span"], "limma_voom"
    )
    model = _variance_model(
        None, None, counts.shape[0], methods=("gene_by_gene", "reml"), **quality
    )
    weighted, given = _quality_weighted_voom(counts, x, sizes, fraction, model)
    notes.extend(given)
    return weighted


def _sample_quality(
    values: np.ndarray, x: np.ndarray, settings: Mapping[str, Any], notes: list[str]
) -> np.ndarray:
    """Sample quality weights of log-expression values, as limma's arrayWeights.

    Their warnings are appended to ``notes``.
    """
    model = _variance_model(
        None, None, values.shape[0], methods=("gene_by_gene", "reml"), **settings
    )
    log_variances, given = _estimate(values, x, None, model)
    notes.extend(given)
    weights: np.ndarray = _weights_of(log_variances)
    return weights


def _singular(settings: Mapping[str, Any]) -> str:
    """Why sample quality weights could not be estimated, and what to change."""
    return (
        "the information about the sample weights is singular: some samples carry no "
        "information about their variance, such as a sample that the design fits "
        "exactly, and quality_weights['prior_n'] "
        f"({settings['prior_n']:g}) is too small to make up for it; a larger prior_n "
        "keeps their weights near 1"
    )


def _adjust_across_groups(fits: list[_GroupFit], contrasts: Sequence[str]) -> None:
    """Add to each table the Benjamini-Hochberg adjustment of its contrast's p-values
    over every group that tests the contrast, after its ``adjusted_p_value``."""
    for contrast in contrasts:
        testing = [fit for fit in fits if contrast in fit.tables]
        if not testing:
            continue
        p_values = np.concatenate([fit.tables[contrast]["p_value"] for fit in testing])
        adjusted = adjust_p_values(p_values, "bh")
        start = 0
        for fit in testing:
            table = fit.tables[contrast]
            stop = start + len(table)
            columns: dict[str, Any] = {}
            for name in table.columns:
                columns[name] = table[name]
                if name == "adjusted_p_value":
                    columns[_ACROSS_GROUPS] = adjusted[start:stop]
            fit.tables[contrast] = Table(columns)
            start = stop


# Checks of the arguments.


def _contrasts_to_test(design: Design, contrasts: Any, function: str) -> Contrasts:
    # make_contrasts refuses contrasts that are or hold a numpy masked array.
    chosen = (
        design.contrasts if contrasts is None else make_contrasts(contrasts, design)
    )
    if not len(chosen):
        raise ValueError(
            f"{function} has no contrasts to test: the design has no named contrasts "
            "and none were given. Name them in the design, as in Design(samples, "
            "formula, contrasts={'stim_vs_ctrl': 'conditionstim'}), or pass "
            f"contrasts= in the same form; the design's columns are: "
            f"{', '.join(design.columns)}"
        )
    return chosen


def _f_test_setting(value: Any) -> dict[str, list[str]] | None:
    """The F-tests: a mapping of name to the names of its contrasts, or None."""
    reject_masked(value, "f_tests")
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(
            "f_tests must be a mapping of an F-test's name to the names of the "
            "contrasts it tests at once, such as {'time': ['t1_vs_t0', 't2_vs_t0']}, "
            f"or None, got {type(value).__name__}"
        )
    tests: dict[str, list[str]] = {}
    for name, members in value.items():
        if not isinstance(name, str):
            raise TypeError(f"f_tests must be keyed by names (str), got {name!r}")
        reject_masked(members, f"f_tests[{name!r}]")
        if isinstance(members, str) or not isinstance(members, Sequence | np.ndarray):
            raise TypeError(
                f"f_tests[{name!r}] must be a list of contrast names, got "
                f"{type(members).__name__}"
            )
        listed = list(members)
        if not listed or not all(isinstance(member, str) for member in listed):
            raise ValueError(
                f"f_tests[{name!r}] must name at least one contrast, as text, got "
                f"{listed!r}"
            )
        repeated = sorted({member for member in listed if listed.count(member) > 1})
        if repeated:
            raise ValueError(
                f"f_tests[{name!r}] names the contrast(s) {quoted(repeated)} more than "
                "once"
            )
        tests[name] = listed
    return tests or None


def _check_f_tests(f_tests: Mapping[str, Sequence[str]], tested: Contrasts) -> None:
    """Refuse F-tests of contrasts that are not tested, or named as a contrast."""
    for name, members in f_tests.items():
        if name in tested.names:
            raise ValueError(
                f"the F-test {name!r} has the name of a contrast; tables are found by "
                "name, so give it another"
            )
        unknown = [member for member in members if member not in tested.names]
        if unknown:
            raise ValueError(
                f"the F-test {name!r} names {quoted(unknown)}, which "
                f"{'is' if len(unknown) == 1 else 'are'} not among the contrasts "
                f"tested: {quoted(list(tested.names))}"
            )


def _sample_weight_settings(
    prior_weights: Any, quality_weights: Any, method: str
) -> dict[str, Any]:
    """The checked settings of the sample weights, which are alternatives."""
    prior_weight_setting(prior_weights)
    quality = _quality_settings(quality_weights, _QUALITY_METHODS[method])
    # edgeR's voomLmFit refuses prior weights together with estimated sample weights
    # (found by probing).
    if prior_weights is not None and quality is not None:
        raise ValueError(
            "give prior_weights or quality_weights, not both: quality weights "
            "estimate the precision of each sample from the data, and prior weights "
            "set it from the number of cells. limma's voomWithQualityWeights takes no "
            "prior weights, and edgeR's voomLmFit refuses the two together"
        )
    cells = None if prior_weights is None else "n_cells"
    return {"prior_weights": cells, "quality_weights": quality}


def _quality_settings(value: Any, method: str) -> dict[str, Any] | None:
    """The settings of sample quality weights: None, or limma's with changes."""
    reject_masked(value, "quality_weights")
    if value is None:
        return None
    if isinstance(value, bool | np.bool_):
        return {"method": method, **_QUALITY_DEFAULTS} if value else None
    if not isinstance(value, Mapping):
        raise TypeError(
            "quality_weights must be True, a mapping of settings such as "
            f"{{'method': 'reml'}}, or False or None for none, got "
            f"{type(value).__name__}"
        )
    settings = {"method": method, **_QUALITY_DEFAULTS}
    for name in value:
        if name not in settings:
            raise ValueError(
                f"quality_weights has the unknown setting {name!r}; the settings are "
                f"{', '.join(settings)}"
            )
    settings |= dict(value)
    return {
        "method": checked_choice(
            settings["method"], "quality_weights['method']", ("gene_by_gene", "reml")
        ),
        "prior_n": non_negative_number(
            settings["prior_n"], "quality_weights['prior_n']"
        ),
        "max_iterations": positive_integer(
            settings["max_iterations"], "quality_weights['max_iterations']"
        ),
        "tolerance": positive_finite_number(
            settings["tolerance"], "quality_weights['tolerance']"
        ),
    }


# Results.


def _summary_table(fits: list[_GroupFit], dream: bool) -> Table:
    columns: dict[str, Any] = {
        "group_id": text_column([fit.group_id for fit in fits]),
        "status": text_column([fit.status for fit in fits]),
        "reason": text_column([fit.reason for fit in fits]),
        "n_samples_used": np.array(
            [np.count_nonzero(fit.used) for fit in fits], dtype=np.int64
        ),
        "n_samples_left_out": np.array(
            [np.count_nonzero(~fit.used) for fit in fits], dtype=np.int64
        ),
        "n_features_tested": np.array(
            [fit.tested.size if fit.status == FITTED else 0 for fit in fits],
            dtype=np.int64,
        ),
        "df_residual": np.array([fit.df_residual for fit in fits], dtype=float),
        "df_prior": np.array([fit.df_prior for fit in fits], dtype=float),
    }
    if dream:
        # The degrees of freedom of the group's tests; empty where none were made.
        columns["df_method"] = text_column(
            [fit.df_method if fit.status == FITTED else "" for fit in fits]
        )
    columns["not_estimable"] = text_column(
        [", ".join(fit.not_estimable) for fit in fits]
    )
    return Table(columns)


# The provenance record.


def _group_record(
    fit: _GroupFit, sample_ids: np.ndarray, method: str, settings: Mapping[str, Any]
) -> dict[str, Any]:
    fitted = fit.status == FITTED
    record: dict[str, Any] = {
        "group_id": fit.group_id,
        "status": fit.status,
        "reason": fit.reason,
        "samples": sample_ids[fit.used].tolist(),
        "left_out": {
            sample_id: reason
            for sample_id, reason in zip(sample_ids.tolist(), fit.reasons, strict=True)
            if reason
        },
        "aliased_columns": list(fit.aliased),
        "not_estimable": dict(fit.not_estimable),
        "n_features_tested": int(fit.tested.size) if fitted else 0,
    }
    if method in ("limma_voom", "dream_voom"):
        # The span of the group's voom trend; null when voom did not run.
        record["voom_span"] = fit.voom_span
    if method == "dream_voom":
        # The tested features whose mixed model has no minimum, and those whose fit
        # stopped without converging; null when the group was not fitted.
        record["features_not_fitted"] = fit.features_not_fitted if fitted else None
        record["features_not_converged"] = (
            fit.features_not_converged if fitted else None
        )
        # The degrees of freedom of the tests and the features whose Kenward-Roger
        # tests fell back to Satterthwaite's; null when the group was not fitted.
        record["df_method"] = fit.df_method if fitted else None
        record["features_satterthwaite_fallback"] = (
            fit.features_satterthwaite_fallback if fitted else None
        )
    # The numerator degrees of freedom of each F-test the group ran; null when the
    # group was not fitted.
    record["f_test_df1"] = dict(fit.f_test_df1) if fitted else None
    # The sample weights of the fit, in the order of "samples"; null when not fitted.
    for key in ("prior_weights", "quality_weights"):
        if settings.get(key) is not None:
            weights = getattr(fit, key)
            record[key] = weights.tolist() if fitted and weights is not None else None
    record["warnings"] = list(fit.warnings)
    return record
