"""Whether a gene responds at a lower dose in one cell type than in another.

The cell types of a pseudobulk series come from the same samples, so one animal's
profiles in two cell types co-vary: in the TCDD-dosed mouse livers of GSE184506 the
profiles of the two hepatocyte zones of one mouse correlate at a median of 0.66 over
their genes. Two EC50 intervals read apart then misstate the difference between the
cell types, and no regulatory document defines a comparison of potency between cell
types. :func:`~cytepool.compare_potency` fits a gene's Hill curves in two cell types
of a :func:`~cytepool.dose_response` result together, with the covariance between the
two cell types' dose-group means taken from the samples they share, and reads the
ratio of their EC50s with its profile-likelihood interval, a test of equal potency
and, at a margin set in advance, a test of equivalence, under three fits: a shared
shape, as in the parallel-curve assays of relative potency (Slob 2002), where the
ratio is that of the doses giving any change; a shared Hill slope; and free shapes
(Ritz et al. 2006), each with a test of what it shares against free shapes
(https://docs.nygen.io/CytePool/statistics/potency#potency-between-cell-types).

References:
    Slob W (2002). Dose-response modeling of continuous endpoints. Toxicological
    Sciences 66, 298-312. doi:10.1093/toxsci/66.2.298

    Ritz C, Cedergreen N, Jensen JE, Streibig JC (2006). Relative potency in
    nonsimilar dose-response curves. Weed Science 54, 407-412.
    doi:10.1614/WS-05-185R.1

    Zellner A (1962). An efficient method of estimating seemingly unrelated
    regressions and tests for aggregation bias. Journal of the American Statistical
    Association 57, 348-368. doi:10.1080/01621459.1962.10480664

    Schuirmann DJ (1987). A comparison of the two one-sided tests procedure and the
    power approach for assessing the equivalence of average bioavailability. Journal
    of Pharmacokinetics and Biopharmaceutics 15, 657-680. doi:10.1007/BF01068419

    Berger RL, Hsu JC (1996). Bioequivalence trials, intersection-union tests and
    equivalence confidence sets. Statistical Science 11, 283-319.
    doi:10.1214/ss/1032280304

    GraphPad Software (2026). Fitting the ratio of two EC50 values. FAQ 901, read
    2026-12-01. https://www.graphpad.com/support/faqid/901/
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import numpy.typing as npt

from ._columns import text_column
from ._doses import dose_group_column
from ._jit import by_chunks, thread_limit
from ._masked_arrays import read_only, reject_masked
from ._messages import close_matches, quoted
from ._sample_scores import value_kind
from .dose_designs import INFERENTIAL
from .dose_responses import CURVES, VEHICLE_MEAN, DoseResponseResult, gene_rows
from .stats._benchmark_dose_search import SCAN_PER_DECADE
from .stats._dose_curve_models import (
    GRID_SIZES,
    LOG_LOGISTIC,
    DoseScale,
    bounds,
    grid,
    model_of,
)
from .stats._potency_ratio_search import (
    N_FITS,
    potency_ratios_parallel,
    potency_ratios_serial,
)
from .stats._shared_sample_covariance import (
    correlation_df,
    cross_block,
    group_design,
    joint_covariance,
    mean_operators,
    residual_correlation,
    shared_positions,
)
from .stats.distributions import f_ppf, f_sf, t_sf
from .stats.dose_curves import CONSTANT, DoseCurveFits
from .stats.multiple_testing import adjust_p_values
from .stats.potency import (
    ABOVE,
    BELOW,
    HILL_CURVES,
    NO_CURVE,
    WITHIN,
    beyond_bends,
    graphpad_terms,
    hill_at_bounds,
)
from .table import Table

__all__ = ["PotencyComparison", "compare_potency"]

FloatArray = npt.NDArray[np.float64]

FITS = ("shared_shape", "shared_slope", "free")
"""The fits of each gene, in the order of the tables: one Hill slope and one maximal
change for both cell types, one Hill slope, and free shapes."""
LEVEL = 0.95
SHAPE_LEVEL = 0.1
"""The level at which the printout counts shape and lack-of-fit tests, as the
reading order reads them."""
FDR = 0.05
# The sets whose Hill curve has EC50s bounded away from 0.
_SETS = ("ll4", "dromics", "dosefinding")
# The log EC50s of the grid at each point of a ratio's profile, four times as dense as
# the fits' grid: a curve of slope s whose EC50 the held ratio puts near a dose has a
# basin about 1 / s wide in log EC50.
PROFILE_LOCATIONS = 4 * GRID_SIZES["locations"]
# The parameters of each fit: two levels and the change or changes, then the slopes
# and EC50s.
_PARAMETERS = (6, 7, 8)


@dataclass(frozen=True, eq=False, repr=False)
class PotencyComparison:
    """The EC50 ratios of genes between two cell types, from
    :func:`~cytepool.compare_potency`.

    Arrays have one row per gene, in the order given; those of the fits a column per
    fit, in the order ``shared_shape``, ``shared_slope``, ``free``; those of the
    curves a last axis per cell type, in the order of ``groups``. They are
    read-only.
    https://docs.nygen.io/CytePool/statistics/potency#potency-between-cell-types
    explains how to read them.

    Attributes:
        groups: The two cell types; each ratio is the first's EC50 over the second's.
        model_set: The result's set of curves.
        model: The Hill curve compared, ``"ll4"`` or ``"sigmoid_emax"``.
        variance: The variance mode of the result's curves.
        unit: The dose axis's unit, of the EC50s.
        equivalence_fold: The margin of the equivalence test, None without it.
        n_shared_samples: The samples both cell types fitted.
        feature_ids: ``(n_genes,)`` the genes' ids.
        symbols: ``(n_genes,)`` their symbols; None when the cube has none.
        residual_correlation: ``(n_genes,)`` the correlation of the two cell types'
            standardised residuals over the shared samples; NaN without them.
        correlation_df: ``(n_genes,)`` tau, its degrees of freedom; 0 without shared
            samples.
        df: ``(n_genes,)`` the denominator degrees of freedom of the tests and
            intervals: the smaller of the two cell types' and, with shared samples,
            of tau.
        passes_gate: ``(n_genes, 2)`` the gate's call in each cell type; None where
            the gate did not run in both.
        not_compared: ``(n_genes,)`` why a gene's rows are NaN, empty where it was
            compared.
        objective: ``(n_genes, 3)`` Q of each fit, the weighted sum of squares of the
            stacked means about the curves.
        ec50_ratio, ec50_ratio_lower, ec50_ratio_upper: ``(n_genes, 3)`` the ratio
            and its two-sided 95% profile-likelihood interval, 0 or infinity at an
            open end, NaN where the profile found a better curve than the fit.
        p_value, adjusted_p_value: ``(n_genes, 3)`` the F-test of a ratio of 1, and
            Benjamini-Hochberg's adjustment over the genes within each fit.
        shape_p_value: ``(n_genes, 3)`` the F-test of the fit against free shapes,
            NaN for free shapes.
        lack_of_fit_p_value: ``(n_genes, 3)`` the F-test of the fit against free
            dose-group means in both cell types.
        equivalence_p_value, adjusted_equivalence_p_value: ``(n_genes, 3)`` the two
            one-sided tests of a ratio within [1/fold, fold]; None without a fold.
        profile_short: ``(n_genes, 3)`` whether a profile found a curve better than
            the fit, whose interval and tests are then not computed.
        ec50, hill_slope, bottom_plateau, top_plateau: ``(n_genes, 3, 2)`` each cell
            type's curve, as the result's table ``"ec50s"`` reads it.
        ec50_status: ``(n_genes, 3, 2)`` where each EC50 lies, ``"within the
            doses"``, ``"below the lowest dose"``, ``"above the top dose"``, or
            ``"no curve"``.
        two_doses_beyond_each_bend: ``(n_genes, 3, 2)`` Sebaugh's condition for
            reporting an EC50.
        parameters_at_bounds: ``(n_genes, 3, 2)`` ``"ec50"``, ``"hill_slope"`` or
            both, where the curve sits at a bound or within 0.01% of it.
    """

    groups: tuple[str, str]
    model_set: str
    model: str
    variance: str
    unit: str
    equivalence_fold: float | None
    n_shared_samples: int
    feature_ids: np.ndarray
    symbols: np.ndarray | None
    residual_correlation: FloatArray
    correlation_df: FloatArray
    df: FloatArray
    passes_gate: np.ndarray | None
    not_compared: np.ndarray
    objective: FloatArray
    ec50_ratio: FloatArray
    ec50_ratio_lower: FloatArray
    ec50_ratio_upper: FloatArray
    p_value: FloatArray
    adjusted_p_value: FloatArray
    shape_p_value: FloatArray
    lack_of_fit_p_value: FloatArray
    equivalence_p_value: FloatArray | None
    adjusted_equivalence_p_value: FloatArray | None
    profile_short: np.ndarray
    ec50: FloatArray
    hill_slope: FloatArray
    bottom_plateau: FloatArray
    top_plateau: FloatArray
    ec50_status: np.ndarray
    two_doses_beyond_each_bend: np.ndarray
    parameters_at_bounds: np.ndarray

    def table(self, name: str = "ratios") -> Table:
        """Return the ratios or the curves as a table.

        ``"ratios"``: one row per gene and fit, genes in the order given and each
        gene's fits in the order ``shared_shape``, ``shared_slope``, ``free``:
        ``feature_id``, ``symbol`` (when the cube has one), ``fit``, ``ec50_ratio``,
        ``ec50_ratio_lower``, ``ec50_ratio_upper``, ``p_value``, ``adjusted_p_value``,
        ``shape_p_value``, ``lack_of_fit_p_value``, ``df``, ``residual_correlation``,
        ``passes_both_gates`` (where the gate ran in both cell types),
        ``ec50s_within_the_doses`` (both EC50s from the lowest positive dose to the
        top dose), ``parameters_at_bounds`` (each with its cell type, or
        ``"shared"`` for a shared slope, such as ``"hill_slope (shared)"``), and
        with a fold ``equivalence_p_value`` and ``adjusted_equivalence_p_value``.

        ``"curves"``: one row per gene, fit and cell type: ``feature_id``,
        ``symbol``, ``fit``, ``group_id``, ``ec50``, ``hill_slope``,
        ``bottom_plateau``, ``top_plateau``, ``ec50_status``, ``passes_gate`` (where
        the gate ran in both cell types), ``two_doses_beyond_each_bend`` and
        ``parameters_at_bounds``, as a row of the result's table ``"ec50s"``.

        Raises:
            TypeError: If ``name`` is not a string.
            ValueError: If ``name`` is not ``"ratios"`` or ``"curves"``.
        """
        if not isinstance(name, str):
            raise TypeError(f"name must be 'ratios' or 'curves' (str), got {name!r}")
        if name not in ("ratios", "curves"):
            raise ValueError(
                f"no table {name!r}; the tables are 'ratios' and 'curves'"
                + close_matches(name, ["ratios", "curves"])
            )
        return self._ratios() if name == "ratios" else self._curves()

    def _genes(self, repeat: int) -> dict[str, np.ndarray]:
        columns = {"feature_id": np.repeat(self.feature_ids, repeat)}
        if self.symbols is not None:
            columns["symbol"] = np.repeat(self.symbols, repeat)
        return columns

    def _ratios(self) -> Table:
        n = self.feature_ids.size
        columns: dict[str, Any] = self._genes(N_FITS)
        columns["fit"] = text_column(list(FITS) * n)
        for column in (
            "ec50_ratio",
            "ec50_ratio_lower",
            "ec50_ratio_upper",
            "p_value",
            "adjusted_p_value",
            "shape_p_value",
            "lack_of_fit_p_value",
        ):
            columns[column] = np.asarray(getattr(self, column)).ravel()
        columns["df"] = np.repeat(self.df, N_FITS)
        columns["residual_correlation"] = np.repeat(self.residual_correlation, N_FITS)
        if self.passes_gate is not None:
            columns["passes_both_gates"] = np.repeat(
                self.passes_gate.all(axis=1), N_FITS
            )
        columns["ec50s_within_the_doses"] = (
            (self.ec50_status == WITHIN).all(axis=2).ravel()
        )
        columns["parameters_at_bounds"] = text_column(
            [
                _bounds_text(self.parameters_at_bounds[g, fit], fit, self.groups)
                for g in range(n)
                for fit in range(N_FITS)
            ]
        )
        if self.equivalence_p_value is not None:
            assert self.adjusted_equivalence_p_value is not None
            columns["equivalence_p_value"] = self.equivalence_p_value.ravel()
            columns["adjusted_equivalence_p_value"] = (
                self.adjusted_equivalence_p_value.ravel()
            )
        return Table(columns)

    def _curves(self) -> Table:
        n = self.feature_ids.size
        columns: dict[str, Any] = self._genes(2 * N_FITS)
        columns["fit"] = text_column(list(np.repeat(FITS, 2)) * n)
        columns["group_id"] = text_column(list(self.groups) * (N_FITS * n))
        for column in ("ec50", "hill_slope", "bottom_plateau", "top_plateau"):
            columns[column] = np.asarray(getattr(self, column)).ravel()
        columns["ec50_status"] = text_column(self.ec50_status.ravel().tolist())
        if self.passes_gate is not None:
            columns["passes_gate"] = np.repeat(self.passes_gate, N_FITS, axis=0).ravel()
        columns["two_doses_beyond_each_bend"] = np.asarray(
            self.two_doses_beyond_each_bend
        ).ravel()
        columns["parameters_at_bounds"] = text_column(
            self.parameters_at_bounds.ravel().tolist()
        )
        return Table(columns)

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        values = {item.name: getattr(self, item.name) for item in fields(self)}
        return (_read_only_comparison, (values,))

    def __repr__(self) -> str:
        n = self.feature_ids.size
        first, second = self.groups
        lines = [
            f"PotencyComparison ({self.model} curves of the {self.model_set!r} set, "
            f"{self.variance} variance): EC50 of {first!r} over {second!r}, "
            f"{n:,} gene{'' if n == 1 else 's'}, {self.n_shared_samples:,} shared "
            "samples"
        ]
        compared = self.not_compared == ""
        if self.n_shared_samples and compared.any():
            lines.append(
                "  residual correlation: median "
                f"{np.nanmedian(self.residual_correlation[compared]):.2f}, on "
                f"{np.median(self.correlation_df[compared]):.3g} degrees of freedom"
            )
        for fit, name in enumerate(FITS):
            lines.append(f"  {name}: " + self._fit_counts(fit, compared))
        missing = int(np.count_nonzero(~compared))
        if missing:
            reasons = sorted(set(self.not_compared[~compared].tolist()))
            lines.append(
                f"  not compared: {missing:,} gene{'' if missing == 1 else 's'}: "
                + "; ".join(reasons)
            )
        if n == 1 and compared[0]:
            for fit, name in enumerate(FITS):
                lines.append(f"  {name} ratio: " + _ratio_text(self, 0, fit))
        return "\n".join(lines)

    def _fit_counts(self, fit: int, compared: np.ndarray) -> str:
        adjusted = self.adjusted_p_value[:, fit]
        ratio = self.ec50_ratio[:, fit]
        with np.errstate(invalid="ignore"):
            below = int(np.count_nonzero((adjusted <= FDR) & (ratio < 1.0)))
            above = int(np.count_nonzero((adjusted <= FDR) & (ratio > 1.0)))
            misfit = int(
                np.count_nonzero(self.lack_of_fit_p_value[:, fit] < SHAPE_LEVEL)
            )
        parts = [f"ratio below 1 at 5% FDR {below:,}, above 1 {above:,}"]
        if fit != len(FITS) - 1:
            with np.errstate(invalid="ignore"):
                shape = int(np.count_nonzero(self.shape_p_value[:, fit] < SHAPE_LEVEL))
            parts.append(f"shape differs from free shapes (p < 0.1) {shape:,}")
            below = int(
                np.count_nonzero(compared & np.isnan(self.shape_p_value[:, fit]))
            )
            if below:
                parts.append(
                    f"shape test not computed {below:,} (the fit lay below free "
                    "shapes, which nest it)"
                )
        parts.append(f"lack of fit (p < 0.1) {misfit:,}")
        bounded = int(
            np.count_nonzero((self.parameters_at_bounds[:, fit] != "").any(axis=1))
        )
        outside = int(
            np.count_nonzero(
                compared & ~(self.ec50_status[:, fit] == WITHIN).all(axis=1)
            )
        )
        parts.append(f"a parameter at a bound {bounded:,}")
        parts.append(f"an EC50 outside the doses {outside:,}")
        if self.equivalence_p_value is not None:
            assert self.adjusted_equivalence_p_value is not None
            with np.errstate(invalid="ignore"):
                equivalent = int(
                    np.count_nonzero(self.adjusted_equivalence_p_value[:, fit] <= FDR)
                )
            parts.append(
                f"within {self.equivalence_fold:g}-fold at 5% FDR {equivalent:,}"
            )
        short = int(np.count_nonzero(self.profile_short[:, fit]))
        if short:
            parts.append(
                f"intervals not computed {short:,} (the profile found a curve "
                "better than the fit)"
            )
        return "; ".join(parts)


def _read_only_comparison(values: dict[str, Any]) -> PotencyComparison:
    """A PotencyComparison of read-only arrays, as compare_potency builds it; pickled
    comparisons are rebuilt by it."""
    frozen: dict[str, Any] = {
        name: read_only(value) if isinstance(value, np.ndarray) else value
        for name, value in values.items()
    }
    return PotencyComparison(**frozen)


def _bounds_text(flags: np.ndarray, fit: int, groups: tuple[str, str]) -> str:
    """The parameters of a fit at a bound, each with its cell type, a shared slope
    once, as ``"hill_slope (shared)"``."""
    parts = []
    for j, group in enumerate(groups):
        for name in str(flags[j]).split(", "):
            if not name:
                continue
            if name == "hill_slope" and fit != FITS.index("free"):
                label = "hill_slope (shared)"
            else:
                label = f"{name} ({group})"
            if label not in parts:
                parts.append(label)
    return ", ".join(parts)


def _ratio_text(found: PotencyComparison, gene: int, fit: int) -> str:
    """A fit's ratio with its interval and p-value, for the printout."""
    ratio = found.ec50_ratio[gene, fit]
    low, high = found.ec50_ratio_lower[gene, fit], found.ec50_ratio_upper[gene, fit]
    interval = (
        "interval not computed"
        if math.isnan(low)
        else f"95% interval {low:.3g} to {high:.3g}"
    )
    return f"{ratio:.3g}, {interval}, p {found.p_value[gene, fit]:.2g}"


def compare_potency(
    result: DoseResponseResult,
    groups: Sequence[str],
    *,
    genes: str | Sequence[str],
    equivalence_fold: float | None = None,
) -> PotencyComparison:
    """Test whether genes respond at a lower dose in one cell type than in another.

    For each gene, its Hill curves in two cell types of a
    :func:`~cytepool.dose_response` result fitted together, by generalised least
    squares on the two cell types' dose-group means stacked, with their covariance:
    each cell type's own, as its curves read it, and between the cell types the
    covariance from the samples they share, from the correlation of their
    standardised residuals over those samples (seemingly unrelated regressions;
    Zellner 1962). The ratio is the first cell type's EC50 over the second's, below 1
    where the first responds at lower doses, with its two-sided 95%
    profile-likelihood interval and the F-test of a ratio of 1, under three fits:

    - ``"shared_shape"``: one Hill slope and one maximal change, each cell type its
      own level at dose 0, so that one curve is the other shifted along log dose
      and the ratio is that of the doses giving any change, benchmark doses at an
      absolute benchmark response included, as in parallel-curve assays of
      relative potency (Slob 2002) and Prism's EC50 shift, which shares the levels
      too (GraphPad FAQ 901).
    - ``"shared_slope"``: one Hill slope, each cell type its own maximal change;
      the ratio is that of the half-maximal doses.
    - ``"free"``: free shapes; the ratio of half-maximal doses of curves that need
      not be parallel, which differs from the ratio at other levels of response
      (Ritz et al. 2006).

    Each fit has the F-test of what it shares against free shapes
    (``shape_p_value``) and of the curves against free dose-group means
    (``lack_of_fit_p_value``). Read the shared shape where both tests give p above
    0.1, then the shared slope where its shape test does, and free shapes
    otherwise; better, choose the fit before seeing the data where the question
    allows, since choosing it by a test moves the coverage of the interval. The
    curves are fitted together, so the cross-covariance moves each cell type's
    EC50s: the free fit's EC50s equal each cell type's own only when the cell types
    share no sample. With ``equivalence_fold``, the two one-sided tests of a ratio
    within [1/fold, fold] (Schuirmann 1987), each from the deviance over its null
    region, and their larger p-value (Berger and Hsu 1996).

    The tests and intervals read F(1, df), df the smaller of the two cell types'
    degrees of freedom and, with shared samples, of tau, those of the correlation.
    Each call computes the two cell types' fits again (:meth:`DoseResponseResult.fit
    <cytepool.DoseResponseResult.fit>`, the time of their analyses), then takes
    about 0.5 s of computing per gene for the three fits and their intervals, shared
    among the analysis's threads; results do not depend on the threads.
    https://docs.nygen.io/CytePool/statistics/potency#potency-between-cell-types
    explains the fits, the covariance and how to read them.

    Args:
        result: A :func:`~cytepool.dose_response` result of a cube's genes with
            ``models`` ``"ll4"``, ``"dromics"`` or ``"dosefinding"``, whose Hill
            curve (``"ll4"``, or the sigmoid Emax model) is compared, in any variance
            mode.
        groups: The two cell types, in order: the ratio is the first's EC50 over
            the second's.
        genes: A feature id or symbol, or a list of them, each with curves in both
            cell types.
        equivalence_fold: None for no equivalence test, or a factor above 1, such
            as 3, which the ratio must lie within.

    Returns:
        The ratios, tests and curves of each gene under each fit.

    Raises:
        TypeError: If ``result`` is not a DoseResponseResult, ``groups`` is not a
            list of two cell types (str), ``genes`` is not a feature id or symbol or
            a list of them, or ``equivalence_fold`` is not a real number.
        ValueError: If the result tests scores or the composition of cell types,
            ran ``rules``, has no curves or curves of ``"epa"`` or
            ``"bmdexpress"``, or weighted or moderated curves with limma's
            approximate standard errors; the two cell types are not distinct; a cell
            type supports only description or was not fitted, or its Hill curve was
            not fitted; ``genes`` is empty or names a gene twice; or
            ``equivalence_fold`` is not finite and above 1.
        KeyError: If a cell type was not checked or has no curves, or a gene has
            no curves in a cell type; the message says why.
    """
    if not isinstance(result, DoseResponseResult):
        raise TypeError(
            f"result must be a DoseResponseResult, got {type(result).__name__}"
        )
    _check_result(result)
    first, second = _checked_groups(result, groups)
    fold = _checked_fold(equivalence_fold)
    reject_masked(genes, "genes")
    if isinstance(genes, Sequence) and not isinstance(genes, str) and not genes:
        raise ValueError("genes is empty; name at least one gene to compare")
    sides = [_CellType.of(result, group) for group in (first, second)]
    rows = [gene_rows(genes, side.features, side.group, "fitted") for side in sides]
    ids = sides[0].features["feature_id"][rows[0]].tolist()
    if len(set(ids)) < len(ids):
        repeated = sorted({gene for gene in ids if ids.count(gene) > 1})
        raise ValueError(
            f"genes names {quoted(repeated)} more than once; name each gene once"
        )
    for side, found in zip(sides, rows, strict=True):
        side.rows = found
    return _compare(result, sides, fold)


def _check_result(result: DoseResponseResult) -> None:
    """Refuse results whose curves cannot be compared."""
    kind = value_kind(result.provenance["scores"])
    if kind is not None:
        raise ValueError(
            f"result tests {kind.description}; compare_potency compares the curves "
            "of a cube's genes, whose samples' fits give the covariance between "
            "cell types"
        )
    settings = result.settings
    if settings.get("rules") is not None:
        raise ValueError(
            f"result ran rules={settings['rules']!r}, whose curves read the rule "
            "set's own values of its genes; run dose_response with models='ll4', "
            "without rules"
        )
    model_set = settings.get("models")
    if model_set is None:
        raise ValueError(
            "result has no curves: dose_response ran without models; run it with "
            "models='ll4'"
        )
    if model_set not in _SETS:
        raise ValueError(
            f"the Hill model of {model_set!r} can put its EC50 at 0, a step at dose "
            "0, where the ratio of two EC50s is 0, infinite or undefined; run "
            "dose_response with models='ll4', whose EC50s start at a hundredth of "
            "the lowest positive dose"
        )
    analysis = result.provenance.get("analysis_settings") or {}
    if (
        settings["variance"] != CONSTANT
        and analysis.get("contrast_standard_errors") == "limma"
    ):
        raise ValueError(
            f"variance={settings['variance']!r} curves with limma's approximate "
            "standard errors (contrast_standard_errors='limma') read a covariance "
            "of the means other than the fit's, to which the covariance between "
            "cell types would not belong; leave contrast_standard_errors out, for "
            "the exact default"
        )


def _checked_groups(result: DoseResponseResult, groups: Any) -> tuple[str, str]:
    """Two distinct cell types of the result, each tested with replicates."""
    reject_masked(groups, "groups")
    if isinstance(groups, str) or not isinstance(groups, Sequence | np.ndarray):
        raise TypeError(
            "groups must be a list of two cell types (str), such as "
            f"['Central Hepatocytes', 'Portal Hepatocytes'], got {groups!r}"
        )
    named = list(groups)
    if len(named) != 2 or not all(isinstance(group, str) for group in named):
        raise TypeError(f"groups must be a list of two cell types (str), got {named!r}")
    if named[0] == named[1]:
        raise ValueError(
            f"groups names {named[0]!r} twice; name two cell types to compare"
        )
    checked = list(result.groups)
    for group in named:
        if group not in checked:
            raise KeyError(
                f"no cell type {group!r} was checked; cell types are: "
                f"{quoted(checked)}{close_matches(group, checked)}"
            )
        entry = next(e for e in result.provenance["groups"] if e["group_id"] == group)
        if entry["status"] != INFERENTIAL or not entry["tested"]:
            why = entry["reason"] or entry["status"]
            raise ValueError(
                f"{group!r} was not tested with replicates ({entry['status']}: {why}), "
                "and intervals and tests of its potency need the variance between "
                "replicates"
            )
    return named[0], named[1]


def _checked_fold(fold: Any) -> float | None:
    """The equivalence margin, a finite factor above 1, or None."""
    if fold is None:
        return None
    if isinstance(fold, bool) or not isinstance(
        fold, int | float | np.integer | np.floating
    ):
        raise TypeError(
            f"equivalence_fold must be a real number, such as 3.0, got {fold!r}"
        )
    value = float(fold)
    if not (math.isfinite(value) and value > 1.0):
        raise ValueError(
            "equivalence_fold must be finite and above 1, the factor within which "
            f"the EC50 ratio counts as equivalent, such as 3.0; got {value!r}"
        )
    return value


class _CellType:
    """One cell type's curve data, its genes and the gate's calls, and its fit's
    values and model, for the genes compared."""

    def __init__(
        self, group: str, fits: DoseCurveFits, curves: Table, name: str
    ) -> None:
        self.group = group
        self.fits = fits
        self.model = name
        self.features = curves.select(
            [column for column in ("feature_id", "symbol") if column in curves]
        )
        self.gate = (
            np.asarray(curves["passes_gate"], dtype=bool)
            if "passes_gate" in curves
            else None
        )
        self.reasons = np.asarray(curves["not_fitted_reason"].tolist(), dtype=object)
        self.rows = np.zeros(0, dtype=np.intp)

    @classmethod
    def of(cls, result: DoseResponseResult, group: str) -> "_CellType":
        fits = result.curve_fits(group)
        name = HILL_CURVES[fits.model_set]
        if name not in fits.models:
            raise ValueError(
                f"the {name} curve was not fitted in {group!r}: "
                f"{fits.models_not_fitted[name]}"
            )
        curves = result.table(group, CURVES)
        hill = curves.filter(np.asarray(curves["model"].tolist()) == name)
        return cls(group, fits, hill, name)

    @classmethod
    def of_fits(
        cls, group: str, fits: DoseCurveFits, feature_ids: Sequence[str]
    ) -> "_CellType":
        """A cell type of curves fitted by :func:`fit_dose_curves`, each of its genes
        compared, in order."""
        name = HILL_CURVES[fits.model_set]
        m = fits.models.index(name)
        curves = Table(
            {
                "feature_id": text_column(list(feature_ids)),
                "not_fitted_reason": text_column(
                    np.asarray(fits.not_fitted_reason)[:, m].tolist()
                ),
            }
        )
        side = cls(group, fits, curves, name)
        side.rows = np.arange(len(feature_ids), dtype=np.intp)
        return side


def _compare(
    result: DoseResponseResult, sides: list[_CellType], fold: float | None
) -> PotencyComparison:
    """The covariance of the genes' means from the two cell types' fits, then their
    comparison."""
    found = [_fit_data(result, side) for side in sides]
    covariance = _shared_covariance(sides, found)
    settings = result.provenance.get("analysis_settings") or {}
    return _compare_curves(
        sides,
        covariance,
        fold,
        settings.get("n_threads"),
        result.dose.unit,
        result.settings["variance"],
    )


@dataclass(frozen=True)
class _Covariance:
    """The covariance of each gene's stacked means, ``(n_genes, K, K)``, with the
    correlation and its degrees of freedom tau that its cross block reads, and the
    samples the cell types share."""

    covariance: FloatArray
    correlation: FloatArray
    tau: FloatArray
    n_shared: int


def _shared_covariance(sides: list[_CellType], found: list["_FitData"]) -> _Covariance:
    """Each cell type's own covariance of its means on the diagonal, and between them
    the covariance from the samples they share."""
    one, two = sides
    n_genes = one.rows.size
    shared1, shared2 = shared_positions(found[0].samples, found[1].samples)
    scale = [np.asarray(side.fits.covariance_scale[side.rows]) for side in sides]
    with np.errstate(invalid="ignore", divide="ignore"):
        if shared1.size:
            correlation = residual_correlation(
                found[0].residuals, found[1].residuals, shared1, shared2
            )
            tau = correlation_df(
                found[0].projection, found[1].projection, shared1, shared2
            )
        else:
            correlation = np.full(n_genes, np.nan)
            tau = np.zeros(n_genes)
        cross = cross_block(
            found[0].operators,
            found[1].operators,
            shared1,
            shared2,
            correlation,
            np.sqrt(scale[0]),
            np.sqrt(scale[1]),
        )
    covariance = joint_covariance(
        np.asarray(one.fits.covariance[one.rows]),
        scale[0],
        np.asarray(two.fits.covariance[two.rows]),
        scale[1],
        cross,
    )
    return _Covariance(covariance, correlation, tau, int(shared1.size))


def _compare_curves(
    sides: list[_CellType],
    covariance: _Covariance,
    fold: float | None,
    n_threads: int | None,
    unit: str,
    variance: str,
) -> PotencyComparison:
    """The three fits of each gene's curves in the two cell types, with the
    covariance of their means, and their tests."""
    one, two = sides
    n_genes = one.rows.size
    df = np.minimum(
        np.asarray(one.fits.df[one.rows], dtype=np.float64),
        np.asarray(two.fits.df[two.rows], dtype=np.float64),
    )
    shared = covariance.n_shared > 0
    if shared:
        df = np.minimum(df, covariance.tau)
    reasons = _not_compared(sides, covariance.correlation, df, shared)
    roots = np.zeros_like(covariance.covariance)
    for g in np.flatnonzero(reasons == ""):
        try:
            factor = np.linalg.cholesky(covariance.covariance[g])
        except np.linalg.LinAlgError:
            reasons[g] = (
                "the covariance of the two cell types' means is not positive "
                "definite, as a correlation of 1 between them makes it"
            )
            continue
        roots[g] = np.tril(np.linalg.inv(factor))
    active = reasons == ""
    with np.errstate(invalid="ignore"):
        thresholds = np.where(
            active, np.asarray(f_ppf(LEVEL, 1.0, np.where(active, df, 1.0))), np.nan
        )
    means = np.concatenate(
        [np.asarray(one.fits.means[one.rows]), np.asarray(two.fits.means[two.rows])],
        axis=1,
    )
    search = _Search.of(sides, fold)
    phi = np.full((n_genes, N_FITS, 4), np.nan)
    alpha = np.full((n_genes, N_FITS, 4), np.nan)
    objective = np.full((n_genes, N_FITS), np.nan)
    converged = np.zeros((n_genes, N_FITS), dtype=bool)
    ends = np.full((n_genes, N_FITS, 2), np.nan)
    zero = np.full((n_genes, N_FITS), np.nan)
    equivalence = np.full((n_genes, N_FITS, 2), np.nan)
    short = np.zeros((n_genes, N_FITS), dtype=bool)
    with thread_limit(n_threads):
        by_chunks(
            potency_ratios_parallel,
            potency_ratios_serial,
            (
                search.pair,
                np.ascontiguousarray(roots),
                np.ascontiguousarray(means),
                _separate_starts(sides),
                np.ascontiguousarray(thresholds),
                active,
                phi,
                alpha,
                objective,
                converged,
                ends,
                zero,
                equivalence,
                short,
            ),
            n_genes,
        )
    return _comparison(
        sides,
        unit,
        variance,
        fold,
        covariance,
        df,
        reasons,
        (phi, alpha, objective, ends, zero, equivalence, short),
    )


class _FitData:
    """A cell type's samples and, for the genes compared, the operators of its means,
    the projections on its residuals and its standardised residuals."""

    def __init__(
        self,
        samples: list[str],
        operators: FloatArray,
        projection: FloatArray,
        residuals: FloatArray,
    ) -> None:
        self.samples = samples
        self.operators = operators
        self.projection = projection
        self.residuals = residuals


def _fit_data(result: DoseResponseResult, side: _CellType) -> _FitData:
    """The cell type's fit, computed again, as its curves read it: under constant
    variance each gene's values against the samples' dose groups, without weights;
    otherwise the fit's model and weights, with its means of the dose groups, the
    vehicle's mean at the samples' average of the design's other terms and each
    dose's difference from it."""
    fit = result.fit(side.group)
    axis = result.dose
    doses = np.asarray(side.fits.doses, dtype=np.float64)
    ids = side.features["feature_id"][side.rows].tolist()
    column_of = {
        feature: column
        for column, feature in enumerate(fit.features["feature_id"].tolist())
    }
    columns = np.array([column_of[feature] for feature in ids], dtype=np.intp)
    values = np.asarray(fit.log2_cpm, dtype=np.float64)[:, columns]
    samples = fit.samples["sample_id"].tolist()
    if result.settings["variance"] == CONSTANT:
        design = group_design(
            np.asarray(fit.samples[axis.column], dtype=np.float64), doses
        )
        operators, projection, residuals = mean_operators(
            design, np.eye(doses.size), None, values
        )
        return _FitData(samples, operators, projection, residuals)
    linear = fit.moderated.fit
    names = [VEHICLE_MEAN] + [dose_group_column(axis.column, d) for d in doses[1:]]
    contrasts = np.asarray(linear.contrasts, dtype=np.float64)[
        :, [linear.coefficient_names.index(name) for name in names]
    ]
    # The vehicle's mean and each dose's difference from it, to the dose-group means.
    to_means = np.eye(doses.size)
    to_means[:, 0] = 1.0
    weights = fit.weights
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim == 2:
            weights = weights[:, columns]
    operators, projection, residuals = mean_operators(
        np.asarray(linear.design, dtype=np.float64),
        to_means @ contrasts.T,
        weights,
        values,
    )
    return _FitData(samples, operators, projection, residuals)


def _not_compared(
    sides: list[_CellType], correlation: FloatArray, df: FloatArray, shared: bool
) -> np.ndarray:
    """Why each gene cannot be compared: its Hill curve was not fitted in a cell
    type, or its correlation cannot be estimated; empty where it can."""
    n = sides[0].rows.size
    out = np.full(n, "", dtype=object)
    for side in sides:
        for g, row in enumerate(side.rows):
            reason = str(side.reasons[row])
            if reason and not out[g]:
                out[g] = (
                    f"its {side.model} curve was not fitted in {side.group!r}: {reason}"
                )
    if shared:
        for g in range(n):
            if out[g]:
                continue
            if not math.isfinite(correlation[g]) or not df[g] > 0.0:
                out[g] = (
                    "its residuals over the shared samples leave no degrees of "
                    "freedom for the correlation between the cell types"
                )
    return out


class _Search:
    """What the compiled search reads of the pair: the stacked log doses, the grids
    of slopes and of each cell type's log EC50s, the bounds, the scan of log ratios,
    the size of the profiles' grid and the equivalence margin."""

    def __init__(self, pair: tuple[Any, ...], kind: int) -> None:
        self.pair = pair
        self.kind = kind

    @classmethod
    def of(cls, sides: list[_CellType], fold: float | None) -> "_Search":
        model_set = sides[0].fits.model_set
        kind = model_of(model_set, sides[0].model).kind
        slope, ec50 = (0, 3) if kind == LOG_LOGISTIC else (3, 2)
        slopes, logs, edges = [], [], []
        for side in sides:
            scale = DoseScale.of(np.asarray(side.fits.doses))
            points, inner = grid(kind, scale, model_set)
            if kind == LOG_LOGISTIC:  # (slope, EC50), the EC50 fastest
                slopes.append(points[::inner, 0])
                ec50s = points[:inner, 1]
            else:  # (EC50, slope), the slope fastest
                slopes.append(points[:inner, 1])
                ec50s = points[::inner, 0]
            logs.append(np.log(ec50s))
            low, high = bounds(kind, scale, model_set)
            edges.append((low[slope], high[slope], low[ec50], high[ec50]))
        # The slope's bounds and grid do not depend on the doses.
        limits = np.array(
            [
                edges[0][0],
                edges[0][1],
                math.log(edges[0][2]),
                math.log(edges[0][3]),
                math.log(edges[1][2]),
                math.log(edges[1][3]),
            ]
        )
        lowest, highest = limits[2] - limits[5], limits[3] - limits[4]
        n_scan = int(math.ceil((highest - lowest) / math.log(10.0) * SCAN_PER_DECADE))
        scan = np.linspace(lowest, highest, n_scan + 1)
        doses = np.concatenate([np.asarray(side.fits.doses) for side in sides])
        with np.errstate(divide="ignore"):
            log_x = np.where(
                doses > 0.0, np.log(np.where(doses > 0.0, doses, 1.0)), -np.inf
            )
        pair = (
            np.ascontiguousarray(log_x),
            int(sides[0].fits.doses.size),
            np.ascontiguousarray(slopes[0]),
            np.ascontiguousarray(logs[0]),
            np.ascontiguousarray(logs[1]),
            limits,
            scan,
            PROFILE_LOCATIONS,
            math.nan if fold is None else math.log(fold),
        )
        return cls(pair, kind)


def _separate_starts(sides: list[_CellType]) -> FloatArray:
    """phi = (s_1, s_2, ln e_1, ln e_2) of each cell type's own Hill fit, a start of
    the free fit."""
    out = np.full((sides[0].rows.size, 4), np.nan)
    for j, side in enumerate(sides):
        fits = side.fits
        m = fits.models.index(side.model)
        slope, ec50 = ("b", "e") if side.model == "ll4" else ("h", "ed50")
        parameters = np.asarray(fits.parameters[side.rows, m])
        out[:, j] = parameters[:, fits.parameter_names.index(slope)]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, 2 + j] = np.log(parameters[:, fits.parameter_names.index(ec50)])
    return out


def _comparison(
    sides: list[_CellType],
    unit: str,
    variance: str,
    fold: float | None,
    covariance: _Covariance,
    df: FloatArray,
    reasons: np.ndarray,
    outputs: tuple[Any, ...],
) -> PotencyComparison:
    """The tests, flags and curves of the search's fits."""
    phi, alpha, objective, ends, zero, equivalence, short = outputs
    correlation, tau = covariance.correlation, covariance.tau
    one, two = sides
    k = one.fits.doses.size + two.fits.doses.size
    active = reasons == ""
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        ratio = np.exp(phi[:, :, 2] - phi[:, :, 3])
        lower = np.where(short, np.nan, ends[:, :, 0])
        upper = np.where(short, np.nan, ends[:, :, 1])
        dfs = np.broadcast_to(df[:, None], ratio.shape)
        p_value = np.where(
            short, np.nan, np.asarray(f_sf(np.maximum(zero, 0.0), 1.0, dfs))
        )
        shape = np.full(ratio.shape, np.nan)
        free = objective[:, 2]
        for fit, q in ((0, 2.0), (1, 1.0)):
            gap = objective[:, fit] - free
            statistic = np.where(gap < -1e-6, np.nan, np.maximum(gap, 0.0)) / q
            shape[:, fit] = np.asarray(f_sf(statistic, q, df))
        spare = np.array([k - p for p in _PARAMETERS], dtype=np.float64)
        lack = np.where(
            spare > 0.0,
            np.asarray(
                f_sf(objective / np.maximum(spare, 1.0), np.maximum(spare, 1.0), dfs)
            ),
            np.nan,
        )
        if fold is None:
            equivalent = None
        else:
            sides_p = np.asarray(t_sf(equivalence, dfs[:, :, None]))
            equivalent = np.where(short, np.nan, np.max(sides_p, axis=2))
    ratio = np.where(active[:, None], ratio, np.nan)
    terms = _curve_terms(sides, phi, alpha, active)
    symbols = (
        np.asarray(one.features["symbol"][one.rows].tolist(), dtype=object)
        if "symbol" in one.features
        else None
    )
    gate = None
    if one.gate is not None and two.gate is not None:
        gate = np.column_stack([one.gate[one.rows], two.gate[two.rows]])
    return PotencyComparison(
        groups=(one.group, two.group),
        model_set=one.fits.model_set,
        model=one.model,
        variance=variance,
        unit=unit,
        equivalence_fold=fold,
        n_shared_samples=covariance.n_shared,
        feature_ids=read_only(
            np.asarray(one.features["feature_id"][one.rows].tolist(), dtype=object)
        ),
        symbols=None if symbols is None else read_only(symbols),
        residual_correlation=read_only(np.where(active, correlation, np.nan)),
        correlation_df=read_only(np.asarray(tau, dtype=np.float64)),
        df=read_only(np.asarray(df, dtype=np.float64)),
        passes_gate=None if gate is None else read_only(gate),
        not_compared=read_only(reasons),
        objective=read_only(objective),
        ec50_ratio=read_only(ratio),
        ec50_ratio_lower=read_only(lower),
        ec50_ratio_upper=read_only(upper),
        p_value=read_only(p_value),
        adjusted_p_value=read_only(adjust_p_values(p_value, "bh", axis=0)),
        shape_p_value=read_only(shape),
        lack_of_fit_p_value=read_only(lack),
        equivalence_p_value=None if equivalent is None else read_only(equivalent),
        adjusted_equivalence_p_value=None
        if equivalent is None
        else read_only(adjust_p_values(equivalent, "bh", axis=0)),
        profile_short=read_only(short),
        **terms,
    )


def _curve_terms(
    sides: list[_CellType], phi: FloatArray, alpha: FloatArray, active: np.ndarray
) -> dict[str, np.ndarray]:
    """Each cell type's curve under each fit as the table ``"ec50s"`` reads it: the
    EC50, Hill slope, plateaus, where the EC50 lies, Sebaugh's condition and the
    parameters at a bound."""
    n = phi.shape[0]
    out: dict[str, np.ndarray] = {
        "ec50": np.full((n, N_FITS, 2), np.nan),
        "hill_slope": np.full((n, N_FITS, 2), np.nan),
        "bottom_plateau": np.full((n, N_FITS, 2), np.nan),
        "top_plateau": np.full((n, N_FITS, 2), np.nan),
        "ec50_status": np.full((n, N_FITS, 2), NO_CURVE, dtype=object),
        "two_doses_beyond_each_bend": np.zeros((n, N_FITS, 2), dtype=bool),
        "parameters_at_bounds": np.full((n, N_FITS, 2), "", dtype=object),
    }
    for j, side in enumerate(sides):
        fits = side.fits
        kind = model_of(fits.model_set, side.model).kind
        positive = fits.doses[fits.doses > 0.0]
        for fit in range(N_FITS):
            level = alpha[:, fit, j]
            change = alpha[:, fit, 2] if fit == 0 else alpha[:, fit, 2 + j]
            slope = phi[:, fit, j]
            with np.errstate(invalid="ignore", over="ignore"):
                ec50 = np.exp(phi[:, fit, 2 + j])
            theta = (
                np.column_stack([slope, level + change, level, ec50])
                if kind == LOG_LOGISTIC
                else np.column_stack([level, change, ec50, slope])
            )
            theta[~active] = np.nan
            values, hill_slope, bottom, top = graphpad_terms(kind, theta)
            status = np.full(n, NO_CURVE, dtype=object)
            with np.errstate(invalid="ignore"):
                status[active & (values < positive[0])] = BELOW
                status[active & (values > fits.doses[-1])] = ABOVE
                status[
                    active & (values >= positive[0]) & (values <= fits.doses[-1])
                ] = WITHIN
            out["ec50"][:, fit, j] = values
            out["hill_slope"][:, fit, j] = hill_slope
            out["bottom_plateau"][:, fit, j] = bottom
            out["top_plateau"][:, fit, j] = top
            out["ec50_status"][:, fit, j] = status
            out["two_doses_beyond_each_bend"][:, fit, j] = beyond_bends(
                values, hill_slope, positive
            )
            flags = hill_at_bounds(fits, kind, theta)
            flags[~active] = ""
            out["parameters_at_bounds"][:, fit, j] = flags
    return {name: read_only(value) for name, value in out.items()}
