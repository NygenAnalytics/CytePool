"""Whether a gene responds at a lower dose in one cell type than in another.

The cell types of a pseudobulk series come from the same samples, so one animal's
profiles in two cell types co-vary: in the TCDD-dosed mouse livers of GSE184506 the
residuals of the two hepatocyte zones' profiles of one mouse correlate at a median of
0.70 over the genes of the repository's fixture that pass both zones' gates. Two EC50
intervals read apart then misstate the difference between the cell types, and no
regulatory document defines a comparison of potency between cell types.
:func:`~cytepool.compare_potency` fits a gene's Hill curves in two cell types of a
:func:`~cytepool.dose_response` result together, with the covariance between the two
cell types' dose-group means taken from the samples they share, and reads the ratio of
their EC50s with its profile-likelihood interval, a test of equal potency and, at a
margin set in advance, a test of equivalence, under three fits: a shared shape, as in
the parallel-curve assays of relative potency (Slob 2002), where the ratio is that of
the doses giving any change; a shared Hill slope; and free shapes (Ritz et al. 2006),
each with a test of what it shares against free shapes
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

    Golub GH, Pereyra V (1973). The differentiation of pseudo-inverses and nonlinear
    least squares problems whose variables separate. SIAM Journal on Numerical
    Analysis 10, 413-432. doi:10.1137/0710036

    Kaufman L (1975). A variable projection method for solving separable nonlinear
    least squares problems. BIT 15, 49-57. doi:10.1007/BF01932995

    Brent RP (1973). Algorithms for Minimization without Derivatives. Prentice-Hall,
    Englewood Cliffs.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import numpy.typing as npt
from numba import prange

from ._columns import text_column
from ._dose_series import refuse_series
from ._doses import dose_group_column
from ._jit import by_chunks, jit, jit_numpy_errors, thread_limit
from ._linear_algebra import cholesky, cholesky_solve
from ._masked_arrays import read_only, reject_masked
from ._messages import close_matches, quoted
from ._options import real_number
from ._sample_scores import value_kind
from .dose_designs import INFERENTIAL
from .dose_responses import CURVES, VEHICLE_MEAN, DoseResponseResult, gene_rows
from .stats._benchmark_dose_search import (
    ABOVE_FIT,
    HELD,
    MAX_CARRIED,
    MAX_ITERATIONS,
    ROOT_TOLERANCE,
    SCAN_PER_DECADE,
    STOP,
    root_point,
    root_start,
    root_update,
)
from .stats._dose_curve_models import (
    FREE,
    GRID_SIZES,
    LOG_LOGISTIC,
    DoseScale,
    bounds,
    grid,
    logistic,
    model_of,
)
from .stats._dose_curve_search import (
    STARTS,
    grid_minima,
    point_fit,
    projected_columns,
    whiten,
)
from .stats.distributions import f_ppf, f_sf, t_sf
from .stats.dose_curves import CONSTANT, DoseCurveFits, fit_dose_curves
from .stats.multiple_testing import adjust_p_values
from .stats.potency import HILL_CURVES, WITHIN, hill_readings
from .table import Table

__all__ = ["PotencyComparison", "compare_potency"]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]

FITS = ("shared_shape", "shared_slope", "free_shapes")
"""The fits of each gene, in the order of the tables: one Hill slope and one maximal
change for both cell types, one Hill slope, and free shapes."""
LEVEL = 0.95
SHAPE_LEVEL = 0.1
"""The level at which the printout counts shape and lack-of-fit tests, as the
reading order reads them."""
FDR = 0.05
NOT_COMPARED = "not compared"
"""The status of a cell type's curve, fitted, of a gene that was not compared."""
# The sets whose Hill curve has EC50s bounded away from 0.
_SETS = ("ll4", "dromics", "dosefinding")
# The log EC50s of the grid at each point of a ratio's profile, four times as dense as
# the fits' grid: a curve of slope s whose EC50 the held ratio puts near a dose has a
# basin about 1 / s wide in log EC50.
PROFILE_LOCATIONS = 4 * GRID_SIZES["locations"]
# The parameters of each fit: two levels and the change or changes, then the slopes
# and EC50s.
_PARAMETERS = (6, 7, 8)
# An SD at most this many times a gene's largest mean is 0 to rounding, as the dose
# tests' check of genes that do not vary reads it.
_ROUNDING = 64.0 * float(np.finfo(np.float64).eps)
# The smallest eigenvalue of the stacked means' correlation matrix below which their
# covariance counts as singular: a correlation of 1 or -1 between the cell types'
# residuals, which Cholesky's factor can pass by rounding alone.
_SINGULAR = 1e-10


@dataclass(frozen=True, eq=False, repr=False)
class PotencyComparison:
    """The EC50 ratios of genes between two cell types, from
    :func:`~cytepool.compare_potency`.

    Arrays have one row per gene, in the order given; those of the fits a column per
    fit, in the order ``shared_shape``, ``shared_slope``, ``free_shapes``; those of
    the curves a last axis per cell type, in the order of ``groups``. They are
    read-only. A gene that was not compared has NaN in every row and its reason in
    ``not_compared_reason``.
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
        correlation_df: ``(n_genes,)`` the degrees of freedom of the correlation:
            the residuals' expected cross-product over the shared samples in units of
            the correlation, n - K when every sample is shared; 0 without shared
            samples.
        df: ``(n_genes,)`` the denominator degrees of freedom of the tests and
            intervals: the smaller of the two cell types' and, with shared samples,
            of ``correlation_df``.
        passes_gate: ``(n_genes, 2)`` the gate's call in each cell type; None where
            the gate did not run in both.
        not_compared_reason: ``(n_genes,)`` why a gene was not compared, empty where
            it was.
        weighted_sum_of_squares: ``(n_genes, 3)`` each fit's sum of squares of the
            stacked means about the curves, weighted by the inverse of their
            covariance.
        converged: ``(n_genes, 3)`` False where a fit's refinement stopped at its
            iteration limit before converging; such a fit is read as it stands.
        ec50_ratio: ``(n_genes, 3)`` the first cell type's EC50 over the second's.
        ec50_ratio_lower: ``(n_genes, 3)`` the lower end of its two-sided 95%
            profile-likelihood interval, 0 at an open end, NaN where the profile
            found a better curve than the fit.
        ec50_ratio_upper: ``(n_genes, 3)`` the upper end, infinity at an open end.
        p_value: ``(n_genes, 3)`` the F-test of a ratio of 1.
        adjusted_p_value: ``(n_genes, 3)`` Benjamini-Hochberg's adjustment of
            ``p_value`` over the genes within each fit.
        shape_p_value: ``(n_genes, 3)`` the F-test of the fit against free shapes,
            NaN for free shapes.
        lack_of_fit_p_value: ``(n_genes, 3)`` the F-test of the fit against free
            dose-group means in both cell types.
        equivalence_p_value: ``(n_genes, 3)`` the two one-sided tests of a ratio
            within [1/fold, fold]; None without a fold.
        adjusted_equivalence_p_value: ``(n_genes, 3)`` their Benjamini-Hochberg
            adjustment over the genes within each fit; None without a fold.
        interval_not_computed: ``(n_genes, 3)`` whether a profile found a curve
            better than the fit, so that the fit was not the minimum; its interval
            and tests of equal potency and equivalence are then NaN.
        ec50: ``(n_genes, 3, 2)`` each cell type's EC50, defined as in
            ``table(group, "ec50s")``, from the joint fit.
        hill_slope: ``(n_genes, 3, 2)`` each cell type's Hill slope, in GraphPad
            Prism's sign.
        bottom_plateau: ``(n_genes, 3, 2)`` each cell type's lower plateau.
        top_plateau: ``(n_genes, 3, 2)`` each cell type's upper plateau.
        ec50_status: ``(n_genes, 3, 2)`` where each EC50 lies, ``"within the
            doses"``, ``"below the lowest dose"`` or ``"above the top dose"``;
            ``"no curve"`` for a cell type without a Hill curve or a fit that found
            none, and ``"not compared"`` for the other cell type of a gene that was
            not compared.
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
    not_compared_reason: np.ndarray
    weighted_sum_of_squares: FloatArray
    converged: np.ndarray
    ec50_ratio: FloatArray
    ec50_ratio_lower: FloatArray
    ec50_ratio_upper: FloatArray
    p_value: FloatArray
    adjusted_p_value: FloatArray
    shape_p_value: FloatArray
    lack_of_fit_p_value: FloatArray
    equivalence_p_value: FloatArray | None
    adjusted_equivalence_p_value: FloatArray | None
    interval_not_computed: np.ndarray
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
        gene's fits in the order ``shared_shape``, ``shared_slope``, ``free_shapes``:
        ``feature_id``, ``symbol`` (when the cube has one), ``fit``, ``ec50_ratio``,
        ``ec50_ratio_lower``, ``ec50_ratio_upper``, ``p_value``, ``adjusted_p_value``,
        ``shape_p_value``, ``lack_of_fit_p_value``, ``df``, ``residual_correlation``,
        ``passes_both_gates`` (where the gate ran in both cell types),
        ``ec50s_within_the_doses`` (both EC50s from the lowest positive dose to the
        top dose), ``parameters_at_bounds`` (each with its cell type, or
        ``"shared"`` for a shared slope, such as ``"hill_slope (shared)"``),
        ``converged``, ``not_compared_reason``, and with a fold
        ``equivalence_p_value`` and ``adjusted_equivalence_p_value``.

        ``"curves"``: one row per gene, fit and cell type: ``feature_id``,
        ``symbol``, ``fit``, ``group_id``, ``ec50``, ``hill_slope``,
        ``bottom_plateau``, ``top_plateau``, ``ec50_status``, ``passes_gate`` (where
        the gate ran in both cell types), ``two_doses_beyond_each_bend``,
        ``parameters_at_bounds`` and ``not_compared_reason``, as a row of the
        result's table ``"ec50s"``.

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
        columns: dict[str, Any] = self._genes(_N_FITS)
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
        columns["df"] = np.repeat(self.df, _N_FITS)
        columns["residual_correlation"] = np.repeat(self.residual_correlation, _N_FITS)
        if self.passes_gate is not None:
            columns["passes_both_gates"] = np.repeat(
                self.passes_gate.all(axis=1), _N_FITS
            )
        columns["ec50s_within_the_doses"] = (
            (self.ec50_status == WITHIN).all(axis=2).ravel()
        )
        columns["parameters_at_bounds"] = text_column(
            [
                _bounds_text(self.parameters_at_bounds[g, fit], fit, self.groups)
                for g in range(n)
                for fit in range(_N_FITS)
            ]
        )
        columns["converged"] = np.asarray(self.converged).ravel()
        columns["not_compared_reason"] = text_column(
            np.repeat(self.not_compared_reason, _N_FITS).tolist()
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
        columns: dict[str, Any] = self._genes(2 * _N_FITS)
        columns["fit"] = text_column(list(np.repeat(FITS, 2)) * n)
        columns["group_id"] = text_column(list(self.groups) * (_N_FITS * n))
        for column in ("ec50", "hill_slope", "bottom_plateau", "top_plateau"):
            columns[column] = np.asarray(getattr(self, column)).ravel()
        columns["ec50_status"] = text_column(self.ec50_status.ravel().tolist())
        if self.passes_gate is not None:
            columns["passes_gate"] = np.repeat(
                self.passes_gate, _N_FITS, axis=0
            ).ravel()
        columns["two_doses_beyond_each_bend"] = np.asarray(
            self.two_doses_beyond_each_bend
        ).ravel()
        columns["parameters_at_bounds"] = text_column(
            self.parameters_at_bounds.ravel().tolist()
        )
        columns["not_compared_reason"] = text_column(
            np.repeat(self.not_compared_reason, 2 * _N_FITS).tolist()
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
        compared = self.not_compared_reason == ""
        if self.n_shared_samples and compared.any():
            lines.append(
                "  residual correlation: median "
                f"{np.nanmedian(self.residual_correlation[compared]):.2f}, on "
                f"{np.median(self.correlation_df[compared]):.3g} degrees of freedom"
            )
        for fit, name in enumerate(FITS):
            lines.append(f"  {name}: " + self._fit_counts(fit, compared))
        if compared.any():
            lines.append("  " + self._reading_order_counts(compared))
        missing = int(np.count_nonzero(~compared))
        if missing:
            reasons = sorted(set(self.not_compared_reason[~compared].tolist()))
            lines.append(
                f"  not compared: {missing:,} gene{'' if missing == 1 else 's'}: "
                + "; ".join(reasons)
            )
        if n == 1 and compared[0]:
            for fit, name in enumerate(FITS):
                lines.append(f"  {name} ratio: " + _ratio_text(self, 0, fit))
        return "\n".join(lines)

    def _fit_counts(self, fit: int, compared: np.ndarray) -> str:
        """The genes of one fit that each check counts, over every gene compared."""
        adjusted = self.adjusted_p_value[:, fit]
        ratio = self.ec50_ratio[:, fit]
        with np.errstate(invalid="ignore"):
            below = int(np.count_nonzero((adjusted <= FDR) & (ratio < 1.0)))
            above = int(np.count_nonzero((adjusted <= FDR) & (ratio > 1.0)))
            misfit = int(
                np.count_nonzero(self.lack_of_fit_p_value[:, fit] < SHAPE_LEVEL)
            )
        parts = [f"{below:,} below 1 and {above:,} above at 5% FDR"]
        if fit != _FREE_SHAPES:
            with np.errstate(invalid="ignore"):
                shape = int(np.count_nonzero(self.shape_p_value[:, fit] < SHAPE_LEVEL))
            parts.append(f"{shape:,} with a shape unlike free shapes (p < 0.1)")
            untested = int(
                np.count_nonzero(compared & np.isnan(self.shape_p_value[:, fit]))
            )
            if untested:
                parts.append(
                    f"{untested:,} without a shape test (the fit lay below free "
                    "shapes, which nest it)"
                )
        parts.append(f"{misfit:,} with lack of fit (p < 0.1)")
        bounded = int(
            np.count_nonzero((self.parameters_at_bounds[:, fit] != "").any(axis=1))
        )
        outside = int(
            np.count_nonzero(
                compared & ~(self.ec50_status[:, fit] == WITHIN).all(axis=1)
            )
        )
        parts.append(f"{bounded:,} with a parameter at a bound")
        parts.append(f"{outside:,} with an EC50 outside the doses")
        if self.equivalence_p_value is not None:
            assert self.adjusted_equivalence_p_value is not None
            with np.errstate(invalid="ignore"):
                equivalent = int(
                    np.count_nonzero(self.adjusted_equivalence_p_value[:, fit] <= FDR)
                )
            parts.append(
                f"{equivalent:,} within {self.equivalence_fold:g}-fold at 5% FDR"
            )
        stopped = int(np.count_nonzero(compared & ~self.converged[:, fit]))
        if stopped:
            parts.append(f"{stopped:,} stopped at the iteration limit")
        short = int(np.count_nonzero(self.interval_not_computed[:, fit]))
        if short:
            parts.append(
                f"{short:,} without an interval (a profile found a curve better than "
                "the fit)"
            )
        return "; ".join(parts)

    def _reading_order_counts(self, compared: np.ndarray) -> str:
        """The genes the reading order reads under each fit, and those whose ratio
        there differs from 1 at 5% FDR."""
        order = _reading_order(self)[compared]
        rows = np.flatnonzero(compared)
        with np.errstate(invalid="ignore"):
            differs = int(np.count_nonzero(self.adjusted_p_value[rows, order] <= FDR))
        read = np.bincount(order, minlength=_N_FITS)
        return (
            f"reading order: {read[0]:,} read under {FITS[0]}, {read[1]:,} under "
            f"{FITS[1]} and {read[2]:,} under {FITS[2]}; {differs:,} of them with a "
            "ratio that differs from 1 at 5% FDR"
        )


def _reading_order(found: PotencyComparison) -> IntArray:
    """The fit the documented reading order reads for each gene: the shared shape
    where its shape and lack-of-fit tests give p of 0.1 or more, then the shared slope
    where its shape test does, and free shapes otherwise."""
    with np.errstate(invalid="ignore"):
        shape = (found.shape_p_value[:, _SHARED_SHAPE] >= SHAPE_LEVEL) & (
            found.lack_of_fit_p_value[:, _SHARED_SHAPE] >= SHAPE_LEVEL
        )
        slope = found.shape_p_value[:, _SHARED_SLOPE] >= SHAPE_LEVEL
    return np.where(shape, _SHARED_SHAPE, np.where(slope, _SHARED_SLOPE, _FREE_SHAPES))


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
            if name == "hill_slope" and fit != _FREE_SHAPES:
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
      too (GraphPad FAQ 901). Relative potency in a bioassay is the inverse, the
      second cell type's EC50 over the first's.
    - ``"shared_slope"``: one Hill slope, each cell type its own maximal change;
      the ratio is that of the half-maximal doses.
    - ``"free_shapes"``: the ratio of half-maximal doses of curves that need not be
      parallel, which differs from the ratio at other levels of response (Ritz et
      al. 2006).

    Each fit has the F-test of what it shares against free shapes
    (``shape_p_value``) and of the curves against free dose-group means
    (``lack_of_fit_p_value``). Read the shared shape where both tests give p of 0.1
    or more, then the shared slope where its shape test does, and free shapes
    otherwise; where the row read has a lack-of-fit p below 0.1, its ratio is
    approximate. Better, choose the fit before seeing the data where the question
    allows, since choosing it by a test moves the coverage of the interval. At a true
    ratio of 1, the shared fits' test of equal potency rejected in 5.9% of genes at
    9 dose groups x 3 with changes of 6 to 12 SDs, in 6% to 7% at 2 replicates or 5
    doses, and in 10% to 12% with changes of 2 to 4 SDs, where the free shapes' test
    rejected in 3% or less; for weak responses, read a shared fit's p-value near 0.05
    as borderline. The curves are fitted together, so the covariance between the cell
    types moves each cell type's EC50s: the free shapes' EC50s equal each cell type's
    own only when the cell types share no sample, and where a curve misses its means
    they can move far from them, so compare them with ``table(group, "ec50s")``
    before reading them as each cell type's own. With ``equivalence_fold``, the two
    one-sided tests of a ratio within [1/fold, fold] (Schuirmann 1987), each from the
    deviance over its null region, and their larger p-value (Berger and Hsu 1996).

    The tests and intervals read F(1, df), df the smaller of the two cell types'
    degrees of freedom and, with shared samples, of the correlation's
    (``correlation_df``). Each call computes the two cell types' fits again
    (:meth:`DoseResponseResult.fit <cytepool.DoseResponseResult.fit>`, the time of
    their analyses), then takes about 0.6 s of computing per gene on 2 threads for
    the three fits, their intervals and the equivalence test; the genes are shared
    among the analysis's threads, and results do not depend on the threads.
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
            cell types. Name genes that pass the gate in both cell types: a flat
            gene's EC50 is arbitrary, and so is a ratio of two. Each gene costs
            about 0.6 s.
        equivalence_fold: None for no equivalence test, or a factor above 1, such
            as 3, which the ratio must lie within.

    Returns:
        The ratios, tests and curves of each gene under each fit.

    Raises:
        TypeError: If ``result`` is not a DoseResponseResult, ``groups`` is not a
            list of cell types (str), ``genes`` is not a feature id or symbol or a
            list of them, or ``equivalence_fold`` is not a real number.
        ValueError: If the result tests scores or the composition of cell types,
            ran ``rules``, has no curves or curves of ``"epa"`` or
            ``"bmdexpress"``, or weighted or moderated curves with limma's
            approximate standard errors; ``groups`` does not name two distinct cell
            types; a cell type supports only description or was not fitted, or its
            Hill curve was not fitted; ``genes`` is empty, names a gene twice, or
            names a symbol that is a different gene in each cell type; or
            ``equivalence_fold`` is not finite and above 1, or lies beyond the
            ratios the two cell types' EC50 bounds allow.
        KeyError: If a cell type was not checked, or genes have no curves in a cell
            type; the message names them all.
    """
    if not isinstance(result, DoseResponseResult):
        raise TypeError(
            f"result must be a DoseResponseResult, got {type(result).__name__}"
        )
    _check_result(result)
    first, second = _checked_groups(result, groups)
    _check_standard_errors(result)
    fold = _checked_fold(equivalence_fold)
    sides = _cell_types(result, (first, second), _named_genes(genes))
    return _compare(result, sides, fold)


def _check_result(result: DoseResponseResult) -> None:
    """Refuse results whose curves cannot be compared."""
    refuse_series(
        result.settings,
        "compare_potency",
        "compare_potency compares the EC50s of two cell types of one series: run "
        "dose_response with models on one series' samples, with a design of them, "
        "and compare its cell types; EC50s are not compared between series yet",
    )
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


def _check_standard_errors(result: DoseResponseResult) -> None:
    """Refuse weighted and moderated curves whose covariance is limma's
    approximation, to which the covariance between cell types would not belong."""
    variance = result.settings["variance"]
    analysis = result.provenance["analysis_settings"]
    if variance != CONSTANT and analysis.get("contrast_standard_errors") == "limma":
        raise ValueError(
            f"variance={variance!r} curves with limma's approximate standard errors "
            "(contrast_standard_errors='limma') read a covariance of the means other "
            "than the fit's, to which the covariance between cell types would not "
            "belong; leave contrast_standard_errors out, for the exact default"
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
    if not all(isinstance(group, str) for group in named):
        raise TypeError(f"groups must be a list of two cell types (str), got {named!r}")
    if len(named) != 2:
        raise ValueError(
            f"groups names {len(named)} cell type{'' if len(named) == 1 else 's'}; "
            "compare_potency compares two at a time, such as "
            "['Central Hepatocytes', 'Portal Hepatocytes']"
        )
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
    value = real_number(fold, "equivalence_fold")
    if not (math.isfinite(value) and value > 1.0):
        raise ValueError(
            "equivalence_fold must be finite and above 1, the factor within which "
            f"the EC50 ratio counts as equivalent, such as 3.0; got {value!r}"
        )
    return value


def _named_genes(genes: Any) -> list[str]:
    """The genes named, as a list of feature ids or symbols."""
    reject_masked(genes, "genes")
    if isinstance(genes, str):
        return [genes]
    if isinstance(genes, Mapping) or not isinstance(genes, Sequence | np.ndarray):
        raise TypeError(
            "genes must be a feature id or symbol, or a list of them, naming the "
            "genes to compare, such as those that pass the gate in both cell types; "
            f"got {type(genes).__name__}"
        )
    named = genes.tolist() if isinstance(genes, np.ndarray) else list(genes)
    if not named:
        raise ValueError("genes is empty; name at least one gene to compare")
    for gene in named:
        if not isinstance(gene, str):
            raise TypeError(
                "genes must be feature ids or symbols (str), got "
                f"{type(gene).__name__} {gene!r}"
            )
    return named


class _CellType:
    """One cell type's curve data, and for the genes compared their rows of its Hill
    curves' table, with its genes, the gate's calls and why a curve was not
    fitted."""

    def __init__(
        self,
        group: str,
        fits: DoseCurveFits,
        curves: Table,
        name: str,
        rows: IntArray,
    ) -> None:
        self.group = group
        self.fits = fits
        self.model = name
        self.rows = rows
        self.features = curves.select(
            [column for column in ("feature_id", "symbol") if column in curves]
        )
        self.gate = (
            np.asarray(curves["passes_gate"], dtype=bool)
            if "passes_gate" in curves
            else None
        )
        self.reasons = np.asarray(curves["not_fitted_reason"].tolist(), dtype=object)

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
        return cls(group, fits, curves, name, np.arange(len(feature_ids)))


def _cell_types(
    result: DoseResponseResult, groups: tuple[str, str], genes: list[str]
) -> list[_CellType]:
    """The two cell types' Hill curves, with the rows of the genes named: each gene
    with curves in both, the same feature in both, and named once."""
    tables = [_hill_curves(result, group) for group in groups]
    unknown = [
        (group, _unknown(genes, hill))
        for group, (_, hill, _) in zip(groups, tables, strict=True)
    ]
    if any(missing for _, missing in unknown):
        raise KeyError(
            "genes without curves in a cell type, as they are not in the cube or did "
            "not pass its expression filter there: "
            + "; ".join(
                f"{quoted(missing)} in {group!r}"
                for group, missing in unknown
                if missing
            )
            + "; name genes with curves in both cell types, such as the feature ids "
            "that both cell types' table(group, 'curves') hold"
        )
    rows = [
        gene_rows(genes, hill, group, "fitted")
        for group, (_, hill, _) in zip(groups, tables, strict=True)
    ]
    ids = [
        hill["feature_id"][found].tolist()
        for (_, hill, _), found in zip(tables, rows, strict=True)
    ]
    different = [
        f"{gene!r} is {one!r} in {groups[0]!r} and {two!r} in {groups[1]!r}"
        for gene, one, two in zip(genes, *ids, strict=True)
        if one != two
    ]
    if different:
        raise ValueError(
            "genes name different features in the two cell types: "
            + "; ".join(different)
            + "; name them by feature id"
        )
    if len(set(ids[0])) < len(ids[0]):
        repeated = sorted({gene for gene in ids[0] if ids[0].count(gene) > 1})
        raise ValueError(
            f"genes names {quoted(repeated)} more than once; name each gene once"
        )
    return [
        _CellType(group, fits, hill, name, found)
        for group, (fits, hill, name), found in zip(groups, tables, rows, strict=True)
    ]


def _hill_curves(
    result: DoseResponseResult, group: str
) -> tuple[DoseCurveFits, Table, str]:
    """A cell type's curve data, the rows of its Hill curve in its table of curves,
    and the Hill curve's name."""
    fits = result.curve_fits(group)
    name = HILL_CURVES[fits.model_set]
    if name not in fits.models:
        raise ValueError(
            f"the {name} curve was not fitted in {group!r}: "
            f"{fits.models_not_fitted[name]}"
        )
    curves = result.table(group, CURVES)
    return fits, curves.filter(np.asarray(curves["model"].tolist()) == name), name


def _unknown(genes: list[str], curves: Table) -> list[str]:
    """The genes named that are neither a feature id nor a symbol of ``curves``."""
    known = set(curves["feature_id"].tolist())
    if "symbol" in curves:
        known.update(curves["symbol"].tolist())
    return [gene for gene in genes if gene not in known]


def _compare(
    result: DoseResponseResult, sides: list[_CellType], fold: float | None
) -> PotencyComparison:
    """The covariance of the genes' means from the two cell types' fits, then their
    comparison."""
    found = [_fit_data(result, side) for side in sides]
    covariance = _shared_covariance(sides, found)
    return _compare_curves(
        sides,
        covariance,
        fold,
        result.provenance["analysis_settings"].get("n_threads"),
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
    shared1, shared2 = _shared_positions(found[0].samples, found[1].samples)
    scale = [np.asarray(side.fits.covariance_scale[side.rows]) for side in sides]
    with np.errstate(invalid="ignore", divide="ignore"):
        if shared1.size:
            correlation = _residual_correlation(
                found[0].residuals, found[1].residuals, shared1, shared2
            )
            tau = _correlation_df(
                found[0].projection, found[1].projection, shared1, shared2
            )
        else:
            correlation = np.full(n_genes, np.nan)
            tau = np.zeros(n_genes)
        cross = _cross_block(
            found[0].operators,
            found[1].operators,
            shared1,
            shared2,
            correlation,
            np.sqrt(scale[0]),
            np.sqrt(scale[1]),
        )
    covariance = _joint_covariance(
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
    pair = _search_inputs(sides, fold)
    _check_fold_within(fold, pair[6])
    df = np.minimum(
        np.asarray(one.fits.df[one.rows], dtype=np.float64),
        np.asarray(two.fits.df[two.rows], dtype=np.float64),
    )
    shared = covariance.n_shared > 0
    if shared:
        df = np.minimum(df, covariance.tau)
    reasons = _not_compared(sides, covariance.correlation, df, shared)
    roots = _whitening(covariance.covariance, reasons)
    active = reasons == ""
    with np.errstate(invalid="ignore"):
        thresholds = np.where(
            active, np.asarray(f_ppf(LEVEL, 1.0, np.where(active, df, 1.0))), np.nan
        )
    means = np.concatenate(
        [np.asarray(one.fits.means[one.rows]), np.asarray(two.fits.means[two.rows])],
        axis=1,
    )
    phi = np.full((n_genes, _N_FITS, 4), np.nan)
    alpha = np.full((n_genes, _N_FITS, 4), np.nan)
    objective = np.full((n_genes, _N_FITS), np.nan)
    converged = np.zeros((n_genes, _N_FITS), dtype=bool)
    ends = np.full((n_genes, _N_FITS, 2), np.nan)
    zero = np.full((n_genes, _N_FITS), np.nan)
    equivalence = np.full((n_genes, _N_FITS, 2), np.nan)
    short = np.zeros((n_genes, _N_FITS), dtype=bool)
    with thread_limit(n_threads):
        by_chunks(
            _potency_ratios_parallel,
            _potency_ratios_serial,
            (
                pair,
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
        (phi, alpha, objective, converged, ends, zero, equivalence, short),
    )


def _check_fold_within(fold: float | None, scan: FloatArray) -> None:
    """Refuse a margin beyond the ratios the EC50 bounds allow, from ``scan[0]`` to
    ``scan[-1]`` in log ratio: no curve lies beyond it, so equivalence would hold by
    construction."""
    if fold is None:
        return
    largest = min(float(scan[-1]), -float(scan[0]))
    # The ends of the scan carry the rounding of the bounds' logarithms.
    if math.log(fold) > largest + 1e-9:
        allowed = f"{round(math.exp(largest)):,}"
        raise ValueError(
            f"equivalence_fold={fold:g} lies beyond the EC50 ratios that the two cell "
            f"types' EC50 bounds allow, up to {allowed}-fold either way, so no curve "
            "lies beyond the margin and equivalence would hold by construction; give "
            f"a fold of at most {allowed}"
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
        return _constant_fit_data(
            samples,
            np.asarray(fit.samples[axis.column], dtype=np.float64),
            doses,
            values,
        )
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
    operators, projection, residuals = _mean_operators(
        np.asarray(linear.design, dtype=np.float64),
        to_means @ contrasts.T,
        weights,
        values,
    )
    return _FitData(samples, operators, projection, residuals)


def _constant_fit_data(
    samples: list[str],
    sample_doses: FloatArray,
    levels: FloatArray,
    values: FloatArray,
) -> _FitData:
    """A cell type's fit under constant variance, as its curves read it: each gene's
    values, samples x genes, against the samples' dose groups, without weights."""
    operators, projection, residuals = _mean_operators(
        _group_design(sample_doses, levels), np.eye(levels.size), None, values
    )
    return _FitData(samples, operators, projection, residuals)


def _constant_pair(
    doses: tuple[FloatArray, FloatArray],
    values: tuple[FloatArray, FloatArray],
    samples: tuple[list[str], list[str]] | None = None,
    groups: tuple[str, str] = ("cell_type_1", "cell_type_2"),
    models: str = "ll4",
) -> tuple[list[_CellType], _Covariance]:
    """Two cell types' constant-variance curves of their sample values, samples x
    genes, every gene compared, and the covariance of their means from the samples
    they share: by default every sample, matched by position. The tests and the
    validation compare pairs of cell types drawn as values through it."""
    if samples is None:
        names = [f"s{i}" for i in range(values[0].shape[0])]
        samples = (names, names)
    ids = [f"gene_{g}" for g in range(values[0].shape[1])]
    sides, found = [], []
    for j in range(2):
        fits = fit_dose_curves(doses[j], values[j], models=models)
        sides.append(_CellType.of_fits(groups[j], fits, ids))
        found.append(
            _constant_fit_data(
                list(samples[j]),
                np.asarray(doses[j], dtype=np.float64),
                np.asarray(fits.doses, dtype=np.float64),
                np.asarray(values[j], dtype=np.float64),
            )
        )
    return sides, _shared_covariance(sides, found)


def _compare_values(
    doses: tuple[FloatArray, FloatArray],
    values: tuple[FloatArray, FloatArray],
    samples: tuple[list[str], list[str]] | None = None,
    *,
    fold: float | None = None,
    n_threads: int | None = None,
    groups: tuple[str, str] = ("cell_type_1", "cell_type_2"),
    models: str = "ll4",
) -> PotencyComparison:
    """The comparison of two cell types' constant-variance curves of their sample
    values, as :func:`_constant_pair` builds them, on doses in ug/kg."""
    sides, covariance = _constant_pair(doses, values, samples, groups, models)
    return _compare_curves(sides, covariance, fold, n_threads, "ug/kg", CONSTANT)


def _not_compared(
    sides: list[_CellType], correlation: FloatArray, df: FloatArray, shared: bool
) -> np.ndarray:
    """Why each gene cannot be compared: its Hill curve was not fitted in a cell
    type, its values there do not vary within dose groups, or its correlation cannot
    be estimated; empty where it can."""
    n = sides[0].rows.size
    out = np.full(n, "", dtype=object)
    for side in sides:
        sd = np.sqrt(np.asarray(side.fits.covariance_scale[side.rows], dtype=float))
        largest = np.max(np.abs(np.asarray(side.fits.means[side.rows])), axis=1)
        for g, row in enumerate(side.rows):
            reason = str(side.reasons[row])
            if out[g]:
                continue
            if reason:
                out[g] = (
                    f"its {side.model} curve was not fitted in {side.group!r}: {reason}"
                )
            elif not sd[g] > _ROUNDING * largest[g]:
                out[g] = (
                    f"its values in {side.group!r} do not vary within dose groups, so "
                    "the variance of its means there is 0 to rounding"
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


def _whitening(covariance: FloatArray, reasons: np.ndarray) -> FloatArray:
    """The inverse of each compared gene's Cholesky factor of its stacked means'
    covariance, which whitens them; a covariance singular to rounding gives the gene
    its reason instead."""
    roots = np.zeros_like(covariance)
    for g in np.flatnonzero(reasons == ""):
        scale = 1.0 / np.sqrt(np.diag(covariance[g]))
        correlations = covariance[g] * np.outer(scale, scale)
        if not np.linalg.eigvalsh(correlations)[0] >= _SINGULAR:
            reasons[g] = (
                "the covariance of the two cell types' means is singular to rounding, "
                "as a correlation of 1 or -1 between their residuals makes it"
            )
            continue
        roots[g] = np.tril(np.linalg.inv(np.linalg.cholesky(covariance[g])))
    return roots


def _search_inputs(sides: list[_CellType], fold: float | None) -> tuple[Any, ...]:
    """What the compiled search reads of the pair: the stacked log doses, the grids
    of slopes and of each cell type's log EC50s, the bounds, the scan of log ratios,
    the size of the profiles' grid and the equivalence margin."""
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
    return (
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


def _tests(
    objective: FloatArray,
    zero: FloatArray,
    equivalence: FloatArray,
    short: np.ndarray,
    df: FloatArray,
    k: int,
    fold: float | None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray | None]:
    """The F-tests of equal potency, from each fit's deviance at a ratio of 1, of the
    shared fits against free shapes and of lack of fit, and the equivalence tests from
    their signed roots, with ``k`` dose groups in all; None for equivalence without a
    margin."""
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        dfs = np.broadcast_to(df[:, None], objective.shape)
        p_value = np.where(
            short, np.nan, np.asarray(f_sf(np.maximum(zero, 0.0), 1.0, dfs))
        )
        shape = np.full(objective.shape, np.nan)
        free = objective[:, _FREE_SHAPES]
        for fit, q in ((_SHARED_SHAPE, 2.0), (_SHARED_SLOPE, 1.0)):
            # A shared fit below free shapes, which nest it, gets no test.
            gap = objective[:, fit] - free
            statistic = np.where(gap < -ABOVE_FIT, np.nan, np.maximum(gap, 0.0)) / q
            shape[:, fit] = np.asarray(f_sf(statistic, q, df))
        spare = np.array([k - p for p in _PARAMETERS], dtype=np.float64)
        lack = np.asarray(f_sf(objective / spare, spare, dfs))
        equivalent = None
        if fold is not None:
            sides_p = np.asarray(t_sf(equivalence, dfs[:, :, None]))
            equivalent = np.where(short, np.nan, np.max(sides_p, axis=2))
    return p_value, shape, lack, equivalent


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
    """The comparison of the search's fits, with their tests, flags and curves."""
    phi, alpha, objective, converged, ends, zero, equivalence, short = outputs
    one, two = sides
    active = reasons == ""
    p_value, shape, lack, equivalent = _tests(
        objective,
        zero,
        equivalence,
        short,
        df,
        one.fits.doses.size + two.fits.doses.size,
        fold,
    )
    with np.errstate(invalid="ignore", over="ignore"):
        ratio = np.exp(phi[:, :, 2] - phi[:, :, 3])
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
        residual_correlation=read_only(
            np.where(active, covariance.correlation, np.nan)
        ),
        correlation_df=read_only(np.asarray(covariance.tau, dtype=np.float64)),
        df=read_only(np.asarray(df, dtype=np.float64)),
        passes_gate=None if gate is None else read_only(gate),
        not_compared_reason=read_only(reasons),
        weighted_sum_of_squares=read_only(objective),
        converged=read_only(converged),
        ec50_ratio=read_only(ratio),
        ec50_ratio_lower=read_only(np.where(short, np.nan, ends[:, :, 0])),
        ec50_ratio_upper=read_only(np.where(short, np.nan, ends[:, :, 1])),
        p_value=read_only(p_value),
        adjusted_p_value=read_only(adjust_p_values(p_value, "bh", axis=0)),
        shape_p_value=read_only(shape),
        lack_of_fit_p_value=read_only(lack),
        equivalence_p_value=None if equivalent is None else read_only(equivalent),
        adjusted_equivalence_p_value=None
        if equivalent is None
        else read_only(adjust_p_values(equivalent, "bh", axis=0)),
        interval_not_computed=read_only(short),
        **_curve_terms(sides, phi, alpha, active),
    )


def _curve_terms(
    sides: list[_CellType], phi: FloatArray, alpha: FloatArray, active: np.ndarray
) -> dict[str, np.ndarray]:
    """Each cell type's curve under each fit as the table ``"ec50s"`` reads it: the
    EC50, Hill slope, plateaus, where the EC50 lies, Sebaugh's condition and the
    parameters at a bound. The search leaves phi and alpha NaN for genes it did not
    compare, whose cell types with a Hill curve read ``"not compared"``."""
    n = phi.shape[0]
    out: dict[str, np.ndarray] = {}
    for j, side in enumerate(sides):
        kind = model_of(side.fits.model_set, side.model).kind
        has_curve = np.array([not side.reasons[row] for row in side.rows], dtype=bool)
        for fit in range(_N_FITS):
            level = alpha[:, fit, j]
            change = alpha[:, fit, 2] if fit == _SHARED_SHAPE else alpha[:, fit, 2 + j]
            slope = phi[:, fit, j]
            with np.errstate(invalid="ignore", over="ignore"):
                ec50 = np.exp(phi[:, fit, 2 + j])
            theta = (
                np.column_stack([slope, level + change, level, ec50])
                if kind == LOG_LOGISTIC
                else np.column_stack([level, change, ec50, slope])
            )
            readings = hill_readings(side.fits, kind, theta)
            readings["status"][~active & has_curve] = NOT_COMPARED
            for name, values in readings.items():
                key = "ec50_status" if name == "status" else name
                if key not in out:
                    out[key] = np.empty((n, _N_FITS, 2), dtype=values.dtype)
                out[key][:, fit, j] = values
    return {name: read_only(value) for name, value in out.items()}


# ---------------------------------------------------------------------------------------
# The covariance between the two cell types' dose-group means, from the samples they
# share
# ---------------------------------------------------------------------------------------

# Cell types of a pseudobulk series come from the same samples, such as the same
# animals, so one sample's profiles in two cell types co-vary, and so do the two cell
# types' dose-group means. Each cell type's fit is a weighted linear model of its
# values y_j on its design X_j with weights W_j, and its dose-group means are linear in
# its values, m_j = E_j (X_j' W_j X_j)^-1 X_j' W_j y_j, E_j mapping the coefficients to
# the means. With standardised errors W_j^(1/2) e_j of variance sigma_j^2, and a
# correlation rho between a sample's standardised errors in the two cell types, the
# means co-vary as Cov(m_1, m_2) = rho sigma_1 sigma_2 L_1 J L_2', with L_j = E_j (X_j'
# W_j X_j)^-1 X_j' W_j^(1/2) and J the matrix with a 1 where a sample of cell type 1 is a
# sample of cell type 2; L_j L_j' is each cell type's own unscaled covariance of its
# means. This is the covariance of seemingly unrelated regressions (Zellner 1962): each
# cell type keeps its own estimates, and the cross block is the only new part.
#
# rho is estimated from the standardised residuals r_j = (I - H_j) W_j^(1/2) y_j, H_j
# the weighted hat matrix, as their correlation over the shared samples,
# sum r_1 r_2 / (sum r_1^2 sum r_2^2)^(1/2), which lies within [-1, 1]: it is the
# residual correlation of a multivariate linear model when both cell types have every
# sample and one design and weights, and lies nearer 0 than rho, by about tau / (tau_1
# tau_2)^(1/2), when some samples are not shared. Its degrees of freedom are tau = tr((I -
# H_1) J (I - H_2) J'), the expected cross-product of the residuals over rho sigma_1
# sigma_2: for dose-group means, the sum over dose groups of n_12 (1 - 1/n_1 - 1/n_2 +
# n_12 / (n_1 n_2)), n - K when every sample is shared.


def _mean_operators(
    design: FloatArray,
    to_means: FloatArray,
    weights: FloatArray | None,
    values: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Each gene's operator from its standardised values to its dose-group means, its
    projection on the residuals, and its standardised residuals.

    Args:
        design: ``(n_samples, p)`` the fit's design X.
        to_means: ``(K, p)`` E, the dose-group means of the coefficients.
        weights: ``(n_samples, n_genes)`` each gene's weights, ``(n_samples,)``
            weights shared by every gene, or None for none.
        values: ``(n_samples, n_genes)`` the values fitted.

    Returns:
        ``(n_genes, K, n_samples)`` L, the means as L W^(1/2) y;
        ``(n_genes, n_samples, n_samples)`` I - H, H the weighted hat matrix;
        ``(n_genes, n_samples)`` the standardised residuals (I - H) W^(1/2) y.
    """
    n_samples, n_genes = values.shape
    if weights is None:
        root = np.ones((n_samples, n_genes))
    elif weights.ndim == 1:
        root = np.broadcast_to(np.sqrt(weights)[:, None], (n_samples, n_genes))
    else:
        root = np.sqrt(weights)
    # X_w = W^(1/2) X per gene, (n_genes, n_samples, p).
    weighted = root.T[:, :, None] * design[None, :, :]
    inverse = np.linalg.inv(np.einsum("gnp,gnq->gpq", weighted, weighted))
    coefficients_of = np.einsum("gpq,gnq->gpn", inverse, weighted)
    operators = np.einsum("kp,gpn->gkn", to_means, coefficients_of)
    hat = np.einsum("gnp,gpm->gnm", weighted, coefficients_of)
    projection = np.eye(n_samples)[None] - hat
    standardised = (root * values).T
    residuals = np.einsum("gnm,gm->gn", projection, standardised)
    return operators, projection, residuals


def _group_design(doses: FloatArray, levels: FloatArray) -> FloatArray:
    """The indicators of each sample's dose group, ``(n_samples, K)``: the design
    whose coefficients are the dose-group means, as curves under constant variance
    read them."""
    group = np.searchsorted(levels, doses)
    out = np.zeros((doses.size, levels.size))
    out[np.arange(doses.size), group] = 1.0
    return out


def _shared_positions(
    samples1: list[str], samples2: list[str]
) -> tuple[IntArray, IntArray]:
    """The positions in each cell type's samples of the samples both have, in the
    order of the first cell type's."""
    where = {sample: position for position, sample in enumerate(samples2)}
    first = [p for p, sample in enumerate(samples1) if sample in where]
    second = [where[samples1[p]] for p in first]
    return np.array(first, dtype=np.intp), np.array(second, dtype=np.intp)


def _residual_correlation(
    residuals1: FloatArray,
    residuals2: FloatArray,
    shared1: IntArray,
    shared2: IntArray,
) -> FloatArray:
    """Each gene's correlation of its two cell types' standardised residuals over the
    shared samples, sum r_1 r_2 / (sum r_1^2 sum r_2^2)^(1/2); NaN where either sum of
    squares is 0, as without shared samples."""
    a, b = residuals1[:, shared1], residuals2[:, shared2]
    cross = np.einsum("gs,gs->g", a, b)
    scale = np.sqrt(np.einsum("gs,gs->g", a, a) * np.einsum("gs,gs->g", b, b))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(scale > 0.0, cross / scale, np.nan)


def _correlation_df(
    projection1: FloatArray,
    projection2: FloatArray,
    shared1: IntArray,
    shared2: IntArray,
) -> FloatArray:
    """tau = tr((I - H_1) J (I - H_2) J') of each gene: the sum over pairs of shared
    samples of the products of their entries of I - H_1 and I - H_2, to 12
    significant digits, so that n - K of a balanced design reads as the integer it
    is rather than with its last bits of rounding."""
    a = projection1[:, shared1][:, :, shared1]
    b = projection2[:, shared2][:, :, shared2]
    tau = np.einsum("gst,gst->g", a, b)
    return np.array([float(f"{value:.12g}") for value in tau], dtype=np.float64)


def _cross_block(
    operators1: FloatArray,
    operators2: FloatArray,
    shared1: IntArray,
    shared2: IntArray,
    correlation: FloatArray,
    sd1: FloatArray,
    sd2: FloatArray,
) -> FloatArray:
    """rho sigma_1 sigma_2 L_1 J L_2' of each gene, ``(n_genes, K_1, K_2)``; 0 where
    rho is NaN."""
    unit = np.einsum(
        "gks,gls->gkl", operators1[:, :, shared1], operators2[:, :, shared2]
    )
    scale = np.where(np.isfinite(correlation), correlation * sd1 * sd2, 0.0)
    return np.asarray(scale[:, None, None] * unit, dtype=np.float64)


def _joint_covariance(
    covariance1: FloatArray,
    scale1: FloatArray,
    covariance2: FloatArray,
    scale2: FloatArray,
    cross: FloatArray,
) -> FloatArray:
    """The covariance of the stacked means (m_1, m_2) of each gene, ``(n_genes, K, K)``:
    each cell type's own s_j^2 C_j on the diagonal and the cross block off it."""
    n_genes, k1, _ = covariance1.shape
    k2 = covariance2.shape[1]
    out = np.zeros((n_genes, k1 + k2, k1 + k2))
    out[:, :k1, :k1] = scale1[:, None, None] * covariance1
    out[:, k1:, k1:] = scale2[:, None, None] * covariance2
    out[:, :k1, k1:] = cross
    out[:, k1:, :k1] = np.swapaxes(cross, 1, 2)
    return out


# ---------------------------------------------------------------------------------------
# The joint fits of one gene's Hill curves in two cell types, and the profile of
# their EC50 ratio, compiled
# ---------------------------------------------------------------------------------------

# Cell type j has K_j dose-group means m_j at doses x_j, stacked as m = (m_1, m_2) of K
# = K_1 + K_2 means with covariance V, whose factor R = L^-1 (V = L L') whitens them.
# Its Hill curve is f_j(x) = d_j + v_j h(x; s_j, e_j), with h = 1 / (1 + exp(-s (ln x -
# ln e))) above dose 0 and h(0) = 0: the log-logistic curve of ``"ll4"`` (b = s, d the
# level at dose 0, c = d + v) and DoseFinding's sigmoid Emax model (e0 = d, emax = v,
# ed50 = e, h = s). Three fits share parameters: the shared shape, one slope and one
# change for both cell types (s_1 = s_2, v_1 = v_2), so that one curve is the other
# shifted along log dose; the shared slope (s_1 = s_2); and free shapes. Each minimises
# Q = ||R (m - f)||^2 by variable projection (Golub and Pereyra 1973): at a point of the
# nonlinear parameters, the slopes and log EC50s phi = (s_1, s_2, ln e_1, ln e_2), the
# levels and changes are the least-squares solution on the whitened columns, and the
# nonlinear parameters are refined within their bounds by a projected quasi-Newton
# (BFGS) method with the exact gradient (the envelope theorem), from the Gauss-Newton
# matrix of variable projection in Kaufman's form (Kaufman 1975), as the profiles of
# benchmark doses are refined. Gauss-Newton steps crawl here: a steep curve's objective
# falls along a curved, nearly flat valley towards the slope's bound.
#
# The starts of a fit are the lowest local minima of a grid of both cell types' log
# EC50s, each point at its best slopes from the set's grid (one slope for the shared
# fits, a pair for free shapes), with the levels projected out so that a point costs a
# dot product, and the fits it nests: each cell type's own Hill fit, the shared shape's
# optimum for the shared slope, both for free shapes, so that Q_shared_shape >=
# Q_shared_slope >= Q_free.
#
# The profile of the log ratio r = ln e_1 - ln e_2 at a fixed r is the fit's minimum
# with ln e_2 = ln e_1 - r, ln e_1 within both cell types' bounds. Its starts are the
# lowest local minima of a grid of ln e_1 over its feasible range, four times as dense
# as the fit's, by the slopes (every other slope for free shapes), local along every
# axis, so that a slope's basin at an EC50 where another slope fits better stays one;
# each cell type's curve a step at each of its doses, its slope at the bound, whose
# basin is narrower than any grid step; and the optima found at the neighbouring point
# of the scan, at most ``MAX_CARRIED``. The deviance is D(r) = Q_p(r) - Q_fit. The scan
# runs outward from the estimate over the ratios the EC50 bounds allow, at 8 points per
# decade. The interval's ends are the lowest and highest ratios of the region
# D <= threshold, each found by Brent's method between the region's extreme and the scan
# point beyond it, open (0 or infinity) where the region reaches the scan's first or
# last point. A deviance below -``ABOVE_FIT`` anywhere means the fit was not the
# minimum: its interval and tests are then not computed. The equivalence statistics at
# a margin m read, for each one-sided null hypothesis (r >= ln m, r <= -ln m), the
# smallest deviance over the null region, the margin itself and every scan point beyond
# it, as the likelihood-ratio test of a composite null hypothesis does, signed by the
# side of the estimate.
#
# Every gene's search is the same sequence of operations whatever the threads, so
# results do not depend on them.


# The fits, in the order of the outputs.
_SHARED_SHAPE, _SHARED_SLOPE, _FREE_SHAPES = 0, 1, 2
_N_FITS = 3
# Where the pair's bounds sit in ``bounds``: the slopes', then each cell type's log
# EC50s.
_SLOPE_LOW, _SLOPE_HIGH, _LOG_EC50_LOW_1, _LOG_EC50_HIGH_1 = 0, 1, 2, 3
_LOG_EC50_LOW_2, _LOG_EC50_HIGH_2 = 4, 5
# The equivalence statistics of a fit: the signed roots of the deviance over the null
# regions r <= -ln m and r >= ln m.
_EQUIVALENCE_LOW, _EQUIVALENCE_HIGH = 0, 1
_DEPENDENT = 1e-12  # a column within this of the span of the other is dropped
_ARMIJO = 1e-4


@jit_numpy_errors
def _hill_terms(log_x: float, slope: float, log_ec50: float) -> tuple[float, float]:
    """h = 1 / (1 + exp(-s (ln x - ln e))) and h (1 - h), its derivative in s (ln x
    - ln e); both 0 at dose 0, whose ln x is minus infinity."""
    if log_x == -math.inf:
        return 0.0, 0.0
    t = slope * (log_x - log_ec50)
    h = logistic(t)
    return h, h * logistic(-t)


@jit_numpy_errors
def _n_linear(fit: int) -> int:
    """The levels and changes of a fit: d_1, d_2 and v, or d_1, d_2, v_1 and v_2."""
    return 3 if fit == _SHARED_SHAPE else 4


@jit_numpy_errors
def _mean_columns(
    fit: int, log_x: FloatArray, first: int, phi: FloatArray, out: FloatArray
) -> None:
    """The columns of the levels and changes at phi, ``(K, 4)``: each cell type's
    level, then the shared change, or each cell type's change; the rows of cell type 1
    come first."""
    for i in range(log_x.size):
        mine = i < first
        h = _hill_terms(
            log_x[i], phi[0] if mine else phi[1], phi[2] if mine else phi[3]
        )[0]
        out[i, 0] = 1.0 if mine else 0.0
        out[i, 1] = 0.0 if mine else 1.0
        if fit == _SHARED_SHAPE:
            out[i, 2] = h
            out[i, 3] = 0.0
        else:
            out[i, 2] = h if mine else 0.0
            out[i, 3] = 0.0 if mine else h


@jit_numpy_errors
def _mean_jacobian(
    fit: int,
    log_x: FloatArray,
    first: int,
    phi: FloatArray,
    alpha: FloatArray,
    out: FloatArray,
) -> None:
    """The derivatives of the means in phi = (s_1, s_2, ln e_1, ln e_2) at the levels
    and changes alpha, ``(K, 4)``."""
    v1 = alpha[2]
    v2 = alpha[2] if fit == _SHARED_SHAPE else alpha[3]
    for i in range(log_x.size):
        for j in range(4):
            out[i, j] = 0.0
        if i < first:
            spread = _hill_terms(log_x[i], phi[0], phi[2])[1]
            if spread > 0.0:
                out[i, 0] = v1 * spread * (log_x[i] - phi[2])
                out[i, 2] = -v1 * spread * phi[0]
        else:
            spread = _hill_terms(log_x[i], phi[1], phi[3])[1]
            if spread > 0.0:
                out[i, 1] = v2 * spread * (log_x[i] - phi[3])
                out[i, 3] = -v2 * spread * phi[1]


# ---------------------------------------------------------------------------------------
# The free nonlinear parameters psi of a fit, profiled at a log ratio or not
# ---------------------------------------------------------------------------------------


@jit_numpy_errors
def _n_free(fit: int, profiled: bool) -> int:
    """The free nonlinear parameters: one slope, or two for free shapes, then the log
    EC50 of cell type 1, and of cell type 2 unless the ratio is held."""
    return (2 if fit == _FREE_SHAPES else 1) + (1 if profiled else 2)


@jit_numpy_errors
def _phi_of(
    fit: int, profiled: bool, log_ratio: float, psi: FloatArray, phi: FloatArray
) -> None:
    """phi = (s_1, s_2, ln e_1, ln e_2) of the free parameters psi."""
    slopes = 2 if fit == _FREE_SHAPES else 1
    phi[0] = psi[0]
    phi[1] = psi[1] if slopes == 2 else psi[0]
    phi[2] = psi[slopes]
    phi[3] = phi[2] - log_ratio if profiled else psi[slopes + 1]


@jit_numpy_errors
def _psi_of(fit: int, profiled: bool, phi: FloatArray, psi: FloatArray) -> None:
    """The free parameters psi of phi; a held ratio reads ln e_1 alone."""
    slopes = 2 if fit == _FREE_SHAPES else 1
    psi[0] = phi[0]
    if slopes == 2:
        psi[1] = phi[1]
    psi[slopes] = phi[2]
    if not profiled:
        psi[slopes + 1] = phi[3]


@jit_numpy_errors
def _psi_bounds(
    fit: int,
    profiled: bool,
    log_ratio: float,
    bounds: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> None:
    """The box of psi: the slopes' bounds, and each log EC50's, or with a held ratio
    the log EC50s of cell type 1 whose partner lies within cell type 2's bounds."""
    slopes = 2 if fit == _FREE_SHAPES else 1
    for j in range(slopes):
        lower[j], upper[j] = bounds[_SLOPE_LOW], bounds[_SLOPE_HIGH]
    low1, high1 = bounds[_LOG_EC50_LOW_1], bounds[_LOG_EC50_HIGH_1]
    low2, high2 = bounds[_LOG_EC50_LOW_2], bounds[_LOG_EC50_HIGH_2]
    if profiled:
        lower[slopes] = max(low1, low2 + log_ratio)
        # At the ends of the ratios, rounding can put the two bounds a unit apart.
        upper[slopes] = max(min(high1, high2 + log_ratio), lower[slopes])
    else:
        lower[slopes], upper[slopes] = low1, high1
        lower[slopes + 1], upper[slopes + 1] = low2, high2


@jit_numpy_errors
def _psi_jacobian(
    fit: int, profiled: bool, jac_phi: FloatArray, out: FloatArray
) -> None:
    """The derivatives in psi of the derivatives in phi: a shared slope moves both
    slopes, and a held ratio both log EC50s."""
    slopes = 2 if fit == _FREE_SHAPES else 1
    for i in range(jac_phi.shape[0]):
        if slopes == 2:
            out[i, 0], out[i, 1] = jac_phi[i, 0], jac_phi[i, 1]
        else:
            out[i, 0] = jac_phi[i, 0] + jac_phi[i, 1]
        if profiled:
            out[i, slopes] = jac_phi[i, 2] + jac_phi[i, 3]
        else:
            out[i, slopes], out[i, slopes + 1] = jac_phi[i, 2], jac_phi[i, 3]


# ---------------------------------------------------------------------------------------
# The objective at a point, and its refinement
# ---------------------------------------------------------------------------------------


@jit_numpy_errors
def _evaluate(
    fit: int,
    profiled: bool,
    log_ratio: float,
    psi: FloatArray,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    z: FloatArray,
    phi: FloatArray,
    columns: FloatArray,
    whitened: FloatArray,
    alpha: FloatArray,
    r: FloatArray,
) -> float:
    """Q at psi, with phi, the whitened columns, the levels and changes alpha and the
    whitened residuals r written; infinite when not finite."""
    _phi_of(fit, profiled, log_ratio, psi, phi)
    _mean_columns(fit, log_x, first, phi, columns)
    whiten(root, columns, whitened)
    q = _n_linear(fit)
    for j in range(4):
        alpha[j] = 0.0
    value = point_fit(FREE, whitened, z, q, alpha)
    for i in range(z.size):
        total = z[i]
        for j in range(q):
            total -= whitened[i, j] * alpha[j]
        r[i] = total
    if not math.isfinite(value):
        return math.inf
    return value


@jit_numpy_errors
def _gradient_at(
    fit: int,
    profiled: bool,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    phi: FloatArray,
    alpha: FloatArray,
    whitened: FloatArray,
    r: FloatArray,
    gradient: FloatArray,
    normal: FloatArray,
) -> None:
    """The gradient of Q in psi, 2 J'r with J the whitened residuals' Jacobian at the
    levels and changes solved (the envelope theorem), and the Gauss-Newton matrix 2
    N'N of variable projection, N the columns of J with the span of the level and
    change columns projected out (Kaufman 1975), with a ridge of 1e-12 of its
    trace."""
    k = log_x.size
    q = _n_linear(fit)
    p = gradient.size
    m = q + p
    jac_phi = np.zeros((k, 4))
    raw, jr = np.zeros((k, p)), np.zeros((k, p))
    jac, projected = np.zeros((k, m)), np.zeros((k, m))
    linear_free = np.zeros(m, dtype=np.bool_)
    moving = np.zeros(m, dtype=np.bool_)
    _mean_jacobian(fit, log_x, first, phi, alpha, jac_phi)
    _psi_jacobian(fit, profiled, jac_phi, raw)
    whiten(root, raw, jr)
    for i in range(k):
        for j in range(q):
            jac[i, j] = -whitened[i, j]
        for j in range(p):
            jac[i, q + j] = -jr[i, j]
    for j in range(m):
        norm = 0.0
        for i in range(k):
            norm += jac[i, j] * jac[i, j]
        linear_free[j] = j < q and norm > 0.0
        moving[j] = j >= q
    projected_columns(jac, linear_free, moving, projected)
    trace = 0.0
    for a in range(p):
        total = 0.0
        for i in range(k):
            total += jac[i, q + a] * r[i]
        gradient[a] = 2.0 * total
        for b in range(p):
            total = 0.0
            for i in range(k):
                total += projected[i, q + a] * projected[i, q + b]
            normal[a, b] = 2.0 * total
        trace += normal[a, a]
    for a in range(p):
        normal[a, a] += 1e-12 * trace + 1e-300


@jit_numpy_errors
def _newton_step(
    hessian: FloatArray,
    gradient: FloatArray,
    free: npt.NDArray[np.bool_],
    step: FloatArray,
) -> bool:
    """step = -H_ff^-1 g_f on the free parameters, 0 on the others, by the Cholesky
    factor of H_ff; False when H_ff is not positive definite."""
    p = gradient.size
    index = np.zeros(p, dtype=np.int64)
    n = 0
    for j in range(p):
        step[j] = 0.0
        if free[j]:
            index[n] = j
            n += 1
    work = np.zeros((n, n))
    right = np.zeros(n)
    for a in range(n):
        right[a] = -gradient[index[a]]
        for b in range(a + 1):
            work[a, b] = hessian[index[a], index[b]]
    if not cholesky(work, n, 0.0):
        return False
    solution = np.zeros(n)
    cholesky_solve(work, n, right, solution)
    for a in range(n):
        step[index[a]] = solution[a]
    return True


@jit_numpy_errors
def _refine(
    fit: int,
    profiled: bool,
    log_ratio: float,
    psi: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    z: FloatArray,
    phi: FloatArray,
    alpha: FloatArray,
) -> tuple[float, bool]:
    """Refine psi in place within [lower, upper] to the nearest minimum of Q; returns
    it and whether the refinement stopped before ``MAX_ITERATIONS``, with phi and the
    levels and changes alpha of the point written.

    A projected quasi-Newton (BFGS) method on the variable-projection objective, as
    the profiles of benchmark doses are refined: a parameter at a bound is held there
    while the gradient points outward, and one within ``HELD`` of its range from a
    bound, with the gradient pointing outward, moves onto it when that does not raise
    Q; the matrix starts as the Gauss-Newton matrix and starts again from it whenever
    the parameters held change or it is not positive definite on the free ones; a
    step moves no parameter by more than half its size or a tenth of its range, and
    backtracks by quadratic interpolation until Q falls by 1e-4 of the decrease the
    step predicts. It stops when that predicted decrease is at most 1e-13 of Q plus
    1, or when no step lowers Q. Gauss-Newton steps crawl here: a steep curve's
    objective is nearly flat along a curved valley towards the slope's bound."""
    k = log_x.size
    p = psi.size
    columns, whitened = np.zeros((k, 4)), np.zeros((k, 4))
    r = np.zeros(k)
    phi_t, alpha_t = np.zeros(4), np.zeros(4)
    columns_t, whitened_t = np.zeros((k, 4)), np.zeros((k, 4))
    r_t = np.zeros(k)
    gradient, new_gradient = np.zeros(p), np.zeros(p)
    hessian, normal = np.zeros((p, p)), np.zeros((p, p))
    step, trial, hs = np.zeros(p), np.zeros(p), np.zeros(p)
    free = np.zeros(p, dtype=np.bool_)
    was_free = np.zeros(p, dtype=np.bool_)
    for j in range(p):
        psi[j] = min(max(psi[j], lower[j]), upper[j])
    value = _evaluate(
        fit,
        profiled,
        log_ratio,
        psi,
        log_x,
        first,
        root,
        z,
        phi,
        columns,
        whitened,
        alpha,
        r,
    )
    if not math.isfinite(value):
        return value, False
    _gradient_at(
        fit, profiled, log_x, first, root, phi, alpha, whitened, r, gradient, normal
    )
    for a in range(p):
        for b in range(p):
            hessian[a, b] = normal[a, b]
    for iteration in range(MAX_ITERATIONS):
        # Onto a bound that the parameter nearly touches and the gradient pushes
        # towards, when that does not raise Q.
        snapped = False
        for j in range(p):
            reach = HELD * (upper[j] - lower[j])
            trial[j] = psi[j]
            if gradient[j] > 0.0 and lower[j] < psi[j] <= lower[j] + reach:
                trial[j], snapped = lower[j], True
            elif gradient[j] < 0.0 and upper[j] - reach <= psi[j] < upper[j]:
                trial[j], snapped = upper[j], True
        if snapped:
            new_value = _evaluate(
                fit,
                profiled,
                log_ratio,
                trial,
                log_x,
                first,
                root,
                z,
                phi_t,
                columns_t,
                whitened_t,
                alpha_t,
                r_t,
            )
            if new_value <= value:
                for j in range(p):
                    psi[j] = trial[j]
                value = _accept(
                    new_value, phi, alpha, whitened, r, phi_t, alpha_t, whitened_t, r_t
                )
                _gradient_at(
                    fit,
                    profiled,
                    log_x,
                    first,
                    root,
                    phi,
                    alpha,
                    whitened,
                    r,
                    gradient,
                    normal,
                )
        n_free = 0
        changed = False
        for j in range(p):
            outward = (psi[j] <= lower[j] and gradient[j] > 0.0) or (
                psi[j] >= upper[j] and gradient[j] < 0.0
            )
            free[j] = not outward
            n_free += 1 if free[j] else 0
            changed = changed or (iteration > 0 and free[j] != was_free[j])
            was_free[j] = free[j]
        if n_free == 0:
            return value, True
        if changed:
            for a in range(p):
                for b in range(p):
                    hessian[a, b] = normal[a, b]
        if not _newton_step(hessian, gradient, free, step):
            for a in range(p):
                for b in range(p):
                    hessian[a, b] = normal[a, b]
            _newton_step(hessian, gradient, free, step)
        # No parameter moves by more than half its size or a tenth of its range.
        factor = 1.0
        for j in range(p):
            cap = max(0.5 * abs(psi[j]), 0.1 * (upper[j] - lower[j]))
            if abs(step[j]) * factor > cap:
                factor = cap / abs(step[j])
        predicted = 0.0
        for j in range(p):
            step[j] *= factor
            predicted -= gradient[j] * step[j]
        if not predicted > STOP * (abs(value) + 1.0):
            return value, True
        size = 1.0
        accepted = False
        new_value = value
        while size > 1e-12:
            moved = False
            for j in range(p):
                trial[j] = psi[j]
                if free[j]:
                    trial[j] = min(max(psi[j] + size * step[j], lower[j]), upper[j])
                    moved = moved or trial[j] != psi[j]
            # Rounding can keep every free parameter in place once the step is a
            # few units of their last digit; the coverage runs' fits stop earlier.
            if not moved:  # pragma: no cover
                break
            new_value = _evaluate(
                fit,
                profiled,
                log_ratio,
                trial,
                log_x,
                first,
                root,
                z,
                phi_t,
                columns_t,
                whitened_t,
                alpha_t,
                r_t,
            )
            if new_value <= value - _ARMIJO * size * predicted:
                accepted = True
                break
            # The minimum of the parabola through Q(0), Q'(0) = -predicted and
            # Q(size).
            shrink = 0.5
            excess = new_value - value + size * predicted
            # A finite trial that fails Armijo's test lies above the tangent, so
            # excess > 0; a trial whose objective is not finite halves the step.
            if math.isfinite(new_value) and excess > 0.0:  # pragma: no branch
                shrink = min(max(0.5 * predicted * size / excess, 0.1), 0.5)
            size *= shrink
        if not accepted:
            return value, True
        _gradient_at(
            fit,
            profiled,
            log_x,
            first,
            root,
            phi_t,
            alpha_t,
            whitened_t,
            r_t,
            new_gradient,
            normal,
        )
        # BFGS with s = trial - psi and y = the change of the gradient; without
        # positive curvature along the step, the Gauss-Newton matrix instead.
        sy, shs = 0.0, 0.0
        for a in range(p):
            total = 0.0
            for b in range(p):
                total += hessian[a, b] * (trial[b] - psi[b])
            hs[a] = total
            shs += (trial[a] - psi[a]) * total
            sy += (trial[a] - psi[a]) * (new_gradient[a] - gradient[a])
        if sy > 0.0 and shs > 0.0:
            for a in range(p):
                for b in range(p):
                    ya = new_gradient[a] - gradient[a]
                    yb = new_gradient[b] - gradient[b]
                    hessian[a, b] += ya * yb / sy - hs[a] * hs[b] / shs
        else:
            for a in range(p):
                for b in range(p):
                    hessian[a, b] = normal[a, b]
        for j in range(p):
            psi[j] = trial[j]
            gradient[j] = new_gradient[j]
        value = _accept(
            new_value, phi, alpha, whitened, r, phi_t, alpha_t, whitened_t, r_t
        )
    return value, False


@jit_numpy_errors
def _accept(
    value: float,
    phi: FloatArray,
    alpha: FloatArray,
    whitened: FloatArray,
    r: FloatArray,
    phi_t: FloatArray,
    alpha_t: FloatArray,
    whitened_t: FloatArray,
    r_t: FloatArray,
) -> float:
    """Copy a trial point's phi, levels and changes, columns and residuals over the
    current point's; returns its Q."""
    for j in range(4):
        phi[j], alpha[j] = phi_t[j], alpha_t[j]
    for i in range(r.size):
        r[i] = r_t[i]
        for j in range(4):
            whitened[i, j] = whitened_t[i, j]
    return value


# ---------------------------------------------------------------------------------------
# Grids of the log EC50s, with the levels projected out
# ---------------------------------------------------------------------------------------


@jit_numpy_errors
def _level_projection(
    first: int, root: FloatArray, z: FloatArray, u: FloatArray, inverse: FloatArray
) -> tuple[FloatArray, float]:
    """The whitened level columns u = R (c_1, c_2), the inverse of their 2 x 2 Gram
    matrix, and the whitened means with the levels projected out, with their sum of
    squares."""
    k = z.size
    levels = np.zeros((k, 2))
    for i in range(k):
        levels[i, 0 if i < first else 1] = 1.0
    whiten(root, levels, u)
    a, b, c = 0.0, 0.0, 0.0
    for i in range(k):
        a += u[i, 0] * u[i, 0]
        b += u[i, 0] * u[i, 1]
        c += u[i, 1] * u[i, 1]
    det = a * c - b * b
    inverse[0, 0], inverse[0, 1] = c / det, -b / det
    inverse[1, 0], inverse[1, 1] = -b / det, a / det
    rest = z.copy()
    _project_out_levels(u, inverse, rest)
    total = 0.0
    for i in range(k):
        total += rest[i] * rest[i]
    return rest, total


@jit_numpy_errors
def _project_out_levels(u: FloatArray, inverse: FloatArray, v: FloatArray) -> None:
    """v minus its projection on the whitened level columns, in place."""
    a0, a1 = 0.0, 0.0
    for i in range(v.size):
        a0 += u[i, 0] * v[i]
        a1 += u[i, 1] * v[i]
    c0 = inverse[0, 0] * a0 + inverse[0, 1] * a1
    c1 = inverse[1, 0] * a0 + inverse[1, 1] * a1
    for i in range(v.size):
        v[i] -= u[i, 0] * c0 + u[i, 1] * c1


@jit_numpy_errors
def _hill_column(
    cell: int,
    first: int,
    log_x: FloatArray,
    slope: float,
    log_ec50: float,
    root: FloatArray,
    u: FloatArray,
    inverse: FloatArray,
    work: FloatArray,
    out: FloatArray,
) -> None:
    """The whitened column of one cell type's Hill term h(x; s, e), 0 on the other
    cell type's rows, with the levels projected out."""
    k = log_x.size
    for i in range(k):
        mine = (i < first) == (cell == 0)
        work[i] = _hill_terms(log_x[i], slope, log_ec50)[0] if mine else 0.0
    whiten(root, work.reshape((k, 1)), out.reshape((k, 1)))
    _project_out_levels(u, inverse, out)


@jit_numpy_errors
def _grid_value(
    fit: int, p1: float, p2: float, g1: float, g2: float, c: float, total: float
) -> float:
    """Q at a grid point from the dot products of the projected columns w_1, w_2 and
    means y: p_j = w_j'y, g_j = w_j'w_j, c = w_1'w_2, total = y'y. The shared shape
    has the one column w_1 + w_2; the other fits both, or the better one where they
    are nearly dependent."""
    if fit == _SHARED_SHAPE:
        den = g1 + 2.0 * c + g2
        return total - (p1 + p2) * (p1 + p2) / den if den > 0.0 else total
    det = g1 * g2 - c * c
    if det > _DEPENDENT * g1 * g2:
        return total - (g2 * p1 * p1 - 2.0 * c * p1 * p2 + g1 * p2 * p2) / det
    best = 0.0
    if g1 > 0.0:
        best = p1 * p1 / g1
    if g2 > 0.0:
        best = max(best, p2 * p2 / g2)
    return total - best


@jit_numpy_errors
def _slope_values(
    fit: int,
    columns1: FloatArray,
    columns2: FloatArray,
    rest: FloatArray,
    total: float,
    out: FloatArray,
) -> None:
    """The grid values at one pair of log EC50s over the slopes, written to ``out``:
    ``(n_slopes, n_slopes)`` for free shapes, each cell type's slope on its axis, and
    ``(n_slopes, 1)`` for the shared fits, one slope for both. ``columns1`` and
    ``columns2`` hold each slope's projected column, ``(n_slopes, K)``."""
    n_slopes, k = columns1.shape
    p1, p2 = np.zeros(n_slopes), np.zeros(n_slopes)
    g1, g2 = np.zeros(n_slopes), np.zeros(n_slopes)
    for a in range(n_slopes):
        for i in range(k):
            p1[a] += columns1[a, i] * rest[i]
            p2[a] += columns2[a, i] * rest[i]
            g1[a] += columns1[a, i] * columns1[a, i]
            g2[a] += columns2[a, i] * columns2[a, i]
    for a1 in range(n_slopes):
        low = 0 if fit == _FREE_SHAPES else a1
        high = n_slopes if fit == _FREE_SHAPES else a1 + 1
        for a2 in range(low, high):
            c = 0.0
            for i in range(k):
                c += columns1[a1, i] * columns2[a2, i]
            value = _grid_value(fit, p1[a1], p2[a2], g1[a1], g2[a2], c, total)
            out[a1, a2 if fit == _FREE_SHAPES else 0] = value


@jit_numpy_errors
def _best_slopes(
    fit: int,
    columns1: FloatArray,
    columns2: FloatArray,
    rest: FloatArray,
    total: float,
) -> tuple[float, int, int]:
    """The lowest grid value over the slopes at one pair of log EC50s, with the slope
    of each cell type that gives it."""
    n_slopes = columns1.shape[0]
    values = np.full((n_slopes, n_slopes if fit == _FREE_SHAPES else 1), math.inf)
    _slope_values(fit, columns1, columns2, rest, total, values)
    best, best1, best2 = math.inf, 0, 0
    for a1 in range(values.shape[0]):
        for a2 in range(values.shape[1]):
            if values[a1, a2] < best:
                best = values[a1, a2]
                best1, best2 = a1, (a2 if fit == _FREE_SHAPES else a1)
    return best, best1, best2


@jit_numpy_errors
def _grid_minima_3d(values: FloatArray) -> npt.NDArray[np.int64]:
    """The flat positions of the lowest local minima of a grid of three axes, at most
    ``STARTS``, lowest first, -1 where there are fewer; a point is a local minimum when
    no neighbour along any axis is lower, and minima of one value, within 1e-9, count
    once."""
    n0, n1, n2 = values.shape
    starts = np.full(STARTS, -1, dtype=np.int64)
    found = np.full(STARTS, math.inf)
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                v = values[i, j, k]
                if (
                    (i > 0 and values[i - 1, j, k] < v)
                    or (i < n0 - 1 and values[i + 1, j, k] < v)
                    or (j > 0 and values[i, j - 1, k] < v)
                    or (j < n1 - 1 and values[i, j + 1, k] < v)
                    or (k > 0 and values[i, j, k - 1] < v)
                    or (k < n2 - 1 and values[i, j, k + 1] < v)
                ):
                    continue
                # A plateau, as of curves whose steps all lie beyond the doses, is
                # one start, not one per point.
                tied = False
                for slot in range(STARTS):
                    if abs(found[slot] - v) <= 1e-9 * max(abs(v), 1.0):
                        tied = True
                if tied:
                    continue
                for slot in range(STARTS):
                    if v < found[slot]:
                        for later in range(STARTS - 1, slot, -1):
                            found[later] = found[later - 1]
                            starts[later] = starts[later - 1]
                        found[slot] = v
                        starts[slot] = (i * n1 + j) * n2 + k
                        break
    return starts


@jit_numpy_errors
def _surface(
    fit: int,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    rest: FloatArray,
    total: float,
    u: FloatArray,
    inverse: FloatArray,
    slopes: FloatArray,
    logs1: FloatArray,
    logs2: FloatArray,
    values: FloatArray,
    chosen: npt.NDArray[np.int64],
) -> None:
    """The grid values over every pair of log EC50s, ``logs2`` fastest, each at its
    best slopes, whose positions go to ``chosen``, ``(n_points, 2)``."""
    k = log_x.size
    n_slopes = slopes.size
    work = np.zeros(k)
    columns1 = np.zeros((logs1.size, n_slopes, k))
    columns2 = np.zeros((logs2.size, n_slopes, k))
    for b in range(logs1.size):
        for a in range(n_slopes):
            _hill_column(
                0,
                first,
                log_x,
                slopes[a],
                logs1[b],
                root,
                u,
                inverse,
                work,
                columns1[b, a],
            )
    for b in range(logs2.size):
        for a in range(n_slopes):
            _hill_column(
                1,
                first,
                log_x,
                slopes[a],
                logs2[b],
                root,
                u,
                inverse,
                work,
                columns2[b, a],
            )
    for b1 in range(logs1.size):
        for b2 in range(logs2.size):
            point = b1 * logs2.size + b2
            value, a1, a2 = _best_slopes(fit, columns1[b1], columns2[b2], rest, total)
            values[point] = value
            chosen[point, 0], chosen[point, 1] = a1, a2


@jit_numpy_errors
def _profile_grid(
    fit: int,
    log_ratio: float,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    rest: FloatArray,
    total: float,
    u: FloatArray,
    inverse: FloatArray,
    slopes: FloatArray,
    logs: FloatArray,
    values: FloatArray,
) -> None:
    """The grid values at a held log ratio over the log EC50s ``logs`` of cell type 1
    and the slopes, ``(n_logs, n_slopes, n_slopes)`` for free shapes and ``(n_logs,
    n_slopes, 1)`` for the shared fits: a slope basin at an EC50 where another slope
    fits better stays a local minimum, as a steep curve's narrow basin at a dose
    is."""
    k = log_x.size
    n_slopes = slopes.size
    work = np.zeros(k)
    columns1 = np.zeros((n_slopes, k))
    columns2 = np.zeros((n_slopes, k))
    for b in range(logs.size):
        for a in range(n_slopes):
            _hill_column(
                0, first, log_x, slopes[a], logs[b], root, u, inverse, work, columns1[a]
            )
            _hill_column(
                1,
                first,
                log_x,
                slopes[a],
                logs[b] - log_ratio,
                root,
                u,
                inverse,
                work,
                columns2[a],
            )
        _slope_values(fit, columns1, columns2, rest, total, values[b])


# ---------------------------------------------------------------------------------------
# Fits and profiles from their starts
# ---------------------------------------------------------------------------------------


@jit_numpy_errors
def _refine_starts(
    fit: int,
    profiled: bool,
    log_ratio: float,
    starts: FloatArray,
    n_starts: int,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    z: FloatArray,
    bounds: FloatArray,
    optima: FloatArray,
    optimum_values: FloatArray,
    alpha_out: FloatArray,
) -> tuple[float, bool]:
    """Refine each start, rows of phi in ``starts``; returns the lowest Q and whether
    its refinement converged, with its levels and changes in ``alpha_out``, and writes
    the distinct optima found, lowest first, at most ``optima.shape[0]``, to
    ``optima`` with their values (infinite where fewer)."""
    p = _n_free(fit, profiled)
    lower, upper = np.zeros(p), np.zeros(p)
    _psi_bounds(fit, profiled, log_ratio, bounds, lower, upper)
    psi = np.zeros(p)
    phi, alpha = np.zeros(4), np.zeros(4)
    for slot in range(optima.shape[0]):
        optimum_values[slot] = math.inf
    best, best_converged = math.inf, False
    for s in range(n_starts):
        if not np.all(np.isfinite(starts[s])):
            continue
        _psi_of(fit, profiled, starts[s], psi)
        value, converged = _refine(
            fit,
            profiled,
            log_ratio,
            psi,
            lower,
            upper,
            log_x,
            first,
            root,
            z,
            phi,
            alpha,
        )
        if not math.isfinite(value):
            continue
        if value < best:
            best, best_converged = value, converged
            for j in range(4):
                alpha_out[j] = alpha[j]
        # Keep the distinct optima, lowest first.
        same = False
        for slot in range(optima.shape[0]):
            if math.isfinite(optimum_values[slot]):
                close = True
                for j in range(4):
                    if abs(optima[slot, j] - phi[j]) > 1e-6 * max(1.0, abs(phi[j])):
                        close = False
                if close:
                    same = True
                    if value < optimum_values[slot]:
                        optimum_values[slot] = value
                        for j in range(4):
                            optima[slot, j] = phi[j]
        if same:
            continue
        for slot in range(optima.shape[0]):
            if value < optimum_values[slot]:
                for later in range(optima.shape[0] - 1, slot, -1):
                    optimum_values[later] = optimum_values[later - 1]
                    for j in range(4):
                        optima[later, j] = optima[later - 1, j]
                optimum_values[slot] = value
                for j in range(4):
                    optima[slot, j] = phi[j]
                break
    return best, best_converged


@jit_numpy_errors
def _fit_pair(
    fit: int,
    log_x: FloatArray,
    first: int,
    root: FloatArray,
    z: FloatArray,
    rest: FloatArray,
    total: float,
    u: FloatArray,
    inverse: FloatArray,
    slopes: FloatArray,
    logs1: FloatArray,
    logs2: FloatArray,
    bounds: FloatArray,
    nested: FloatArray,
    n_nested: int,
    phi_out: FloatArray,
    alpha_out: FloatArray,
) -> tuple[float, bool]:
    """One fit of a gene: the lowest local minima of its grid and the ``nested``
    starts, rows of phi, each refined; writes the best phi and its levels and changes,
    and returns its Q and whether its refinement converged."""
    n_points = logs1.size * logs2.size
    values = np.full(n_points, math.inf)
    chosen = np.zeros((n_points, 2), dtype=np.int64)
    _surface(
        fit,
        log_x,
        first,
        root,
        rest,
        total,
        u,
        inverse,
        slopes,
        logs1,
        logs2,
        values,
        chosen,
    )
    minima = grid_minima(values, logs2.size)
    starts = np.full((STARTS + n_nested, 4), math.nan)
    n = 0
    for start in minima:
        if start < 0:
            continue
        b1, b2 = start // logs2.size, start % logs2.size
        starts[n, 0] = slopes[chosen[start, 0]]
        starts[n, 1] = slopes[chosen[start, 1]]
        starts[n, 2], starts[n, 3] = logs1[b1], logs2[b2]
        n += 1
    for s in range(n_nested):
        for j in range(4):
            starts[n, j] = nested[s, j]
        n += 1
    optima = np.full((1, 4), math.nan)
    optimum_values = np.zeros(1)
    value, converged = _refine_starts(
        fit,
        False,
        0.0,
        starts,
        n,
        log_x,
        first,
        root,
        z,
        bounds,
        optima,
        optimum_values,
        alpha_out,
    )
    for j in range(4):
        phi_out[j] = optima[0, j]
    return value, converged


@jit_numpy_errors
def _profile_at(
    fit: int,
    log_ratio: float,
    gene: tuple,  # type: ignore[type-arg]
    carried: FloatArray,
    n_carried: int,
    optima: FloatArray,
    optimum_values: FloatArray,
) -> float:
    """The profile of a fit at a held log ratio: the lowest Q from the local minima of
    the grid of ``n_logs`` log EC50s of cell type 1 over their feasible range and
    the slopes, each cell type's curve a step at each of its doses, and the carried
    optima, rows of phi; writes the distinct optima found to ``optima``. ``gene`` is
    the gene's search, as :func:`_gene_ratios` packs it."""
    log_x, first, root, z, rest, total, u, inverse, slopes, n_logs, bounds = gene
    lower, upper = np.zeros(4), np.zeros(4)
    _psi_bounds(fit, True, log_ratio, bounds, lower, upper)
    slots = 2 if fit == _FREE_SHAPES else 1
    low, high = lower[slots], upper[slots]
    n = n_logs if high > low else 1
    logs = np.empty(n)
    for b in range(n):
        logs[b] = low + (high - low) * b / (n - 1) if n > 1 else low
    if n > 1:
        logs[n - 1] = high
    # Free shapes read every other slope of the grid, whose pairs would otherwise
    # cost four times as much.
    grid_slopes = np.ascontiguousarray(slopes[::2]) if fit == _FREE_SHAPES else slopes
    n_slopes = grid_slopes.size
    values = np.full((n, n_slopes, n_slopes if fit == _FREE_SHAPES else 1), math.inf)
    _profile_grid(
        fit,
        log_ratio,
        log_x,
        first,
        root,
        rest,
        total,
        u,
        inverse,
        grid_slopes,
        logs,
        values,
    )
    minima = _grid_minima_3d(values)
    starts = np.full((STARTS + log_x.size + n_carried, 4), math.nan)
    count = 0
    n2 = values.shape[2]
    for start in minima:
        if start < 0:
            continue
        b, a1, a2 = start // (n_slopes * n2), (start // n2) % n_slopes, start % n2
        starts[count, 0] = grid_slopes[a1]
        starts[count, 1] = grid_slopes[a2 if fit == _FREE_SHAPES else a1]
        starts[count, 2] = logs[b]
        starts[count, 3] = logs[b] - log_ratio
        count += 1
    count = _steep_starts(
        log_x, first, log_ratio, low, high, bounds, starts[0], starts, count
    )
    for s in range(n_carried):
        for j in range(4):
            starts[count, j] = carried[s, j]
        count += 1
    alpha = np.zeros(4)
    value, _ = _refine_starts(
        fit,
        True,
        log_ratio,
        starts,
        count,
        log_x,
        first,
        root,
        z,
        bounds,
        optima,
        optimum_values,
        alpha,
    )
    return value


@jit_numpy_errors
def _steep_starts(
    log_x: FloatArray,
    first: int,
    log_ratio: float,
    low: float,
    high: float,
    bounds: FloatArray,
    best: FloatArray,
    starts: FloatArray,
    count: int,
) -> int:
    """Starts at a held log ratio with one cell type's curve a step at
    one of its positive doses: its slope at the upper bound and its EC50 at the dose,
    the other slope from ``best``, the grid's lowest start (both slopes the bound for
    the shared fits, which read the first). A steep curve's basin lies
    within a few hundredths of a log unit of the level it gives that dose, too narrow
    for a grid to sample; from its dose the slope stays at the bound and the EC50
    moves into it. Written from row ``count``, which is returned advanced."""
    for i in range(log_x.size):
        if log_x[i] == -math.inf:
            continue
        mine = i < first
        at = log_x[i] if mine else log_x[i] + log_ratio
        if not low <= at <= high:
            continue
        starts[count, 0] = bounds[_SLOPE_HIGH] if mine else best[0]
        starts[count, 1] = best[1] if mine else bounds[_SLOPE_HIGH]
        starts[count, 2] = at
        starts[count, 3] = at - log_ratio
        count += 1
    return count


@jit_numpy_errors
def _carried(
    optima: FloatArray,
    optimum_values: FloatArray,
    sources: tuple,  # type: ignore[type-arg]
    phi_hat: FloatArray,
    out: FloatArray,
) -> int:
    """The starts that a profile point carries, written to ``out``: the finite optima
    of each scan point in ``sources``, or the fit's own phi for a source of -1;
    returns how many."""
    n = 0
    for source in sources:
        if source < 0:
            for j in range(4):
                out[n, j] = phi_hat[j]
            n += 1
            continue
        for slot in range(MAX_CARRIED):
            if math.isfinite(optimum_values[source, slot]):
                for j in range(4):
                    out[n, j] = optima[source, slot, j]
                n += 1
    return n


@jit_numpy_errors
def _scan_deviances(
    fit: int,
    gene: tuple,  # type: ignore[type-arg]
    scan: FloatArray,
    phi_hat: FloatArray,
    objective: float,
    deviance: FloatArray,
    optima: FloatArray,
    optimum_values: FloatArray,
) -> bool:
    """The profile's deviance at each point of the scan, written to ``deviance`` with
    each point's optima, outward from the estimate, each point also from its
    neighbour's optima; returns whether a profile found a curve better than the fit by
    more than ``ABOVE_FIT``."""
    m = scan.size
    estimate = phi_hat[2] - phi_hat[3]
    short = False
    carried = np.zeros((MAX_CARRIED, 4))
    above = 0
    while above < m and scan[above] < estimate:
        above += 1
    for direction in range(2):
        if direction == 0:
            begin, stop, move = above, m, 1
        else:
            begin, stop, move = above - 1, -1, -1
        previous = -1
        point = begin
        while point != stop:
            n_carried = _carried(optima, optimum_values, (previous,), phi_hat, carried)
            value = _profile_at(
                fit,
                scan[point],
                gene,
                carried,
                n_carried,
                optima[point],
                optimum_values[point],
            )
            deviance[point] = value - objective
            short = short or deviance[point] < -ABOVE_FIT
            previous = point
            point += move
    return short


@jit_numpy_errors
def _interval_ends(
    fit: int,
    gene: tuple,  # type: ignore[type-arg]
    scan: FloatArray,
    phi_hat: FloatArray,
    objective: float,
    threshold: float,
    deviance: FloatArray,
    optima: FloatArray,
    optimum_values: FloatArray,
    ends: FloatArray,
) -> bool:
    """The interval's ends, written to ``ends`` as ratios: the lowest and highest
    ratios of the region within ``threshold`` on the scan, each found by Brent's
    method between the region's extreme and the scan point beyond it, each profile
    from the optima of both; 0 or infinity where the region reaches the scan's first
    or last point. Returns whether a profile found a curve better than the fit."""
    m = scan.size
    estimate = phi_hat[2] - phi_hat[3]
    short = False
    low, high = estimate, estimate
    low_point, high_point = -1, -1
    for point in range(m):
        if deviance[point] <= threshold:
            if scan[point] < low:
                low, low_point = scan[point], point
            if scan[point] > high:
                high, high_point = scan[point], point
    state = np.zeros(8)
    trial_optima = np.zeros((MAX_CARRIED, 4))
    trial_values = np.zeros(MAX_CARRIED)
    bracket = np.full((2 * MAX_CARRIED + 1, 4), math.nan)
    for side in range(2):
        inside = low if side == 0 else high
        inside_point = low_point if side == 0 else high_point
        if side == 0 and inside <= scan[0]:
            ends[0] = 0.0
            continue
        if side == 1 and inside >= scan[m - 1]:
            ends[1] = math.inf
            continue
        beyond = 0
        if side == 0:
            beyond = m - 1
            while scan[beyond] >= inside:
                beyond -= 1
        else:
            while scan[beyond] <= inside:
                beyond += 1
        f_inside = (
            -threshold if inside_point < 0 else deviance[inside_point] - threshold
        )
        n_carried = _carried(
            optima, optimum_values, (inside_point, beyond), phi_hat, bracket
        )
        root_start(state, scan[beyond], deviance[beyond] - threshold, inside, f_inside)
        x, done = root_point(state, ROOT_TOLERANCE)
        while not done:
            value = _profile_at(
                fit, x, gene, bracket, n_carried, trial_optima, trial_values
            )
            d = value - objective
            short = short or d < -ABOVE_FIT
            root_update(state, x, d - threshold)
            x, done = root_point(state, ROOT_TOLERANCE)
        ends[side] = math.exp(x)
    return short


@jit_numpy_errors
def _deviances_at(
    fit: int,
    gene: tuple,  # type: ignore[type-arg]
    scan: FloatArray,
    phi_hat: FloatArray,
    objective: float,
    at: FloatArray,
    optima: FloatArray,
    optimum_values: FloatArray,
    found: FloatArray,
) -> bool:
    """The deviance at each log ratio of ``at`` that is not NaN, written to
    ``found``, from the fit's optimum and the optima of the scan points either side;
    returns whether a profile found a curve better than the fit. The EC50 bounds put
    every log ratio asked for within the scan."""
    m = scan.size
    short = False
    trial_optima = np.zeros((MAX_CARRIED, 4))
    trial_values = np.zeros(MAX_CARRIED)
    bracket = np.zeros((2 * MAX_CARRIED + 1, 4))
    for which in range(at.size):
        if not math.isfinite(at[which]):
            continue
        above = 0
        while above < m - 1 and scan[above] < at[which]:
            above += 1
        n_carried = _carried(
            optima, optimum_values, (-1, max(above - 1, 0), above), phi_hat, bracket
        )
        value = _profile_at(
            fit, at[which], gene, bracket, n_carried, trial_optima, trial_values
        )
        found[which] = value - objective
        short = short or found[which] < -ABOVE_FIT
    return short


@jit_numpy_errors
def _ratio_profile(
    fit: int,
    gene: tuple,  # type: ignore[type-arg]
    scan: FloatArray,
    phi_hat: FloatArray,
    objective: float,
    threshold: float,
    margin: float,
    ends: FloatArray,
    equivalence: FloatArray,
) -> tuple[float, bool]:
    """The interval of a fit's EC50 ratio, written to ``ends`` as ratios, the
    deviance at a ratio of 1, returned, and with a margin, the signed roots of the
    equivalence statistics, written to ``equivalence``; returns also whether a
    profile found a curve better than the fit by more than ``ABOVE_FIT``. ``gene`` is
    the gene's search, as :func:`_gene_ratios` packs it."""
    m = scan.size
    deviance = np.full(m, math.inf)
    optima = np.full((m, MAX_CARRIED, 4), math.nan)
    optimum_values = np.full((m, MAX_CARRIED), math.inf)
    short = _scan_deviances(
        fit, gene, scan, phi_hat, objective, deviance, optima, optimum_values
    )
    if _interval_ends(
        fit,
        gene,
        scan,
        phi_hat,
        objective,
        threshold,
        deviance,
        optima,
        optimum_values,
        ends,
    ):
        short = True
    at = np.array([0.0, -margin, margin])
    found = np.full(3, math.nan)
    if _deviances_at(
        fit, gene, scan, phi_hat, objective, at, optima, optimum_values, found
    ):
        short = True
    if math.isfinite(margin):
        estimate = phi_hat[2] - phi_hat[3]
        for side in range(2):
            equivalence[side] = _equivalence_root(
                side, estimate, margin, found[1 + side], scan, deviance
            )
    return found[0], short


@jit_numpy_errors
def _equivalence_root(
    side: int,
    estimate: float,
    margin: float,
    at_edge: float,
    scan: FloatArray,
    deviance: FloatArray,
) -> float:
    """The signed root of the likelihood-ratio statistic of one one-sided null
    hypothesis of equivalence, the log ratio at or below -ln m (side 0) or at or above
    ln m (side 1): the square root of the smallest deviance over the null region, the
    margin's own (``at_edge``) and that of every scan point beyond it, positive where
    the estimate lies outside the null region; minus the root of the margin's
    deviance where the estimate lies inside it."""
    edge = -margin if side == 0 else margin
    inside_null = estimate <= edge if side == 0 else estimate >= edge
    if inside_null:
        return -math.sqrt(max(at_edge, 0.0))
    smallest = at_edge
    for point in range(scan.size):
        beyond_edge = scan[point] < edge if side == 0 else scan[point] > edge
        if beyond_edge and deviance[point] < smallest:
            smallest = deviance[point]
    return math.sqrt(max(smallest, 0.0))


# ---------------------------------------------------------------------------------------
# Every gene
# ---------------------------------------------------------------------------------------


@jit_numpy_errors
def _gene_ratios(
    pair: tuple,  # type: ignore[type-arg]
    root: FloatArray,
    means: FloatArray,
    separate: FloatArray,
    threshold: float,
    phi: FloatArray,
    alpha: FloatArray,
    values: FloatArray,
    converged: npt.NDArray[np.bool_],
    ends: FloatArray,
    zero: FloatArray,
    equivalence: FloatArray,
    short: npt.NDArray[np.bool_],
) -> None:
    """The three fits of one gene, each with its interval, deviance at a ratio of 1
    and equivalence statistics; ``separate`` is phi of each cell type's own fit."""
    log_x, first, slopes, logs1, logs2, bounds, scan, n_logs, margin = pair
    k = log_x.size
    z = np.zeros(k)
    whiten(root, means.reshape((k, 1)), z.reshape((k, 1)))
    u, inverse = np.zeros((k, 2)), np.zeros((2, 2))
    rest, total = _level_projection(first, root, z, u, inverse)
    # Starts that each fit nests: each cell type's own fit with either cell type's
    # slope for both (rows 0 and 1), the shared shape's optimum (2), the shared
    # slope's (3), and for free shapes each cell type's own fit as it is (4).
    nested = np.full((5, 4), math.nan)
    for row in (0, 1, 4):
        for j in range(4):
            nested[row, j] = separate[j]
    nested[0, 1] = separate[0]
    nested[1, 0] = separate[1]
    for fit in range(_N_FITS):
        n_nested = 5 if fit == _FREE_SHAPES else 2 + fit
        values[fit], converged[fit] = _fit_pair(
            fit,
            log_x,
            first,
            root,
            z,
            rest,
            total,
            u,
            inverse,
            slopes,
            logs1,
            logs2,
            bounds,
            nested,
            n_nested,
            phi[fit],
            alpha[fit],
        )
        if fit < 2:
            for j in range(4):
                nested[2 + fit, j] = phi[fit, j]
    gene = (log_x, first, root, z, rest, total, u, inverse, slopes, n_logs, bounds)
    for fit in range(_N_FITS):
        if not math.isfinite(values[fit]):
            continue
        zero[fit], short[fit] = _ratio_profile(
            fit,
            gene,
            scan,
            phi[fit],
            values[fit],
            threshold,
            margin,
            ends[fit],
            equivalence[fit],
        )


@jit_numpy_errors
def _genes_range(
    pair: tuple,  # type: ignore[type-arg]
    roots: FloatArray,
    means: FloatArray,
    separate: FloatArray,
    thresholds: FloatArray,
    active: npt.NDArray[np.bool_],
    phi: FloatArray,
    alpha: FloatArray,
    values: FloatArray,
    converged: npt.NDArray[np.bool_],
    ends: FloatArray,
    zero: FloatArray,
    equivalence: FloatArray,
    short: npt.NDArray[np.bool_],
    start: int,
    stop: int,
) -> None:
    for g in range(start, stop):
        if active[g]:
            _gene_ratios(
                pair,
                roots[g],
                means[g],
                separate[g],
                thresholds[g],
                phi[g],
                alpha[g],
                values[g],
                converged[g],
                ends[g],
                zero[g],
                equivalence[g],
                short[g],
            )


@jit(parallel=True)
def _potency_ratios_parallel(
    pair: tuple,  # type: ignore[type-arg]
    roots: FloatArray,
    means: FloatArray,
    separate: FloatArray,
    thresholds: FloatArray,
    active: npt.NDArray[np.bool_],
    phi: FloatArray,
    alpha: FloatArray,
    values: FloatArray,
    converged: npt.NDArray[np.bool_],
    ends: FloatArray,
    zero: FloatArray,
    equivalence: FloatArray,
    short: npt.NDArray[np.bool_],
    n_runs: int,
) -> None:
    """Every gene's fits and profiles in ``n_runs`` runs of genes on numba's
    threads."""
    n = means.shape[0]
    for run in prange(n_runs):
        _genes_range(
            pair,
            roots,
            means,
            separate,
            thresholds,
            active,
            phi,
            alpha,
            values,
            converged,
            ends,
            zero,
            equivalence,
            short,
            run * n // n_runs,
            (run + 1) * n // n_runs,
        )


@jit
def _potency_ratios_serial(
    pair: tuple,  # type: ignore[type-arg]
    roots: FloatArray,
    means: FloatArray,
    separate: FloatArray,
    thresholds: FloatArray,
    active: npt.NDArray[np.bool_],
    phi: FloatArray,
    alpha: FloatArray,
    values: FloatArray,
    converged: npt.NDArray[np.bool_],
    ends: FloatArray,
    zero: FloatArray,
    equivalence: FloatArray,
    short: npt.NDArray[np.bool_],
) -> None:
    """Every gene's fits and profiles on the calling thread."""
    _genes_range(
        pair,
        roots,
        means,
        separate,
        thresholds,
        active,
        phi,
        alpha,
        values,
        converged,
        ends,
        zero,
        equivalence,
        short,
        0,
        means.shape[0],
    )
