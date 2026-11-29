"""Benchmark doses and target doses of fitted dose-response curves, with
profile-likelihood or bootstrap bounds.

A fitted curve says what shape a response takes, not at which dose the response
reaches a given size. Regulators read that dose as a benchmark dose (BMD): the dose at
which the curve's change from its level at dose 0 reaches a stated benchmark response
(BMR), with a lower bound (BMDL) and an upper bound (BMDU) (Crump 1984; US EPA 2012).
:func:`benchmark_doses` computes them for every gene of a
:class:`~cytepool.stats.dose_curves.DoseCurveFits`, at one or several
:class:`~cytepool.BenchmarkResponse` values, and :class:`BenchmarkDoses` holds them with
the statistics that the checks of regulatory guidance read: those of BMDS, NTP 2018,
EPA's ETAP 2024 and EFSA 2022. The definitions, the bounds and the checks are in
https://docs.nygen.io/CytePool/statistics/potency#benchmark-doses.

The BMD:
    The lowest dose x above 0 at which |f(x) - f(0)| = R, R the BMR's size, searched
    from a hundredth of the lowest positive dose (DRomics' ``minBMD``) to 50 times the
    top dose. A crossing below the search's lowest dose is given as that dose, as
    DRomics gives it; a crossing above the top dose is given, as BMDS gives it.

The bounds:
    The BMDL and BMDU are the lowest and highest doses b whose profile log-likelihood,
    the largest log-likelihood of a curve whose change at b is R in the BMD's
    direction, lies within half the chi-square(1) quantile at 0.90 of the maximum:
    one-sided 95% bounds each, given the gene's chosen model, and BMDL to BMDU a
    two-sided 90% interval (US EPA 2012 Sec. 2.3.8). Where the BMR is a multiple of
    the SD, the SD moves with the curve in the profile, as BMDS profiles it. Where the
    curves weigh dose-group means with a first-stage variance s^2 on df degrees of
    freedom, an absolute BMR's bounds read the increase of the weighted sum of squares
    over s^2 against F(1, df) at 0.90, which is Fieller's (1954) exact bound for a
    straight line; an SD-based BMR's profile adds the likelihood of s^2 and reads
    chi-square(1).

Averaged curves:
    One model per gene understates the uncertainty of a BMD: the chosen model's
    bounds do not carry the doubt about the choice (Buckland et al. 1997; Ringblom et
    al. 2014). With ``model="average"`` each gene's curve is the sum of its models'
    curves weighted by their Akaike weights, the AICc weights of the fits (Burnham and
    Anderson 2002), the indirect averaging of EFSA 2022 (Aerts et al. 2020), and its
    BMD is the first crossing of the BMR on that curve, not given above the top dose,
    where the members that still change carry it. Its bounds are the 5th and 95th
    percentiles of the BMDs of resamples of the dose-group means, drawn as
    DoseFinding's ``bFitMod(type = "bootstrap")`` draws them (Bornkamp et al. 2026),
    each refitted with every model and averaged again (Wheeler and Bailer 2007):
    resamples that do not reach the BMR within the doses count as infinity, as
    DRomics' ``bmdboot`` counts them. ``bounds="bootstrap"`` gives the same bounds for
    one model per gene, the best chosen again in each resample.

Target doses:
    :func:`target_doses` reads the lowest dose at which each gene's curve reaches a
    stated change from dose 0 in its direction, DoseFinding's TD, the target dose of
    MCP-Mod's modelling step (Pinheiro et al. 2014), with the 2.5th and 97.5th
    percentiles of the resamples' target doses as its two-sided 95% interval.

EC50s, Hill slopes and plateaus:
    :func:`ec50s` reads each gene's Hill curve, the log-logistic curve of the sets
    ``"ll4"`` and ``"dromics"``, the Hill model of ``"epa"`` and ``"bmdexpress"`` or the
    sigmoid Emax model of ``"dosefinding"``, as pharmacologists read it (Neubig et al. 2003): the EC50, the dose of half the curve's
    change from its level at dose 0 to its plateau at high doses (Sebaugh 2011's
    relative EC50); the Hill slope, in GraphPad Prism's sign, positive for a rise; and
    the two plateaus. The EC50's two-sided 95% interval holds the EC50s whose profile,
    the curve's fit with the EC50 held there, lies within an F quantile at 0.95 of the
    maximum: F(1, n - 4) on the curve's residual variance under constant variance,
    Prism's extra-sum-of-squares F test, searched as Venzon and Moolgavkar (1988)
    describe, or F(1, df) on the variance of a moderated fit. An EC50 is reportable with
    two tested doses beyond each bend of the curve (Sebaugh 2011), where the curve has
    covered 17.6% and 82.4% of its change: at EC50 / 4.6805^(1/|h|) and EC50 x
    4.6805^(1/|h|), h the Hill slope (Sebaugh and McCray 2003, as Micheli et al. 2021
    give the constant). https://docs.nygen.io/CytePool/statistics/potency#ec50s explains
    them.

References:
    Crump KS (1984). A new method for determining allowable daily intakes.
    Fundamental and Applied Toxicology 4, 854-871. doi:10.1016/0272-0590(84)90107-6

    US EPA (2012). Benchmark Dose Technical Guidance. EPA/100/R-12/001, Risk
    Assessment Forum, US Environmental Protection Agency, Washington, DC.

    Fieller EC (1954). Some problems in interval estimation. Journal of the Royal
    Statistical Society, Series B 16, 175-185. doi:10.1111/j.2517-6161.1954.tb00159.x

    Neubig RR, Spedding M, Kenakin T, Christopoulos A (2003). International Union of
    Pharmacology Committee on Receptor Nomenclature and Drug Classification. XXXVIII.
    Update on terms and symbols in quantitative pharmacology. Pharmacological Reviews
    55, 597-606. doi:10.1124/pr.55.4.4

    Sebaugh JL (2011). Guidelines for accurate EC50/IC50 estimation. Pharmaceutical
    Statistics 10, 128-134. doi:10.1002/pst.426

    Sebaugh JL, McCray PD (2003). Defining the linear portion of a sigmoid-shaped
    curve: bend points. Pharmaceutical Statistics 2, 167-174. doi:10.1002/pst.62

    Micheli P, Ribeiro R, Giorgetti A (2021). A mechanistic model of NMDA and AMPA
    receptor-mediated synaptic transmission in individual hippocampal CA3-CA1
    synapses: a computational multiscale approach. International Journal of
    Molecular Sciences 22, 1536. doi:10.3390/ijms22041536

    Venzon DJ, Moolgavkar SH (1988). A method for computing profile-likelihood-based
    confidence intervals. Applied Statistics 37, 87-94. doi:10.2307/2347496

    Buckland ST, Burnham KP, Augustin NH (1997). Model selection: an integral part of
    inference. Biometrics 53, 603-618. doi:10.2307/2533961

    Burnham KP, Anderson DR (2002). Model Selection and Multimodel Inference, 2nd
    edition. Springer, New York. doi:10.1007/b97636

    Wheeler MW, Bailer AJ (2007). Properties of model-averaged BMDLs: a study of model
    averaging in dichotomous response risk estimation. Risk Analysis 27, 659-670.
    doi:10.1111/j.1539-6924.2007.00920.x

    Aerts M, Wheeler MW, Cortiñas Abrahantes J (2020). An extended and unified
    modeling framework for benchmark dose estimation for both continuous and binary
    data. Environmetrics 31, e2630. doi:10.1002/env.2630

    Ringblom J, Johanson G, Öberg M (2014). Current modeling practice may lead to
    falsely high benchmark dose estimates. Regulatory Toxicology and Pharmacology 69,
    171-177. doi:10.1016/j.yrtph.2014.03.004

    EFSA Scientific Committee (2022). Guidance on the use of the benchmark dose
    approach in risk assessment. EFSA Journal 20, e07584. doi:10.2903/j.efsa.2022.7584

    Pinheiro J, Bornkamp B, Glimm E, Bretz F (2014). Model-based dose finding under
    model uncertainty using general parametric models. Statistics in Medicine 33,
    1646-1661. doi:10.1002/sim.6052

    Bornkamp B, Pinheiro J, Bretz F, Sandig L, Thomas M, Sabanes Bove D (2026).
    DoseFinding: Planning and Analyzing Dose Finding Experiments. R package version
    1.4-2. https://cran.r-project.org/package=DoseFinding
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from numbers import Real
from typing import Any

import numpy as np
import numpy.typing as npt

from cytepool._columns import text_column
from cytepool._jit import by_chunks, thread_limit
from cytepool._masked_arrays import read_only, reject_masked
from cytepool._messages import close_matches, listing
from cytepool._options import (
    checked_flag,
    positive_integer,
    real_number,
    recorded_seed,
)
from cytepool._rule_sets import BY_NAME, ETAP_2024, MODELS, NTP_2018
from cytepool.benchmark_responses import ABSOLUTE, BenchmarkResponse
from cytepool.stats._benchmark_dose_flags import (
    FlagInputs,
    accepted_rows,
    checked_flag_sets,
    failed_checks,
    kept_rows,
)
from cytepool.stats._benchmark_dose_search import (
    A0,
    BMD,
    CHANGE_GIVEN_VARIANCE,
    CHANGE_IN_SD,
    CHANGE_PROFILED_VARIANCE,
    CROSSED,
    CROSSED_BELOW_RANGE,
    DIRECTION,
    FORM,
    N_EFF,
    NEVER_CROSSED,
    OBJECTIVE_FIT,
    PIECE,
    S2,
    THRESHOLD,
    VALUE,
    EC50_ESTIMATE,
    EC50_OBJECTIVE,
    EC50_S2,
    EC50_SCALE,
    EC50_THRESHOLD,
    bounds_parallel,
    bounds_serial,
    ec50_intervals_parallel,
    ec50_intervals_serial,
    first_crossings,
    scan_doses,
    search_range,
    sum_crossings_parallel,
    sum_crossings_serial,
    sum_scan_doses,
)
from cytepool.stats._dose_curve_models import (
    C_MAX,
    EXPONENT_MAX,
    EXPONENT_MIN,
    LOG_LOGISTIC,
    SET_PARAMETERS,
    SETS,
    DoseScale,
    bounds,
    constraint,
    exponential_sign_gap,
    grid,
    internal,
    is_linear,
    location_doses,
    mean_values,
    model_of,
    n_linear,
    turn_doses,
)
from cytepool.stats._dose_curve_search import grid_bases, whitening_roots
from cytepool.stats._result_tables import feature_id_column
from cytepool.stats.distributions import chi2_ppf, chi2_sf, f_ppf
from cytepool.stats.dose_curves import (
    TIE,
    DoseCurveFits,
    _GeneResamples,
    _refit_resamples,
)
from cytepool.table import Table

__all__ = [
    "BenchmarkDoses",
    "EC50s",
    "TargetDoses",
    "benchmark_doses",
    "ec50s",
    "target_doses",
]

FloatArray = npt.NDArray[np.float64]

LEVEL = 0.95
BOUNDS = "one-sided 95% profile-likelihood bounds"
BOOTSTRAP_BOUNDS = "one-sided 95% bootstrap bounds"
BEST = "best"
AVERAGE = "average"
"""Each gene's curve averaged over its models by their Akaike weights."""
PROFILE, BOOTSTRAP = "profile", "bootstrap"
N_RESAMPLES = 1000
"""The resamples of the bootstrap by default: DRomics' least number for ``bmdboot``
and DoseFinding's default ``nSim``."""

WITHIN = "within the doses"
BELOW = "below the lowest dose"
FLOORED = "below a hundredth of the lowest dose"
ABOVE = "above the top dose"
NOT_REACHED = "not reached"
NO_CURVE = "no curve"
NO_MODEL = "no model chosen"
UNDEFINED = "BMR undefined"
STATUSES = (WITHIN, BELOW, FLOORED, ABOVE, NOT_REACHED, NO_CURVE, NO_MODEL, UNDEFINED)
"""The statuses of a BMD, in the order the repr counts them."""

# A curve's SD at most this share of the largest dose-group mean is rounding alone:
# the values have no spread about the curve.
_ROUNDING = 64.0 * float(np.finfo(np.float64).eps)


@dataclass(frozen=True, eq=False, repr=False)
class BenchmarkDoses:
    """The benchmark doses of every gene's curve, with their bounds and the
    statistics that the checks of BMDS, NTP 2018, EPA's ETAP 2024 and EFSA 2022 read.

    Rows of the arrays of shape ``(n_bmrs, n_genes)`` are the BMRs, in the order of
    ``benchmark_responses``; columns are genes, in the fits' order. The arrays are
    read-only.
    https://docs.nygen.io/CytePool/statistics/potency#benchmark-doses defines each
    quantity and how to read it.

    Attributes:
        benchmark_responses: The BMRs, as given, then the 1 SD comparison that US EPA
            2012 asks to present beside any other BMR, unless given.
        model_set: The set of the curves: ``"epa"``, ``"bmdexpress"``, ``"ll4"``,
            ``"dromics"`` or ``"dosefinding"``.
        model: ``"best"``, each gene's model of lowest AICc; ``"average"``, each
            gene's curve averaged over its models by their Akaike weights; a
            document's choice, ``"ntp_2018"``, ``"etap_2024"`` or ``"bmds_2026"``; or
            the name of the model every gene's BMD was computed from.
        gene_models: ``(n_genes,)`` the model of each gene's BMD, ``"average"`` for
            an averaged curve, empty where none; the ``models`` of
            :class:`~cytepool.stats.dose_curves.DoseCurveFits` name the models
            fitted.
        variance: How the curves weighed the dose-group means: ``"constant"``,
            ``"weighted"`` or ``"moderated"``.
        bounds: Whether bounds were computed; a cell type that supports only
            description gets none.
        bounded: ``(n_genes,)`` the genes whose bounds were computed: every gene
            with ``bounds``, or under ``dose_response(averaging="akaike")`` the genes
            that pass the gate.
        n_resamples: The resamples of bootstrap bounds; 0 for profile-likelihood
            bounds or none.
        seed: The seed of bootstrap bounds, which
            ``benchmark_doses(fits, bmr, ..., rng=seed)`` takes back to draw the same
            resamples; None without them.
        lowest_dose: The lowest positive dose of the fits.
        top_dose: The highest dose of the fits.
        bmr_change: The BMR's size R in the values' units, such as log2 units for an
            SD-based BMR.
        bmd: The BMD; NaN where not reached, without a curve or with the BMR
            undefined (``status``), and for an averaged curve whose BMD lies above
            the top dose, where the members that still change there carry it.
        bmdl: The lower bound, the lowest dose of the likelihood's region, or under
            NTP's and ETAP's choices of the piece of it that holds the BMD, as BMDS 2
            bounds a BMD; or the 5th percentile of the resamples' BMDs for bootstrap
            bounds; 0 where that reaches the search's lowest dose; NaN without
            bounds, without a BMD, where the values have no spread about the curve,
            or, for every BMR of the gene, where the profile found a likelihood above
            the fit's, at a BMD or at a dose of the search, so that the fit was not
            its maximum, or more than half the resamples had no curve. Bootstrap
            bounds need not hold the BMD: a BMDL can lie above it.
        bmdu: The upper bound, the highest dose of the same region or piece, or the
            95th percentile of the resamples' BMDs, those beyond the top dose or not
            reached counting as infinity; infinity where that reaches the search's
            highest dose or beyond the top dose for bootstrap bounds; NaN as for
            ``bmdl``.
        direction: ``"up"`` or ``"down"``, the direction of the change at the BMD;
            empty without a BMD.
        status: Where the BMD lies: ``"within the doses"``, ``"below the lowest
            dose"``, ``"below a hundredth of the lowest dose"`` (the BMD is given as
            that dose), ``"above the top dose"``, ``"not reached"`` (no crossing up
            to 50 times the top dose), ``"no curve"`` (no model to read: none fitted,
            or none with a finite AICc), ``"no model chosen"`` (a document's choice
            found no model whose BMD it keeps) or ``"BMR undefined"`` (an SD of 0,
            values without spread about the curve, or no vehicle to scale the SD to).
        threshold: The deviance the bounds read: chi-square(1) at 0.90, or F(1, df)
            at 0.90 for an absolute BMR whose curves weigh a first stage's variance;
            NaN without bounds and for bootstrap bounds.
        fit_p_value: ``(n_genes,)`` the p-value of BMDS's test 4, the likelihood ratio
            test of each gene's model against a mean per dose group, (df + K) log(1 +
            (K - p) F / df) on a chi-square of K - p degrees of freedom, F the curves'
            F-test of lack of fit; for an averaged curve, its best model's, which says
            whether one of the models it averages fits. Outside a document's choice
            every parameter counts
            in p, as in the curves' AIC, so that where a parameter is at a bound the
            p-value differs from the fit p-value of BMDS 2 and pybmds, which leave
            such parameters out; under a document's choice, p counts the mean
            parameters as that document's program does: those not at a bound of BMDS
            2's programs for NTP and ETAP, those pybmds does not flag as bounded for
            BMDS. NaN without replicates.
        scaled_residual_near_bmd: The scaled residual of the dose group nearest the
            BMD on the dose scale, the lower dose on a tie (BMDS's residual of
            interest); an averaged curve's residuals are those of its means about the
            averaged curve, scaled by its SD as a single curve's are.
        scaled_residual_at_vehicle: ``(n_genes,)`` the scaled residual of the vehicle
            group.
        vehicle_sd_ratio: ``(n_genes,)`` under constant variance, the curve's SD over
            the vehicle replicates' sample SD (at least 1e-6), BMDS's check of the
            modelled SD; NaN otherwise.
        constant_variance_p_value: ``(n_genes,)`` under constant variance, the
            likelihood ratio test of one variance against a variance per dose group
            (BMDS's test 2), on K - 1 degrees of freedom; NaN otherwise, and where a
            group has fewer than two samples or no spread.
        model_choice: ``(n_genes,)`` under a document's choice, why each gene's
            model was chosen, such as ``"lowest AIC"``; empty otherwise.
        feature_ids: ``(n_genes,)`` the genes' ids that :meth:`table` writes, from
            :meth:`DoseResponseResult.benchmark_doses
            <cytepool.DoseResponseResult.benchmark_doses>`; None from
            :func:`benchmark_doses`, whose table numbers the genes.
    """

    benchmark_responses: tuple[BenchmarkResponse, ...]
    model_set: str
    model: str
    gene_models: np.ndarray
    variance: str
    bounds: bool
    lowest_dose: float
    top_dose: float
    bmr_change: FloatArray
    bmd: FloatArray
    bmdl: FloatArray
    bmdu: FloatArray
    direction: np.ndarray
    status: np.ndarray
    threshold: FloatArray
    fit_p_value: FloatArray
    scaled_residual_near_bmd: FloatArray
    scaled_residual_at_vehicle: FloatArray
    vehicle_sd_ratio: FloatArray
    constant_variance_p_value: FloatArray
    model_choice: np.ndarray
    bounded: np.ndarray
    n_resamples: int
    seed: int | None
    feature_ids: np.ndarray | None = None

    def accepted(self, flag_set: str) -> npt.NDArray[np.bool_]:
        """Whether each BMD passes a document's acceptance: a BMD whose fit p-value
        is a number and that fails none of the document's checks but those it keeps
        aside, such as NTP's flag of a BMD more than 10-fold below the lowest dose
        (https://docs.nygen.io/CytePool/statistics/potency#rule-sets). The checks
        skip what a row lacks, and acceptance asks for all a criterion reads, so a
        gene without bounds is not accepted.

        Args:
            flag_set: ``"ntp_2018"`` or ``"etap_2024"``; BMDS's bins and EFSA's
                indicators accept no gene and are refused.

        Returns:
            ``(n_bmrs, n_genes)``, rows the BMRs in order.

        Raises:
            ValueError: If ``flag_set`` is not ``"ntp_2018"`` or ``"etap_2024"``,
                or the BMDs have no bounds, which both documents' criteria read.
            TypeError: If ``flag_set`` is not text.
        """
        if not isinstance(flag_set, str):
            raise TypeError(f"flag_set must be text, got {type(flag_set).__name__}")
        if flag_set not in (NTP_2018, ETAP_2024):
            raise ValueError(
                "accepted reads a document's acceptance of a gene's BMD, which "
                f"'ntp_2018' and 'etap_2024' state; got {flag_set!r}"
                f"{close_matches(flag_set, (NTP_2018, ETAP_2024))}; BMDS's bins "
                "('bmds_2026') and EFSA's indicators ('efsa_2022') accept no gene"
            )
        kept = accepted_rows(flag_set, self._flag_inputs())
        return read_only(kept.reshape(self.bmd.shape))

    def table(self, *, feature_ids: Any = None, flags: Any = None) -> Table:
        """Return the benchmark doses as a table, one row per BMR and gene.

        The BMRs in order, each with every gene in order: ``feature_id``, ``bmr`` (the
        BMR's label), ``model``, under a document's choice ``model_choice`` and
        ``fit_p_value``, then ``direction``, ``bmr_change``, ``bmd``, ``bmdl``,
        ``bmdu``, ``bmd_status``, then ``flags_<set>`` for each set of ``flags``: the
        checks the row fails, joined by "; ", empty when none
        (https://docs.nygen.io/CytePool/statistics/potency#benchmark-dose-flags).

        Args:
            feature_ids: One id per gene, as text; by default the result's
                ``feature_ids``, or ``feature_0``, ``feature_1``, ... without them.
            flags: The checks of BMDS, NTP, ETAP or EFSA, as a set's name or a list
                of names: ``"bmds_2026"``, ``"ntp_2018"``, ``"etap_2024"`` or
                ``"efsa_2022"``; None for none.

        Raises:
            ValueError: If ``feature_ids`` does not give one id per gene, or a set is
                unknown or repeated.
            TypeError: If an id or a set is not text, or ``feature_ids`` is a numpy
                masked array.
        """
        sets = checked_flag_sets(flags)
        n_bmrs, n_genes = self.bmd.shape
        given = self.feature_ids if feature_ids is None else feature_ids
        ids = feature_id_column(given, n_genes)
        genes = np.tile(np.arange(n_genes), n_bmrs)
        labels = np.repeat([bmr.label for bmr in self.benchmark_responses], n_genes)
        columns: dict[str, Any] = {
            "feature_id": ids[genes],
            "bmr": text_column(labels.tolist()),
            "model": text_column(self.gene_models[genes].tolist()),
        }
        if self.model in DOCUMENTS:
            columns["model_choice"] = text_column(self.model_choice[genes].tolist())
            columns["fit_p_value"] = self.fit_p_value[genes]
        columns |= {
            "direction": text_column(self.direction.ravel().tolist()),
            "bmr_change": self.bmr_change.ravel(),
            "bmd": self.bmd.ravel(),
            "bmdl": self.bmdl.ravel(),
            "bmdu": self.bmdu.ravel(),
            "bmd_status": text_column(self.status.ravel().tolist()),
        }
        for flag_set in sets:
            columns[f"flags_{flag_set}"] = text_column(
                failed_checks(flag_set, self._flag_inputs())
            )
        return Table(columns)

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        values = {item.name: getattr(self, item.name) for item in fields(self)}
        return (_frozen_benchmark_doses, (values,))

    def _flag_inputs(self) -> FlagInputs:
        n_bmrs = self.bmd.shape[0]

        def rows(values: FloatArray) -> FloatArray:
            return np.tile(values, n_bmrs)

        return FlagInputs(
            bmd=self.bmd.ravel(),
            bmdl=self.bmdl.ravel(),
            bmdu=self.bmdu.ravel(),
            bounds=np.tile(self.bounded, n_bmrs),
            lowest_dose=self.lowest_dose,
            top_dose=self.top_dose,
            fit_p_value=rows(self.fit_p_value),
            residual_near_bmd=self.scaled_residual_near_bmd.ravel(),
            residual_at_vehicle=rows(self.scaled_residual_at_vehicle),
            vehicle_sd_ratio=rows(self.vehicle_sd_ratio),
            constant_variance_p_value=rows(self.constant_variance_p_value),
        )

    def __repr__(self) -> str:
        n_genes = self.bmd.shape[1]
        model = (
            "curves averaged by Akaike weights"
            if self.model == AVERAGE
            else f"{self.model} model"
        )
        lines = [
            f"BenchmarkDoses ({self.model_set}, {model}, {self.variance} variance): "
            f"{n_genes:,} gene{'' if n_genes == 1 else 's'}; {self._bounds_text()}"
        ]
        for i, bmr in enumerate(self.benchmark_responses):
            lines.append(f"  {bmr.label}: {_status_counts(self.status[i])}")
        missing = int(np.count_nonzero(self._bounds_missing()))
        if missing:
            why = (
                "the profile found a likelihood above the fit's, or the values have "
                "no spread about the curve"
                if self.n_resamples == 0
                else "more than half the resamples had no curve, or the values have "
                "no spread"
            )
            lines.append(
                f"  bounds not computed for {missing:,} BMD"
                f"{'' if missing == 1 else 's'}: {why}"
            )
        return "\n".join(lines)

    def _bounds_text(self) -> str:
        """How the bounds were computed, for printouts and records."""
        if not self.bounds:
            return "no bounds"
        if self.n_resamples == 0:
            return BOUNDS
        text = f"{BOOTSTRAP_BOUNDS} from {self.n_resamples:,} resamples"
        bounded = int(np.count_nonzero(self.bounded))
        if bounded < self.bounded.size:
            text += f", for {bounded:,} gene{'' if bounded == 1 else 's'}"
        return text

    def _bounds_missing(self) -> np.ndarray:
        """Rows with a BMD whose bounds were asked for and could not be computed."""
        return np.asarray(
            self.bounded[None, :] & np.isfinite(self.bmd) & np.isnan(self.bmdl)
        )


def _frozen_benchmark_doses(values: dict[str, Any]) -> BenchmarkDoses:
    """BenchmarkDoses of read-only arrays, as benchmark_doses builds them; pickled
    results are rebuilt by it."""
    frozen: dict[str, Any] = {
        name: read_only(value) if isinstance(value, np.ndarray) else value
        for name, value in values.items()
    }
    return BenchmarkDoses(**frozen)


def _status_counts(status: np.ndarray) -> str:
    """The count of each status, in the order of ``STATUSES``, for printouts."""
    parts = [
        f"{int(np.count_nonzero(status == name)):,} {name}"
        for name in STATUSES
        if np.any(status == name)
    ]
    return ", ".join(parts) or "none"


def _benchmark_record(found: BenchmarkDoses | None) -> dict[str, Any] | None:
    """The record of a cell type's benchmark doses: the BMRs, the bounds or why there
    are none, the distribution each BMR's bounds read, the doses searched and the BMDs
    whose bounds could not be computed; None without them."""
    if found is None:
        return None
    low, high = search_range(found.lowest_dose, found.top_dose)
    bootstrap = found.n_resamples > 0
    return {
        "bmrs": [bmr.to_dict() for bmr in found.benchmark_responses],
        "model": found.model,
        "bounds": (
            found._bounds_text()
            if found.bounds
            else "none: the cell type supports only description"
        ),
        "thresholds": {
            bmr.label: (
                "5th and 95th percentiles of the resamples' BMDs"
                if bootstrap
                else _threshold_name(found.variance, bmr)
            )
            for bmr in found.benchmark_responses
        },
        "n_resamples": found.n_resamples,
        "seed": found.seed,
        "n_genes_bounded": int(np.count_nonzero(found.bounded)),
        "doses_searched": [low, high],
        "n_bounds_not_computed": int(np.count_nonzero(found._bounds_missing())),
    }


def _threshold_name(variance: str, bmr: BenchmarkResponse) -> str:
    """The distribution whose 0.90 quantile the bounds of a BMR read."""
    if variance == "constant" or bmr.kind != ABSOLUTE:
        return "chi-square(1) at 0.90"
    return "F(1, df) at 0.90, df the degrees of freedom of each gene's variance"


def benchmark_doses(
    fits: DoseCurveFits,
    bmr: BenchmarkResponse | Sequence[BenchmarkResponse],
    *,
    model: str = BEST,
    bounds: bool | str = True,
    n_resamples: int | None = None,
    rng: Any = None,
    n_threads: int | None = None,
) -> BenchmarkDoses:
    """Compute the benchmark dose of every gene's curve, with its bounds.

    The BMD is the lowest dose at which the curve's change from its level at dose 0
    reaches the BMR, and the BMDL and BMDU are one-sided 95% bounds by profile
    likelihood, given each gene's chosen model, so that BMDL to BMDU is a two-sided
    90% interval (Crump 1984; US EPA 2012); the bounds do not carry the uncertainty
    of the model's choice
    (https://docs.nygen.io/CytePool/statistics/potency#potency-limits). Averaged
    curves, ``model="average"``, carry it: each gene's curve is the sum of its models'
    curves weighted by their Akaike weights (Buckland et al. 1997; Wheeler and Bailer
    2007), and its bounds are the 5th and 95th percentiles of the BMDs of resamples of
    the dose-group means, each refitted with every model and averaged again
    (https://docs.nygen.io/CytePool/statistics/potency#averaged-curves). The 1 SD BMD,
    which US EPA 2012 asks to present beside any other BMR, is added unless given.
    Results do not depend on the number of threads.
    https://docs.nygen.io/CytePool/statistics/potency#benchmark-doses defines the
    BMD, its bounds and where each lies.

    Bootstrap bounds cost one fit of the set per resample: 1,000 resamples of a gene
    take about as long as fitting its curves to 1,000 genes, about 4 s with ``"epa"``
    on 2 threads.

    Args:
        fits: Curves of named models, from
            :func:`~cytepool.stats.dose_curves.fit_dose_curves` or
            :meth:`DoseResponseResult.curve_fits <cytepool.DoseResponseResult.curve_fits>`.
        bmr: A :class:`~cytepool.BenchmarkResponse`, or a list of them with distinct
            labels.
        model: ``"best"`` (default), each gene's model of lowest AICc; ``"average"``,
            each gene's curve averaged over the models fitted to it by their Akaike
            weights, whose BMD above the top dose is not given; the name of a model
            of the fits' set, for every gene it was fitted to; or a document's
            choice: ``"ntp_2018"`` or ``"etap_2024"`` on the set ``"bmdexpress"``,
            the lowest AIC as BMDS 2 counts it among the models whose BMD has both
            bounds, ETAP's leaving out a Hill fit whose k is below a third of the
            lowest dose; ``"bmds_2026"`` on the set ``"epa"``, BMDS's recommended
            model as pybmds 25.2 chooses it among linear, polynomial 2, power, Hill,
            exponential 3 and 5, which ``dose_response`` makes with
            ``selection="bmds_2026"``, and with ``rules`` the documents' choices.
            Under NTP's and ETAP's choices the bounds end at the piece of the
            likelihood's region that holds the BMD, as BMDS 2's do. A document's
            choice reads the first BMR, keeps that model for the other BMRs, needs
            constant variance and bounds, and computes the bounds of the models it
            passes over, so it costs more.
        bounds: True (default) for each choice's own bounds: profile likelihood for
            one model per gene, the bootstrap for averaged curves; ``"bootstrap"``
            for bootstrap bounds of one model per gene, the best model chosen again
            in each resample, or a named model refitted alone; False for BMDs
            without bounds, as for curves of dose groups without replicates.
        n_resamples: The resamples of bootstrap bounds, a positive integer; None
            gives 1,000, DRomics' least number for ``bmdboot`` and DoseFinding's
            default.
        rng: A numpy random generator, an integer seed or None, for the resamples;
            the result records the seed (``seed``). Gene g draws from
            ``numpy.random.default_rng([seed, g])``, g its row in ``fits``.
        n_threads: The most threads to use; None keeps numba's setting.

    Returns:
        The BMDs, with their bounds and the statistics the checks of regulatory
        guidance read. Its ``table(flags=...)`` lists the checks of BMDS, NTP, ETAP
        or EFSA that each BMD fails.

    Raises:
        TypeError: If ``fits`` is not a ``DoseCurveFits``, ``bmr`` not a
            ``BenchmarkResponse`` or a list of them, ``model`` not a str, ``bounds``
            not True, False or ``"bootstrap"``, ``n_resamples`` not an integer, or
            ``rng`` not a generator, an integer or None.
        ValueError: If ``bmr`` is empty or repeats a label, ``model`` names no model
            of the set or one not fitted, ``"average"`` for a set of one model, or a
            document's choice for fits of another set, of variance other than
            constant, without bounds or with bootstrap bounds; bounds are asked for
            curves without replicates; ``n_resamples`` is below 1, or it or ``rng``
            is given without bootstrap bounds; or the seed is negative.
    """
    return _benchmark_doses(fits, bmr, model, bounds, n_resamples, rng, None, n_threads)


def _benchmark_doses(
    fits: DoseCurveFits,
    bmr: Any,
    model: Any,
    bounds: Any,
    n_resamples: Any,
    rng: Any,
    bounded_rows: np.ndarray | None,
    n_threads: int | None,
) -> BenchmarkDoses:
    """:func:`benchmark_doses`, with bootstrap bounds for the genes at
    ``bounded_rows`` alone, every gene for None, as ``dose_response`` bounds the genes
    that pass the gate: a gene's resamples depend on its row in ``fits``, not on the
    rows bounded."""
    if not isinstance(fits, DoseCurveFits):
        raise TypeError(f"fits must be a DoseCurveFits, got {type(fits).__name__}")
    responses = _with_comparison(_checked_responses(bmr))
    method = _bounds_method(fits, model, bounds)
    count, seed = _bootstrap_settings(method == BOOTSTRAP, n_resamples, rng, "bounds")
    with thread_limit(n_threads):
        if model == AVERAGE:
            found = _averaged_doses(fits, responses)
        else:
            found = _one_model_doses(fits, responses, model, method == PROFILE)
        if method != BOOTSTRAP:
            return found
        assert seed is not None  # the bootstrap's settings give one
        rows = np.arange(fits.means.shape[0]) if bounded_rows is None else bounded_rows
        return _with_bootstrap_bounds(found, fits, model, count, seed, rows)


def _one_model_doses(
    fits: DoseCurveFits,
    responses: list[BenchmarkResponse],
    model: str,
    with_bounds: bool,
) -> BenchmarkDoses:
    """The BMDs of one model per gene, best, named or a document's choice, with
    profile-likelihood bounds when asked."""
    document = _checked_document(fits, model, with_bounds)
    if document is None:
        chosen = _chosen_models(fits, model)
    why = np.full(fits.means.shape[0], "", dtype=object)
    if document is not None:
        # The AIC and test 4 count the mean parameters as the document's program
        # does.
        counted = (
            _pybmds_counted(fits) if document == BMDS_2026 else _bmds2_counted(fits)
        )
        aic = -2.0 * fits.log_likelihood + 2.0 * (counted + 1.0)
        test_4 = _test_4_p_values(fits, counted)
        if document == BMDS_2026:
            chosen, why = _bmds_choice(fits, responses[0], aic, test_4)
        else:
            chosen, why = _bmdexpress_choice(fits, responses[0], document, aic)
    genes = _GeneFits.of(fits, chosen)
    # BMDS 2, which NTP and ETAP run, bounds a BMD by the piece of the region that
    # holds it.
    piece = document in (NTP_2018, ETAP_2024)
    rows = [_for_response(fits, genes, bmr_, with_bounds, piece) for bmr_ in responses]
    stacked = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    # A fit that is not the profile's maximum at one BMR is not the maximum of the
    # likelihood: no bounds are measured from it at any BMR.
    missing = with_bounds & np.isfinite(stacked["bmd"]) & np.isnan(stacked["bmdl"])
    unbounded = np.any(missing, axis=0)
    stacked["bmdl"][:, unbounded] = np.nan
    stacked["bmdu"][:, unbounded] = np.nan
    names = np.array([fits.models[m] if m >= 0 else "" for m in chosen], dtype=object)
    fit_p = genes.fit_p_value
    if document is not None:
        picked = chosen >= 0
        fit_p = np.full(chosen.size, np.nan)
        fit_p[picked] = test_4[np.flatnonzero(picked), chosen[picked]]
        fitted = (fits.not_fitted_reason != "").sum(axis=1) < len(fits.models)
        stacked["status"][:, ~picked & fitted] = NO_MODEL
    return _benchmark_result(
        fits, responses, model, genes, names, stacked, fit_p, why, with_bounds
    )


def _benchmark_result(
    fits: DoseCurveFits,
    responses: list[BenchmarkResponse],
    model: str,
    genes: "_GeneFits",
    names: np.ndarray,
    stacked: dict[str, np.ndarray],
    fit_p: FloatArray,
    why: np.ndarray,
    with_bounds: bool,
) -> BenchmarkDoses:
    """The BenchmarkDoses of each BMR's results, ``stacked`` one row per BMR, with
    the statistics the checks read from ``genes``; profile bounds when
    ``with_bounds``."""
    n_genes = fits.means.shape[0]
    near = np.stack([_residuals_near(fits, genes, bmd) for bmd in stacked["bmd"]])
    return BenchmarkDoses(
        benchmark_responses=tuple(responses),
        model_set=fits.model_set,
        model=model,
        gene_models=read_only(names),
        variance=fits.variance,
        bounds=with_bounds,
        lowest_dose=float(fits.doses[fits.doses > 0.0][0]),
        top_dose=float(fits.doses[-1]),
        bmr_change=read_only(stacked["size"]),
        bmd=read_only(stacked["bmd"]),
        bmdl=read_only(stacked["bmdl"]),
        bmdu=read_only(stacked["bmdu"]),
        direction=read_only(stacked["direction"]),
        status=read_only(stacked["status"]),
        threshold=read_only(stacked["threshold"]),
        fit_p_value=read_only(fit_p),
        scaled_residual_near_bmd=read_only(near),
        scaled_residual_at_vehicle=read_only(
            genes.scaled_residuals[:, 0]
            if fits.doses[0] == 0.0
            else np.full(n_genes, np.nan)
        ),
        vehicle_sd_ratio=read_only(_vehicle_sd_ratio(fits, genes)),
        constant_variance_p_value=read_only(_constant_variance_test(fits)),
        model_choice=read_only(why),
        bounded=read_only(np.full(n_genes, with_bounds)),
        n_resamples=0,
        seed=None,
    )


# ---------------------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------------------


def _bounds_method(fits: DoseCurveFits, model: Any, bounds: Any) -> str | None:
    """The bounds of a choice of model: ``"profile"``, ``"bootstrap"`` or None,
    refused where they do not suit it or the fits."""
    if isinstance(bounds, str):
        if bounds != BOOTSTRAP:
            raise ValueError(
                f"bounds must be True, False or 'bootstrap', got {bounds!r}"
                f"{close_matches(bounds, (BOOTSTRAP,))}"
            )
        method: str | None = BOOTSTRAP
    else:
        method = PROFILE if checked_flag(bounds, "bounds") else None
    if not isinstance(model, str):
        raise TypeError(f"model must be a str, got {type(model).__name__}")
    if model == AVERAGE:
        _check_averaged(fits)
        # The bootstrap bounds an averaged curve, which has no profile.
        method = BOOTSTRAP if method is not None else None
    elif model in DOCUMENTS and method == BOOTSTRAP:
        raise ValueError(
            f"model={model!r} chooses each gene's model by the profile-likelihood "
            "bounds of every model it passes over, as its program does; leave bounds "
            "at True"
        )
    if method is not None and not np.all(fits.df > 0):
        raise ValueError(
            "bounds need replicates within dose groups: these fits have no degrees "
            "of freedom for the variance (df 0), as for a cell type that supports "
            "only description; pass bounds=False for BMDs without bounds"
        )
    return method


def _check_averaged(fits: DoseCurveFits) -> None:
    """Refuse an average of a set of one model, whose average is that model."""
    if len(SETS[fits.model_set]) == 1:
        raise ValueError(
            f"model='average' averages a set's models, and {fits.model_set!r} holds "
            "one; for bootstrap bounds of its curve, pass bounds='bootstrap'"
        )


# What gives a bootstrap where none runs.
_NO_BOOTSTRAP = {
    "bounds": "one model per gene has profile-likelihood bounds by default, so pass "
    "bounds='bootstrap' or model='average'",
    "intervals": "intervals=False computes none",
}


def _bootstrap_settings(
    bootstrap: bool, n_resamples: Any, rng: Any, what: str
) -> tuple[int, int | None]:
    """The resamples and the seed of a bootstrap, (0, None) without one, where
    ``n_resamples`` and ``rng`` are refused."""
    if not bootstrap:
        for name, value in (("n_resamples", n_resamples), ("rng", rng)):
            if value is not None:
                raise ValueError(
                    f"{name} sets the resamples of bootstrap {what}, and no bootstrap "
                    f"runs here: {_NO_BOOTSTRAP[what]}; or leave {name} out"
                )
        return 0, None
    count = (
        N_RESAMPLES
        if n_resamples is None
        else positive_integer(n_resamples, "n_resamples")
    )
    return count, recorded_seed(rng)


def _checked_responses(bmr: Any) -> list[BenchmarkResponse]:
    responses = [bmr] if isinstance(bmr, BenchmarkResponse) else bmr
    if isinstance(responses, str | bytes) or not isinstance(responses, Sequence):
        raise TypeError(
            "bmr must be a BenchmarkResponse or a list of them, got "
            f"{type(bmr).__name__}; build one with BenchmarkResponse.sd(1.349) or "
            "BenchmarkResponse.absolute(change)"
        )
    responses = list(responses)
    if not responses:
        raise ValueError("bmr must hold at least one BenchmarkResponse")
    for item in responses:
        if not isinstance(item, BenchmarkResponse):
            raise TypeError(
                f"bmr must hold BenchmarkResponse values, got {type(item).__name__}"
            )
    labels = [item.label for item in responses]
    repeated = sorted({label for label in labels if labels.count(label) > 1})
    if repeated:
        raise ValueError(
            f"bmr repeats {listing([repr(label) for label in repeated])}; give each "
            "BMR once, with values that differ in their first 6 significant digits"
        )
    return responses


def _with_comparison(responses: list[BenchmarkResponse]) -> list[BenchmarkResponse]:
    """The BMRs with the 1 SD comparison (US EPA 2012 Sec. 2.2.2) added last, unless
    a BMR of that label is given."""
    one_sd = BenchmarkResponse.sd(1.0)
    labels = [bmr.label for bmr in responses]
    return responses if one_sd.label in labels else [*responses, one_sd]


def _chosen_models(fits: DoseCurveFits, model: Any) -> np.ndarray:
    """The position in ``fits.models`` of each gene's model, -1 where none."""
    if not isinstance(model, str):
        raise TypeError(f"model must be a str, got {type(model).__name__}")
    if model == BEST:
        return np.asarray(fits.best, dtype=np.int64)
    names = [m.name for m in SETS[fits.model_set]]
    if model not in names:
        raise ValueError(
            f"model must be 'best', 'average' or a model of the set {fits.model_set!r}, "
            f"{listing(names)}; got {model!r}{close_matches(model, names)}"
        )
    if model not in fits.models:
        raise ValueError(
            f"model {model!r} was not fitted: "
            f"{fits.models_not_fitted.get(model, 'it is not among the fits')}"
        )
    position = fits.models.index(model)
    fitted = fits.not_fitted_reason[:, position] == ""
    return np.where(fitted, position, -1).astype(np.int64)


# ---------------------------------------------------------------------------------------
# Each gene's curve and likelihood
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _GeneFits:
    """Each gene's chosen model: its kind, internal parameters, the whitening factor
    of the means' covariance, the weighted sum of squares and, under constant
    variance, the curve's maximum-likelihood variance."""

    chosen: np.ndarray  # per gene, the position in fits.models, -1 for none
    kinds: np.ndarray  # per gene, the kind, -1 for none
    theta: list[FloatArray]  # per gene, internal parameters (empty without a model)
    roots: FloatArray  # one factor under constant variance, else one per gene
    q_min: FloatArray  # per gene
    variance: FloatArray  # per gene, (S_w + Q) / n; NaN in the plug-in modes
    fit_p_value: FloatArray  # per gene, BMDS's test 4
    scaled_residuals: FloatArray  # genes x dose groups
    scale: FloatArray  # per gene, the largest |dose-group mean|

    @classmethod
    def of(cls, fits: DoseCurveFits, chosen: np.ndarray) -> "_GeneFits":
        n_genes, n_groups = fits.means.shape
        names = SET_PARAMETERS[fits.model_set]
        kinds = np.full(n_genes, -1, dtype=np.int64)
        theta: list[FloatArray] = [np.zeros(0)] * n_genes
        fitted = np.full((n_genes, n_groups), np.nan)
        spare = np.full(n_genes, np.nan)
        for m, name in enumerate(fits.models):
            genes = np.flatnonzero(chosen == m)
            if genes.size == 0:
                continue
            model = model_of(fits.model_set, name)
            columns = [names.index(p) for p in model.parameters]
            values = np.ascontiguousarray(
                internal(model.kind, fits.parameters[genes][:, m, columns])
            )
            kinds[genes] = model.kind
            fitted[genes] = mean_values(model.kind, values, fits.doses)
            spare[genes] = n_groups - model.n_parameters
            for i, g in enumerate(genes):
                theta[g] = values[i]
        roots = whitening_roots(
            fits.covariance, fits.n_samples, fits.variance == "constant"
        )
        # Test 4 exists where the curves' F-test of lack of fit does: not for cell
        # types that support only description.
        rows = np.arange(n_genes)
        tested = (chosen >= 0) & np.isfinite(
            fits.lack_of_fit_p_value[rows, np.maximum(chosen, 0)]
        )
        q_min, variance, scaled = _about_curves(fits, roots, fitted)
        return cls(
            chosen,
            kinds,
            theta,
            roots,
            q_min,
            variance,
            np.where(tested, _test_4(fits, q_min, spare), np.nan),
            scaled,
            np.max(np.abs(fits.means), axis=1),
        )

    @classmethod
    def averaged(cls, fits: DoseCurveFits) -> "_GeneFits":
        """Each gene's averaged curve, the sum of its models' curves weighted by
        their Akaike weights, read at the doses: its weighted sum of squares, SD and
        scaled residuals, with its best model's test 4. Its curve is read as a sum by
        :func:`_mixture`, so ``kinds`` holds -1 and ``theta`` nothing."""
        n_genes = fits.means.shape[0]
        kinds, theta, weights = _mixture(fits)
        fitted = np.zeros(fits.means.shape)
        for m, kind in enumerate(kinds):
            rows = np.flatnonzero(weights[:, m] > 0.0)
            values = mean_values(
                int(kind), np.ascontiguousarray(theta[rows, m]), fits.doses
            )
            fitted[rows] += weights[rows, m, None] * values
        curve = weights.sum(axis=1) > 0.0
        chosen = np.where(curve, fits.best, -1).astype(np.int64)
        roots = whitening_roots(
            fits.covariance, fits.n_samples, fits.variance == "constant"
        )
        q_min, variance, scaled = _about_curves(fits, roots, fitted)
        best = cls.of(fits, np.asarray(fits.best, dtype=np.int64))
        return cls(
            chosen,
            np.full(n_genes, -1, dtype=np.int64),
            [np.zeros(0)] * n_genes,
            roots,
            q_min,
            variance,
            np.where(curve, best.fit_p_value, np.nan),
            scaled,
            np.max(np.abs(fits.means), axis=1),
        )


def _about_curves(
    fits: DoseCurveFits, roots: FloatArray, fitted: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The weighted sum of squares Q of each gene's means about its curve, read at
    the doses as ``fitted``, the curve's maximum-likelihood variance under constant
    variance (NaN otherwise) and its scaled residuals: sigma / sqrt(n_k) under
    constant variance, s sqrt(C_kk) otherwise, as the fits define them."""
    n_genes, n_groups = fits.means.shape
    residuals = fits.means - fitted
    root_for = (
        roots
        if roots.shape[0] == n_genes
        else np.broadcast_to(roots, (n_genes, n_groups, n_groups))
    )
    whitened = np.einsum("gij,gj->gi", root_for, residuals)
    q_min = np.sum(whitened * whitened, axis=1)
    if fits.variance == "constant":
        n = float(fits.n_samples.sum())
        variance = _curve_variance(
            fits.variance,
            _within_sum(fits),
            fits.covariance_scale,
            fits.df,
            q_min,
            n,
            n_groups,
        )
        errors = np.sqrt(variance)[:, None] / np.sqrt(fits.n_samples)[None, :]
    else:
        variance = np.full(n_genes, np.nan)
        diagonal = np.diagonal(fits.covariance, axis1=1, axis2=2)
        errors = np.sqrt(fits.covariance_scale[:, None] * diagonal)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = residuals / errors
    return q_min, variance, scaled


def _mixture(fits: DoseCurveFits) -> tuple[np.ndarray, FloatArray, FloatArray]:
    """Each gene's averaged curve as a weighted sum: the kind of each model fitted,
    each gene's internal parameters ``(n_genes, n_models, p)``, NaN past a model's
    own, and the Akaike weights, 0 where a model was not fitted."""
    n_genes = fits.means.shape[0]
    names = SET_PARAMETERS[fits.model_set]
    models = [model_of(fits.model_set, name) for name in fits.models]
    width = max(model.n_parameters for model in models)
    theta = np.full((n_genes, len(models), width), np.nan)
    for m, model in enumerate(models):
        columns = [names.index(p) for p in model.parameters]
        theta[:, m, : model.n_parameters] = internal(
            model.kind, fits.parameters[:, m, columns]
        )
    kinds = np.array([model.kind for model in models], dtype=np.int64)
    weights = np.where(np.isfinite(fits.akaike_weight), fits.akaike_weight, 0.0)
    return kinds, theta, np.ascontiguousarray(weights)


def _test_4(fits: DoseCurveFits, q_min: FloatArray, spare: FloatArray) -> FloatArray:
    """BMDS's test 4, the likelihood ratio of a gene's curve against a mean per dose
    group: (df + K) log(1 + Q / (df s^2)), with s^2 on df degrees of freedom, on a
    chi-square of K - p degrees of freedom; Q / s^2 at infinite df. Under constant
    variance df s^2 is the within-group sum of squares and df + K the samples, BMDS's
    form; in the plug-in modes it is the likelihood ratio of the likelihood that
    holds s^2 with the curve. NaN without a curve or replicates."""
    n_groups = fits.doses.size
    s2, df = fits.covariance_scale, fits.df
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        statistic = np.where(
            np.isfinite(df),
            (df + n_groups) * np.log1p(q_min / (df * s2)),
            q_min / s2,
        )
    ok = np.isfinite(statistic) & (spare > 0) & (df > 0) & (s2 > 0)
    p = np.asarray(
        chi2_sf(np.where(ok, statistic, 0.0), np.where(ok, spare, 1.0)),
        dtype=np.float64,
    )
    return np.where(ok, p, np.nan)


def _within_sum(fits: DoseCurveFits) -> FloatArray:
    """The within-group sum of squares of each gene under constant variance: the
    pooled variance times its degrees of freedom, 0 without replicates."""
    with np.errstate(invalid="ignore"):
        total = fits.covariance_scale * fits.df
    return np.asarray(np.where(fits.df > 0, total, 0.0), dtype=np.float64)


@dataclass(frozen=True)
class _Likelihood:
    """What the profile of one BMR reads for each gene: the form, the constants of
    the likelihood, the BMR's value in the search (R, or the SD multiple scaled to
    a vehicle replicate), its size R (0 where the values have no spread about the
    curve and the BMR is SD-based), the objective at the fit, the threshold, and
    whether the likelihood's variance exceeds rounding, so that bounds exist."""

    forms: np.ndarray
    a0: FloatArray
    n_eff: FloatArray
    s2: FloatArray
    values: FloatArray
    sizes: FloatArray
    objective_fit: FloatArray
    thresholds: FloatArray
    spread: np.ndarray


def _likelihood(
    fits: DoseCurveFits, genes: _GeneFits, bmr: BenchmarkResponse
) -> _Likelihood:
    n_genes, n_groups = fits.means.shape
    chi_square = float(chi2_ppf(2.0 * LEVEL - 1.0, 1.0))
    q_min = genes.q_min
    ones = np.ones(n_genes)
    with np.errstate(divide="ignore", invalid="ignore"):
        if fits.variance == "constant":
            within = _within_sum(fits)
            n = float(fits.n_samples.sum())
            sigma2 = genes.variance
            spread = _spread(sigma2, genes)
            if bmr.kind == ABSOLUTE:
                return _Likelihood(
                    np.full(n_genes, CHANGE_PROFILED_VARIANCE),
                    within,
                    n * ones,
                    ones,
                    bmr.value * ones,
                    bmr.value * ones,
                    n * np.log(within + q_min),
                    chi_square * ones,
                    spread,
                )
            return _Likelihood(
                np.full(n_genes, CHANGE_IN_SD),
                within,
                n * ones,
                ones,
                bmr.value * ones,
                np.where(spread, bmr.value * np.sqrt(sigma2), 0.0),
                n * np.log(sigma2) + n,
                chi_square * ones,
                spread,
            )
        s2 = fits.covariance_scale
        df = fits.df
        if bmr.kind == ABSOLUTE:
            return _Likelihood(
                np.full(n_genes, CHANGE_GIVEN_VARIANCE),
                np.zeros(n_genes),
                np.zeros(n_genes),
                s2,
                bmr.value * ones,
                bmr.value * ones,
                q_min / s2,
                np.asarray(f_ppf(2.0 * LEVEL - 1.0, 1.0, df), dtype=np.float64),
                _spread(s2, genes),
            )
        # The SD of a vehicle replicate: sigma sqrt(n_0 C_00), C_00 the vehicle
        # mean's unscaled variance; no vehicle, no SD to scale to.
        multiple = bmr.value * _vehicle_scale(fits)
        finite = np.isfinite(df)
        a0 = np.where(finite, df * s2, 0.0)
        n_eff = np.where(finite, df + n_groups, 0.0)
        sigma2 = _curve_variance(
            fits.variance, np.zeros(n_genes), s2, df, q_min, 0.0, n_groups
        )
        spread = _spread(sigma2, genes)
        sizes = np.where(spread, multiple * np.sqrt(sigma2), 0.0)
        return _Likelihood(
            np.where(finite, CHANGE_IN_SD, CHANGE_GIVEN_VARIANCE).astype(np.int64),
            a0,
            n_eff,
            s2,
            np.where(finite, multiple, sizes),
            sizes,
            np.where(finite, n_eff * np.log(sigma2) + n_eff, q_min / s2),
            chi_square * ones,
            spread,
        )


def _spread(variance: FloatArray, genes: _GeneFits) -> np.ndarray:
    """Whether each gene's SD in the likelihood exceeds rounding: more than 64
    machine epsilons of its largest dose-group mean."""
    with np.errstate(invalid="ignore"):
        return np.asarray(np.sqrt(variance) > _ROUNDING * genes.scale)


# ---------------------------------------------------------------------------------------
# The BMDs and bounds of one BMR
# ---------------------------------------------------------------------------------------


def _for_response(
    fits: DoseCurveFits,
    genes: _GeneFits,
    bmr: BenchmarkResponse,
    with_bounds: bool,
    piece: bool = False,
) -> dict[str, np.ndarray]:
    """Each gene's BMD at one BMR, with its bounds when asked: the ends of the
    profile's region, or with ``piece`` of the piece of it that holds the BMD."""
    n_genes = fits.means.shape[0]
    likelihood = _likelihood(fits, genes, bmr)
    scale = DoseScale.of(fits.doses)
    sizes = likelihood.sizes
    defined = np.isfinite(sizes) & (sizes > 0.0)
    bmd, direction, how = _crossings(fits, genes, sizes)
    bmdl = np.full(n_genes, np.nan)
    bmdu = np.full(n_genes, np.nan)
    if with_bounds:
        scan = scan_doses(scale.lowest, scale.top)
        # Values without spread about the curve leave the likelihood without a
        # variance to bound with.
        reached = (how >= 0) & (how != NEVER_CROSSED) & likelihood.spread
        for kind in np.unique(genes.kinds[reached]):
            rows = np.flatnonzero(reached & (genes.kinds == kind))
            bmdl[rows], bmdu[rows] = _bounds_of_kind(
                fits,
                genes,
                likelihood,
                int(kind),
                rows,
                _thetas(genes, rows),
                bmd[rows],
                direction[rows],
                scan,
                piece,
            )
    status = _statuses(genes.chosen, defined, how, bmd, scale)
    thresholds = np.where(with_bounds & np.isfinite(bmd), likelihood.thresholds, np.nan)
    return {
        "size": np.where(defined, sizes, np.nan),
        "bmd": bmd,
        "bmdl": bmdl,
        "bmdu": bmdu,
        "direction": np.array(
            ["up" if d > 0 else "down" if d < 0 else "" for d in direction],
            dtype=object,
        ),
        "status": status,
        "threshold": thresholds,
    }


def _crossings(
    fits: DoseCurveFits, genes: _GeneFits, sizes: FloatArray
) -> tuple[FloatArray, FloatArray, np.ndarray]:
    """Each gene's BMD at a change of its own size: the first dose in the search at
    which its model's change reaches the size, the change's sign there and how the
    search found it (``CROSSED``, ``CROSSED_BELOW_RANGE`` or ``NEVER_CROSSED``); NaN,
    0 and -1 without a model or for a size that is not a number above 0."""
    scale = DoseScale.of(fits.doses)
    low, high = search_range(scale.lowest, scale.top)
    n_genes = genes.chosen.size
    bmd = np.full(n_genes, np.nan)
    direction = np.zeros(n_genes)
    how = np.full(n_genes, -1, dtype=np.int64)
    defined = np.isfinite(sizes) & (sizes > 0.0)
    for kind in np.unique(genes.kinds[genes.kinds >= 0]):
        rows = np.flatnonzero((genes.kinds == kind) & defined)
        if rows.size == 0:
            continue
        theta = _thetas(genes, rows)
        found = np.full(rows.size, np.nan)
        signs = np.zeros(rows.size)
        codes = np.zeros(rows.size, dtype=np.int64)
        first_crossings(
            int(kind),
            theta,
            np.ascontiguousarray(sizes[rows]),
            np.ascontiguousarray(turn_doses(int(kind), theta, high)),
            low,
            high,
            found,
            signs,
            codes,
        )
        bmd[rows], direction[rows], how[rows] = found, signs, codes
    return bmd, direction, how


def _thetas(genes: _GeneFits, rows: np.ndarray) -> FloatArray:
    """The internal parameters of the genes at ``rows``, one row each."""
    return np.ascontiguousarray(np.stack([genes.theta[g] for g in rows]))


def _bmds_at_changes(
    fits: DoseCurveFits, gene_models: np.ndarray, changes: FloatArray
) -> FloatArray:
    """The BMD of each gene's model, named in ``gene_models`` (empty for none), at a
    change of the gene's own size, without bounds: the first dose in the search at
    which the change reaches it; NaN where it is not reached or the size is not a
    number above 0."""
    chosen = np.array(
        [fits.models.index(name) if name else -1 for name in gene_models],
        dtype=np.int64,
    )
    return _crossings(fits, _GeneFits.of(fits, chosen), changes)[0]


def _bounds_of_kind(
    fits: DoseCurveFits,
    genes: _GeneFits,
    likelihood: _Likelihood,
    kind: int,
    rows: np.ndarray,
    theta: FloatArray,
    bmd: FloatArray,
    signs: FloatArray,
    scan: FloatArray,
    piece: bool,
) -> tuple[FloatArray, FloatArray]:
    """The BMDL and BMDU of the genes of one kind of model."""
    if rows.size == 0:
        return np.zeros(0), np.zeros(0)
    model, points, inner, phi_fit = _search_model(fits, kind, theta)
    bases, usable = grid_bases(kind, model[2], points, fits.doses)
    roots = genes.roots if genes.roots.shape[0] == 1 else genes.roots[rows]
    found = np.full((rows.size, 2), np.nan)
    by_chunks(
        bounds_parallel,
        bounds_serial,
        (
            model,
            points,
            inner,
            usable,
            np.ascontiguousarray(bases),
            scan,
            _grid_changes(kind, model[2], points, scan),
            fits.doses,
            np.ascontiguousarray(fits.means[rows]),
            np.ascontiguousarray(roots),
            _gene_numbers(likelihood, rows, signs, bmd, piece),
            phi_fit,
            found,
        ),
        rows.size,
    )
    return found[:, 0], found[:, 1]


def _search_model(
    fits: DoseCurveFits, kind: int, theta: FloatArray
) -> tuple[tuple[Any, ...], FloatArray, int, FloatArray]:
    """What the search reads of a kind of model: its fixed description (kind, the
    constraint of its linear parameters, their number, the positions of its
    nonlinear parameters, their bounds and the gap of DRomics' exponential rate),
    the grid of its nonlinear parameters with the grid's inner size, and each
    gene's fitted nonlinear parameters, from the genes' internal parameters
    ``theta``. The straight line and the quadratic have no nonlinear parameters:
    their grid is one point."""
    scale = DoseScale.of(fits.doses)
    q = n_linear(kind)
    p = theta.shape[1]
    nonlinear = [j for j in range(p) if not is_linear(kind, j)]
    index = np.array(nonlinear if p > q else [], dtype=np.int64)
    if index.size:
        points, inner = grid(kind, scale, fits.model_set)
        lower, upper = bounds(kind, scale, fits.model_set)
        lower, upper = lower[index], upper[index]
        phi_fit = theta[:, index]
    else:
        points, inner = np.zeros((1, 1)), 1
        lower = upper = np.zeros(0)
        phi_fit = np.zeros((theta.shape[0], 1))
    model = (
        kind,
        int(constraint(kind)),
        q,
        index,
        np.ascontiguousarray(lower, dtype=np.float64),
        np.ascontiguousarray(upper, dtype=np.float64),
        float(exponential_sign_gap(scale)),
    )
    return (
        model,
        np.ascontiguousarray(points, dtype=np.float64),
        inner,
        np.ascontiguousarray(phi_fit, dtype=np.float64),
    )


def _grid_changes(
    kind: int, q: int, points: FloatArray, doses: FloatArray
) -> FloatArray:
    """The linear columns of every grid point at each dose minus at dose 0, ``(n_points,
    n_doses, q)``; NaN where not finite."""
    at_doses, _ = grid_bases(kind, q, points, doses)
    at_zero, _ = grid_bases(kind, q, points, np.zeros(1))
    change = at_doses - at_zero
    change[~np.isfinite(change)] = np.nan
    return np.ascontiguousarray(change)


def _gene_numbers(
    likelihood: _Likelihood,
    rows: np.ndarray,
    signs: FloatArray,
    bmd: FloatArray,
    piece: bool = False,
) -> FloatArray:
    """Each gene's numbers, as the search reads them: the columns ``FORM`` to
    ``PIECE``, with ``piece`` for bounds that end at the piece of the likelihood's
    region that holds the BMD."""
    numbers = np.empty((rows.size, PIECE + 1))
    numbers[:, FORM] = likelihood.forms[rows]
    numbers[:, VALUE] = likelihood.values[rows]
    numbers[:, DIRECTION] = signs
    numbers[:, A0] = likelihood.a0[rows]
    numbers[:, N_EFF] = likelihood.n_eff[rows]
    numbers[:, S2] = likelihood.s2[rows]
    numbers[:, BMD] = bmd
    numbers[:, OBJECTIVE_FIT] = likelihood.objective_fit[rows]
    numbers[:, THRESHOLD] = likelihood.thresholds[rows]
    numbers[:, PIECE] = 1.0 if piece else 0.0
    return numbers


def _statuses(
    chosen: np.ndarray,
    defined: np.ndarray,
    how: np.ndarray,
    bmd: FloatArray,
    scale: DoseScale,
) -> np.ndarray:
    status = np.full(how.size, NO_CURVE, dtype=object)
    curve = chosen >= 0
    status[curve & ~defined] = UNDEFINED
    status[curve & defined & (how == NEVER_CROSSED)] = NOT_REACHED
    status[curve & defined & (how == CROSSED_BELOW_RANGE)] = FLOORED
    found = curve & defined & (how == CROSSED)
    with np.errstate(invalid="ignore"):
        status[found & (bmd < scale.lowest)] = BELOW
        status[found & (bmd >= scale.lowest) & (bmd <= scale.top)] = WITHIN
        status[found & (bmd > scale.top)] = ABOVE
    return status


# ---------------------------------------------------------------------------------------
# Averaged curves and bootstrap bounds
# ---------------------------------------------------------------------------------------


def _averaged_doses(
    fits: DoseCurveFits, responses: list[BenchmarkResponse]
) -> BenchmarkDoses:
    """The BMDs of each gene's averaged curve, without bounds: the first crossing of
    the BMR either way, not given above the top dose."""
    genes = _GeneFits.averaged(fits)
    kinds, theta, weights = _mixture(fits)
    scale = DoseScale.of(fits.doses)
    scan = sum_scan_doses(scale.lowest, scale.top, fits.doses)
    extras = _landmarks(kinds, theta, weights, scale.top)
    n_genes = fits.means.shape[0]
    rows = []
    for bmr in responses:
        sizes = _likelihood(fits, genes, bmr).sizes
        defined = np.isfinite(sizes) & (sizes > 0.0)
        dose, sign, how = _sum_crossings(
            kinds, theta, weights, sizes, np.zeros(n_genes), scan, extras
        )
        status = _statuses(genes.chosen, defined, how, dose, scale)
        given = status != ABOVE
        rows.append(
            {
                "size": np.where(defined, sizes, np.nan),
                "bmd": np.where(given, dose, np.nan),
                "bmdl": np.full(n_genes, np.nan),
                "bmdu": np.full(n_genes, np.nan),
                "direction": _direction_text(np.where(given, sign, 0.0)),
                "status": status,
                "threshold": np.full(n_genes, np.nan),
            }
        )
    stacked = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    names = np.where(genes.chosen >= 0, AVERAGE, "").astype(object)
    why = np.full(n_genes, "", dtype=object)
    return _benchmark_result(
        fits, responses, AVERAGE, genes, names, stacked, genes.fit_p_value, why, False
    )


def _direction_text(signs: FloatArray) -> np.ndarray:
    """ "up", "down" or empty, for the signs of changes."""
    return np.array(
        ["up" if d > 0 else "down" if d < 0 else "" for d in signs], dtype=object
    )


def _landmarks(
    kinds: np.ndarray, theta: FloatArray, weights: FloatArray, top: float
) -> FloatArray:
    """The doses a weighted sum's scan adds, ``(n, 2 n_curves)``: each curve's
    location and turn, NaN for none and for curves of weight 0."""
    n, n_curves = weights.shape
    out = np.full((n, 2 * n_curves), np.nan)
    for c, kind in enumerate(kinds):
        used = weights[:, c] > 0.0
        out[used, 2 * c] = location_doses(int(kind), theta[used, c])
        out[used, 2 * c + 1] = turn_doses(int(kind), theta[used, c], top)
    return np.ascontiguousarray(out)


def _sum_crossings(
    kinds: np.ndarray,
    theta: FloatArray,
    weights: FloatArray,
    sizes: FloatArray,
    directions: FloatArray,
    scan: FloatArray,
    extras: FloatArray,
) -> tuple[FloatArray, FloatArray, np.ndarray]:
    """The first crossing of each row's weighted sum of curves, its direction and how
    it was found; NaN, 0 and -1 for a row of no curve or a size that is not a number
    above 0."""
    n = theta.shape[0]
    dose = np.full(n, np.nan)
    sign = np.zeros(n)
    how = np.full(n, -1, dtype=np.int64)
    by_chunks(
        sum_crossings_parallel,
        sum_crossings_serial,
        (
            np.ascontiguousarray(kinds, dtype=np.int64),
            np.ascontiguousarray(theta),
            np.ascontiguousarray(weights),
            np.ascontiguousarray(sizes, dtype=np.float64),
            np.ascontiguousarray(directions, dtype=np.float64),
            scan,
            extras,
            dose,
            sign,
            how,
        ),
        n,
    )
    return dose, sign, how


def _with_bootstrap_bounds(
    found: BenchmarkDoses,
    fits: DoseCurveFits,
    model: str,
    n_resamples: int,
    seed: int,
    rows: np.ndarray,
) -> BenchmarkDoses:
    """BMDs with bootstrap bounds for the genes at ``rows``: the 5th and 95th
    percentiles of their resamples' BMDs, each read on the resample's own curve in the
    direction of the gene's BMD."""
    n_bmrs, n_genes = found.bmd.shape
    bmdl = np.full((n_bmrs, n_genes), np.nan)
    bmdu = np.full((n_bmrs, n_genes), np.nan)
    bounded = np.zeros(n_genes, dtype=bool)
    bounded[rows] = True
    for g in _with_spread(fits, rows):
        needed = np.flatnonzero(np.isfinite(found.bmd[:, g]))
        if needed.size == 0:
            continue
        resamples = _GeneResampleCurves.of(fits, g, model, n_resamples, seed)
        for i in needed:
            sizes = resamples.sizes(found.benchmark_responses[i])
            s = 1.0 if found.direction[i, g] == "up" else -1.0
            draws = resamples.doses(sizes, s)
            bmdl[i, g], bmdu[i, g] = _percentiles(draws, (0.05, 0.95))
    return replace(
        found,
        bounds=True,
        bmdl=read_only(bmdl),
        bmdu=read_only(bmdu),
        threshold=read_only(np.full((n_bmrs, n_genes), np.nan)),
        bounded=read_only(bounded),
        n_resamples=n_resamples,
        seed=seed,
    )


def _with_spread(fits: DoseCurveFits, rows: np.ndarray) -> np.ndarray:
    """The genes at ``rows`` whose means have a variance to resample them with."""
    s2 = fits.covariance_scale[rows]
    with np.errstate(invalid="ignore"):
        return np.asarray(rows[np.isfinite(s2) & (s2 > 0.0)], dtype=np.int64)


@dataclass(frozen=True)
class _GeneResampleCurves:
    """One gene's resamples, each read as one curve: its averaged curve, its best
    model or a named model, as weighted sums of the models refitted to it, with what
    an SD-based BMR and the first crossings read."""

    fits: DoseCurveFits
    gene: int
    resamples: _GeneResamples
    kinds: np.ndarray
    theta: FloatArray  # (n_resamples, n_models, p)
    weights: FloatArray  # (n_resamples, n_models), 0 for none
    extras: FloatArray
    scan: FloatArray
    limit: float  # the highest dose read: the top dose for averaged curves

    @classmethod
    def of(
        cls, fits: DoseCurveFits, gene: int, model: str, n_resamples: int, seed: int
    ) -> "_GeneResampleCurves":
        only = None if model in (BEST, AVERAGE) else model
        found = _refit_resamples(fits, gene, n_resamples, seed, only)
        n_models = len(found.models)
        width = max(m.n_parameters for m in found.models)
        theta = np.full((n_resamples, n_models, width), np.nan)
        for m, spec in enumerate(found.models):
            theta[:, m, : spec.n_parameters] = found.theta[m]
        if model == AVERAGE:
            weights = np.where(np.isfinite(found.weights), found.weights, 0.0)
        elif model == BEST:
            weights = np.zeros((n_resamples, n_models))
            chosen = found.best >= 0
            weights[np.flatnonzero(chosen), found.best[chosen]] = 1.0
        else:
            weights = np.isfinite(found.theta[0]).all(axis=1)[:, None].astype(float)
        kinds = np.array([spec.kind for spec in found.models], dtype=np.int64)
        scale = DoseScale.of(fits.doses)
        return cls(
            fits,
            gene,
            found,
            kinds,
            theta,
            np.ascontiguousarray(weights),
            _landmarks(kinds, theta, weights, scale.top),
            sum_scan_doses(scale.lowest, scale.top, fits.doses),
            _read_up_to(model, scale),
        )

    def sizes(self, bmr: BenchmarkResponse) -> FloatArray:
        """The BMR's size R in each resample: its value for an absolute BMR, or v
        times the resample curve's SD, as :func:`_likelihood` defines a curve's."""
        n = self.weights.shape[0]
        if bmr.kind == ABSOLUTE:
            return np.full(n, bmr.value)
        fits, g = self.fits, self.gene
        with np.errstate(invalid="ignore"):
            fitted = np.einsum(
                "rm,rmk->rk", self.weights, np.nan_to_num(self.resamples.fitted)
            )
        residuals = self.resamples.means - fitted
        root = whitening_roots(
            fits.covariance[g][None], fits.n_samples, fits.variance == "constant"
        )[0]
        whitened = residuals @ root.T
        q = np.sum(whitened * whitened, axis=1)
        variance = _curve_variance(
            fits.variance,
            self.resamples.within,
            self.resamples.covariance_scale,
            np.full(n, float(fits.df[g])),
            q,
            float(fits.n_samples.sum()),
            fits.doses.size,
        )
        vehicle = (
            1.0 if fits.variance == "constant" else _vehicle_scale(fits)[g] * np.ones(n)
        )
        with np.errstate(invalid="ignore"):
            sizes = bmr.value * vehicle * np.sqrt(variance)
        curve = self.weights.sum(axis=1) > 0.0
        return np.where(curve & (variance > 0.0), sizes, np.nan)

    def doses(self, sizes: FloatArray, direction: float) -> FloatArray:
        """Each resample's first crossing of its size in the stated direction: below
        the search's lowest dose as 0; not reached, or for averaged curves beyond
        the top dose, as infinity; NaN without a curve or a size."""
        n = sizes.size
        dose, _, how = _sum_crossings(
            self.kinds,
            self.theta,
            self.weights,
            sizes,
            np.full(n, direction),
            self.scan,
            self.extras,
        )
        draws = np.where(how == CROSSED_BELOW_RANGE, 0.0, dose)
        beyond = (how == NEVER_CROSSED) | ((how == CROSSED) & (dose > self.limit))
        draws = np.where(beyond, np.inf, draws)
        return np.where(how < 0, np.nan, draws)


def _read_up_to(model: str, scale: DoseScale) -> float:
    """The highest dose at which a curve's crossing is given: the top dose for
    averaged curves, whose members extrapolate beyond it, and the search's highest
    dose, 50 times the top dose, for one model per gene, as BMDS gives BMDs above the
    top dose."""
    return scale.top if model == AVERAGE else search_range(scale.lowest, scale.top)[1]


def _vehicle_scale(fits: DoseCurveFits) -> FloatArray:
    """The SD of a vehicle replicate over sigma, sqrt(n_0 C_00), in the modes whose
    means come from a fit; NaN without a vehicle."""
    if fits.doses[0] != 0.0:
        return np.full(fits.means.shape[0], np.nan)
    return np.asarray(
        np.sqrt(fits.n_samples[0] * fits.covariance[:, 0, 0]), dtype=np.float64
    )


def _curve_variance(
    variance: str,
    within: FloatArray,
    s2: FloatArray,
    df: FloatArray,
    q: FloatArray,
    n: float,
    n_groups: int,
) -> FloatArray:
    """The variance of the likelihood of curves whose weighted sum of squares of the
    means is q: (S_w + q) / n under constant variance, S_w the within-group sum of
    squares; (df s^2 + q) / (df + K) with a first stage's s^2 on df degrees of
    freedom, or s^2 at infinite df."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if variance == "constant":
            return np.asarray((within + q) / n, dtype=np.float64)
        finite = np.isfinite(df)
        a0 = np.where(finite, df * s2, 0.0)
        n_eff = np.where(finite, df + n_groups, 0.0)
        return np.asarray(np.where(finite, (a0 + q) / n_eff, s2), dtype=np.float64)


def _percentiles(draws: FloatArray, levels: tuple[float, ...]) -> tuple[float, ...]:
    """Percentiles of resampled doses by R's default rule, type 7, which DoseFinding
    reads: with the n draws that have a curve sorted, x_(j) + g (x_(j+1) - x_(j)),
    j + g = (n - 1) p. A draw beyond the top dose or not reached is infinity, and a
    percentile is infinity where its upper order statistic is, with a weight above 0;
    a draw below the search's lowest dose is 0, as is a percentile whose lower order
    statistic is 0, at levels below one half; NaN where more than half the draws have
    no curve (DRomics' ``bmdboot``)."""
    kept = np.sort(draws[~np.isnan(draws)])
    n = kept.size
    if n == 0 or 2 * n < draws.size:
        return tuple(np.nan for _ in levels)
    out = []
    for p in levels:
        h = (n - 1) * p
        j = int(np.floor(h))
        g = h - j
        lower, upper = float(kept[j]), float(kept[min(j + 1, n - 1)])
        if g == 0.0 or lower == upper:
            out.append(lower)
        elif math.isinf(upper):
            out.append(0.0 if (p < 0.5 and lower == 0.0) else math.inf)
        elif lower == 0.0:
            out.append(0.0)
        else:
            out.append(lower + g * (upper - lower))
    return tuple(out)


# ---------------------------------------------------------------------------------------
# What the checks of regulatory guidance read
# ---------------------------------------------------------------------------------------


def _residuals_near(
    fits: DoseCurveFits, genes: _GeneFits, bmd: FloatArray
) -> FloatArray:
    """The scaled residual of the dose group nearest each BMD, the lower dose on a
    tie (BMDS's residual of interest); NaN without a BMD."""
    doses = fits.doses
    out = np.full(bmd.size, np.nan)
    ok = np.isfinite(bmd)
    after = np.clip(np.searchsorted(doses, bmd[ok]), 1, doses.size - 1)
    before = after - 1
    nearest = np.where(bmd[ok] - doses[before] <= doses[after] - bmd[ok], before, after)
    out[ok] = genes.scaled_residuals[np.flatnonzero(ok), nearest]
    return out


def _vehicle_sd_ratio(fits: DoseCurveFits, genes: _GeneFits) -> FloatArray:
    """Under constant variance, the curve's SD over the vehicle replicates' sample SD,
    at least 1e-6, as BMDS checks it; NaN otherwise."""
    n_genes = fits.means.shape[0]
    if fits.variance != "constant" or fits.doses[0] != 0.0 or fits.n_samples[0] < 2:
        return np.full(n_genes, np.nan)
    observed = fits.within_group_sd[:, 0]
    sigma = np.sqrt(genes.variance)
    return np.asarray(sigma / np.maximum(observed, 1e-6), dtype=np.float64)


def _constant_variance_test(fits: DoseCurveFits) -> FloatArray:
    """BMDS's test 2: one variance against a variance per dose group, n log(S_w / n)
    - sum_k n_k log(S_k / n_k) on K - 1 degrees of freedom, under constant variance;
    NaN otherwise and where a group has fewer than two samples or no spread."""
    n_genes, n_groups = fits.means.shape
    if fits.variance != "constant" or np.any(fits.n_samples < 2):
        return np.full(n_genes, np.nan)
    sums = fits.within_group_sd**2 * (fits.n_samples - 1.0)
    n = float(fits.n_samples.sum())
    total = sums.sum(axis=1)
    ok = np.all(sums > 0.0, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = n * np.log(total / n) - np.sum(
            fits.n_samples * np.log(sums / fits.n_samples), axis=1
        )
    p = np.asarray(
        chi2_sf(np.maximum(statistic, 0.0), n_groups - 1.0), dtype=np.float64
    )
    return np.where(ok, p, np.nan)


# ---------------------------------------------------------------------------------------
# The documents' choices of each gene's model
# ---------------------------------------------------------------------------------------

BMDS_2026 = "bmds_2026"
DOCUMENTS = {NTP_2018: MODELS, ETAP_2024: MODELS, BMDS_2026: "epa"}
"""Each document's choice of model, with the set of the program it runs: BMDS 2's
programs in BMDExpress 2 for NTP 2018 and ETAP, pybmds 25.2 for BMDS's
recommendation."""
BMDS_MODELS = (
    "linear",
    "polynomial_2",
    "power",
    "hill",
    "exponential_3",
    "exponential_5",
)
"""The continuous models that BMDS fits and recommends among."""
CLOSE_BMDLS = 3.0
"""BMDS recommends the lowest AIC when the viable models' BMDLs lie within this
factor of each other, and the lowest BMDL otherwise."""
# Why each gene has its model.
LOWEST_AIC = "lowest AIC"
HILL_LEFT_OUT = "lowest AIC, Hill left out: k below a third of the lowest dose"
LATER_AIC = "lowest AIC of the models with a BMD and bounds"
NO_CHOICE = "no model with a BMD and bounds"
VIABLE_AIC = "lowest AIC of the viable models, BMDLs within 3-fold"
VIABLE_BMDL = "lowest BMDL of the viable models, BMDLs more than 3-fold apart"
NO_VIABLE = "no viable model"
# Beyond the search's highest dose, the change of every model of these sets has
# reached its limit at this multiple of it: a model whose change reaches the BMR
# there crosses it beyond the search, as BMDS 2 reports such BMDs.
_FAR = 1e6


def _bmds2_counted(fits: DoseCurveFits) -> FloatArray:
    """The mean parameters of each fit that BMDS 2's programs count, in the AIC and
    the degrees of freedom of test 4: those not at a bound that the programs have
    (Hill's and power's n, and exponential 3 and 5's d, at 1 or 18; Hill's k, the
    exponentials' a, b and c at 0). CytePool's own search limits, such as Hill's k at
    1,000 times the top dose in ``"bmdexpress"``, are not bounds of the programs."""
    names = SET_PARAMETERS[fits.model_set]
    out = np.full(fits.aic.shape, np.nan)
    for m, name in enumerate(fits.models):
        model = model_of(fits.model_set, name)
        at = np.zeros(fits.aic.shape[0])
        for parameter in model.parameters:
            value = fits.parameters[:, m, names.index(parameter)]
            if parameter in ("n", "d"):
                at += (value == EXPONENT_MIN) | (value == EXPONENT_MAX)
            elif parameter in ("k", "a", "b", "c"):
                at += value == 0.0
        out[:, m] = model.n_parameters - at
    return out


def _pybmds_counted(fits: DoseCurveFits) -> FloatArray:
    """The mean parameters of each fit that pybmds counts in its AIC and the degrees
    of freedom of its test 4: those not at a bound of the fits' set, which mirror
    pybmds's bounds in ``"epa"``, but for c at 1,000, a limit of CytePool's own:
    pybmds leaves c unbounded above, so c there counts."""
    sizes = np.array([model_of(fits.model_set, m).n_parameters for m in fits.models])
    bounded = np.vectorize(lambda text: len(text.split(", ")) if text else 0)(
        fits.parameters_at_bounds
    )
    c = fits.parameters[:, :, SET_PARAMETERS[fits.model_set].index("c")]
    with np.errstate(invalid="ignore"):
        at_limit = c >= C_MAX
    return np.asarray(sizes[None, :] - bounded + at_limit, dtype=np.float64)


def _test_4_p_values(fits: DoseCurveFits, counted: FloatArray) -> FloatArray:
    """BMDS's test 4 of every fit, ``(n_genes, n_models)``, on K minus ``counted``
    degrees of freedom, as the documents' programs count a fit's parameters; NaN
    where they are none, where the groups have no spread and without a fit."""
    n_groups = fits.doses.size
    found = np.full(counted.shape, np.nan)
    for m in range(len(fits.models)):
        fitted = np.isfinite(fits.log_likelihood[:, m])
        if fitted.any():
            q_min = _GeneFits.of(fits, np.where(fitted, m, -1)).q_min
            found[:, m] = np.where(
                fitted, _test_4(fits, q_min, n_groups - counted[:, m]), np.nan
            )
    return found


def _lowest(
    aic: FloatArray, open_: np.ndarray, order: FloatArray | None = None
) -> np.ndarray:
    """Each row's model of lowest AIC among the open ones, a tie within ``TIE``
    going to the lowest ``order`` (fewer parameters) and then to the first in set
    order; -1 where none is open."""
    values = np.where(open_, aic, np.inf)
    lowest = values.min(axis=1)
    tied = open_ & (values <= lowest[:, None] + TIE)
    if order is not None:
        rank = np.where(tied, order, np.inf)
        tied &= rank == rank.min(axis=1, keepdims=True)
    return np.where(open_.any(axis=1), np.argmax(tied, axis=1), -1)


def _per_model(
    fits: DoseCurveFits,
    bmr: BenchmarkResponse,
    m: int,
    with_bounds: bool,
    rows: np.ndarray | None = None,
    piece: bool = False,
) -> tuple[_GeneFits, dict[str, np.ndarray]]:
    """Model m's BMDs of every gene it was fitted to, or of ``rows`` only, with
    bounds when asked, those of the piece that holds the BMD with ``piece``."""
    chosen = np.where(fits.not_fitted_reason[:, m] == "", m, -1).astype(np.int64)
    if rows is not None:
        keep = np.zeros(chosen.size, dtype=bool)
        keep[rows] = True
        chosen = np.where(keep, chosen, -1)
    genes = _GeneFits.of(fits, chosen)
    return genes, _for_response(fits, genes, bmr, with_bounds, piece)


def _reaches_beyond(
    fits: DoseCurveFits, genes: _GeneFits, row: dict[str, np.ndarray]
) -> np.ndarray:
    """Whether each gene's change, not reached within the search, reaches the BMR's
    size beyond it."""
    scale = DoseScale.of(fits.doses)
    far = _FAR * search_range(scale.lowest, scale.top)[1]
    out = np.zeros(genes.chosen.size, dtype=bool)
    for g in np.flatnonzero((row["status"] == NOT_REACHED) & (genes.chosen >= 0)):
        values = mean_values(
            int(genes.kinds[g]), genes.theta[g][None, :], np.array([0.0, far])
        )
        out[g] = abs(values[0, 1] - values[0, 0]) >= row["size"][g]
    return out


def _bmdexpress_choice(
    fits: DoseCurveFits, bmr: BenchmarkResponse, document: str, aic: FloatArray
) -> tuple[np.ndarray, np.ndarray]:
    """NTP's and ETAP's choice as BMDExpress 2 makes it: the lowest AIC as BMDS 2
    counts it (``aic``), among the models whose BMD is reached (within the search or
    beyond it) and whose BMDL and BMDU are numbers, 0 and infinity included; ETAP
    leaves out a Hill fit whose k is below a third of the lowest dose. Bounds are
    computed for each gene's best remaining model, round by round."""
    n_genes, n_models = fits.aic.shape
    fitted = (fits.not_fitted_reason == "") & np.isfinite(aic)
    reached = np.zeros((n_genes, n_models), dtype=bool)
    for m in range(n_models):
        genes, row = _per_model(fits, bmr, m, False)
        reached[:, m] = np.isfinite(row["bmd"]) | _reaches_beyond(fits, genes, row)
    flagged = _flagged_hill(fits, BY_NAME[document].hill_k_fraction)
    open_ = fitted & reached & ~flagged

    def with_bounds(rows: np.ndarray, models: np.ndarray) -> np.ndarray:
        ok = np.zeros(rows.size, dtype=bool)
        for m in np.unique(models):
            mine = models == m
            _, row = _per_model(fits, bmr, int(m), True, rows[mine], piece=True)
            bmdl, bmdu = row["bmdl"][rows[mine]], row["bmdu"][rows[mine]]
            beyond = row["status"][rows[mine]] == NOT_REACHED
            ok[mine] = beyond | (~np.isnan(bmdl) & ~np.isnan(bmdu))
        return ok

    chosen = _first_with_bounds(aic, open_, with_bounds)
    first = _lowest(aic, fitted)
    without_hill = _lowest(aic, fitted & ~flagged)
    why = np.full(n_genes, NO_CHOICE, dtype=object)
    picked = chosen >= 0
    why[picked] = LATER_AIC
    why[picked & (chosen == without_hill) & (without_hill != first)] = HILL_LEFT_OUT
    why[picked & (chosen == first)] = LOWEST_AIC
    return chosen, why


def _check_inputs(
    fits: DoseCurveFits,
    genes: _GeneFits,
    row: dict[str, np.ndarray],
    fit_p_value: FloatArray,
    with_bounds: bool,
) -> FlagInputs:
    """What the documents' checks read of one model's BMDs, with ``fit_p_value`` as
    its fit test."""
    return FlagInputs(
        bmd=row["bmd"],
        bmdl=row["bmdl"],
        bmdu=row["bmdu"],
        bounds=with_bounds,
        lowest_dose=float(fits.doses[fits.doses > 0.0][0]),
        top_dose=float(fits.doses[-1]),
        fit_p_value=fit_p_value,
        residual_near_bmd=_residuals_near(fits, genes, row["bmd"]),
        residual_at_vehicle=genes.scaled_residuals[:, 0],
        vehicle_sd_ratio=_vehicle_sd_ratio(fits, genes),
        constant_variance_p_value=_constant_variance_test(fits),
    )


def _bmds_choice(
    fits: DoseCurveFits, bmr: BenchmarkResponse, aic: FloatArray, test_4: FloatArray
) -> tuple[np.ndarray, np.ndarray]:
    """BMDS's recommended model as pybmds 25.2 makes it: each of its six continuous
    models binned by the default checks with pybmds's test 4 as the fit test
    (``test_4``, whose degrees of freedom leave out the parameters at a bound, as its
    AIC, ``aic``, does), bounds computed only for the models that the checks without
    bounds leave viable; among the viable, the lowest AIC when their BMDLs lie within
    3-fold of each other, the lowest BMDL otherwise; ties to the fewest parameters,
    then the set's order."""
    n_genes, n_models = fits.aic.shape
    positions = [fits.models.index(m) for m in BMDS_MODELS if m in fits.models]
    sizes = np.array([model_of(fits.model_set, m).n_parameters for m in fits.models])
    viable = np.zeros((n_genes, n_models), dtype=bool)
    bmdl = np.full((n_genes, n_models), np.nan)
    for m in positions:
        genes, row = _per_model(fits, bmr, m, False)
        inputs = _check_inputs(fits, genes, row, test_4[:, m], False)
        # A model without a likelihood has no results, which pybmds counts unusable.
        fitted = (genes.chosen >= 0) & np.isfinite(aic[:, m])
        keep = fitted & kept_rows(BMDS_2026, inputs)
        if keep.any():
            genes, row = _per_model(fits, bmr, m, True, np.flatnonzero(keep))
            inputs = _check_inputs(fits, genes, row, test_4[:, m], True)
            keep &= kept_rows(BMDS_2026, inputs)
            bmdl[:, m] = np.where(keep, row["bmdl"], np.nan)
        viable[:, m] = keep
    return _recommended(aic, bmdl, viable, sizes + 1.0)


def _recommended(
    aic: FloatArray, bmdl: FloatArray, viable: np.ndarray, n_parameters: FloatArray
) -> tuple[np.ndarray, np.ndarray]:
    """BMDS's recommendation among each gene's viable models: the lowest AIC when the
    largest of their BMDLs above 0 is at most 3 times the smallest, the lowest BMDL
    otherwise; a tie to the fewest parameters (``n_parameters``, the variance's
    included), then the first in set order. -1 and the reason where none is
    viable."""
    with np.errstate(invalid="ignore", divide="ignore"):
        positive = np.where(viable & (bmdl > 0.0), bmdl, np.nan)
        ratio = np.nanmax(positive, axis=1, initial=-np.inf) / np.nanmin(
            positive, axis=1, initial=np.inf
        )
    by_aic = ratio <= CLOSE_BMDLS
    # BMDLs are compared on the log scale, so that a tie within TIE is relative, the
    # same in any dose unit.
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.where(by_aic[:, None], aic, np.log(bmdl))
    order = np.broadcast_to(n_parameters, viable.shape).astype(np.float64)
    chosen = _lowest(values, viable, order)
    why = np.full(viable.shape[0], NO_VIABLE, dtype=object)
    why[(chosen >= 0) & by_aic] = VIABLE_AIC
    why[(chosen >= 0) & ~by_aic] = VIABLE_BMDL
    return chosen, why


def _checked_document(fits: DoseCurveFits, model: Any, with_bounds: bool) -> str | None:
    """The document whose choice ``model`` names, checked against the fits; None for
    ``"best"`` and the models' names."""
    if not isinstance(model, str) or model not in DOCUMENTS:
        return None
    needed = DOCUMENTS[model]
    if fits.model_set != needed:
        program = (
            "pybmds 25.2" if model == BMDS_2026 else "BMDS 2's programs in BMDExpress 2"
        )
        raise ValueError(
            f"model={model!r} is the choice that {program} makes among the models of "
            f"the set {needed!r}, and these fits are of {fits.model_set!r}; fit the "
            f"curves with models={needed!r}"
        )
    if fits.variance != "constant":
        raise ValueError(
            f"model={model!r} reads each model's likelihood of the samples, its test 4 "
            f"and AIC, which the {fits.variance} fits do not have; fit the curves under "
            "constant variance"
        )
    if not with_bounds:
        raise ValueError(
            f"model={model!r} keeps a model only where its BMD has bounds; leave bounds "
            "at True, which needs replicates within dose groups"
        )
    return model


def _flagged_hill(fits: DoseCurveFits, fraction: float | None) -> np.ndarray:
    """Where a Hill fit's k lies below ``fraction`` of the lowest positive dose, which
    BMDExpress flags (``kParameterValue`` 3 for a third) and ETAP leaves out of its
    choice; nowhere for None, a document without the rule."""
    flagged = np.zeros(fits.aic.shape, dtype=bool)
    if fraction is not None and "hill" in fits.models:
        m = fits.models.index("hill")
        k = fits.parameters[:, m, SET_PARAMETERS[fits.model_set].index("k")]
        lowest = float(fits.doses[fits.doses > 0.0][0])
        with np.errstate(invalid="ignore"):
            flagged[:, m] = k < fraction * lowest
    return flagged


def _first_with_bounds(
    aic: FloatArray,
    open_: np.ndarray,
    with_bounds: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    """Each gene's model of lowest AIC among the open ones whose bounds are numbers:
    ``with_bounds(genes, models)`` says so for each gene's best remaining model, round
    by round, and a model without them leaves the race; -1 where none is left."""
    remaining = open_.copy()
    chosen = np.full(aic.shape[0], -1, dtype=np.int64)
    undecided = remaining.any(axis=1)
    while undecided.any():
        rows = np.flatnonzero(undecided)
        best = _lowest(aic[rows], remaining[rows])
        ok = with_bounds(rows, best)
        chosen[rows[ok]] = best[ok]
        undecided[rows[ok]] = False
        remaining[rows[~ok], best[~ok]] = False
        undecided[rows] &= remaining[rows].any(axis=1)
    return chosen


# ---------------------------------------------------------------------------------------
# Target doses
# ---------------------------------------------------------------------------------------

INTERVAL_LEVELS = (0.025, 0.975)
TARGET_INTERVALS = "two-sided 95% bootstrap intervals"
TARGET_STATUSES = (WITHIN, BELOW, FLOORED, ABOVE, NOT_REACHED, NO_CURVE)
"""The statuses of a target dose, in the order the repr counts them."""


@dataclass(frozen=True, eq=False, repr=False)
class TargetDoses:
    """The target dose of every gene's curve, the lowest dose whose change from dose
    0 reaches a stated change, with its two-sided 95% bootstrap interval.

    Rows of the arrays of shape ``(n_changes, n_genes)`` are the changes, in the
    order of ``changes``; columns are genes, in the fits' order. The arrays are
    read-only. https://docs.nygen.io/CytePool/statistics/potency#target-doses defines
    each quantity and how to read it.

    Attributes:
        changes: The target changes from dose 0, in the values' units, such as log2
            units for expression; a change below 0 is a fall.
        model_set: The set of the curves, such as ``"dosefinding"``.
        model: ``"best"``, each gene's model of lowest AICc; ``"average"``, each
            gene's curve averaged over its models by their Akaike weights; or the
            name of the model every gene's target dose was read from.
        gene_models: ``(n_genes,)`` the model of each gene's target dose,
            ``"average"`` for an averaged curve, empty where none.
        variance: How the curves weighed the dose-group means: ``"constant"``,
            ``"weighted"`` or ``"moderated"``.
        intervals: Whether intervals were computed; a cell type that supports only
            description gets none.
        n_resamples: The resamples of the intervals; 0 without them.
        seed: The seed of the intervals, which ``target_doses(fits, changes, ...,
            rng=seed)`` takes back to draw the same resamples; None without them.
        lowest_dose: The lowest positive dose of the fits.
        top_dose: The highest dose of the fits.
        target_dose: The lowest dose at which the curve's change from dose 0 reaches
            the change in its direction (DoseFinding's TD), in the doses' unit; NaN
            where not reached up to 50 times the top dose, without a curve, and for an
            averaged curve above the top dose, where its members extrapolate
            (``status``).
        target_dose_lower: The interval's lower end, the 2.5th percentile of the
            resamples' target doses; 0 where it lies below the search's lowest dose;
            infinity where it lies among the resamples that do not reach the change;
            NaN without intervals or where more than half the resamples had no curve.
        target_dose_upper: The upper end, the 97.5th percentile, resamples that do
            not reach the change, up to 50 times the top dose for one model per gene
            and within the doses for averaged curves, counting as infinity; NaN as
            for ``target_dose_lower``. A target dose not reached can have an
            interval whose lower end is a dose, from which some resamples reach the
            change.
        status: Where the target dose lies: ``"within the doses"``, ``"below the
            lowest dose"``, ``"below a hundredth of the lowest dose"`` (given as
            that dose), ``"above the top dose"`` (given for one model per gene, not
            for an averaged curve), ``"not reached"`` (no crossing up to 50 times the
            top dose) or ``"no curve"``.
        feature_ids: ``(n_genes,)`` the genes' ids that :meth:`table` writes, from
            :meth:`DoseResponseResult.target_doses
            <cytepool.DoseResponseResult.target_doses>`; None from
            :func:`target_doses`, whose table numbers the genes.
    """

    changes: tuple[float, ...]
    model_set: str
    model: str
    gene_models: np.ndarray
    variance: str
    intervals: bool
    n_resamples: int
    seed: int | None
    lowest_dose: float
    top_dose: float
    target_dose: FloatArray
    target_dose_lower: FloatArray
    target_dose_upper: FloatArray
    status: np.ndarray
    feature_ids: np.ndarray | None = None

    def table(self, *, feature_ids: Any = None) -> Table:
        """Return the target doses as a table, one row per change and gene.

        The changes in order, each with every gene in order: ``feature_id``,
        ``change``, ``model``, ``target_dose``, ``target_dose_lower``,
        ``target_dose_upper`` and ``target_dose_status``.

        Args:
            feature_ids: One id per gene, as text; by default the result's
                ``feature_ids``, or ``feature_0``, ``feature_1``, ... without them.

        Raises:
            ValueError: If ``feature_ids`` does not give one id per gene.
            TypeError: If an id is not text, or ``feature_ids`` is a numpy masked
                array.
        """
        n_changes, n_genes = self.target_dose.shape
        given = self.feature_ids if feature_ids is None else feature_ids
        ids = feature_id_column(given, n_genes)
        genes = np.tile(np.arange(n_genes), n_changes)
        return Table(
            {
                "feature_id": ids[genes],
                "change": np.repeat(np.array(self.changes, dtype=np.float64), n_genes),
                "model": text_column(self.gene_models[genes].tolist()),
                "target_dose": self.target_dose.ravel(),
                "target_dose_lower": self.target_dose_lower.ravel(),
                "target_dose_upper": self.target_dose_upper.ravel(),
                "target_dose_status": text_column(self.status.ravel().tolist()),
            }
        )

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        values = {item.name: getattr(self, item.name) for item in fields(self)}
        return (_frozen_target_doses, (values,))

    def __repr__(self) -> str:
        n_genes = self.target_dose.shape[1]
        model = (
            "curves averaged by Akaike weights"
            if self.model == AVERAGE
            else f"{self.model} model"
        )
        intervals = (
            f"{TARGET_INTERVALS} from {self.n_resamples:,} resamples"
            if self.intervals
            else "no intervals"
        )
        lines = [
            f"TargetDoses ({self.model_set}, {model}, {self.variance} variance): "
            f"{n_genes:,} gene{'' if n_genes == 1 else 's'}; {intervals}"
        ]
        for i, change in enumerate(self.changes):
            counts = [
                f"{int(np.count_nonzero(self.status[i] == name)):,} {name}"
                for name in TARGET_STATUSES
                if np.any(self.status[i] == name)
            ]
            lines.append(f"  change {change:g}: {', '.join(counts) or 'none'}")
        return "\n".join(lines)


def _frozen_target_doses(values: dict[str, Any]) -> TargetDoses:
    """TargetDoses of read-only arrays, as target_doses builds them; pickled results
    are rebuilt by it."""
    frozen: dict[str, Any] = {
        name: read_only(value) if isinstance(value, np.ndarray) else value
        for name, value in values.items()
    }
    return TargetDoses(**frozen)


def target_doses(
    fits: DoseCurveFits,
    change: float | Sequence[float],
    *,
    model: str = BEST,
    intervals: bool = True,
    n_resamples: int | None = None,
    rng: Any = None,
    n_threads: int | None = None,
) -> TargetDoses:
    """Find the dose at which each gene's curve reaches a target change, with a
    two-sided 95% bootstrap interval.

    The target dose is the lowest dose whose change from dose 0 reaches the change in
    its direction, DoseFinding's TD (Pinheiro et al. 2014; Bornkamp et al. 2026): a
    rise for a change above 0, a fall below. An averaged curve is read within the
    doses, since beyond the top dose its members extrapolate, and one model per gene
    up to 50 times the top dose, as its benchmark doses are. The interval holds the
    2.5th to 97.5th percentiles of the target doses of resamples of the gene's
    dose-group means, as DoseFinding's ``bFitMod(type = "bootstrap")`` draws them,
    each refitted and read on its own curve: the best model chosen again, the curve
    averaged again or the named model refitted, so that the interval carries the
    uncertainty of the model's choice. A resample that does not reach the change
    within that range counts as infinity, and one below the search's lowest dose, a
    hundredth of the lowest positive dose, as 0.
    https://docs.nygen.io/CytePool/statistics/potency#target-doses defines them and
    how to read them.

    The intervals cost one fit of the set per resample and gene: 1,000 resamples of a
    gene take about as long as fitting its curves to 1,000 genes, about 1 s with
    ``"dosefinding"`` and 4 s with ``"epa"`` on 2 threads. Several changes in one call
    share the resamples' fits; pass fits of the genes you need.

    Args:
        fits: Curves of named models, from
            :func:`~cytepool.stats.dose_curves.fit_dose_curves` or
            :meth:`DoseResponseResult.curve_fits <cytepool.DoseResponseResult.curve_fits>`.
        change: The target change from dose 0, in the values' units, such as -1.0 for
            a halving of expression on log2 scale; finite and not 0. A list gives
            several, each once.
        model: ``"best"`` (default), each gene's model of lowest AICc; ``"average"``,
            each gene's curve averaged over its models by their Akaike weights; or
            the name of a model of the fits' set, for every gene it was fitted to.
        intervals: False gives target doses without intervals, as for curves of
            dose groups without replicates.
        n_resamples: The resamples of the intervals, a positive integer; None gives
            1,000, DoseFinding's default.
        rng: A numpy random generator, an integer seed or None, for the resamples;
            the result records the seed (``seed``). Gene g draws from
            ``numpy.random.default_rng([seed, g])``, g its row in ``fits``, as
            :func:`benchmark_doses` draws its bootstrap bounds.
        n_threads: The most threads to use; None keeps numba's setting.

    Returns:
        The target doses, with their intervals and where each lies.

    Raises:
        TypeError: If ``fits`` is not a ``DoseCurveFits``, ``change`` not a number or
            a list of them, ``model`` not a str, ``intervals`` not True or False,
            ``n_resamples`` not an integer, or ``rng`` not a generator, an integer
            or None.
        ValueError: If a change is 0 or not finite, or repeated; ``model`` names no
            model of the set or one not fitted, or is a document's choice, or
            ``"average"`` for a set of one model; intervals are asked for curves
            without replicates; ``n_resamples`` is below 1, or it or ``rng`` is
            given without intervals.

    Example:
        >>> import numpy as np
        >>> from cytepool.stats.dose_curves import fit_dose_curves
        >>> doses = np.repeat([0.0, 0.1, 0.3, 1.0, 3.0, 10.0], 3)
        >>> mean = 6.0 - 2.0 * doses / (1.0 + doses)
        >>> noise = np.tile([-0.1, 0.0, 0.1], 6)
        >>> fits = fit_dose_curves(doses, (mean + noise)[:, None], models="dosefinding")
        >>> found = target_doses(fits, -1.0, intervals=False)
        >>> round(float(found.target_dose[0, 0]), 2)
        1.0
    """
    return _target_doses(
        fits, change, model, intervals, n_resamples, rng, None, n_threads
    )


def _checked_changes(change: Any) -> tuple[float, ...]:
    """The target changes: one number or a list of numbers, finite, not 0 and
    distinct."""
    reject_masked(change, "change")
    values = [change] if isinstance(change, Real) else change
    if isinstance(values, str | bytes) or not isinstance(values, Sequence | np.ndarray):
        raise TypeError(
            "change must be a number or a list of numbers, such as -1.0 for a fall of "
            f"1 log2 unit, got {type(change).__name__}"
        )
    out = []
    for value in values:
        number = real_number(value, "change")
        if not math.isfinite(number) or number == 0.0:
            raise ValueError(
                "change must be finite and not 0: the change from dose 0 that the "
                f"target dose reaches, above 0 for a rise and below for a fall; got "
                f"{number!r}"
            )
        out.append(number)
    if not out:
        raise ValueError("change must hold at least one number")
    if len(set(out)) != len(out):
        raise ValueError(f"change repeats a value: {out}; give each change once")
    return tuple(out)


def _check_target_model(fits: DoseCurveFits, model: Any) -> None:
    """Refuse a choice of model that target doses do not read."""
    if not isinstance(model, str):
        raise TypeError(f"model must be a str, got {type(model).__name__}")
    if model in DOCUMENTS:
        raise ValueError(
            f"model={model!r} is a document's choice of model for benchmark doses; "
            "target doses read 'best', 'average' or a model's name"
        )
    if model == AVERAGE:
        _check_averaged(fits)
    elif model != BEST:
        _chosen_models(fits, model)


def _target_doses(
    fits: DoseCurveFits,
    change: Any,
    model: Any,
    intervals: Any,
    n_resamples: Any,
    rng: Any,
    rows: np.ndarray | None,
    n_threads: int | None,
) -> TargetDoses:
    """:func:`target_doses` of the genes at ``rows`` alone, every gene for None, as
    ``DoseResponseResult.target_doses`` reads the genes that pass the gate: a gene's
    resamples depend on its row in ``fits``, not on the rows read."""
    if not isinstance(fits, DoseCurveFits):
        raise TypeError(f"fits must be a DoseCurveFits, got {type(fits).__name__}")
    changes = _checked_changes(change)
    _check_target_model(fits, model)
    with_intervals = checked_flag(intervals, "intervals")
    if with_intervals and not np.all(fits.df > 0):
        raise ValueError(
            "intervals need replicates within dose groups: these fits have no degrees "
            "of freedom for the variance (df 0), as for a cell type that supports "
            "only description; pass intervals=False for target doses without "
            "intervals"
        )
    count, seed = _bootstrap_settings(with_intervals, n_resamples, rng, "intervals")
    genes = np.arange(fits.means.shape[0]) if rows is None else np.asarray(rows)
    with thread_limit(n_threads):
        return _read_target_doses(fits, changes, model, count, seed, genes)


def _read_target_doses(
    fits: DoseCurveFits,
    changes: tuple[float, ...],
    model: str,
    n_resamples: int,
    seed: int | None,
    genes: np.ndarray,
) -> TargetDoses:
    """The target doses of the genes at rows ``genes``, with bootstrap intervals when
    ``n_resamples`` is above 0."""
    kinds, theta, weights = _target_curves(fits, model)
    kinds, theta, weights = kinds, theta[genes], weights[genes]
    scale = DoseScale.of(fits.doses)
    scan = sum_scan_doses(scale.lowest, scale.top, fits.doses)
    extras = _landmarks(kinds, theta, weights, scale.top)
    n = genes.size
    curve = weights.sum(axis=1) > 0.0
    dose = np.full((len(changes), n), np.nan)
    status = np.full((len(changes), n), NO_CURVE, dtype=object)
    for i, change in enumerate(changes):
        found, _, how = _sum_crossings(
            kinds,
            theta,
            weights,
            np.full(n, abs(change)),
            np.full(n, math.copysign(1.0, change)),
            scan,
            extras,
        )
        status[i] = _statuses(np.where(curve, 0, -1), curve, how, found, scale)
        dose[i] = np.where(found > _read_up_to(model, scale), np.nan, found)
    lower = np.full(dose.shape, np.nan)
    upper = np.full(dose.shape, np.nan)
    if n_resamples > 0:
        assert seed is not None  # the bootstrap's settings give one
        for r in np.flatnonzero(curve):
            g = int(genes[r])
            if _with_spread(fits, np.array([g])).size == 0:
                continue
            resamples = _GeneResampleCurves.of(fits, g, model, n_resamples, seed)
            for i, change in enumerate(changes):
                sizes = np.full(n_resamples, abs(change))
                draws = resamples.doses(sizes, math.copysign(1.0, change))
                lower[i, r], upper[i, r] = _percentiles(draws, INTERVAL_LEVELS)
    if model == AVERAGE:
        names = np.where(curve, AVERAGE, "").astype(object)
    else:
        picked = np.argmax(weights > 0.0, axis=1)
        named = np.array(fits.models, dtype=object)[picked]
        names = np.where(curve, named, "").astype(object)
    return TargetDoses(
        changes=changes,
        model_set=fits.model_set,
        model=model,
        gene_models=read_only(names),
        variance=fits.variance,
        intervals=n_resamples > 0,
        n_resamples=n_resamples,
        seed=seed,
        lowest_dose=scale.lowest,
        top_dose=scale.top,
        target_dose=read_only(dose),
        target_dose_lower=read_only(lower),
        target_dose_upper=read_only(upper),
        status=read_only(status),
    )


def _target_curves(
    fits: DoseCurveFits, model: str
) -> tuple[np.ndarray, FloatArray, FloatArray]:
    """Each gene's curve as a weighted sum of the models fitted: weights of 1 on its
    best or named model, or its Akaike weights for averaged curves."""
    kinds, theta, weights = _mixture(fits)
    if model == AVERAGE:
        return kinds, theta, weights
    chosen = _chosen_models(fits, model)
    one = np.zeros(weights.shape)
    picked = chosen >= 0
    one[np.flatnonzero(picked), chosen[picked]] = 1.0
    return kinds, theta, one


# ---------------------------------------------------------------------------------------
# EC50s, Hill slopes and plateaus
# ---------------------------------------------------------------------------------------

EC50_LEVEL = 0.95
INTERVAL = "two-sided 95% profile-likelihood interval"
HILL_CURVES = {
    "ll4": "ll4",
    "dromics": "ll4",
    "epa": "hill",
    "bmdexpress": "hill",
    "dosefinding": "sigmoid_emax",
}
"""The Hill curve of each set, whose EC50s are read."""
BEND = 4.6805
"""Sebaugh and McCray's (2003) constant: a Hill curve's bends lie at EC50 / BEND^(1/|h|)
and EC50 x BEND^(1/|h|), where it has covered 1 / (1 + BEND) and BEND / (1 + BEND) of
its change."""
# A slope or EC50 this near a bound of the fit, relative to the bound, is at it: the
# refinement stops where the objective keeps falling toward a bound by less than its
# stopping rule, which left slopes up to 1e-4 short of 18 with the bound's objective
# within 2e-10 of the fit's.
AT_BOUND = 1e-4


@dataclass(frozen=True, eq=False, repr=False)
class EC50s:
    """The EC50, Hill slope and plateaus of every gene's Hill curve, with the EC50's
    profile-likelihood interval.

    Arrays have one entry per gene, in the fits' order, and are read-only.
    https://docs.nygen.io/CytePool/statistics/potency#ec50s defines each number and
    how to read it.

    Attributes:
        model_set: The set of the curves: ``"ll4"``, ``"dromics"``, ``"epa"`` or
            ``"bmdexpress"``.
        model: The Hill curve whose EC50s are read: ``"ll4"``, or ``"hill"`` for
            ``"epa"`` and ``"bmdexpress"``.
        variance: How the curves weighed the dose-group means: ``"constant"``,
            ``"weighted"`` or ``"moderated"``.
        intervals: Whether intervals were computed; a cell type that supports only
            description gets none.
        lowest_dose: The lowest positive dose of the fits.
        top_dose: The highest dose of the fits.
        ec50: The dose of half the curve's change from its level at dose 0 to its
            plateau at high doses, in the doses' unit; NaN without a curve. Its
            log10 is GraphPad Prism's LogEC50; drc's ``ED()`` prints the EC50 itself.
        ec50_lower: The interval's lower end: 0 where the region of the profile
            likelihood reaches the lowest EC50 a curve can have, a hundredth of the
            lowest positive dose for the log-logistic curve and 0 for the Hill model;
            NaN without an interval.
        ec50_upper: The interval's upper end: infinity where the region reaches the
            highest, 5 times the top dose, or 1,000 times in ``"bmdexpress"``; NaN
            without an interval.
        hill_slope: The curve's steepness as GraphPad Prism writes it, positive for a
            rise and negative for a fall: b of the log-logistic curve or n of the Hill
            model, with that sign. NaN where the curve's two levels are equal, and at
            an EC50 of 0, where the slope no longer changes the curve at positive
            doses. The slope of a nearly flat curve, such as a gene's that does not
            respond, is as arbitrary as its EC50.
        bottom_plateau: The lower of the curve's two levels, GraphPad's Bottom, in
            the values' units, such as log2 for expression.
        top_plateau: The higher, GraphPad's Top. The plateau at high doses, the top
            plateau of a rise and the bottom plateau of a fall, is an extrapolation
            when the EC50 lies above the top dose: with the EC50 at 5 times the top
            dose and the slope at 18, it lies up to about 4 x 10^12 times the change
            at the top dose away, and further in ``"bmdexpress"``, whose EC50 can
            reach 1,000 times the top dose.
        status: Where the EC50 lies: ``"within the doses"``, from the lowest
            positive dose to the top dose, ``"below the lowest dose"``, ``"above the
            top dose"``, or ``"no curve"`` where the Hill curve was not fitted to the
            gene.
        two_doses_beyond_each_bend: Whether two positive doses or more lie strictly
            below the curve's lower bend and two or more strictly above its upper bend,
            Sebaugh's (2011) condition for reporting an EC50; the bends are where the
            curve has covered 17.6% and 82.4% of its change, and the vehicle is not
            counted. False without a slope.
        best_model: Whether the Hill curve is the gene's best model by AICc; always
            True with ``"ll4"``, a set of one model.
        parameters_at_bounds: ``"ec50"``, ``"hill_slope"`` or both, comma-separated,
            where the fit sits at a bound of the parameter, or within 0.01% of it,
            whose value is then a limit, not an estimate: slopes of 0.1 and 18 for
            the log-logistic curve and 1 and 18 for the Hill model, and EC50s at the
            ends of the interval's range; empty for none.
        threshold: The F quantile at 0.95 that each interval read: F(1, n - 4) under
            constant variance, F(1, df) otherwise; NaN where no interval was computed.
        feature_ids: ``(n_genes,)`` the genes' ids that :meth:`table` writes, from
            :meth:`DoseResponseResult.ec50s <cytepool.DoseResponseResult.ec50s>`; None
            from :func:`ec50s`, whose table numbers the genes.
    """

    model_set: str
    model: str
    variance: str
    intervals: bool
    lowest_dose: float
    top_dose: float
    ec50: FloatArray
    ec50_lower: FloatArray
    ec50_upper: FloatArray
    hill_slope: FloatArray
    bottom_plateau: FloatArray
    top_plateau: FloatArray
    status: np.ndarray
    two_doses_beyond_each_bend: np.ndarray
    best_model: np.ndarray
    parameters_at_bounds: np.ndarray
    threshold: FloatArray
    feature_ids: np.ndarray | None = None

    def table(self, *, feature_ids: Any = None) -> Table:
        """Return the EC50s as a table, one row per gene in the fits' order.

        Columns: ``feature_id``, ``best_model``, ``ec50``, ``ec50_lower``,
        ``ec50_upper``, ``hill_slope``, ``bottom_plateau``, ``top_plateau``,
        ``ec50_status``, ``two_doses_beyond_each_bend`` and
        ``parameters_at_bounds``.

        Args:
            feature_ids: One id per gene, as text; by default the result's
                ``feature_ids``, or ``feature_0``, ``feature_1``, ... without them.

        Raises:
            ValueError: If ``feature_ids`` does not give one id per gene.
            TypeError: If an id is not text, or ``feature_ids`` is a numpy masked
                array.
        """
        given = self.feature_ids if feature_ids is None else feature_ids
        return Table(
            {
                "feature_id": feature_id_column(given, self.ec50.size),
                "best_model": self.best_model,
                "ec50": self.ec50,
                "ec50_lower": self.ec50_lower,
                "ec50_upper": self.ec50_upper,
                "hill_slope": self.hill_slope,
                "bottom_plateau": self.bottom_plateau,
                "top_plateau": self.top_plateau,
                "ec50_status": text_column(self.status.tolist()),
                "two_doses_beyond_each_bend": self.two_doses_beyond_each_bend,
                "parameters_at_bounds": text_column(self.parameters_at_bounds.tolist()),
            }
        )

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        values = {item.name: getattr(self, item.name) for item in fields(self)}
        return (_frozen_ec50s, (values,))

    def __repr__(self) -> str:
        n = self.ec50.size
        intervals = INTERVAL if self.intervals else "no intervals"
        lines = [
            f"EC50s ({self.model} curve of the {self.model_set!r} set, "
            f"{self.variance} variance): {n:,} gene{'' if n == 1 else 's'}; "
            f"{intervals}",
            f"  {_status_counts(self.status)}",
            "  two doses beyond each bend: "
            f"{int(np.count_nonzero(self.two_doses_beyond_each_bend)):,}",
        ]
        bounded = int(np.count_nonzero(self.parameters_at_bounds != ""))
        if bounded:
            lines.append(
                "  genes with a parameter at a bound (a limit, not an estimate): "
                f"{bounded:,}"
            )
        computed = np.isfinite(self.threshold)
        if np.any(computed):
            low = int(np.count_nonzero(computed & (self.ec50_lower == 0.0)))
            high = int(np.count_nonzero(computed & np.isinf(self.ec50_upper)))
            lines.append(f"  intervals open below: {low:,}; open above: {high:,}")
            missing = int(np.count_nonzero(computed & np.isnan(self.ec50_lower)))
            if missing:
                lines.append(
                    f"  intervals not computed for {missing:,} gene"
                    f"{'' if missing == 1 else 's'}: the profile found a curve better "
                    "than the fit"
                )
        return "\n".join(lines)


def _frozen_ec50s(values: dict[str, Any]) -> EC50s:
    """EC50s of read-only arrays, as ec50s builds them; pickled results are rebuilt by
    it."""
    frozen: dict[str, Any] = {
        name: read_only(value) if isinstance(value, np.ndarray) else value
        for name, value in values.items()
    }
    return EC50s(**frozen)


def ec50s(
    fits: DoseCurveFits, *, intervals: bool = True, n_threads: int | None = None
) -> EC50s:
    """Read every gene's Hill curve as an EC50, Hill slope and plateaus, with the
    EC50's two-sided 95% profile-likelihood interval.

    The Hill curve is the set's: the log-logistic curve of ``"ll4"`` and ``"dromics"``,
    or the Hill model of ``"epa"`` and ``"bmdexpress"``, for every gene it was fitted
    to, whether or not it is the gene's best model (``best_model`` says). The EC50 is
    the dose of half the curve's change from its level at dose 0 to its plateau at high
    doses (Sebaugh 2011's relative EC50), the Hill slope its steepness in GraphPad
    Prism's sign, positive for a rise and negative for a fall, and the plateaus its two
    levels, in the values' units. The interval holds the EC50s whose profile, the
    curve's fit with the EC50 held there, lies within the F quantile at 0.95 of the
    maximum: under constant variance F(1, n - 4) on the curve's residual variance, as
    Prism's extra-sum-of-squares F test reads it; with the variance of a moderated fit,
    F(1, df) on it. Its ends are the region's lowest and highest EC50 over the fit's
    range of EC50s, open (0 or infinity) where the region reaches the range's ends. Two
    positive doses beyond each bend of the curve, where it has covered 17.6% and 82.4%
    of its change, make an EC50 reportable (Sebaugh 2011). The intervals take about 5 ms
    of computing per gene, shared among the threads: 23 s for 10,000 genes on 2 threads
    in the benchmark; they do not depend on the threads. They need replicates within
    dose groups: the variance then comes from the replicates as well as from the curve's
    residuals, where Prism, given one value per dose, reads the residuals alone.
    https://docs.nygen.io/CytePool/statistics/potency#ec50s explains each number and
    https://docs.nygen.io/CytePool/statistics/potency#ec50-intervals the interval.

    Args:
        fits: Curves of a set of named models, from
            :func:`~cytepool.stats.dose_curves.fit_dose_curves` or
            :meth:`DoseResponseResult.curve_fits <cytepool.DoseResponseResult.curve_fits>`.
        intervals: False gives EC50s without intervals, as for curves of dose groups
            without replicates.
        n_threads: The most threads to use; None keeps numba's setting.

    Returns:
        The EC50s, Hill slopes and plateaus, with the intervals and where each EC50
        lies.

    Raises:
        TypeError: If ``fits`` is not a ``DoseCurveFits``, ``intervals`` not True or
            False, or ``n_threads`` not an integer or None.
        ValueError: If the set's Hill curve was not fitted, as at 4 dose groups,
            intervals are asked for curves without replicates, or ``n_threads`` is
            below 1.

    Example:
        >>> import numpy as np
        >>> from cytepool.stats.dose_curves import fit_dose_curves
        >>> doses = np.repeat([0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0], 3)
        >>> mean = 6.0 + 2.0 / (1.0 + (0.3 / np.maximum(doses, 1e-12)) ** 1.5)
        >>> noise = np.tile([-0.2, 0.0, 0.2], 9)
        >>> fits = fit_dose_curves(doses, (mean + noise)[:, None], models="ll4")
        >>> found = ec50s(fits)
        >>> [round(float(found.ec50[0]), 3), round(float(found.hill_slope[0]), 2)]
        [0.3, 1.5]
        >>> [round(float(found.ec50_lower[0]), 3), round(float(found.ec50_upper[0]), 3)]
        [0.225, 0.403]
    """
    if not isinstance(fits, DoseCurveFits):
        raise TypeError(f"fits must be a DoseCurveFits, got {type(fits).__name__}")
    with_intervals = checked_flag(intervals, "intervals")
    if with_intervals and not np.all(fits.df > 0):
        raise ValueError(
            "intervals need replicates within dose groups: these fits have no degrees "
            "of freedom for the variance (df 0), as for a cell type that supports "
            "only description; pass intervals=False for EC50s without intervals"
        )
    name = HILL_CURVES[fits.model_set]
    chosen = _chosen_models(fits, name)
    m = fits.models.index(name)
    fitted = chosen >= 0
    genes = _GeneFits.of(fits, chosen)
    kind = model_of(fits.model_set, name).kind
    n_genes = fits.means.shape[0]
    theta = np.full((n_genes, 4), np.nan)
    for g in np.flatnonzero(fitted):
        theta[g] = genes.theta[g]
    ec50, hill_slope, bottom, top = _graphpad_terms(kind, theta)
    positive = fits.doses[fits.doses > 0.0]
    with thread_limit(n_threads):
        lower, upper, thresholds = _ec50_intervals(
            fits, genes, kind, theta, fitted & with_intervals
        )
    status = np.full(n_genes, NO_CURVE, dtype=object)
    with np.errstate(invalid="ignore"):
        status[fitted & (ec50 < positive[0])] = BELOW
        status[fitted & (ec50 > fits.doses[-1])] = ABOVE
        status[fitted & (ec50 >= positive[0]) & (ec50 <= fits.doses[-1])] = WITHIN
    return EC50s(
        model_set=fits.model_set,
        model=name,
        variance=fits.variance,
        intervals=with_intervals,
        lowest_dose=float(positive[0]),
        top_dose=float(fits.doses[-1]),
        ec50=read_only(ec50),
        ec50_lower=read_only(lower),
        ec50_upper=read_only(upper),
        hill_slope=read_only(hill_slope),
        bottom_plateau=read_only(bottom),
        top_plateau=read_only(top),
        status=read_only(status),
        two_doses_beyond_each_bend=read_only(_beyond_bends(ec50, hill_slope, positive)),
        best_model=read_only(np.asarray(fits.best == m)),
        parameters_at_bounds=read_only(_hill_at_bounds(fits, kind, theta)),
        threshold=read_only(thresholds),
    )


def _graphpad_terms(
    kind: int, theta: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """The EC50, Hill slope, Bottom and Top of Hill curves as GraphPad's Y = Bottom +
    (Top - Bottom) / (1 + 10^((log10 EC50 - log10 x) HillSlope)) writes them: from the
    log-logistic curve's (b, c, d, e), d at dose 0, c at high doses and b > 0, or the
    Hill model's (g, v, k, n), g at dose 0 and g + v at high doses; NaN rows give
    NaN."""
    with np.errstate(invalid="ignore"):
        if kind == LOG_LOGISTIC:
            slope, start, end, ec50 = theta[:, 0], theta[:, 2], theta[:, 1], theta[:, 3]
        else:
            start, ec50 = theta[:, 0], theta[:, 2]
            end = start + theta[:, 1]
            # At an EC50 of 0 the curve is a step at dose 0, whatever its slope.
            slope = np.where(ec50 > 0.0, theta[:, 3], np.nan)
        rise = np.sign(end - start)
        hill_slope = np.where(rise != 0.0, rise * slope, np.nan)
    return ec50, hill_slope, np.fmin(start, end), np.fmax(start, end)


def _hill_at_bounds(fits: DoseCurveFits, kind: int, theta: FloatArray) -> np.ndarray:
    """``"ec50"``, ``"hill_slope"`` or both, comma-separated, where a curve's EC50 or
    slope lies at a bound of the fit or within ``AT_BOUND`` of it, relative to the
    bound; empty for none and without a curve. Both parameters' bounds are 0 or
    positive."""
    low, high = bounds(kind, DoseScale.of(fits.doses), fits.model_set)
    ec50, slope = (3, 0) if kind == LOG_LOGISTIC else (2, 3)
    hits = []
    with np.errstate(invalid="ignore"):
        for column, label in ((ec50, "ec50"), (slope, "hill_slope")):
            values = theta[:, column]
            near = (values <= low[column] * (1.0 + AT_BOUND)) | (
                values >= high[column] * (1.0 - AT_BOUND)
            )
            hits.append((near, label))
    return np.array(
        [
            ", ".join(label for near, label in hits if near[g])
            for g in range(theta.shape[0])
        ],
        dtype=object,
    )


def _beyond_bends(
    ec50: FloatArray, hill_slope: FloatArray, positive: FloatArray
) -> np.ndarray:
    """Whether two positive doses or more lie strictly below each curve's lower bend
    and two or more strictly above its upper bend; False without a slope."""
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        spread = BEND ** (1.0 / np.abs(hill_slope))
        below = np.sum(positive[None, :] < (ec50 / spread)[:, None], axis=1)
        above = np.sum(positive[None, :] > (ec50 * spread)[:, None], axis=1)
    return np.asarray((below >= 2) & (above >= 2) & np.isfinite(hill_slope))


def _ec50_intervals(
    fits: DoseCurveFits,
    genes: _GeneFits,
    kind: int,
    theta: FloatArray,
    fitted: np.ndarray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The interval of each gene asked for and the threshold it read; NaN where the
    values lie on the curve without spread, so that the variance has no scale."""
    n_genes, n_groups = fits.means.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        if fits.variance == "constant":
            n = float(fits.n_samples.sum())
            within = _within_sum(fits)
            s2 = (within + genes.q_min) / (n - 4.0)
            thresholds = np.full(n_genes, float(f_ppf(EC50_LEVEL, 1.0, n - 4.0)))
            scales = within
        else:
            s2 = fits.covariance_scale
            thresholds = np.asarray(f_ppf(EC50_LEVEL, 1.0, fits.df), dtype=np.float64)
            scales = fits.covariance_scale * n_groups
    rows = np.flatnonzero(fitted & _spread(s2, genes) & np.isfinite(thresholds))
    lower = np.full(n_genes, np.nan)
    upper = np.full(n_genes, np.nan)
    if rows.size:
        scale = DoseScale.of(fits.doses)
        points, inner = grid(kind, scale, fits.model_set)
        if kind == LOG_LOGISTIC:  # (slope, EC50), the EC50 fastest
            slopes, scan, position = points[::inner, 0], points[:inner, 1], 3
        else:  # (EC50, exponent), 0 the first EC50
            slopes, scan, position = points[:inner, 1], points[::inner, 0], 2
        low, high = bounds(kind, scale, fits.model_set)
        numbers = np.empty((rows.size, 5))
        numbers[:, EC50_ESTIMATE] = theta[rows, position]
        numbers[:, EC50_SCALE] = scales[rows]
        numbers[:, EC50_OBJECTIVE] = genes.q_min[rows]
        numbers[:, EC50_S2] = s2[rows]
        numbers[:, EC50_THRESHOLD] = thresholds[rows]
        roots = genes.roots if genes.roots.shape[0] == 1 else genes.roots[rows]
        ends = np.full((rows.size, 2), np.nan)
        hill = (
            kind,
            position,
            np.ascontiguousarray(scan),
            np.ascontiguousarray(slopes),
            low,
            high,
        )
        by_chunks(
            ec50_intervals_parallel,
            ec50_intervals_serial,
            (
                hill,
                fits.doses,
                np.ascontiguousarray(fits.means[rows]),
                np.ascontiguousarray(roots),
                numbers,
                ends,
            ),
            rows.size,
        )
        lower[rows], upper[rows] = ends[:, 0], ends[:, 1]
    computed = np.zeros(n_genes, dtype=bool)
    computed[rows] = True
    return lower, upper, np.where(computed, thresholds, np.nan)
