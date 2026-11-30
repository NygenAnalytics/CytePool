"""Averaged curves, bootstrap bounds and the resamples behind them.

References in ``tests/data/model_averaging/`` come from ``validation/model_averaging.py``:
MuMIn's ``Weights()`` and ``AICc()``, R's averaged curves and their benchmark doses
from the documented means with CytePool's parameters, R's percentiles of its own
averaged crossings of CytePool's resample fits, DoseFinding's bootstrap draws and R's
``quantile(type = 7)``. The other tests check what the references cannot: closed forms
written here, a dense scan of curves written here, the distribution of the resamples
over many draws, and invariants of seeds, threads, rows and refusals.
"""

import dataclasses
import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import optimize, special

from cytepool import BenchmarkResponse
from cytepool.stats._dose_curve_models import (
    GAUSS_PROBIT,
    GAUSS_PROBIT_MONOTONE,
    GAUSS_PROBIT_SYMMETRIC,
    HILL,
    LOG_GAUSS_PROBIT,
    LOG_GAUSS_PROBIT_MONOTONE,
    LOG_GAUSS_PROBIT_SYMMETRIC,
    LOG_LOGISTIC,
)
from cytepool.stats.dose_curves import (
    DoseCurveFits,
    _akaike_weights,
    _CurveData,
    _fit_means,
    _resampled_means,
    fit_dose_curves,
)
from cytepool.stats.potency import (
    _averaged_values,
    _benchmark_doses,
    _GeneResampleCurves,
    _landmarks,
    _mixture,
    _percentiles,
    _sum_crossings,
    benchmark_doses,
    target_doses,
)

DATA = Path(__file__).parent / "data" / "model_averaging"
HALF_LOG = np.array([0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
LOG2_15 = math.log2(1.5)


def load(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((DATA / name).read_text())
    return found


def fixture_fits(record: dict[str, Any]) -> DoseCurveFits:
    """A fixture case's fits: refitted from its samples under constant variance, or
    from its dose-group means, covariance and variances otherwise."""
    if "plug_in" not in record:
        values = np.array(record["values"], dtype=float).T
        return fit_dose_curves(
            np.array(record["doses"]), values, models=record["model_set"]
        )
    p = record["plug_in"]
    data = _CurveData(
        record["variance"],
        np.array(p["doses"]),
        np.array(p["n_samples"]),
        np.array(p["means"]),
        np.array(p["covariance"]),
        np.array(p["covariance_scale"]),
        np.array(p["df"]),
        None,
    )
    return _fit_means(data, record["model_set"])


def decoded(values: Any) -> np.ndarray:
    """R's doses: -1 for infinity, -2 or null for a missing value."""
    out = np.array([math.nan if v is None else v for v in values], dtype=float)
    out[out == -1.0] = math.inf
    out[out == -2.0] = math.nan
    return out


def sigmoid(x: np.ndarray, e0: float, emax: float, ed50: float, h: float) -> np.ndarray:
    """The sigmoid Emax model, written from DoseFinding's documentation."""
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore"):
        share = np.where(
            x > 0, 1.0 / (1.0 + (ed50 / np.where(x > 0, x, 1.0)) ** h), 0.0
        )
    return e0 + emax * share


@pytest.fixture(scope="module")
def emax_fits() -> DoseCurveFits:
    """Six genes of Emax-like rises and two flat genes at the half-log ladder x 3."""
    rng = np.random.default_rng(20261260)
    x = np.repeat(HALF_LOG, 3)
    ed50 = [0.05, 0.3, 1.0, 3.0, 0.5, 2.0]
    genes = [sigmoid(x, 6.0, 1.5, e, 1.2) for e in ed50] + [np.full(x.size, 6.0)] * 2
    values = np.column_stack([g + rng.normal(0.0, 0.25, x.size) for g in genes])
    return fit_dose_curves(x, values, models="dosefinding")


# ---------------------------------------------------------------------------------------
# Akaike weights and averaged curves against MuMIn and R
# ---------------------------------------------------------------------------------------


def test_akaike_weights_match_mumin() -> None:
    found = load("weights.json")
    for item in found["weights"]:
        aicc = np.array(item["aicc"])
        aicc[np.array(item["infinite"], dtype=bool)] = math.inf
        # The weights of these AICc as CytePool computes them for a gene's fits.
        ours = _akaike_weights(
            aicc[None, :], np.full((1, aicc.size), "", dtype=object)
        )[0]
        assert_allclose(ours, np.atleast_1d(item["mumin"]), rtol=0, atol=1e-10)


def test_aicc_of_the_line_and_the_quadratic_match_mumin() -> None:
    for item in load("weights.json")["aicc_lm"]:
        doses = np.array(item["doses"])
        values = np.array(item["values"])[:, None]
        epa = fit_dose_curves(doses, values, models="epa")
        dosefinding = fit_dose_curves(doses, values, models="dosefinding")
        assert_allclose(
            epa.aicc[0, epa.models.index("linear")], item["linear"], rtol=1e-10
        )
        assert_allclose(
            dosefinding.aicc[0, dosefinding.models.index("quadratic")],
            item["quadratic"],
            rtol=1e-10,
        )


STATUS = {"never": "not reached", "below": "below a hundredth of the lowest dose"}


def r_status(found: dict[str, Any], lowest: float) -> tuple[str, float]:
    """R's crossing within the doses, where averaged curves are read."""
    if found["how"] in STATUS:
        return STATUS[found["how"]], (
            lowest / 100.0 if found["how"] == "below" else math.nan
        )
    dose = float(decoded([found["dose"]])[0])
    return ("below the lowest dose" if dose < lowest else "within the doses"), dose


@pytest.mark.parametrize("case", range(len(load("curves.json")["cases"])))
def test_averaged_bmds_match_r(case: int) -> None:
    record = load("curves.json")["cases"][case]
    fits = fixture_fits(record)
    found = benchmark_doses(
        fits, BenchmarkResponse.absolute(LOG2_15), model="average", bounds=False
    )
    for i, g in enumerate(range(fits.means.shape[0])):
        for row, theirs in enumerate(record["bmds"][i]):
            status, dose = r_status(theirs, found.lowest_dose)
            assert found.status[row, g] == status, (record["name"], g, row)
            assert_allclose(found.bmr_change[row, g], theirs["size"], rtol=1e-10)
            if math.isfinite(dose):
                assert_allclose(found.bmd[row, g], dose, rtol=1e-10)
            else:
                assert math.isnan(found.bmd[row, g])
                assert found.direction[row, g] == ""


@pytest.mark.parametrize(
    "case",
    [
        c
        for c, record in enumerate(load("curves.json")["cases"])
        if any(curve is not None for curve in record["curves"])
    ],
)
def test_averaged_curves_match_r(case: int) -> None:
    """The averaged curve as the averaging code reads it, the models' internal
    parameters weighted and summed, against R's weighted sum of the documented means
    with the reported parameters."""
    record = load("curves.json")["cases"][case]
    fits = fixture_fits(record)
    kinds, theta, weights = _mixture(fits)
    for g, curve in enumerate(record["curves"]):
        if curve is None:
            continue
        at, theirs = np.array(curve[0]), np.array(curve[1])
        ours = _averaged_values(kinds, theta[[g]], weights[[g]], at)[0]
        assert_allclose(
            ours - fits.means[g, 0],
            theirs,
            rtol=0,
            atol=1e-10 * max(np.abs(theirs).max(), 1e-8),
        )


# ---------------------------------------------------------------------------------------
# Averaged benchmark doses: what the references cannot check
# ---------------------------------------------------------------------------------------


def dense_crossing(change: Any, size: float, low: float, high: float) -> float:
    """The first dose at which |change(x)| reaches size, by a scan of 100,000 doses
    per decade and brentq, or NaN."""
    n = int(math.ceil(math.log10(high / low) * 100_000)) + 1
    x = np.geomspace(low, high, n)
    values = change(x)
    reached = np.flatnonzero(np.abs(values) >= size)
    if reached.size == 0:
        return math.nan
    i = int(reached[0])
    if i == 0:
        return low
    s = math.copysign(1.0, values[i])
    return math.exp(
        optimize.brentq(
            lambda u: s * change(np.array([math.exp(u)]))[0] - size,
            math.log(x[i - 1]),
            math.log(x[i]),
            xtol=1e-15,
        )
    )


def test_an_averaged_curve_of_two_models_written_here(emax_fits: DoseCurveFits) -> None:
    """The averaged emax and sigmoid Emax curve, its SD and its BMD, from the weights
    and the documented means alone."""
    fits = emax_fits
    found = benchmark_doses(
        fits, BenchmarkResponse.absolute(LOG2_15), model="average", bounds=False
    )
    n = float(fits.n_samples.sum())
    for g in range(6):
        w = np.nan_to_num(fits.akaike_weight[g])
        p = {name: fits.parameters[g, m] for m, name in enumerate(fits.models)}
        assert fits.parameter_names == (
            "e0",
            "emax",
            "ed50",
            "h",
            "e1",
            "delta",
            "b1",
            "b2",
        )

        def curve(
            x: np.ndarray, p: dict[str, np.ndarray] = p, w: np.ndarray = w
        ) -> np.ndarray:
            # e0, emax, ed50, h, e1, delta, b1, b2: DoseFinding's means.
            parts = {
                "emax": lambda v: v[0] + v[1] * x / (v[2] + x),
                "sigmoid_emax": lambda v: sigmoid(x, v[0], v[1], v[2], v[3]),
                "exponential": lambda v: v[0] + v[4] * (np.exp(x / v[5]) - 1.0),
                "quadratic": lambda v: v[0] + v[6] * x + v[7] * x * x,
            }
            total = np.zeros(np.shape(x))
            for m, name in enumerate(fits.models):
                if w[m] > 0:
                    total = total + w[m] * parts[name](p[name])
            return total

        def change(x: np.ndarray, curve: Any = curve) -> np.ndarray:
            return curve(x) - curve(np.zeros(1))[0]

        fitted = curve(fits.doses)
        within = fits.covariance_scale[g] * fits.df[g]
        q = float(np.sum(fits.n_samples * (fits.means[g] - fitted) ** 2))
        sd = math.sqrt((within + q) / n)
        assert_allclose(found.bmr_change[1, g], sd, rtol=1e-12)
        for row, size in ((0, LOG2_15), (1, sd)):
            dose = dense_crossing(change, size, 1e-4, 1500.0)
            if math.isfinite(dose) and dose <= 30.0:
                assert_allclose(found.bmd[row, g], dose, rtol=1e-9)
            else:
                assert math.isnan(found.bmd[row, g])
        # The averaged curve's scaled residual at the vehicle, sigma / sqrt(n_k).
        assert_allclose(
            found.scaled_residual_at_vehicle[g],
            (fits.means[g, 0] - fitted[0]) / (sd / math.sqrt(3.0)),
            rtol=1e-10,
        )


def test_averaged_bmds_over_dromics_curves_match_a_dense_scan() -> None:
    """Curves averaged over DRomics' eight models, bells among them: each BMD against
    a dense scan of the averaged change, from the documented means, within the
    doses."""
    rng = np.random.default_rng(20261266)
    x = np.repeat(HALF_LOG, 3)
    log_x = np.log(np.where(x > 0, x, 1.0))
    bell = np.where(x > 0, 1.6 * np.exp(-((log_x - math.log(0.5)) ** 2) / 2.0), 0.0)
    genes = [
        bell,
        -bell,
        sigmoid(x, 0.0, 1.5, 0.3, 1.5),
        sigmoid(x, 0.0, -1.2, 3.0, 2.0),
        0.04 * x,
        np.zeros(x.size),
    ]
    values = np.column_stack([6.0 + g + rng.normal(0.0, 0.25, x.size) for g in genes])
    fits = fit_dose_curves(x, values, models="dromics")
    found = benchmark_doses(
        fits, BenchmarkResponse.absolute(LOG2_15), model="average", bounds=False
    )
    turning = [fits.models.index(m) for m in ("gauss_probit", "log_gauss_probit")]
    assert np.nanmax(fits.akaike_weight[:2, turning]) > 0.1
    for g in range(len(genes)):

        def change(dose: np.ndarray, g: int = g) -> np.ndarray:
            return _averaged_change(fits, g, dose)

        dose = dense_crossing(change, LOG2_15, 1e-4, 30.0)
        if math.isfinite(dose):
            assert_allclose(found.bmd[0, g], dose, rtol=1e-9)
        else:
            assert math.isnan(found.bmd[0, g])
    assert np.isfinite(found.bmd[0, :4]).all()


def test_an_averaged_curve_is_read_within_the_doses() -> None:
    """Flat genes whose averaged curves reach the BMR only beyond the top dose,
    carried by members that keep changing there: not reached, as an averaged curve
    is read within the doses, while some best models, read up to 50 times the top
    dose, do not reach it at all."""
    rng = np.random.default_rng(20261261)
    x = np.repeat(HALF_LOG, 3)
    values = 6.0 + rng.normal(0.0, 0.25, (x.size, 40))
    fits = fit_dose_curves(x, values, models="epa")
    bmr = BenchmarkResponse.absolute(LOG2_15)
    averaged = benchmark_doses(fits, bmr, model="average", bounds=False)
    best = benchmark_doses(fits, bmr, bounds=False)
    assert "above the top dose" not in set(averaged.status.ravel())
    beyond = [
        g
        for g in np.flatnonzero(averaged.status[0] == "not reached")
        if abs(_averaged_change(fits, g, np.array([1500.0]))[0]) >= LOG2_15
    ]
    assert beyond
    for g in beyond:
        assert math.isnan(averaged.bmd[0, g]) and averaged.direction[0, g] == ""
        assert abs(_averaged_change(fits, g, np.array([30.0]))[0]) < LOG2_15
    assert np.any(best.status[0, beyond] == "not reached")


def _averaged_change(fits: DoseCurveFits, g: int, x: np.ndarray) -> np.ndarray:
    """The averaged curve's change from dose 0, from the documented means."""
    from cytepool.stats._dose_curve_models import curve_values, model_of

    weights = np.nan_to_num(fits.akaike_weight[g])
    total = np.zeros(x.size)
    for m, name in enumerate(fits.models):
        if weights[m] > 0:
            spec = model_of(fits.model_set, name)
            columns = [fits.parameter_names.index(p) for p in spec.parameters]
            values = curve_values(
                spec, fits.parameters[g, m][None, columns], np.r_[0.0, x]
            )[0]
            total += weights[m] * (values[1:] - values[0])
    return total


def test_averaged_rows_read_the_best_model_s_fit_p_value(
    emax_fits: DoseCurveFits,
) -> None:
    bmr = BenchmarkResponse.absolute(LOG2_15)
    averaged = benchmark_doses(emax_fits, bmr, model="average", bounds=False)
    best = benchmark_doses(emax_fits, bmr, bounds=False)
    assert_array_equal(averaged.fit_p_value, best.fit_p_value)
    assert set(averaged.gene_models) == {"average"}
    assert np.all(np.isnan(averaged.threshold))
    assert "curves averaged by Akaike weights" in repr(averaged)


# ---------------------------------------------------------------------------------------
# The crossing of a weighted sum of curves
# ---------------------------------------------------------------------------------------


def test_a_narrow_excursion_between_scan_doses_is_found() -> None:
    """Two steep Hill curves of opposite directions whose locations lie between two
    doses of the scan, 7.5% apart at 32 doses per decade: their sum exceeds the size
    only between those doses, so the scan finds it at the curves' locations, and
    misses it without them."""
    from cytepool.stats._benchmark_dose_search import sum_scan_doses
    from cytepool.stats.potency import _landmarks

    scan = sum_scan_doses(0.01, 30.0, HALF_LOG)
    i = int(np.searchsorted(scan, 2.0))
    a, b = scan[i - 1], scan[i]
    k1, k2 = a * (b / a) ** 0.3, a * (b / a) ** 0.55
    kinds = np.array([HILL, HILL], dtype=np.int64)
    theta = np.array([[[0.0, 1.0, k1, 200.0], [0.0, -1.0, k2, 200.0]]])
    weights = np.array([[0.5, 0.5]])
    extras = _landmarks(kinds, theta, weights, 30.0)
    size = 0.2

    def change(x: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return 0.5 * (1.0 / (1.0 + (k1 / x) ** 200) - 1.0 / (1.0 + (k2 / x) ** 200))

    assert np.all(np.abs(change(np.array([a, b]))) < size)
    expected = dense_crossing(change, size, 1e-4, 1500.0)
    assert a < expected < b
    dose, sign, how = _sum_crossings(
        kinds, theta, weights, np.array([size]), np.zeros(1), scan, extras
    )
    assert_allclose(dose[0], expected, rtol=1e-12)
    assert sign[0] == 1.0 and how[0] == 0
    blind, _, missed = _sum_crossings(
        kinds,
        theta,
        weights,
        np.array([size]),
        np.zeros(1),
        scan,
        np.full((1, 4), np.nan),
    )
    assert missed[0] == 2 and math.isnan(blind[0])


def _steep_step(kind: int, k: float, rise: float) -> tuple[list[float], Any]:
    """A steep curve of a monotone kind from 0 to ``rise``, located at k: its
    parameters and its mean, written from the model's formula."""
    if kind == LOG_LOGISTIC:
        # c + (d - c) / (1 + (x/e)^b), d at dose 0 and c at high doses.
        def mean(x: np.ndarray) -> np.ndarray:
            with np.errstate(over="ignore"):
                return rise - rise / (1.0 + (x / k) ** 200.0)

        return [200.0, rise, 0.0, k], mean
    if kind == GAUSS_PROBIT_MONOTONE:
        # d + (c - d) Phi((x - e) / b).
        width = 1e-3 * k
        return [width, rise, 0.0, k], lambda x: rise * special.ndtr((x - k) / width)

    # LOG_GAUSS_PROBIT_MONOTONE: d + (c - d) Phi((ln x - ln e) / b), d at dose 0.
    def log_mean(x: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return rise * special.ndtr(np.log(x / k) / 2e-3)

    return [2e-3, rise, 0.0, k], log_mean


def _narrow_bell(kind: int, e: float) -> tuple[list[float], Any]:
    """A bell of height 1 centred at e, narrower than a step of the scan: its
    parameters and its mean, written from the model's formula."""
    log = kind in (LOG_GAUSS_PROBIT, LOG_GAUSS_PROBIT_SYMMETRIC)
    width = 2e-3 if log else 2e-3 * e

    def mean(x: np.ndarray) -> np.ndarray:
        # f exp(-z^2 / 2) + d, with c = d for the curves that also have c.
        with np.errstate(divide="ignore"):
            z = np.log(x / e) / width if log else (x - e) / width
        return np.exp(-(z**2) / 2.0)

    if kind in (GAUSS_PROBIT, LOG_GAUSS_PROBIT):
        return [width, 0.0, 0.0, e, 1.0], mean
    return [width, 0.0, e, 1.0], mean


@pytest.mark.parametrize(
    ("kind", "shape"),
    [
        (LOG_LOGISTIC, "steps"),
        (GAUSS_PROBIT_MONOTONE, "steps"),
        (LOG_GAUSS_PROBIT_MONOTONE, "steps"),
        (GAUSS_PROBIT, "bell"),
        (GAUSS_PROBIT_SYMMETRIC, "bell"),
        (LOG_GAUSS_PROBIT, "bell"),
        (LOG_GAUSS_PROBIT_SYMMETRIC, "bell"),
    ],
)
def test_each_kind_s_location_finds_what_the_scan_steps_over(
    kind: int, shape: str
) -> None:
    """Two steep steps of opposite directions between two doses of the scan, or a
    narrow bell between two doses beyond the top dose, where it has no turn within
    the doses: the change reaches the size only between those doses, so the scan
    finds it at the curves' locations, and misses it without them."""
    from cytepool.stats._benchmark_dose_search import sum_scan_doses
    from cytepool.stats.potency import _landmarks

    scan = sum_scan_doses(0.01, 30.0, HALF_LOG)
    i = int(np.searchsorted(scan, 2.0 if shape == "steps" else 100.0))
    a, b = scan[i - 1], scan[i]
    if shape == "steps":
        (first, rise), (second, fall) = (
            _steep_step(kind, a * (b / a) ** 0.3, 1.0),
            _steep_step(kind, a * (b / a) ** 0.55, -1.0),
        )
        theta = np.array([[first, second]])
        weights = np.array([[0.5, 0.5]])

        def change(x: np.ndarray) -> np.ndarray:
            return 0.5 * (rise(x) - rise(np.zeros(1))) + 0.5 * (
                fall(x) - fall(np.zeros(1))
            )

        size = 0.2
    else:
        bell, change = _narrow_bell(kind, math.sqrt(a * b))
        theta = np.array([[bell]])
        weights = np.array([[1.0]])
        size = 0.5
    kinds = np.full(weights.shape[1], kind, dtype=np.int64)
    extras = _landmarks(kinds, theta, weights, 30.0)
    assert np.all(np.abs(change(np.array([a, b]))) < size)
    expected = dense_crossing(change, size, 1e-4, 1500.0)
    assert a < expected < b
    dose, sign, how = _sum_crossings(
        kinds, theta, weights, np.array([size]), np.zeros(1), scan, extras
    )
    assert_allclose(dose[0], expected, rtol=1e-10)
    assert sign[0] == 1.0 and how[0] == 0
    blind, _, missed = _sum_crossings(
        kinds,
        theta,
        weights,
        np.array([size]),
        np.zeros(1),
        scan,
        np.full(extras.shape, np.nan),
    )
    assert missed[0] == 2 and math.isnan(blind[0])


def test_crossings_at_a_scan_dose_and_rows_without_a_curve() -> None:
    """A line of slope 1 changes by x exactly: a size equal to a dose of the scan is
    reached there, and one equal to the range's lowest dose at that dose, both as
    crossings; a size that is not a number above 0, a row without weights and a
    curve whose change is NaN give no crossing."""
    from cytepool.stats._benchmark_dose_search import sum_scan_doses
    from cytepool.stats._dose_curve_models import LINE

    scan = sum_scan_doses(0.01, 30.0, HALF_LOG)
    kinds = np.array([LINE], dtype=np.int64)
    line = np.array([[[0.0, 1.0]]])
    no_extras = np.full((1, 2), np.nan)
    for size, expected in ((scan[40], scan[40]), (scan[0], scan[0])):
        dose, sign, how = _sum_crossings(
            kinds,
            line,
            np.ones((1, 1)),
            np.array([size]),
            np.zeros(1),
            scan,
            no_extras,
        )
        assert dose[0] == expected and sign[0] == 1.0 and how[0] == 0
    rows = 4
    dose, sign, how = _sum_crossings(
        kinds,
        np.concatenate([np.repeat(line, 3, axis=0), [[[math.nan, 1.0]]]]),
        np.array([[1.0], [1.0], [0.0], [1.0]]),
        np.array([math.nan, 0.0, 1.0, 1.0]),
        np.zeros(rows),
        scan,
        np.full((rows, 2), np.nan),
    )
    assert np.isnan(dose).all() and (sign == 0.0).all()
    assert how.tolist() == [-1, -1, -1, 2]


def test_one_curve_of_weight_one_crosses_at_its_bmd(emax_fits: DoseCurveFits) -> None:
    """A single model read as a weighted sum gives PR 11's first crossing."""
    from cytepool.stats.potency import target_doses

    bmr = BenchmarkResponse.absolute(0.6)
    best = benchmark_doses(emax_fits, bmr, bounds=False)
    rising = best.direction[0] == "up"
    found = target_doses(emax_fits, 0.6, intervals=False)
    assert rising[:6].all()
    assert_allclose(found.target_dose[0, :6], best.bmd[0, :6], rtol=1e-12)


# ---------------------------------------------------------------------------------------
# Percentiles
# ---------------------------------------------------------------------------------------


# The search's lowest dose of the ladder, a hundredth of 0.01: draws below it are 0.
FLOOR = 1e-4


def test_percentiles_match_r_type_7() -> None:
    for item in load("percentiles.json")["items"]:
        draws = np.array(item["draws"])
        draws[np.array(item["infinite"], dtype=bool)] = math.inf
        ours = _percentiles(draws, tuple(item["probs"]), FLOOR)
        assert_allclose(np.array(ours), decoded(item["quantiles"]), rtol=1e-12)


def test_percentiles_by_hand() -> None:
    draws = np.arange(1.0, 101.0)  # 1 to 100
    # type 7: x_(j) + g (x_(j+1) - x_(j)), j + g = 99 p
    assert _percentiles(draws, (0.05, 0.95), FLOOR) == pytest.approx((5.95, 95.05))
    infinite = draws.copy()
    infinite[-5:] = math.inf  # the 95th percentile reads x_(94) and x_(95)
    assert _percentiles(infinite, (0.95,), FLOOR)[0] == math.inf
    infinite[-5:] = 96.0
    infinite[-4:] = math.inf  # 4 infinite draws: x_(94) = 95 and x_(95) = 96
    assert _percentiles(infinite, (0.95,), FLOOR)[0] == pytest.approx(95.05)
    exact = np.arange(1.0, 102.0)  # 101 draws: 100 p is whole at 0.05 and 0.95
    exact[-5:] = math.inf
    assert _percentiles(exact, (0.95,), FLOOR)[0] == 96.0
    # A lower order statistic below the search's lowest dose reads 0.
    low = np.r_[np.zeros(5), np.arange(1.0, 96.0)]
    assert _percentiles(low, (0.05,), FLOOR)[0] == 0.0
    assert _percentiles(low, (0.06,), FLOOR)[0] == pytest.approx(1.94)
    # Missing draws are left out; more than half missing gives no bounds.
    missing = np.r_[np.full(50, np.nan), np.arange(1.0, 51.0)]
    assert _percentiles(missing, (0.5,), FLOOR)[0] == pytest.approx(25.5)
    assert math.isnan(_percentiles(np.r_[np.nan, missing], (0.5,), FLOOR)[0])


def test_a_percentile_between_a_zero_and_an_infinite_draw() -> None:
    """Below one half, a percentile between a draw below the search (0) and an
    unreached draw (infinity) reads 0, a deliberate difference from R's type 7, which
    gives infinity; at one half and above, infinity."""
    draws = np.r_[np.zeros(5), np.full(95, np.inf)]
    assert _percentiles(draws, (0.05, 0.95), FLOOR) == (0.0, math.inf)
    half = np.r_[np.zeros(50), np.full(50, np.inf)]
    assert _percentiles(half, (0.25, 0.5), FLOOR) == (0.0, math.inf)


def test_an_upper_end_does_not_fall_below_the_search() -> None:
    """At one half and above, draws below the search read as its lowest dose, where a
    BMD below it is given: 97 of 100 draws below the search give a 95th percentile at
    the floor, not 0, and one interpolated from the floor to the next draw; below one
    half they read 0."""
    draws = np.r_[np.zeros(97), [0.5, 1.0, 2.0]]
    assert _percentiles(draws, (0.05, 0.95), FLOOR) == (0.0, FLOOR)
    mixed = np.r_[np.zeros(95), [0.5, 1.0, 2.0, 3.0, 4.0]]
    # The 95th percentile: x_(94) + 0.05 (x_(95) - x_(94)), x_(94) the floor.
    upper = _percentiles(mixed, (0.95,), FLOOR)[0]
    assert upper == pytest.approx(FLOOR + 0.05 * (0.5 - FLOOR), rel=1e-12)


# ---------------------------------------------------------------------------------------
# The resamples
# ---------------------------------------------------------------------------------------


def plug_in_fits(df: float, covariance: np.ndarray, means: np.ndarray) -> DoseCurveFits:
    n_groups = covariance.shape[0]
    data = _CurveData(
        "weighted",
        HALF_LOG[:n_groups],
        np.full(n_groups, 3.0),
        means[None, :],
        covariance[None],
        np.array([0.04]),
        np.array([df]),
        None,
    )
    return _fit_means(data, "dosefinding")


def test_resamples_follow_their_distribution() -> None:
    """Over 20,000 resamples: the means average ybar and their covariance is s^2 C,
    with C's correlations; s^2* has mean s^2 and variance 2 s^4 / df."""
    k = 6
    correlation = 0.3 ** np.abs(np.subtract.outer(np.arange(k), np.arange(k)))
    covariance = correlation * np.outer(
        np.linspace(0.3, 0.6, k), np.linspace(0.3, 0.6, k)
    )
    means = 6.0 + np.linspace(0.0, 1.0, k)
    fits = plug_in_fits(12.0, covariance, means)
    n = 20_000
    drawn, within, s2 = _resampled_means(fits, 0, n, 7)
    assert within is None
    target = 0.04 * covariance
    se = np.sqrt(np.diag(target) / n)
    assert np.all(np.abs(drawn.mean(axis=0) - means) < 4.0 * se)
    observed = np.cov(drawn, rowvar=False)
    # The SE of a sample covariance: sqrt((S_ii S_jj + S_ij^2) / n).
    se_cov = np.sqrt((np.outer(np.diag(target), np.diag(target)) + target**2) / n)
    assert np.all(np.abs(observed - target) < 4.0 * se_cov)
    assert abs(s2.mean() - 0.04) < 4.0 * math.sqrt(2.0 * 0.04**2 / 12.0 / n)
    assert abs(s2.var() - 2.0 * 0.04**2 / 12.0) < 0.05 * 2.0 * 0.04**2 / 12.0
    # At infinite df, s^2 is held.
    _, _, held = _resampled_means(plug_in_fits(math.inf, covariance, means), 0, 50, 7)
    assert_array_equal(held, np.full(50, 0.04))


def test_constant_variance_resamples_draw_each_group_s_sum_of_squares() -> None:
    """Under constant variance: each group's within-group sum of squares is s^2
    chi-square(n_k - 1), 0 for a group of one sample, and s^2* is their pooled
    variance."""
    x = np.r_[np.repeat(HALF_LOG[:5], 3), 30.0]  # the top dose has one sample
    rng = np.random.default_rng(3)
    values = (6.0 + 0.1 * x + rng.normal(0.0, 0.2, x.size))[:, None]
    fits = fit_dose_curves(x, values, models="dosefinding")
    s2, df = float(fits.covariance_scale[0]), float(fits.df[0])
    n = 20_000
    means, within, pooled = _resampled_means(fits, 0, n, 11)
    assert within is not None
    assert_array_equal(within[:, -1], 0.0)
    spare = fits.n_samples[:-1] - 1.0
    assert np.all(
        np.abs(within[:, :-1].mean(axis=0) - s2 * spare)
        < 4.0 * s2 * np.sqrt(2.0 * spare / n)
    )
    assert_allclose(pooled, within.sum(axis=1) / df, rtol=1e-14)
    # The variance of s^2 chi-square(v) is 2 s^4 v, and a sample variance of n
    # draws of it has an SE of s^4 sqrt((8 v^2 + 48 v) / n), from the chi-square's
    # fourth central moment, 12 v (v + 4).
    assert np.all(
        np.abs(within[:, :-1].var(axis=0) - 2.0 * s2**2 * spare)
        < 4.0 * s2**2 * np.sqrt((8.0 * spare**2 + 48.0 * spare) / n)
    )
    se = np.sqrt(s2 / fits.n_samples / n)
    assert np.all(np.abs(means.mean(axis=0) - fits.means[0]) < 4.0 * se)
    assert np.all(
        np.abs(means.var(axis=0) - s2 / fits.n_samples)
        < 4.0 * np.sqrt(2.0 / n) * s2 / fits.n_samples
    )


def test_a_gene_s_resamples_depend_on_its_row_and_the_seed(
    emax_fits: DoseCurveFits,
) -> None:
    first = _resampled_means(emax_fits, 2, 30, 5)[0]
    again = _resampled_means(emax_fits, 2, 30, 5)[0]
    other_seed = _resampled_means(emax_fits, 2, 30, 6)[0]
    assert_array_equal(first, again)
    assert not np.array_equal(first, other_seed)
    # The first resamples of a larger number are the same draws.
    assert_array_equal(_resampled_means(emax_fits, 2, 60, 5)[0][:30], first)

    # The standard normals behind rows 2 and 3, whitened by each row's own factor,
    # differ under one seed: each row draws from its own stream.
    def normals(g: int) -> np.ndarray:
        drawn = _resampled_means(emax_fits, g, 30, 5)[0]
        factor = np.linalg.cholesky(
            emax_fits.covariance_scale[g] * emax_fits.covariance[g]
        )
        return np.linalg.solve(factor, (drawn - emax_fits.means[g]).T).T

    assert not np.allclose(normals(2), normals(3))


# ---------------------------------------------------------------------------------------
# Bootstrap bounds
# ---------------------------------------------------------------------------------------


def read_by(draws: np.ndarray, p: float) -> np.ndarray:
    """The draws that R's type 7 reads for the percentile p, missing ones left out:
    x_(j), and x_(j+1) where g > 0, j + g = (n - 1) p."""
    kept = np.sort(draws[~np.isnan(draws)])
    h = (kept.size - 1) * p
    j = int(math.floor(h))
    return kept[j : j + 2] if h > j else kept[j : j + 1]


def test_resamples_are_read_as_r_reads_them() -> None:
    """Each resample's crossing on the curve of CytePool's resample fits, against R's
    reading of the same fits, which recomputes each resample's AICc from its means and
    variance, averages by MuMIn's weights or takes the lowest AICc, and scans: draws
    not reached, below the search or without a curve identical, the rest within 1e-8.
    The bounds and intervals equal R's type-7 percentiles of R's draws, but where a
    draw below the search enters them: a lower end then reads 0 where R interpolates,
    and an upper end the search's lowest dose, where R reads 0, so that the upper end
    does not fall below a BMD given there."""
    kinds: set[str] = set()
    for record in load("resamples.json")["cases"]:
        fits = fixture_fits(record)
        model, n, seed = record["model"], record["n"], record["seed"]
        curves = _GeneResampleCurves.of(fits, 0, model, n, seed)
        reading = record["reading"]
        if "change" in reading:
            change = reading["change"]
            ours = curves.doses(np.full(n, abs(change)), math.copysign(1.0, change))
            found = target_doses(fits, change, model=model, n_resamples=n, rng=seed)
            ends = [found.target_dose_lower[0, 0], found.target_dose_upper[0, 0]]
            estimate = found.target_dose[0, 0]
        else:
            bmr = BenchmarkResponse(**reading)
            found = benchmark_doses(
                fits,
                bmr,
                model=model,
                bounds=True if model == "average" else "bootstrap",
                n_resamples=n,
                rng=seed,
            )
            s = 1.0 if found.direction[0, 0] == "up" else -1.0
            ours = curves.doses(curves.sizes(bmr), s)
            ends = [found.bmdl[0, 0], found.bmdu[0, 0]]
            estimate = found.bmd[0, 0]
        theirs = decoded(record["draws"])
        open_draws = ~np.isfinite(theirs) | (theirs == 0.0)
        assert_array_equal(ours[open_draws], theirs[open_draws])
        assert_allclose(ours[~open_draws], theirs[~open_draws], rtol=1e-8)
        for v in theirs[open_draws]:
            kinds.add("infinite" if np.isinf(v) else "missing" if np.isnan(v) else "0")
        for p, end, r_end in zip(
            record["probs"], ends, decoded(record["percentiles"]), strict=True
        ):
            read = read_by(theirs, p)
            if p < 0.5 and read[0] == 0.0 and read[-1] != 0.0:
                assert end == 0.0 and r_end > 0.0
            elif p >= 0.5 and np.any(read == 0.0):
                assert r_end == 0.0 and end >= estimate > 0.0
            else:
                assert_allclose(end, r_end, rtol=1e-8)
    assert kinds == {"infinite", "missing", "0"}


def test_bootstrap_bounds_of_the_sigmoid_emax_model_match_bfitmod() -> None:
    """A fall and a rise under weighted variance and a rise under constant variance."""
    seen = set()
    for record in load("bootstrap.json")["cases"]:
        fits = fixture_fits(record)
        item = next(b for b in record["bootstrap"] if b["model"] == "sigmoid_emax")
        draws = np.array(item["draws"], dtype=float)
        draws[draws == -1.0] = math.inf
        found = _benchmark_doses(
            fits,
            BenchmarkResponse.absolute(abs(item["change"])),
            "sigmoid_emax",
            "bootstrap",
            item["n"],
            item["seed"],
            None,
            None,
        )
        assert found.direction[0, 0] == ("up" if item["change"] > 0 else "down")
        se = math.sqrt(0.05 * 0.95 * 2.0 / item["n"])
        assert abs(np.mean(draws < found.bmdl[0, 0]) - 0.05) < 4.0 * se
        assert abs(np.mean(draws > found.bmdu[0, 0]) - 0.05) < 4.0 * se
        seen.add((record["variance"], found.direction[0, 0]))
    assert seen == {("weighted", "down"), ("weighted", "up"), ("constant", "up")}


def test_unreached_resamples_count_as_infinity(emax_fits: DoseCurveFits) -> None:
    """A change that the averaged curve reaches just below the top dose: many
    resamples reach it only beyond, and count as infinity, so the BMDU is infinite and
    the BMDL a dose."""
    g = 3  # ED50 of 3: the curve still rises at the top dose
    change = float(_averaged_change(emax_fits, g, np.array([25.0]))[0])
    found = benchmark_doses(
        emax_fits,
        BenchmarkResponse.absolute(abs(change)),
        model="average",
        n_resamples=200,
        rng=4,
    )
    assert 10.0 < found.bmd[0, g] <= 30.0
    assert found.bmdu[0, g] == math.inf
    assert 0.0 < found.bmdl[0, g] < found.bmd[0, g]


def test_bootstrap_bounds_are_reproducible(emax_fits: DoseCurveFits) -> None:
    bmr = BenchmarkResponse.absolute(LOG2_15)
    found = benchmark_doses(emax_fits, bmr, model="average", n_resamples=60, rng=9)
    assert found.seed == 9 and found.n_resamples == 60 and found.bounded.all()
    again = benchmark_doses(
        emax_fits, bmr, model="average", n_resamples=60, rng=9, n_threads=1
    )
    assert_array_equal(found.bmdl, again.bmdl)
    assert_array_equal(found.bmdu, again.bmdu)
    # A gene bounded alone has the bounds it has among the others.
    alone = _benchmark_doses(
        emax_fits, bmr, "average", True, 60, 9, np.array([4]), None
    )
    assert_array_equal(alone.bmdl[:, 4], found.bmdl[:, 4])
    assert alone.bounded.tolist() == [g == 4 for g in range(8)]
    assert np.all(np.isnan(alone.bmdl[:, alone.bounded == False]))  # noqa: E712
    # A generator gives its seed back.
    drawn = benchmark_doses(
        emax_fits, bmr, model="average", n_resamples=60, rng=np.random.default_rng(1)
    )
    replay = benchmark_doses(
        emax_fits, bmr, model="average", n_resamples=60, rng=drawn.seed
    )
    assert_array_equal(drawn.bmdl, replay.bmdl)


def test_best_models_chosen_again_in_each_resample(emax_fits: DoseCurveFits) -> None:
    bmr = BenchmarkResponse.absolute(LOG2_15)
    profile = benchmark_doses(emax_fits, bmr)
    boot = benchmark_doses(emax_fits, bmr, bounds="bootstrap", n_resamples=80, rng=2)
    assert_array_equal(boot.bmd, profile.bmd)
    assert boot.n_resamples == 80 and profile.n_resamples == 0
    assert np.all(np.isnan(boot.threshold))
    named = benchmark_doses(
        emax_fits, bmr, model="emax", bounds="bootstrap", n_resamples=80, rng=2
    )
    assert not np.array_equal(named.bmdl, boot.bmdl)
    assert "bootstrap bounds from 80 resamples" in repr(boot)


def test_a_pickled_result_reads_back(emax_fits: DoseCurveFits) -> None:
    found = benchmark_doses(
        emax_fits,
        BenchmarkResponse.absolute(LOG2_15),
        model="average",
        n_resamples=20,
        rng=1,
    )
    back = pickle.loads(pickle.dumps(found))
    assert back.seed == 1 and back.n_resamples == 20
    assert_array_equal(back.bmdl, found.bmdl)
    assert not back.bounded.flags.writeable


def test_arguments_are_refused(emax_fits: DoseCurveFits) -> None:
    bmr = BenchmarkResponse.absolute(LOG2_15)
    with pytest.raises(ValueError, match="'bootstrap'"):
        benchmark_doses(emax_fits, bmr, bounds="profile")
    with pytest.raises(TypeError, match="bounds"):
        benchmark_doses(emax_fits, bmr, bounds=1)
    with pytest.raises(ValueError, match="n_resamples sets the resamples"):
        benchmark_doses(emax_fits, bmr, n_resamples=10)
    with pytest.raises(ValueError, match="rng sets the resamples"):
        benchmark_doses(emax_fits, bmr, rng=1)
    # The advice follows the cause: profile bounds by default, or no bounds asked.
    with pytest.raises(ValueError, match="profile-likelihood bounds by default"):
        benchmark_doses(emax_fits, bmr, n_resamples=10)
    with pytest.raises(
        ValueError, match="bounds=False computes no bounds, so pass bounds=True;"
    ):
        benchmark_doses(emax_fits, bmr, model="average", bounds=False, n_resamples=10)
    with pytest.raises(
        ValueError, match="bounds=False computes no bounds, so pass bounds='bootstrap'"
    ):
        benchmark_doses(emax_fits, bmr, bounds=False, rng=1)
    with pytest.raises(ValueError, match="did you mean 'average'"):
        benchmark_doses(emax_fits, bmr, model="averaged")
    with pytest.raises(ValueError, match="n_resamples"):
        benchmark_doses(emax_fits, bmr, model="average", n_resamples=0)
    with pytest.raises(ValueError, match="negative"):
        benchmark_doses(emax_fits, bmr, model="average", rng=-1)
    x = np.repeat(HALF_LOG, 3)
    ll4 = fit_dose_curves(
        x, np.random.default_rng(1).normal(6, 0.2, (x.size, 1)), models="ll4"
    )
    with pytest.raises(ValueError, match="holds one"):
        benchmark_doses(ll4, bmr, model="average")
    bmdexpress = fit_dose_curves(
        x, np.random.default_rng(1).normal(6, 0.2, (x.size, 1)), models="bmdexpress"
    )
    with pytest.raises(ValueError, match="leave bounds at True"):
        benchmark_doses(bmdexpress, bmr, model="ntp_2018", bounds="bootstrap")
    no_replicates = fit_dose_curves(
        HALF_LOG, np.random.default_rng(1).normal(6, 0.2, (9, 1)), models="epa"
    )
    with pytest.raises(ValueError, match="replicates"):
        benchmark_doses(no_replicates, bmr, model="average")
    # Averaged BMDs without bounds need no replicates.
    found = benchmark_doses(no_replicates, bmr, model="average", bounds=False)
    assert not found.bounds and not found.bounded.any()


def test_flags_and_acceptance_read_each_gene_s_bounds(emax_fits: DoseCurveFits) -> None:
    bmr = BenchmarkResponse.absolute(LOG2_15)
    some = _benchmark_doses(
        emax_fits, bmr, "average", True, 30, 3, np.array([0, 1]), None
    )
    table = some.table(flags="ntp_2018")
    texts = table["flags_ntp_2018"].tolist()[:8]
    # Unbounded genes are not flagged for bounds they were not asked to have.
    for g in range(2, 6):
        assert "BMDL or BMDU not computed" not in texts[g]
    accepted = some.accepted("ntp_2018")
    assert not accepted[:, 2:].any()
    none = dataclasses.replace(some, bounded=np.zeros(8, dtype=bool))
    with pytest.raises(ValueError, match="have none"):
        none.accepted("ntp_2018")


# ---------------------------------------------------------------------------------------
# How each resample is read
# ---------------------------------------------------------------------------------------


def test_best_is_chosen_again_in_each_resample(emax_fits: DoseCurveFits) -> None:
    """Gene 2's best model is emax, and more than a tenth of its resamples choose
    another: the best model's bootstrap bounds then differ from emax's refitted alone
    on the same resamples."""
    from cytepool.stats.dose_curves import _refit_resamples

    bmr = BenchmarkResponse.absolute(LOG2_15)
    g = 2
    assert emax_fits.models[emax_fits.best[g]] == "emax"
    chosen = _refit_resamples(emax_fits, g, 80, 2).best
    assert np.mean(chosen != emax_fits.best[g]) > 0.1
    best = benchmark_doses(emax_fits, bmr, bounds="bootstrap", n_resamples=80, rng=2)
    named = benchmark_doses(
        emax_fits, bmr, model="emax", bounds="bootstrap", n_resamples=80, rng=2
    )
    assert best.bmdl[0, g] != named.bmdl[0, g]


def test_bootstrap_bmd_bounds_read_the_bmd_s_direction() -> None:
    """A J-shaped gene, a dip then a rise: its averaged BMD is up, near 21; resamples
    whose dip passes the BMR first are still read where they rise past it, so the
    BMDL lies beyond the dip, which returns to the vehicle's level at 16."""
    x = np.repeat(np.array([0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 22.0, 30.0]), 3)
    rng = np.random.default_rng(7)
    values = (6.0 - 0.12 * x + 0.0075 * x * x + rng.normal(0.0, 0.2, x.size))[:, None]
    fits = fit_dose_curves(x, values, models="dosefinding")
    found = benchmark_doses(
        fits,
        BenchmarkResponse.absolute(LOG2_15),
        model="average",
        n_resamples=200,
        rng=3,
    )
    assert found.direction[0, 0] == "up" and 16.0 < found.bmd[0, 0] < 30.0
    assert 16.0 < found.bmdl[0, 0] < found.bmd[0, 0]


def test_the_scan_adds_each_curve_s_turn() -> None:
    """A narrow Gauss-probit bump on a fall, c - d = -f, between two doses of the
    scan: its peak, at its turn z* = -0.40, reaches 0.578, its centre 0.5, so a rise
    of 0.55 is reached only near the turn, which the scan finds there."""
    from cytepool.stats._benchmark_dose_search import sum_scan_doses

    scan = sum_scan_doses(0.01, 30.0, HALF_LOG)
    i = int(np.searchsorted(scan, 2.0))
    a, b = scan[i - 1], scan[i]
    e = math.sqrt(a * b)
    width = 2e-4 * e
    theta = np.array([[[width, -1.0, 0.0, e, 1.0]]])  # b, c, d, e, f
    kinds = np.array([GAUSS_PROBIT], dtype=np.int64)
    weights = np.array([[1.0]])

    def change(x: np.ndarray) -> np.ndarray:
        z, z0 = (x - e) / width, -e / width
        return (np.exp(-(z**2) / 2) - special.ndtr(z)) - (
            math.exp(-(z0**2) / 2) - special.ndtr(z0)
        )

    xs = np.linspace(a, b, 2_000_001)
    expected = xs[np.flatnonzero(change(xs) >= 0.55)[0]]
    extras = _landmarks(kinds, theta, weights, 30.0)
    dose, sign, how = _sum_crossings(
        kinds, theta, weights, np.array([0.55]), np.ones(1), scan, extras
    )
    assert how[0] == 0 and sign[0] == 1.0
    assert_allclose(dose[0], expected, rtol=1e-7)


def test_bootstrap_bounds_are_nan_where_the_bmd_is_not_given(
    emax_fits: DoseCurveFits,
) -> None:
    bmr = BenchmarkResponse.absolute(LOG2_15)
    found = benchmark_doses(emax_fits, bmr, model="average", n_resamples=40, rng=9)
    missing = ~np.isfinite(found.bmd)
    assert (missing & found.bounded[None, :]).any()
    assert np.isnan(found.bmdl[missing]).all() and np.isnan(found.bmdu[missing]).all()
    assert np.isfinite(found.bmdl[~missing]).any()


def test_resamples_below_the_search_read_as_zero() -> None:
    """An Emax rise of 2 whose ED50 sits at its lowest bound, a hundredth of the lowest
    dose: the change at that dose is already 1, above the BMR, so most resamples cross
    below the search; the BMDL reads 0, and the BMDU does not fall below the BMD,
    given at the search's lowest dose."""
    x = np.repeat(HALF_LOG, 3)
    rng = np.random.default_rng(4)
    values = (6.0 + 2.0 * x / (1e-5 + x) + rng.normal(0.0, 0.1, x.size))[:, None]
    fits = fit_dose_curves(x, values, models="dosefinding")
    found = benchmark_doses(
        fits,
        BenchmarkResponse.absolute(LOG2_15),
        model="emax",
        bounds="bootstrap",
        n_resamples=100,
        rng=1,
    )
    assert found.status[0, 0] == "below a hundredth of the lowest dose"
    assert found.bmd[0, 0] == FLOOR
    assert found.bmdl[0, 0] == 0.0 and found.bmdu[0, 0] >= FLOOR


def test_one_model_s_intervals_read_resamples_beyond_the_top_dose() -> None:
    """An exponential rise reaching 12 at 37, beyond the top dose of 30: one model's
    resamples are read up to 50 times the top dose, as its target dose is, so the
    interval's upper end is a dose, not infinity."""
    rng = np.random.default_rng(20261262)
    x = np.repeat(HALF_LOG, 3)
    values = (6.0 + 0.3 * (np.exp(x / 10.0) - 1.0) + rng.normal(0.0, 0.2, x.size))[
        :, None
    ]
    fits = fit_dose_curves(x, values, models="dosefinding")
    found = target_doses(fits, 12.0, model="exponential", n_resamples=100, rng=1)
    assert found.status[0, 0] == "above the top dose"
    assert 30.0 < found.target_dose_upper[0, 0] < 1500.0


def test_replicates_equal_but_for_rounding_have_no_bounds() -> None:
    """A straight line whose replicates differ by a unit in the last place: its
    variance, about 1e-31, is rounding, so neither the profile nor the bootstrap
    bounds it, and its target doses get no interval, as for replicates that agree
    exactly."""
    x = np.repeat(HALF_LOG, 3)
    exact = 6.0 + 0.05 * x
    values = (exact + np.tile([0.0, 1.0, 0.0], 9) * np.spacing(exact))[:, None]
    fits = fit_dose_curves(x, values, models="dosefinding")
    assert 0.0 < fits.covariance_scale[0] < 1e-28
    bmr = BenchmarkResponse.absolute(0.4)
    for found in (
        benchmark_doses(fits, bmr, model="quadratic"),
        benchmark_doses(
            fits, bmr, model="quadratic", bounds="bootstrap", n_resamples=20, rng=1
        ),
        benchmark_doses(fits, bmr, model="average", n_resamples=20, rng=1),
    ):
        assert_allclose(found.bmd[0, 0], 8.0, rtol=1e-6)
        assert math.isnan(found.bmdl[0, 0]) and math.isnan(found.bmdu[0, 0])
    td = target_doses(fits, 0.4, model="average", n_resamples=20, rng=1)
    assert_allclose(td.target_dose[0, 0], 8.0, rtol=1e-6)
    assert math.isnan(td.target_dose_lower[0, 0])
    assert math.isnan(td.target_dose_upper[0, 0])
