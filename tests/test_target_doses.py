"""Target doses and their bootstrap intervals: target_doses and TargetDoses.

References in ``tests/data/model_averaging/`` come from ``validation/model_averaging.py``:
DoseFinding's ``TD`` of ``Mods(..., fullMod = TRUE)`` given CytePool's parameters, and
``bFitMod(type = "bootstrap")`` with ``TD()`` of every draw. The other tests check
closed forms of each model's target dose written here, the statuses at their edges,
the agreement with benchmark doses, and invariants of seeds, threads, rows and
refusals.
"""

import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from cytepool import BenchmarkResponse
from cytepool.stats.dose_curves import (
    DoseCurveFits,
    _CurveData,
    _fit_means,
    fit_dose_curves,
)
from cytepool.stats.potency import (
    TargetDoses,
    _target_doses,
    benchmark_doses,
    target_doses,
)

DATA = Path(__file__).parent / "data" / "model_averaging"
HALF_LOG = np.array([0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])


def load(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((DATA / name).read_text())
    return found


def fixture_fits(record: dict[str, Any]) -> DoseCurveFits:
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


@pytest.fixture(scope="module")
def fits() -> DoseCurveFits:
    """Rises and falls of each DoseFinding model at the half-log ladder x 3, SD 0.2."""
    rng = np.random.default_rng(20261262)
    x = np.repeat(HALF_LOG, 3)
    curves = [
        6.0 + 1.5 * x / (0.5 + x),
        6.0 - 1.2 * x**1.5 / (2.0**1.5 + x**1.5),
        6.0 + 0.3 * (np.exp(x / 10.0) - 1.0),
        6.0 + 0.2 * x - 0.006 * x * x,
        np.full(x.size, 6.0),
    ]
    values = np.column_stack([c + rng.normal(0.0, 0.2, x.size) for c in curves])
    return fit_dose_curves(x, values, models="dosefinding")


def parameter(fits: DoseCurveFits, g: int, model: str, name: str) -> float:
    return float(
        fits.parameters[g, fits.models.index(model), fits.parameter_names.index(name)]
    )


# ---------------------------------------------------------------------------------------
# Target doses of one model, against closed forms and DoseFinding
# ---------------------------------------------------------------------------------------


def closed_form(fits: DoseCurveFits, g: int, model: str, change: float) -> float:
    """Each model's target dose from its parameters, written from its mean: the lowest
    dose whose change from dose 0 reaches ``change`` in its direction, NaN where none."""
    p = {k: parameter(fits, g, model, k) for k in fits.parameter_names}
    if model == "emax":
        # emax x / (ed50 + x) = change
        rho = change / p["emax"]
        return rho * p["ed50"] / (1.0 - rho) if 0.0 < rho < 1.0 else math.nan
    if model == "sigmoid_emax":
        rho = change / p["emax"]
        return (
            p["ed50"] * (rho / (1.0 - rho)) ** (1.0 / p["h"])
            if 0.0 < rho < 1.0
            else math.nan
        )
    if model == "exponential":
        # e1 (exp(x / delta) - 1) = change
        ratio = change / p["e1"]
        return p["delta"] * math.log1p(ratio) if ratio > 0.0 else math.nan
    # b1 x + b2 x^2 = change: the lowest positive root, s (b1 x + b2 x^2) reaching |change|.
    b1, b2 = p["b1"], p["b2"]
    roots = np.roots([b2, b1, -change])
    real = [r.real for r in roots if abs(r.imag) < 1e-12 and r.real > 0.0]
    return min(real) if real else math.nan


@pytest.mark.parametrize("model", ["emax", "sigmoid_emax", "exponential", "quadratic"])
def test_target_doses_of_each_model_match_their_closed_forms(
    fits: DoseCurveFits, model: str
) -> None:
    changes = [0.3, 0.8, -0.3, -0.8]
    found = target_doses(fits, changes, model=model, intervals=False)
    for i, change in enumerate(changes):
        for g in range(fits.means.shape[0]):
            expected = closed_form(fits, g, model, change)
            ours = found.target_dose[i, g]
            if math.isfinite(expected) and 1e-4 <= expected <= 1500.0:
                assert_allclose(ours, expected, rtol=1e-10)
            elif math.isfinite(expected) and expected < 1e-4:
                assert ours == 0.01 / 100.0
                assert found.status[i, g] == "below a hundredth of the lowest dose"
            else:
                assert math.isnan(ours) and found.status[i, g] == "not reached"


@pytest.mark.parametrize(
    "case",
    range(len(load("target_doses.json")["cases"])),
)
def test_target_doses_match_dosefinding_td(case: int) -> None:
    record = load("target_doses.json")["cases"][case]
    fits = fixture_fits(record)
    changes = record["changes"]
    top, lowest = float(fits.doses[-1]), float(fits.doses[fits.doses > 0][0])
    by_model: dict[str, TargetDoses] = {}
    for item in record["td"]:
        model = item["model"]
        if model not in by_model:
            by_model[model] = target_doses(fits, changes, model=model, intervals=False)
        found = by_model[model]
        for i, theirs in enumerate(item["td"]):
            ours, status = (
                found.target_dose[i, item["gene"]],
                found.status[i, item["gene"]],
            )
            if theirs is None or theirs > 50.0 * top:
                assert math.isnan(ours) and status == "not reached"
            elif theirs < lowest / 100.0:
                assert status == "below a hundredth of the lowest dose"
            else:
                assert_allclose(ours, theirs, rtol=1e-10)


def test_a_target_dose_is_the_bmd_of_its_change(fits: DoseCurveFits) -> None:
    """For a monotone curve, the target dose of a change +R in the curve's direction is
    PR 11's BMD at an absolute BMR of R."""
    for model in ("emax", "sigmoid_emax"):
        found = benchmark_doses(
            fits, BenchmarkResponse.absolute(0.4), model=model, bounds=False
        )
        for g, sign in ((0, 1.0), (1, -1.0)):
            assert found.direction[0, g] == ("up" if sign > 0 else "down")
            td = target_doses(fits, sign * 0.4, model=model, intervals=False)
            assert_allclose(td.target_dose[0, g], found.bmd[0, g], rtol=1e-12)


def test_statuses_at_their_edges() -> None:
    """An Emax curve's target dose x = change ED50 / (emax - change) placed 1% on each
    side of each edge: a hundredth of the lowest dose, the lowest dose, the top dose
    and 50 times it."""
    x = np.repeat(HALF_LOG, 3)
    curve = 6.0 + 2.0 * x / (1.0 + x)
    fits = fit_dose_curves(
        x, (curve + np.tile([-0.1, 0.0, 0.1], 9))[:, None], models="dosefinding"
    )
    emax, ed50 = parameter(fits, 0, "emax", "emax"), parameter(fits, 0, "emax", "ed50")

    def change_at(dose: float) -> float:
        return emax * dose / (ed50 + dose)

    edges = (0.01 / 100.0, 0.01, 30.0, 1500.0)
    targets = [edge * side for edge in edges for side in (0.99, 1.01)]
    found = target_doses(
        fits, [change_at(d) for d in targets], model="emax", intervals=False
    )
    assert found.status[:, 0].tolist() == [
        "below a hundredth of the lowest dose",
        "below the lowest dose",
        "below the lowest dose",
        "within the doses",
        "within the doses",
        "above the top dose",
        "above the top dose",
        "not reached",
    ]
    assert found.target_dose[0, 0] == 0.01 / 100.0
    assert_allclose(found.target_dose[1:7, 0], targets[1:7], rtol=1e-10)
    assert math.isnan(found.target_dose[7, 0])
    # Beyond the change the curve can reach, and the other way, it is not reached.
    beyond = target_doses(fits, [emax * 1.01, -0.5], model="emax", intervals=False)
    assert beyond.status[:, 0].tolist() == ["not reached", "not reached"]


def averaged_change(fits: DoseCurveFits, g: int, dose: float) -> float:
    """The averaged curve's change from dose 0 at a dose, from the documented means of
    the reported parameters and the Akaike weights."""
    from cytepool.stats._dose_curve_models import curve_values, model_of

    weights = np.nan_to_num(fits.akaike_weight[g])
    total = 0.0
    for m, name in enumerate(fits.models):
        if weights[m] > 0:
            spec = model_of(fits.model_set, name)
            columns = [fits.parameter_names.index(p) for p in spec.parameters]
            values = curve_values(
                spec, fits.parameters[g, m][None, columns], np.array([0.0, dose])
            )[0]
            total += weights[m] * (values[1] - values[0])
    return total


def test_averaged_curves_are_read_within_the_doses(fits: DoseCurveFits) -> None:
    """An averaged curve that has not reached the change by the top dose has not
    reached it, where one model is read beyond; a change met exactly at the top dose
    is within the doses, and a change a little larger is not reached."""
    exponential = target_doses(fits, 0.4, model="exponential", intervals=False)
    averaged = target_doses(fits, 0.4, model="average", intervals=False)
    g = 2  # the exponential rise, 0.3 (exp(x / 10) - 1), reaches 0.4 at 8.5
    assert exponential.status[0, g] == "within the doses"
    # 0.3 (exp(x / 10) - 1) reaches 12 at 37, beyond the top dose of 30.
    far = target_doses(fits, 12.0, model="average", intervals=False)
    assert far.status[0, g] == "not reached" and math.isnan(far.target_dose[0, g])
    assert averaged.gene_models[g] == "average"
    one = target_doses(fits, 12.0, model="exponential", intervals=False)
    assert one.status[0, g] == "above the top dose" and one.target_dose[0, g] > 30.0
    at_top = averaged_change(fits, g, 30.0)
    edge = target_doses(
        fits, [at_top, at_top * (1.0 + 1e-6)], model="average", intervals=False
    )
    assert edge.status[:, g].tolist() == ["within the doses", "not reached"]
    assert_allclose(edge.target_dose[0, g], 30.0, rtol=1e-9)


# ---------------------------------------------------------------------------------------
# Intervals
# ---------------------------------------------------------------------------------------


def test_intervals_match_bfitmod() -> None:
    """A fall and a rise under weighted variance and a rise under constant variance,
    each of the Emax and sigmoid Emax models."""
    signs = set()
    for record in load("bootstrap.json")["cases"]:
        fits = fixture_fits(record)
        for item in record["bootstrap"]:
            draws = np.array(item["draws"], dtype=float)
            draws[draws == -1.0] = math.inf
            found = target_doses(
                fits,
                item["change"],
                model=item["model"],
                n_resamples=item["n"],
                rng=item["seed"],
            )
            se = math.sqrt(0.025 * 0.975 * 2.0 / item["n"])
            lower, upper = found.target_dose_lower[0, 0], found.target_dose_upper[0, 0]
            assert math.isfinite(lower) and math.isfinite(upper)
            assert abs(np.mean(draws < lower) - 0.025) < 4.0 * se
            assert abs(np.mean(draws > upper) - 0.025) < 4.0 * se
            signs.add((record["variance"], item["change"] > 0))
    assert signs == {("weighted", False), ("weighted", True), ("constant", True)}


def test_intervals_hold_the_target_dose_and_follow_the_direction(
    fits: DoseCurveFits,
) -> None:
    found = target_doses(fits, [0.5, -0.5], model="average", n_resamples=100, rng=3)
    rise = found.target_dose[0, 0]
    assert found.target_dose_lower[0, 0] < rise < found.target_dose_upper[0, 0]
    fall = found.target_dose[1, 1]
    assert found.target_dose_lower[1, 1] < fall < found.target_dose_upper[1, 1]
    # A rise never falls: no resample reaches -0.5 within the doses.
    assert found.target_dose_lower[1, 0] == math.inf
    assert found.intervals and found.n_resamples == 100 and found.seed == 3


def test_a_target_dose_not_reached_can_have_a_lower_end() -> None:
    """An Emax curve whose fitted plateau lies just below the change: the target dose
    is not reached, while resamples of a higher plateau reach it."""
    x = np.repeat(HALF_LOG, 3)
    rng = np.random.default_rng(5)
    values = (6.0 + 1.0 * x / (0.3 + x) + rng.normal(0.0, 0.2, x.size))[:, None]
    fits = fit_dose_curves(x, values, models="dosefinding")
    plateau = parameter(fits, 0, "emax", "emax")
    found = target_doses(fits, plateau * 1.02, model="emax", n_resamples=200, rng=1)
    assert found.status[0, 0] == "not reached"
    assert math.isfinite(found.target_dose_lower[0, 0])
    assert found.target_dose_upper[0, 0] == math.inf


def test_a_gene_without_spread_has_no_interval() -> None:
    """Replicates that agree within each dose group leave no variance to resample the
    means with: the target dose is read, its interval is not, and the other genes'
    intervals are those they get alone. The means are sums of powers of 2, so that
    the replicates' sum of squares about them is 0 exactly."""
    rng = np.random.default_rng(20261264)
    x = np.repeat(HALF_LOG, 3)
    rise = [0.0, 0.0625, 0.125, 0.25, 0.5, 0.875, 1.25, 1.375, 1.5]
    agreeing = np.repeat(6.0 + np.array(rise), 3)
    noisy = 6.0 + 1.5 * x / (0.5 + x) + rng.normal(0.0, 0.2, x.size)
    fits = fit_dose_curves(x, np.column_stack([agreeing, noisy]), models="dosefinding")
    assert fits.covariance_scale[0] == 0.0 < fits.covariance_scale[1]
    found = target_doses(fits, 0.5, n_resamples=40, rng=3)
    point = target_doses(fits, 0.5, intervals=False)
    assert 0.1 < found.target_dose[0, 0] < 1.0
    assert_array_equal(found.target_dose, point.target_dose)
    assert math.isnan(found.target_dose_lower[0, 0])
    assert math.isnan(found.target_dose_upper[0, 0])
    assert np.isfinite(found.target_dose_lower[0, 1])
    alone = _target_doses(fits, 0.5, "best", True, 40, 3, np.array([1]), None)
    assert_array_equal(alone.target_dose_lower[0], found.target_dose_lower[0, 1:])
    assert_array_equal(alone.target_dose_upper[0], found.target_dose_upper[0, 1:])


def test_intervals_are_reproducible(fits: DoseCurveFits) -> None:
    first = target_doses(fits, 0.5, model="average", n_resamples=40, rng=8)
    again = target_doses(fits, 0.5, model="average", n_resamples=40, rng=8, n_threads=1)
    assert_array_equal(first.target_dose_lower, again.target_dose_lower)
    assert_array_equal(first.target_dose_upper, again.target_dose_upper)
    # A gene read alone has the interval it has among the others.
    alone = _target_doses(fits, 0.5, "average", True, 40, 8, np.array([3]), None)
    assert alone.target_dose.shape == (1, 1)
    assert_array_equal(alone.target_dose_upper[0], first.target_dose_upper[0, [3]])
    # Several changes share the resamples: each change's interval is its own call's.
    both = target_doses(fits, [0.5, 0.2], model="average", n_resamples=40, rng=8)
    assert_array_equal(both.target_dose_lower[0], first.target_dose_lower[0])


def test_weighted_and_moderated_means() -> None:
    """Fits of dose-group means with their covariance: s^2 is drawn on its df, and
    held at infinite df, and each interval holds its target dose."""
    from cytepool.stats.dose_curves import _resampled_means

    k = 7
    doses = HALF_LOG[:k]
    covariance = np.diag(np.full(k, 1.0 / 3.0)) + 0.02
    means = 6.0 + 1.2 * doses / (0.05 + doses)
    for df in (14.0, math.inf):
        data = _CurveData(
            "moderated" if math.isinf(df) else "weighted",
            doses,
            np.full(k, 3.0),
            means[None, :] + np.array([[0.05, -0.04, 0.03, 0.0, -0.02, 0.04, -0.03]]),
            covariance[None],
            np.array([0.04]),
            np.array([df]),
            None,
        )
        fits = _fit_means(data, "dosefinding")
        s2 = _resampled_means(fits, 0, 60, 2)[2]
        if math.isinf(df):
            assert_array_equal(s2, np.full(60, 0.04))
        else:
            assert np.unique(s2).size == 60 and abs(np.mean(s2) - 0.04) < 0.01
        found = target_doses(fits, 0.6, n_resamples=60, rng=2)
        assert (
            found.target_dose_lower[0, 0]
            < found.target_dose[0, 0]
            < found.target_dose_upper[0, 0]
        )


# ---------------------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------------------


def test_the_table_reads_back(fits: DoseCurveFits) -> None:
    found = target_doses(fits, [0.5, -0.5], n_resamples=20, rng=1)
    table = found.table(feature_ids=[f"g{i}" for i in range(5)])
    assert table.columns == (
        "feature_id",
        "change",
        "model",
        "target_dose",
        "target_dose_lower",
        "target_dose_upper",
        "target_dose_status",
    )
    assert table["feature_id"].tolist() == [f"g{i}" for i in range(5)] * 2
    assert table["change"].tolist() == [0.5] * 5 + [-0.5] * 5
    assert_array_equal(np.asarray(table["target_dose"]), found.target_dose.ravel())
    assert table["model"].tolist()[:5] == [fits.models[m] for m in fits.best]
    text = repr(found)
    assert "TargetDoses (dosefinding, best model" in text
    assert "two-sided 95% bootstrap intervals from 20 resamples" in text
    assert "change 0.5:" in text and "change -0.5:" in text
    back = pickle.loads(pickle.dumps(found))
    assert_array_equal(back.target_dose_upper, found.target_dose_upper)
    assert back.changes == (0.5, -0.5) and not back.status.flags.writeable


def test_arguments_are_refused(fits: DoseCurveFits) -> None:
    for change in (0.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="finite and not 0"):
            target_doses(fits, change, intervals=False)
    with pytest.raises(ValueError, match="repeats"):
        target_doses(fits, [0.5, 0.5], intervals=False)
    with pytest.raises(ValueError, match="at least one"):
        target_doses(fits, [], intervals=False)
    with pytest.raises(TypeError, match="number"):
        target_doses(fits, "0.5", intervals=False)
    with pytest.raises(TypeError, match="change"):
        target_doses(fits, True, intervals=False)
    with pytest.raises(ValueError, match="document's choice"):
        target_doses(fits, 0.5, model="ntp_2018", intervals=False)
    with pytest.raises(ValueError, match="model must be 'best'"):
        target_doses(fits, 0.5, model="hill", intervals=False)
    with pytest.raises(TypeError, match="model must be a str, got int"):
        target_doses(fits, 0.5, model=1, intervals=False)
    with pytest.raises(
        ValueError,
        match="n_resamples sets the resamples of bootstrap intervals, and no "
        "bootstrap runs here: intervals=False computes none, so pass intervals=True",
    ):
        target_doses(fits, 0.5, intervals=False, n_resamples=10)
    with pytest.raises(ValueError, match="rng sets"):
        target_doses(fits, 0.5, intervals=False, rng=1)
    with pytest.raises(TypeError, match="DoseCurveFits"):
        target_doses(np.zeros(3), 0.5)  # type: ignore[arg-type]
    x = np.repeat(HALF_LOG, 3)
    ll4 = fit_dose_curves(
        x, np.random.default_rng(1).normal(6, 0.2, (x.size, 1)), models="ll4"
    )
    with pytest.raises(ValueError, match="holds one"):
        target_doses(ll4, 0.5, model="average")
    single = fit_dose_curves(
        HALF_LOG, np.random.default_rng(1).normal(6, 0.2, (9, 1)), models="dosefinding"
    )
    with pytest.raises(ValueError, match="replicates"):
        target_doses(single, 0.5)
    assert target_doses(single, 0.5, intervals=False).n_resamples == 0
