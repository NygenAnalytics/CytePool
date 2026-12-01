"""Tests for points_of_departure, PointsOfDeparture, gene_set_benchmark_doses and the
rules on arrays that they call.

References: values derived by hand from the rules' texts (NTP 2018, pp. 3 and 9; US
EPA 2024, Sec. 3.4.5.4 and 3.4.5.5; Reardon et al. 2023; Crizer et al. 2021; Costa et
al. 2024); first modes placed by symmetry; random collections against draws of whole
sets made in the test; results of dose_response whose benchmark doses are set by hand,
so that each gene's fate is written down before the code runs; runs of dose_response
made in the test; and invariants. Fixtures written by
``validation/points_of_departure.py`` hold R's rules and density on seeded inputs.
"""

import contextlib
import dataclasses
import functools
import io
import json
import math
import pickle
import re
from collections.abc import Mapping
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from cytepool import (
    BenchmarkResponse,
    Design,
    DoseAxis,
    DoseResponseResult,
    GeneSets,
    PointsOfDeparture,
    Table,
    dose_response,
    gene_set_benchmark_doses,
    points_of_departure,
    simulate_dose_series,
)
from cytepool.stats._kernel_density import silverman_bandwidth
from cytepool.stats._points_of_departure import (
    CENSORED,
    NO_VALUE,
    choose_set,
    distribution_value,
    first_mode,
    lowest_consistent_response_dose,
    random_collections,
    random_summary,
    set_medians,
    status_of,
)

DATA = Path(__file__).parent / "data" / "points_of_departure"
CHAPTER = Path(__file__).resolve().parents[1] / "docs/source/statistics/potency.md"
DOSES = [0.0, 1.0, 3.0, 10.0, 30.0]  # the lowest positive dose 1, the top dose 30
AXIS = DoseAxis("dose", unit="mg/kg", metric="administered")
RULES = (
    "ntp_2018",
    "etap_2024",
    "5th_percentile",
    "25th_gene",
    "first_mode",
    "lowest_consistent_response_dose",
)


def spread(n: int, centre: float, sd: float) -> np.ndarray:
    """n values at the normal quantiles of a distribution, symmetric about centre."""
    return centre + sd * np.array(
        [NormalDist().inv_cdf((i + 0.5) / n) for i in range(n)]
    )


# Rules on arrays.


def test_the_5th_percentile_is_the_gene_at_reardon_s_index() -> None:
    # Reardon et al. (2023) take the gene at floor(0.05 n), counted from 0: the 2nd
    # gene of 25 and of 39, the 3rd of 40. R's type 7 would interpolate between
    # genes, and a 1-based rank would take the 1st gene of 39.
    for n, rank in ((25, 2), (39, 2), (40, 3), (60, 4)):
        bmds = 0.1 * np.arange(1, n + 1)
        value, reason, _ = distribution_value("5th_percentile", bmds)
        assert value == pytest.approx(0.1 * rank, rel=1e-15) and reason == ""


@pytest.mark.parametrize(
    "rule",
    ["5th_percentile", "25th_gene", "first_mode", "lowest_consistent_response_dose"],
)
def test_the_rules_without_gene_sets_need_25_genes(rule: str) -> None:
    bmds = 10.0 ** np.linspace(-1.0, 1.0, 25)
    value, reason, peak = distribution_value(rule, bmds[:24])
    assert math.isnan(value) and math.isnan(peak)
    assert reason == "24 genes entered; the rule needs 25"
    assert distribution_value(rule, bmds[:1])[1] == "1 gene entered; the rule needs 25"
    assert distribution_value(rule, bmds[:0])[1] == "no gene entered; the rule needs 25"
    value, reason, peak = distribution_value(rule, bmds)
    assert np.isfinite(value) and reason == ""
    # Only the first mode counts the genes of its peak: here one peak of all 25.
    assert peak == 25.0 if rule == "first_mode" else math.isnan(peak)
    if rule == "25th_gene":
        assert value == bmds[24]


def test_the_lowest_consistent_response_dose_takes_the_largest_group() -> None:
    # Three groups that ratios of 1.66 or more split: 5 BMDs near 0.001, 15 from 0.1
    # and 5 near 10. Reardon et al. take the largest group's lowest BMD, 0.1; Crizer
    # et al.'s last group without such a ratio would give 10.
    low = 0.001 * 1.1 ** np.arange(5)
    middle = 0.1 * 1.2 ** np.arange(15)
    high = 10.0 * 1.05 ** np.arange(5)
    bmds = np.concatenate([low, middle, high])
    assert lowest_consistent_response_dose(bmds) == 0.1
    # Two groups of 13 tie: the lower one wins.
    bmds = np.concatenate([1.0 * 1.1 ** np.arange(13), 100.0 * 1.1 ** np.arange(13)])
    assert lowest_consistent_response_dose(bmds) == 1.0
    # A ratio of exactly 1.66 splits (Crizer: "all subsequent changes ... are <1.66"),
    # so the 12 BMDs from 1.66 form a group of their own, larger than the 11 below.
    below = 1.0 / 1.5 ** np.arange(10, -1, -1)
    above = 1.66 * 1.5 ** np.arange(12)
    bmds = np.concatenate([below, above])
    assert above[0] / below[-1] == 1.66
    assert lowest_consistent_response_dose(bmds) == 1.66


def test_the_first_mode_of_two_bumps_is_the_first_by_symmetry() -> None:
    # 30 log10 BMDs placed symmetrically about -2 and 100 about +3: the second bump's
    # density at -2 is below e^-200, so the first local maximum is -2 itself, however
    # wide the bandwidth. The highest mode would be the second bump's.
    # The density's minimum between the bumps leaves the first bump's 30 genes in the
    # first mode's peak.
    first = spread(30, -2.0, 0.1)
    second = spread(100, 3.0, 0.2)
    bmds = 10.0 ** np.sort(np.concatenate([first, second]))
    value, peak = first_mode(bmds)
    assert value == pytest.approx(0.01, rel=1e-10) and peak == 30


def test_equal_bmds_are_their_own_first_mode() -> None:
    # 25 equal BMDs have no spread for a bandwidth: the mode is their value.
    assert first_mode(np.full(25, 0.37)) == (0.37, 25)


def test_one_isolated_gene_is_the_first_mode() -> None:
    # Reardon et al.'s rule unchanged: a gene far below the others forms a bump of
    # its own, and its BMD is the first mode, of one gene.
    bmds = np.sort(np.concatenate([[1e-4], 10.0 ** spread(40, 0.0, 0.2)]))
    value, peak = first_mode(bmds)
    assert value == pytest.approx(1e-4, rel=1e-9) and peak == 1


def test_the_first_mode_s_grid_covers_three_bandwidths_around_each_gene() -> None:
    # log10 BMDs 0, 0.1 and 10 with a bandwidth of 0.1: the grid, steps of a fiftieth
    # of it from -0.3, keeps every step within 3 bandwidths of a gene and none further
    # than one step beyond, so none of the 9.3 log10 units between 0.4 and 9.7.
    from cytepool.stats._points_of_departure import _scan_grid

    x = np.array([0.0, 0.1, 10.0])
    grid = _scan_grid(x, 0.1)
    steps = np.round((grid + 0.3) / 0.002).astype(int)
    assert_allclose(grid, -0.3 + 0.002 * steps, atol=1e-12)
    lattice = -0.3 + 0.002 * np.arange(5400)
    near = np.min(np.abs(lattice[:, None] - x), axis=1)
    kept = np.isin(np.arange(5400), steps)
    assert kept[near <= 0.3 - 1e-9].all()
    assert (near[kept] <= 0.3 + 0.002 + 1e-9).all()


def test_nearly_tied_bmds_keep_the_first_mode_s_grid_small() -> None:
    # 20 of 30 BMDs within a factor 1 + 1e-6 of 0.5 shrink the bandwidth to about
    # 1e-7 log10 units, so a grid of a fiftieth of it over the 3 log10 units of the
    # BMDs would hold about 10^9 points; each isolated gene forms a bump of its own,
    # and the lowest, 0.01, is the first mode. The memory cap of the test run stops
    # a grid of that size.
    tied = 0.5 * (1.0 + 1e-6 * np.linspace(0.0, 1.0, 20))
    spread_out = 10.0 ** np.linspace(-2.0, 1.0, 10)
    bmds = np.sort(np.concatenate([tied, spread_out]))
    assert silverman_bandwidth(np.log10(bmds)) < 1e-6
    value, peak = first_mode(bmds)
    assert value == pytest.approx(0.01, rel=1e-9) and peak == 1


def test_a_shoulder_is_not_a_mode() -> None:
    # 10 log10 BMDs about -0.4 beside 60 about 0: with Silverman's bandwidth their
    # density rises through a shoulder near -0.29, where its slope dips without
    # turning, to one maximum near 0. A bandwidth 0.7 times as wide would give the
    # shoulder a maximum of its own near -0.37.
    x = np.sort(np.concatenate([spread(60, 0.0, 0.25), spread(10, -0.4, 0.05)]))
    grid = np.linspace(-1.5, 1.5, 30001)

    def maxima(bandwidth: float) -> np.ndarray:
        density = np.exp(-0.5 * ((grid[:, None] - x) / bandwidth) ** 2).sum(axis=1)
        inner = (density[1:-1] > density[:-2]) & (density[1:-1] >= density[2:])
        return grid[1:-1][inner]

    bandwidth = silverman_bandwidth(x)
    assert maxima(bandwidth).size == 1 and maxima(0.7 * bandwidth).size == 2
    value, peak = first_mode(10.0**x)
    mode = math.log10(value)
    assert mode == pytest.approx(float(maxima(bandwidth)[0]), abs=2e-4)
    # One maximum: no minimum follows it, so every gene is in its peak.
    assert mode > -0.05 and peak == 70


def test_set_medians_by_hand() -> None:
    values = np.array([4.0, 1.0, 3.0, 2.0])
    # Sets {4, 1, 3}, {2, 3, 1, 4} and an empty one.
    medians = set_medians(
        np.array([0, 3, 7, 7]), np.array([0, 1, 2, 3, 2, 1, 0]), values
    )
    assert_array_equal(medians[:2], [3.0, 2.5])
    assert math.isnan(medians[2])


def test_the_random_collections_summary_by_hand() -> None:
    # Ties count as at most the real value; collections without a value do not.
    values = np.array([0.5, 1.0, 2.0, np.nan, 1.0])
    median, share, p = random_summary(1.0, values)
    assert median == 1.0 and share == 0.8 and p == (1 + 3) / (1 + 5)
    # The median only when at least half of the collections give a value.
    median, share, p = random_summary(0.1, np.array([0.5, np.nan, np.nan, 2.0]))
    assert median == 1.25 and share == 0.5 and p == 1 / 5
    median, share, p = random_summary(0.1, np.array([0.5, np.nan, np.nan]))
    assert math.isnan(median) and share == pytest.approx(1 / 3) and p == 1 / 4
    # No real value: no p-value.
    assert math.isnan(random_summary(math.nan, np.array([1.0]))[2])
    # ETAP's no value more than 3-fold below the lowest dose (-inf) lies below every
    # value: no value in the share or the median, at or below in the p-value, and a
    # real set in that case counts the collections in it.
    values = np.array([-np.inf, 0.5, 2.0, np.nan])
    median, share, p = random_summary(1.0, values)
    assert median == 1.25 and share == 0.5 and p == (1 + 2) / (1 + 4)
    assert random_summary(-np.inf, values)[2] == (1 + 1) / (1 + 4)


def direct_draws(
    sizes: list[int],
    universe: list[str],
    bmd: Mapping[str, float],
    bmdl: Mapping[str, float],
    lowest: float,
    runs: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Random collections drawn whole: each set draws its measured genes from the
    universe and keeps those that entered, then each document's rule reads them, with
    -inf for ETAP's no value more than 3-fold below the lowest dose."""
    generator = np.random.default_rng(seed)
    found: dict[str, list[float]] = {"ntp_2018": [], "etap_2024": []}
    for _ in range(runs):
        stats = []
        for size in sizes:
            drawn = generator.choice(len(universe), size, replace=False)
            genes = [universe[i] for i in drawn if universe[i] in bmd]
            if len(genes) >= 3:
                stats.append(
                    (
                        float(np.median([bmd[g] for g in genes])),
                        float(np.median([bmdl[g] for g in genes])),
                        len(genes),
                        size,
                    )
                )
        ntp = [s for s in stats if 100 * s[2] >= 5 * s[3]]
        if ntp:
            low = min(s[0] for s in ntp)
            found["ntp_2018"].append(max(low, lowest / 10.0))
        else:
            found["ntp_2018"].append(math.nan)
        if stats:
            best = min(stats, key=lambda s: (s[0], s[1]))
            found["etap_2024"].append(-math.inf if best[0] < lowest / 3.0 else best[1])
        else:
            found["etap_2024"].append(math.nan)
    return {rule: np.array(values) for rule, values in found.items()}


def test_random_collections_have_the_law_of_whole_sets_drawn() -> None:
    # 60 sets of 8 to 40 genes from 300 measured genes, 45 of which entered with
    # BMDs from 0.3 to 30: the hypergeometric counts and draws among the entered
    # genes against whole sets drawn in the test, on the share of collections with a
    # value and the median value, within 4 Monte Carlo standard errors (the
    # median's from a bootstrap of the direct draws).
    generator = np.random.default_rng(5)
    universe = [f"g{i:03d}" for i in range(300)]
    entered = sorted(generator.choice(universe, 45, replace=False).tolist())
    bmd = {g: float(10 ** generator.uniform(-0.5, 1.5)) for g in entered}
    bmdl = {g: bmd[g] / float(generator.uniform(1.5, 4.0)) for g in entered}
    sizes = generator.integers(8, 41, size=60).tolist()
    runs = 2000
    ours = random_collections(
        ("ntp_2018", "etap_2024"),
        np.array(sizes, dtype=np.int64),
        len(universe),
        np.array([bmd[g] for g in entered]),
        np.array([bmdl[g] for g in entered]),
        1.0,
        runs,
        np.random.default_rng(6),
    )
    theirs = direct_draws(sizes, universe, bmd, bmdl, 1.0, runs, 7)
    boot = np.random.default_rng(8)
    for rule in ("ntp_2018", "etap_2024"):
        a, b = ours[rule], theirs[rule]
        share_a, share_b = np.isfinite(a).mean(), np.isfinite(b).mean()
        pooled = (share_a + share_b) / 2
        se = math.sqrt(max(pooled * (1 - pooled), 1e-12) * 2 / runs)
        assert abs(share_a - share_b) <= 4 * se + 1e-12
        held_a, held_b = a[np.isfinite(a)], b[np.isfinite(b)]
        medians = [np.median(boot.choice(held_b, held_b.size)) for _ in range(400)]
        se = float(np.std(medians, ddof=1)) * math.sqrt(2)
        assert abs(np.median(held_a) - np.median(held_b)) <= 4 * se


def test_the_medians_of_random_sets_sort_small_and_large_sets_alike() -> None:
    # The kernel sorts sets of up to 32 genes by insertion and larger ones by numpy's
    # sort, in place; both give numpy's median of the first values, ties included.
    from cytepool.stats._points_of_departure import _median_of_first

    rng = np.random.default_rng(5)
    for size in (3, 4, 31, 32, 33, 34, 120):
        values = rng.choice(np.round(rng.uniform(0.1, 10.0, 40), 1), size + 7)
        expected = float(np.median(values[:size]))
        assert _median_of_first(values.copy(), size) == expected, size


def test_random_collections_need_3_genes_that_entered() -> None:
    values = random_collections(
        ("ntp_2018", "etap_2024"),
        np.array([10, 20]),
        50,
        np.array([1.0, 2.0]),
        np.array([0.5, 1.0]),
        1.0,
        30,
        np.random.default_rng(1),
    )
    for found in values.values():
        assert np.isnan(found).all()
        median, share, p = random_summary(1.0, found)
        assert math.isnan(median) and share == 0.0 and p == 1 / 31


def test_random_collections_when_every_measured_gene_entered() -> None:
    # Every gene entered: each set holds all its measured genes, coverage 100%, so
    # every collection has an active set and a value, the lowest of its sets' medians,
    # which sets drawn whole in the test give alike.
    generator = np.random.default_rng(4)
    universe = [f"g{i:02d}" for i in range(30)]
    bmd = {g: float(10 ** generator.uniform(0.0, 1.0)) for g in universe}
    bmdl = {g: b / 2 for g, b in bmd.items()}
    runs = 2000
    ours = random_collections(
        ("ntp_2018", "etap_2024"),
        np.array([3, 5, 8]),
        30,
        np.array([bmd[g] for g in universe]),
        np.array([bmdl[g] for g in universe]),
        1.0,
        runs,
        np.random.default_rng(2),
    )
    theirs = direct_draws([3, 5, 8], universe, bmd, bmdl, 1.0, runs, 3)
    boot = np.random.default_rng(5)
    for rule in ("ntp_2018", "etap_2024"):
        assert np.isfinite(ours[rule]).all() and np.isfinite(theirs[rule]).all()
        medians = [np.median(boot.choice(theirs[rule], runs)) for _ in range(400)]
        se = float(np.std(medians, ddof=1)) * math.sqrt(2)
        assert abs(np.median(ours[rule]) - np.median(theirs[rule])) <= 4 * se


def test_random_collections_keep_sets_of_exactly_3_measured_genes() -> None:
    # One set of 3 measured genes, all entered: every collection holds the 3, so NTP
    # gives their median BMD, 2, and ETAP their median BMDL, 1.
    bmd = np.array([1.0, 2.0, 4.0])
    found = random_collections(
        ("ntp_2018", "etap_2024"),
        np.array([3]),
        3,
        bmd,
        bmd / 2,
        0.1,
        20,
        np.random.default_rng(1),
    )
    assert (found["ntp_2018"] == 2.0).all() and (found["etap_2024"] == 1.0).all()


def test_random_collections_below_a_third_of_the_lowest_dose() -> None:
    # 300 of 2,000 measured genes entered, 15 of them (5%) with BMDs below a third of
    # the lowest dose 1: a collection whose lowest median BMD lies there has no ETAP
    # value and counts as below every value (-inf). Its share and the share and
    # median of the values, against sets drawn whole in the test.
    generator = np.random.default_rng(12)
    universe = [f"g{i:04d}" for i in range(2000)]
    entered = sorted(generator.choice(universe, 300, replace=False).tolist())
    low = 10.0 ** generator.uniform(-1.5, -0.6, 15)
    rest = 10.0 ** generator.uniform(-0.3, 1.5, 285)
    bmd = dict(
        zip(entered, generator.permutation(np.concatenate([low, rest])), strict=True)
    )
    bmdl = {g: b / 2 for g, b in bmd.items()}
    sizes = generator.integers(15, 60, 300).tolist()
    runs = 500
    ours = random_collections(
        ("etap_2024",),
        np.array(sizes),
        2000,
        np.array([bmd[g] for g in entered]),
        np.array([bmdl[g] for g in entered]),
        1.0,
        runs,
        np.random.default_rng(13),
    )["etap_2024"]
    theirs = direct_draws(sizes, universe, bmd, bmdl, 1.0, runs, 14)["etap_2024"]
    for kind in (np.isneginf, np.isfinite):
        a, b = kind(ours).mean(), kind(theirs).mean()
        pooled = (a + b) / 2
        assert 0.05 < pooled < 0.95
        assert abs(a - b) <= 4 * math.sqrt(pooled * (1 - pooled) * 2 / runs)
    # The real value at the 20th percentile of the values: the collections below a
    # third of the lowest dose and the values at or below it make b.
    real = float(np.quantile(ours[np.isfinite(ours)], 0.2))
    expected = (
        1 + np.isneginf(ours).sum() + (ours[np.isfinite(ours)] <= real).sum()
    ) / (1 + runs)
    assert random_summary(real, ours)[2] == expected


# The roll-up of gene BMDs into gene sets.


def test_the_roll_up_by_hand() -> None:
    genes = Table(
        {
            "feature_id": ["a", "b", "c", "d", "e", "f"],
            "bmd": [1.0, 2.0, 4.0, 8.0, 3.0, 5.0],
            "bmdl": [0.5, 1.0, 2.0, 4.0, 1.5, 2.5],
            "bmdu": [2.0, 4.0, 8.0, 16.0, 6.0, np.inf],
        }
    )
    sets = {
        # a, b, c of 3 measured genes: median 2 of 1, 2, 4.
        "three": ["a", "b", "c"],
        # b, d, e, f and 6 measured genes without a BMD, 10 in all; z unmeasured:
        # median of 2, 8, 3, 5 is (3 + 5) / 2 = 4; BMDU median of 4, 16, 6, inf is
        # (6 + 16) / 2 = 11.
        "four": ["b", "d", "e", "f", "u1", "u2", "u3", "u4", "u5", "u6", "z"],
        # one gene: listed, inactive in both documents.
        "one": ["f", "u1"],
        # no gene of the table: left out.
        "none": ["u2", "u3"],
    }
    measured = ["a", "b", "c", "d", "e", "f", "u1", "u2", "u3", "u4", "u5", "u6"]
    table = gene_set_benchmark_doses(genes, sets, measured_genes=measured)
    assert table["gene_set"].tolist() == ["three", "four", "one"]
    assert_array_equal(table["n_genes"], [3, 4, 1])
    assert_array_equal(table["n_genes_measured"], [3, 10, 2])
    assert_allclose(table["percent_coverage"], [100.0, 40.0, 50.0])
    assert_array_equal(table["median_bmd"], [2.0, 4.0, 5.0])
    assert_array_equal(table["median_bmdl"], [1.0, 2.0, 2.5])
    assert_array_equal(table["median_bmdu"], [4.0, 11.0, np.inf])
    assert_array_equal(table["active_ntp_2018"], [True, True, False])
    assert_array_equal(table["active_etap_2024"], [True, True, False])
    assert table["genes"].tolist() == ["a; b; c", "b; d; e; f", "f"]


def test_rows_of_one_gene_are_averaged() -> None:
    # Three rows of gene a: the mean BMD (1 + 3 + 8) / 3 = 4, where their median is 3;
    # the mean BMDL 1.5, and the mean BMDU infinity. The set's median of 4, 5 and 6
    # is 5, where the median of a's rows would give 4.
    genes = Table(
        {
            "symbol": ["a", "b", "a", "c", "a"],
            "bmd": [1.0, 5.0, 3.0, 6.0, 8.0],
            "bmdl": [0.5, 2.0, 1.5, 3.0, 2.5],
            "bmdu": [2.0, 9.0, np.inf, 9.0, 10.0],
        }
    )
    table = gene_set_benchmark_doses(
        genes,
        {"s": ["a", "b", "c"]},
        measured_genes=["a", "b", "c"],
        id_column="symbol",
    )
    assert table["median_bmd"][0] == 5.0 and table["median_bmdl"][0] == 2.0
    found = gene_set_benchmark_doses(
        genes, {"s": ["a"]}, measured_genes=["a", "b", "c"], id_column="symbol"
    )
    assert found["median_bmd"][0] == 4.0 and found["median_bmdl"][0] == 1.5
    assert found["median_bmdu"][0] == np.inf and found["n_genes"][0] == 1


def test_ntp_s_criteria_at_their_edges() -> None:
    # 3 of 60 measured genes is 5% and active; 3 of 61 is 4.9% and not; 2 genes are
    # never active; ETAP needs only the 3 genes.
    genes = Table(
        {
            "feature_id": ["a", "b", "c"],
            "bmd": [1.0, 2.0, 3.0],
            "bmdl": [0.5, 1.0, 1.5],
            "bmdu": [2.0, 4.0, 6.0],
        }
    )
    filler = [f"u{i}" for i in range(70)]
    sets = {
        "sixty": ["a", "b", "c", *filler[:57]],
        "sixty_one": ["a", "b", "c", *filler[:58]],
        "two": ["a", "b"],
    }
    table = gene_set_benchmark_doses(
        genes, sets, measured_genes=["a", "b", "c", *filler]
    )
    rows = {name: i for i, name in enumerate(table["gene_set"].tolist())}
    assert table["n_genes_measured"][rows["sixty"]] == 60
    assert table["active_ntp_2018"][rows["sixty"]]
    assert not table["active_ntp_2018"][rows["sixty_one"]]
    assert table["active_etap_2024"][rows["sixty_one"]]
    assert not table["active_ntp_2018"][rows["two"]]
    assert not table["active_etap_2024"][rows["two"]]
    # two's median, 1.5, comes first; sixty and sixty_one tie on medians and genes,
    # and the higher coverage comes first.
    assert table["gene_set"].tolist() == ["two", "sixty", "sixty_one"]


def test_rows_in_any_order_give_the_same_roll_up() -> None:
    generator = np.random.default_rng(3)
    ids = [f"g{i}" for i in range(40)] * 2
    bmd = 10.0 ** generator.uniform(-1, 1, 80)
    columns = {
        "feature_id": ids,
        "bmd": bmd,
        "bmdl": bmd / 2,
        "bmdu": bmd * 3,
    }
    sets = {f"s{k}": [f"g{i}" for i in generator.choice(40, 9)] for k in range(12)}
    first = gene_set_benchmark_doses(Table(columns), sets, measured_genes=ids[:40])
    order = generator.permutation(80)
    shuffled = {
        name: np.asarray(values, dtype=object if name == "feature_id" else float)[order]
        for name, values in columns.items()
    }
    second = gene_set_benchmark_doses(Table(shuffled), sets, measured_genes=ids[:40])
    assert first.equals(second)


def test_the_roll_up_takes_a_data_frame() -> None:
    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame(
        {
            "feature_id": ["a", "b", "c"],
            "bmd": [1.0, 2.0, 3.0],
            "bmdl": [0.5, 1.0, 1.5],
            "bmdu": [2.0, 3.0, 4.0],
        }
    )
    table = gene_set_benchmark_doses(
        frame, GeneSets({"s": ["a", "b", "c"]}), measured_genes=["a", "b", "c"]
    )
    assert table["median_bmd"][0] == 2.0


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"bmd": [1.0, np.nan]}, ValueError, "a BMD must be finite and above 0"),
        ({"bmd": [1.0, 0.0]}, ValueError, "a BMD must be finite and above 0"),
        ({"bmdl": [0.5, 0.0]}, ValueError, "a BMDL of 0 marks a bound"),
        ({"bmdl": [0.5, 2.5]}, ValueError, "at most the BMD"),
        ({"bmdu": [2.0, 1.0]}, ValueError, "a BMDU must be at least the BMD"),
        ({"bmdu": [2.0, np.nan]}, ValueError, "a BMDU must be at least the BMD"),
        ({"feature_id": ["a", None]}, ValueError, "1 row of genes has no id"),
        ({"feature_id": ["a", "x"]}, ValueError, "not among measured_genes"),
        ({"bmd": ["1", "2"]}, TypeError, "must hold numbers"),
    ],
)
def test_the_roll_up_refuses_values_out_of_range(
    change: dict[str, Any], error: type[Exception], match: str
) -> None:
    columns: dict[str, Any] = {
        "feature_id": ["a", "b"],
        "bmd": [1.0, 2.0],
        "bmdl": [0.5, 1.0],
        "bmdu": [2.0, 3.0],
    } | change
    with pytest.raises(error, match=match):
        gene_set_benchmark_doses(
            Table(columns), {"s": ["a", "b"]}, measured_genes=["a", "b"]
        )


def test_the_roll_up_refuses_what_it_cannot_read() -> None:
    genes = Table({"feature_id": ["a"], "bmd": [1.0], "bmdl": [0.5], "bmdu": [2.0]})
    sets = {"s": ["a"]}
    with pytest.raises(TypeError, match="genes must be a Table or a pandas"):
        gene_set_benchmark_doses({"feature_id": ["a"]}, sets, measured_genes=["a"])
    with pytest.raises(ValueError, match="genes has no column 'bmdu'"):
        gene_set_benchmark_doses(
            genes.select(["feature_id", "bmd", "bmdl"]), sets, measured_genes=["a"]
        )
    with pytest.raises(ValueError, match="genes has no row"):
        gene_set_benchmark_doses(genes.take([]), sets, measured_genes=["a"])
    with pytest.raises(ValueError) as error:
        gene_set_benchmark_doses(genes, {"s": ["q"]}, measured_genes=["a"])
    assert str(error.value) == (
        "no gene of any set is among measured_genes (such as 'a'), and the sets name "
        "genes such as 'q'; the sets and measured_genes must name genes the same way"
    )
    with pytest.raises(ValueError, match="gene_sets is empty"):
        gene_set_benchmark_doses(genes, {}, measured_genes=["a"])
    with pytest.raises(TypeError, match="id_column must be a str"):
        gene_set_benchmark_doses(genes, sets, measured_genes=["a"], id_column=1)
    with pytest.raises(TypeError, match="must hold gene ids as text"):
        gene_set_benchmark_doses(
            Table({"feature_id": [1], "bmd": [1.0], "bmdl": [0.5], "bmdu": [2.0]}),
            sets,
            measured_genes=["a"],
        )
    with pytest.raises(TypeError, match="masked"):
        gene_set_benchmark_doses(
            genes, sets, measured_genes=np.ma.masked_array(["a"], mask=[False])
        )


# The documents' choices among gene sets.


def test_ntp_reports_a_tenth_of_the_lowest_dose_as_a_limit() -> None:
    # The lowest dose 10: a median BMD of 0.999 lies below 10 / 10 = 1 and is
    # reported as 1, without medians; a median of exactly 1 is a value.
    n, m = np.array([3, 3]), np.array([3, 3])
    for low, expected in ((0.999, CENSORED), (1.0, "below the lowest dose")):
        choice = choose_set(
            "ntp_2018",
            n,
            m,
            np.array([low, 5.0]),
            np.array([low / 2, 2.0]),
            np.array([low * 2, 9.0]),
            10.0,
        )
        assert choice.status == expected and choice.value == 1.0
        assert_array_equal(choice.sets, [0])
        if expected == CENSORED:
            assert math.isnan(choice.median_bmd) and math.isnan(choice.median_bmdl)
            assert math.isnan(choice.median_bmdu)
        else:
            assert choice.median_bmdl == 0.5 and choice.median_bmdu == 2.0


def test_etap_has_no_value_more_than_3_fold_below_the_lowest_dose() -> None:
    # The lowest dose 3: a median BMD of 0.999 lies more than 3-fold below; exactly
    # 1 is 3-fold below, not more, and gives the set's median BMDL.
    n, m = np.array([3]), np.array([10])
    choice = choose_set(
        "etap_2024", n, m, np.array([0.999]), np.array([0.4]), np.array([2.0]), 3.0
    )
    assert choice.status == NO_VALUE and math.isnan(choice.value)
    assert (
        choice.reason
        == "the lowest median BMD, 0.999, lies more than 3-fold below the lowest dose, 3"
    )
    assert choice.median_bmd == 0.999
    choice = choose_set(
        "etap_2024", n, m, np.array([1.0]), np.array([0.4]), np.array([2.0]), 3.0
    )
    assert choice.value == 0.4 and choice.status == "below the lowest dose"


def test_etap_breaks_ties_in_its_order() -> None:
    # Six sets of median BMD 2 hold 3 genes or more: the lowest median BMDL leaves
    # sets 1 to 4, leaving out set 6, which has the most genes; the most genes
    # leaves 2 to 4; the highest coverage 3 and 4, which tie and are named together.
    # Set 0 has a lower BMDL but only 2 genes, and set 5 a higher median BMD.
    n = np.array([2, 3, 5, 5, 5, 3, 8])
    m = np.array([4, 10, 50, 20, 20, 3, 8])
    bmd = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 2.0])
    bmdl = np.array([0.1, 1.0, 1.0, 1.0, 1.0, 0.5, 1.5])
    choice = choose_set("etap_2024", n, m, bmd, bmdl, bmd * 2, 1.0)
    assert_array_equal(choice.sets, [3, 4])
    assert choice.value == 1.0 and choice.n_eligible == 6
    # NTP orders its active sets alike: set 2 (10% of 50) and sets 3 and 4 (25%).
    choice = choose_set("ntp_2018", n, m, bmd, bmdl, bmd * 2, 1.0)
    assert_array_equal(choice.sets, [3, 4])
    assert choice.value == 2.0 and choice.n_eligible == 6
    for rule, reason in (
        ("ntp_2018", "no gene set holds 3 genes or more and 5% of its measured genes"),
        ("etap_2024", "no gene set holds 3 genes or more"),
    ):
        choice = choose_set(rule, n[:1], m[:1], bmd[:1], bmdl[:1], bmd[:1], 1.0)
        assert choice.status == NO_VALUE and choice.reason == reason
        assert choice.sets.size == 0


# Points of departure of a dose-response result.


@functools.cache
def series(cell_types: tuple[str, ...] = ("liver",), seed: int = 11) -> Any:
    cube, _ = simulate_dose_series(
        DOSES,
        replicates=3,
        cell_types=list(cell_types),
        cells=300.0,
        n_genes=120,
        responsive=0.4,
        rng=seed,
    )
    # Symbols G0 to G99, again for the features after the 100th, and none for the
    # last feature.
    symbols: list[str | None] = [f"G{i % 100}" for i in range(len(cube.features))]
    symbols[-1] = None
    return cube.with_columns(features={"symbol": symbols})


@functools.cache
def analysis(
    cell_types: tuple[str, ...] = ("liver",), rules: str | None = None
) -> DoseResponseResult:
    cube = series(cell_types)
    design = Design(cube.samples, "~ 1")
    if rules is not None:
        return dose_response(cube, design, dose=AXIS, rules=rules, rng=1)
    return dose_response(
        cube, design, dose=AXIS, models="epa", bmr=BenchmarkResponse.sd(1.349), rng=1
    )


def genes_of(result: DoseResponseResult, group: str) -> list[str]:
    return result.table(group, "gate")["feature_id"].tolist()


def crafted(
    result: DoseResponseResult,
    group: str,
    values: Mapping[str, tuple[float, float, float, float, bool]],
) -> DoseResponseResult:
    """The result with each named gene's BMD, BMDL, BMDU, fit p-value (BMDS's test
    4) and gate call set by hand, at every BMR; the other genes fail the gate."""
    rebuild, args = result.__reduce__()
    summary, tables, fits, report, provenance, curves, doses, cube, design = args
    original = doses[group]
    genes = curves[group][0]["feature_id"].tolist()
    n_bmrs = original.bmd.shape[0]
    arrays = {
        name: np.full(len(genes), np.nan) for name in ("bmd", "bmdl", "bmdu", "p")
    }
    calls = {gene: False for gene in genes}
    for gene, (bmd, bmdl, bmdu, p, passes) in values.items():
        i = genes.index(gene)
        for name, value in zip(
            ("bmd", "bmdl", "bmdu", "p"), (bmd, bmdl, bmdu, p), strict=True
        ):
            arrays[name][i] = value
        calls[gene] = passes
    doses = dict(doses)
    doses[group] = dataclasses.replace(
        original,
        bmd=np.tile(arrays["bmd"], (n_bmrs, 1)),
        bmdl=np.tile(arrays["bmdl"], (n_bmrs, 1)),
        bmdu=np.tile(arrays["bmdu"], (n_bmrs, 1)),
        fit_p_value=arrays["p"],
    )
    tables = dict(tables)
    gate = tables[(group, "gate")]
    tables[(group, "gate")] = gate.with_columns(
        {"passes_gate": np.array([calls[g] for g in gate["feature_id"].tolist()])}
    )
    rebuilt: DoseResponseResult = rebuild(
        summary, tables, fits, report, provenance, curves, doses, cube, design
    )
    return rebuilt


def test_the_genes_that_enter_without_a_rule_set() -> None:
    # The lowest dose 1 and the top dose 30. Each gene below is set to fail one
    # check, or to pass all of them; only the passing ones enter.
    result = analysis()
    genes = genes_of(result, "liver")
    values = {
        genes[0]: (2.0, 1.0, 4.0, 0.5, True),  # enters
        genes[1]: (5.0, 2.0, np.inf, 0.5, True),  # enters: an open BMDU is allowed
        genes[2]: (2.0, 1.0, 4.0, 0.5, False),  # fails the gate
        genes[3]: (30.0, 10.0, 60.0, 0.5, True),  # BMD not below the top dose
        genes[4]: (2.0, 1.0, 4.0, 0.1, True),  # fit p-value not above 0.1
        genes[5]: (0.01, 0.0, 0.5, 0.5, True),  # BMDL 0, at the search's floor
        genes[6]: (np.nan, np.nan, np.nan, 0.5, True),  # no BMD
        genes[7]: (2.0, np.nan, np.nan, 0.5, True),  # no bounds
        genes[8]: (2.0, 1.0, 4.0, np.nan, True),  # no fit p-value
        genes[9]: (29.9, 10.0, 60.0, 0.11, True),  # enters
    }
    points = points_of_departure(crafted(result, "liver", values), rules="25th_gene")
    table = points.table("liver", "genes")
    assert sorted(table["feature_id"].tolist()) == sorted(
        [genes[0], genes[1], genes[9]]
    )
    assert_array_equal(table["bmd"], [2.0, 5.0, 29.9])
    assert_array_equal(table["bmdu"], [4.0, np.inf, 60.0])
    row = points.summary
    assert row["n_genes_entered"][0] == 3.0
    assert row["status"][0] == NO_VALUE
    assert row["reason"][0] == "3 genes entered; the rule needs 25"
    assert row["lowest_dose"][0] == 1.0 and row["top_dose"][0] == 30.0


def test_no_gene_entered_says_why() -> None:
    result = analysis()
    genes = genes_of(result, "liver")
    points = points_of_departure(
        crafted(result, "liver", {genes[0]: (2.0, 1.0, 4.0, 0.5, False)}),
        gene_sets={"s": genes[:5]},
        n_random_collections=10,
        rng=1,
    )
    summary = points.summary
    assert set(summary["reason"].tolist()) == {
        "no gene entered: no gene passes the gate"
    }
    assert (summary["status"] == NO_VALUE).all()
    assert (summary["n_genes_entered"] == 0).all()
    points = points_of_departure(
        crafted(result, "liver", {genes[0]: (40.0, 10.0, 80.0, 0.5, True)}),
        rules="first_mode",
    )
    assert points.summary["reason"][0] == (
        "no gene entered: no gene that passes the gate has a BMD below the top dose, "
        "a fit p-value above 0.1 and a BMDL above 0"
    )


def test_the_genes_that_enter_under_a_rule_set_are_the_accepted_ones() -> None:
    result = analysis(rules="etap_2024")
    rule_set = result.table("liver", "rule_set")
    accepted = np.asarray(rule_set["accepted"], dtype=bool)
    assert 3 <= accepted.sum() < len(rule_set)
    points = points_of_departure(result, rules="5th_percentile")
    table = points.table("liver", "genes")
    order = np.argsort(np.asarray(rule_set["bmd"])[accepted], kind="stable")
    assert (
        table["feature_id"].tolist()
        == np.asarray(rule_set["feature_id"])[accepted][order].tolist()
    )
    # The BMDs of the document's BMR, 1.349 SD, not of the 1 SD beside it.
    assert_array_equal(table["bmd"], np.asarray(rule_set["bmd"])[accepted][order])
    doses = result.table("liver", "benchmark_doses")
    one_sd = doses.filter(bmr="1 SD")
    assert not np.allclose(
        np.sort(table["bmd"]),
        np.sort(
            np.asarray(one_sd["bmd"])[
                np.isin(one_sd["feature_id"], table["feature_id"])
            ]
        ),
    )
    assert points.settings["genes"] == "accepted by the rule set etap_2024"


def test_features_of_one_gene_are_averaged_and_features_without_an_id_left_out() -> (
    None
):
    # Symbols G0 to G99 repeat for the features after the 100th, so two tested
    # features share a symbol; the last feature has none and is left out.
    result = analysis()
    genes = genes_of(result, "liver")
    cube = result.cube
    assert cube is not None
    symbol = dict(
        zip(
            cube.features["feature_id"].tolist(),
            cube.features["symbol"].tolist(),
            strict=True,
        )
    )
    shared = next(
        s
        for s in (symbol[g] for g in genes)
        if [symbol[g] for g in genes].count(s) == 2
    )
    pair = [g for g in genes if symbol[g] == shared]
    unnamed = cube.features["feature_id"].tolist()[-1]
    values = {
        pair[0]: (2.0, 1.0, 4.0, 0.5, True),
        pair[1]: (4.0, 2.0, np.inf, 0.5, True),
    }
    if unnamed in genes:
        values[unnamed] = (5.0, 2.0, 9.0, 0.5, True)
    points = points_of_departure(
        crafted(result, "liver", values), id_column="symbol", rules="25th_gene"
    )
    table = points.table("liver", "genes")
    assert table["symbol"].tolist() == [shared]
    assert_array_equal(table["n_features"], [2])
    assert (
        table["bmd"][0] == 3.0
        and table["bmdl"][0] == 1.5
        and table["bmdu"][0] == np.inf
    )
    entry = points.provenance["groups"][0]
    assert entry["n_genes_of_several_features"] == 1 and entry["n_genes"] == 1
    assert entry["n_features_without_id"] == (1 if unnamed in genes else 0)
    assert entry["n_features_entered"] == len(values)
    # One of the pair entered: its own values, one feature.
    values[pair[1]] = (4.0, 2.0, 8.0, 0.05, True)
    table = points_of_departure(
        crafted(result, "liver", values), id_column="symbol", rules="25th_gene"
    ).table("liver", "genes")
    assert table["bmd"][0] == 2.0 and table["n_features"][0] == 1


def craft_sets(
    result: DoseResponseResult, group: str
) -> tuple[DoseResponseResult, dict[str, list[str]]]:
    """A result whose genes 0 to 29 enter with BMDs set by hand, and sets that make
    each document's choice a hand value: lowest dose 1."""
    genes = genes_of(result, group)
    values = {}
    for i in range(30):
        bmd = 2.0 + i
        values[genes[i]] = (bmd, bmd / 2, bmd * 2, 0.5, True)
    sets = {
        # genes 0, 1, 2: median BMD 3, BMDL 1.5; 3 of 3 measured.
        "low": genes[0:3],
        # genes 10 to 14: median 14.
        "middle": genes[10:15],
        # genes 0 and 1 and 58 unentered genes: 2 genes, never eligible.
        "thin": [*genes[0:2], *genes[60:118]],
    }
    return crafted(result, group, values), sets


def test_the_gene_set_rules_on_a_result_by_hand() -> None:
    result, sets = craft_sets(analysis(), "liver")
    points = points_of_departure(result, gene_sets=sets, n_random_collections=0, rng=1)
    summary = points.summary
    ntp = {name: summary[name][0] for name in summary.columns}
    assert ntp["rule"] == "ntp_2018" and ntp["point_of_departure"] == 3.0
    assert ntp["gene_set"] == "low" and ntp["n_active_gene_sets"] == 2.0
    assert ntp["median_bmdl"] == 1.5 and ntp["median_bmdu"] == 6.0
    etap = {name: summary[name][1] for name in summary.columns}
    assert etap["point_of_departure"] == 1.5 and etap["gene_set"] == "low"
    # The distribution rules on the 28 BMDs 2 to 29 below the top dose of 30: the 5th
    # percentile is the gene at floor(1.4) = 1, BMD 3; the 25th gene BMD 26; the
    # BMDs form one group, from 2.
    values = dict(
        zip(
            summary["rule"].tolist(),
            summary["point_of_departure"].tolist(),
            strict=True,
        )
    )
    assert values["5th_percentile"] == 3.0 and values["25th_gene"] == 26.0
    assert values["lowest_consistent_response_dose"] == 2.0
    assert math.isnan(ntp["random_collections_point_of_departure"])
    table = points.table("liver", "gene_sets")
    # thin's two genes have the median 2.5, below low's 3.
    assert table["gene_set"].tolist() == ["thin", "low", "middle"]
    assert not table["below_a_tenth_of_lowest_dose"].any()


def test_points_scale_with_the_doses() -> None:
    # The same genes with every BMD 1,000 times larger and doses 1,000 times larger
    # give every value 1,000 times larger with the same statuses: no rule holds a
    # threshold in absolute units.
    result = analysis()
    genes = genes_of(result, "liver")
    generator = np.random.default_rng(4)
    bmds = 10.0 ** generator.uniform(-1.3, 1.4, 40)
    sets = {
        f"s{k}": [genes[i] for i in generator.choice(60, 12, replace=False)]
        for k in range(15)
    }

    def points(factor: float) -> PointsOfDeparture:
        values = {
            genes[i]: (
                bmds[i] * factor,
                bmds[i] * factor / 3,
                bmds[i] * factor * 2,
                0.5,
                True,
            )
            for i in range(40)
        }
        found = crafted(result, "liver", values)
        if factor != 1.0:
            rebuild, args = found.__reduce__()
            summary, tables, fits, report, provenance, curves, doses, cube, design = (
                args
            )
            genes_table, fits_ = curves["liver"]
            curves = {
                "liver": (
                    genes_table,
                    dataclasses.replace(fits_, doses=fits_.doses * factor),
                )
            }
            doses = {
                "liver": dataclasses.replace(
                    doses["liver"],
                    lowest_dose=doses["liver"].lowest_dose * factor,
                    top_dose=doses["liver"].top_dose * factor,
                )
            }
            found = rebuild(
                summary, tables, fits, report, provenance, curves, doses, cube, design
            )
        return points_of_departure(
            found, gene_sets=sets, n_random_collections=200, rng=9
        )

    one, thousand = points(1.0), points(1000.0)
    assert one.summary["status"].tolist() == thousand.summary["status"].tolist()
    for name in (
        "point_of_departure",
        "median_bmd",
        "median_bmdl",
        "random_collections_point_of_departure",
    ):
        assert_allclose(thousand.summary[name], one.summary[name] * 1000.0, rtol=1e-10)
    assert_array_equal(
        thousand.summary["random_collections_p_value"],
        one.summary["random_collections_p_value"],
    )


def test_the_random_collections_do_not_depend_on_feature_order_or_other_cell_types() -> (
    None
):
    result = analysis(("liver", "kidney"))
    genes = genes_of(result, "liver")
    generator = np.random.default_rng(6)
    sets = {
        f"s{k}": [genes[i] for i in generator.choice(100, 15, replace=False)]
        for k in range(20)
    }
    values = {
        genes[i]: (1.0 + i, 0.5 + i / 2, 2.0 + 2 * i, 0.5, True) for i in range(35)
    }
    base = crafted(result, "liver", values)
    both = points_of_departure(
        base,
        gene_sets=sets,
        rules=["ntp_2018", "etap_2024"],
        n_random_collections=300,
        rng=2,
    )
    # The cube's features in another order: every number the same.
    cube = result.cube
    assert cube is not None
    order = np.random.default_rng(7).permutation(len(cube.features))
    other = dose_response(
        cube.select(features=order),
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="epa",
        bmr=BenchmarkResponse.sd(1.349),
        rng=1,
    )
    shuffled = points_of_departure(
        crafted(other, "liver", values),
        gene_sets=sets,
        rules=["ntp_2018", "etap_2024"],
        n_random_collections=300,
        rng=2,
    )
    alone = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="epa",
        bmr=BenchmarkResponse.sd(1.349),
        groups=["liver"],
        rng=1,
    )
    single = points_of_departure(
        crafted(alone, "liver", values),
        gene_sets=sets,
        rules=["ntp_2018", "etap_2024"],
        n_random_collections=300,
        rng=2,
    )
    rows = both.summary["group_id"] == "liver"
    assert np.isfinite(both.summary["random_collections_p_value"][rows]).all()
    for name in both.summary.columns:
        assert_array_equal(
            np.asarray(shuffled.summary[name])[rows],
            np.asarray(both.summary[name])[rows],
        )
        assert_array_equal(
            np.asarray(single.summary[name]), np.asarray(both.summary[name])[rows]
        )


def test_the_random_collections_draw_from_the_measured_genes_of_the_sets() -> None:
    # Three sets of 12 cover 35 of the cube's 120 genes, and 30 of those 35 entered:
    # a random set of 12 of the 35 nearly always holds 3 genes that entered, so
    # nearly every collection has an active set. Drawing the 12 from the cube's 120
    # measured genes would leave a set 3 genes on average, and a collection without
    # an active set would be common. The shares and the medians are compared with
    # sets drawn whole in the test.
    result = analysis()
    genes = genes_of(result, "liver")[:35]
    bmds = {gene: float(10 ** (-1 + 2 * i / 29)) for i, gene in enumerate(genes[:30])}
    values = {gene: (bmd, bmd / 2, bmd * 2, 0.5, True) for gene, bmd in bmds.items()}
    sets = {"a": genes[:12], "b": genes[11:23], "c": genes[23:]}
    universe = sorted({gene for members in sets.values() for gene in members})
    cube = result.cube
    assert cube is not None and len(universe) == 35 and len(cube.features) == 120
    runs = 1000
    summary = points_of_departure(
        crafted(result, "liver", values),
        gene_sets=sets,
        rules=["ntp_2018"],
        n_random_collections=runs,
        rng=5,
    ).summary
    theirs = direct_draws(
        [len(members) for members in sets.values()],
        universe,
        bmds,
        {gene: bmd / 2 for gene, bmd in bmds.items()},
        1.0,
        runs,
        6,
    )["ntp_2018"]
    share = float(summary["share_of_random_collections_with_a_value"][0])
    expected = float(np.isfinite(theirs).mean())
    assert share > 0.95 and expected > 0.95
    pooled = (share + expected) / 2
    se = math.sqrt(max(pooled * (1 - pooled), 1e-12) * 2 / runs)
    assert abs(share - expected) <= 4 * se + 1e-12
    held = theirs[np.isfinite(theirs)]
    boot = np.random.default_rng(7)
    medians = [np.median(boot.choice(held, held.size)) for _ in range(400)]
    se = float(np.std(medians, ddof=1)) * math.sqrt(2)
    assert (
        abs(summary["random_collections_point_of_departure"][0] - np.median(held))
        <= 4 * se
    )


def test_the_study_rule_takes_the_lowest_cell_type() -> None:
    result = analysis(("liver", "kidney"))
    liver, kidney = genes_of(result, "liver"), genes_of(result, "kidney")
    # Liver: set a of median BMD 4 and BMDL 0.5; kidney: set b of median BMD 3 and
    # BMDL 1.2. ETAP chooses by the median BMD, so kidney's 1.2, although liver's
    # median BMDL is lower; NTP takes kidney's 3.
    found = crafted(
        result,
        "liver",
        {liver[i]: (4.0, 0.5, 8.0, 0.5, True) for i in range(3)},
    )
    found = crafted(
        found,
        "kidney",
        {kidney[i]: (3.0, 1.2, 6.0, 0.5, True) for i in range(3, 6)},
    )
    sets = {"a": liver[:3], "b": kidney[3:6]}
    points = points_of_departure(
        found,
        gene_sets=sets,
        rules=["ntp_2018", "etap_2024", "25th_gene"],
        study_rule="lowest",
        n_random_collections=0,
    )
    study = points.study
    assert study is not None
    assert study["rule"].tolist() == ["ntp_2018", "etap_2024", "25th_gene"]
    assert study["group_id"].tolist()[:2] == ["kidney", "kidney"]
    assert_array_equal(study["point_of_departure"][:2], [3.0, 1.2])
    assert study["gene_set"].tolist()[:2] == ["b", "b"]
    assert_array_equal(study["n_cell_types"], [2, 2, 2])
    assert_array_equal(study["n_cell_types_compared"], [2, 2, 0])
    assert (
        study["status"][2] == NO_VALUE
        and study["reason"][2] == "no cell type has a value"
    )


def test_the_study_rule_reports_ntp_s_limit_and_etap_s_no_value() -> None:
    # Liver: set a of median BMD 0.05, below a tenth of the lowest dose 1, so NTP
    # reports the limit 0.1 and ETAP has no value, more than 3-fold below; kidney:
    # set b of median BMD 4. Both documents pick liver's lower set across cell types.
    result = analysis(("liver", "kidney"))
    liver, kidney = genes_of(result, "liver"), genes_of(result, "kidney")
    found = crafted(
        result, "liver", {liver[i]: (0.05, 0.02, 0.1, 0.5, True) for i in range(3)}
    )
    found = crafted(
        found, "kidney", {kidney[i]: (4.0, 2.0, 8.0, 0.5, True) for i in range(3, 6)}
    )
    points = points_of_departure(
        found,
        gene_sets={"a": liver[:3], "b": kidney[3:6]},
        rules=["ntp_2018", "etap_2024"],
        study_rule="lowest",
        n_random_collections=0,
    )
    study = points.study
    assert study is not None
    assert study["group_id"].tolist() == ["liver", "liver"]
    assert study["status"].tolist() == [CENSORED, NO_VALUE]
    assert study["point_of_departure"][0] == 0.1
    assert math.isnan(study["point_of_departure"][1])
    assert study["reason"][1] == (
        "in liver, the lowest median BMD, 0.05, lies more than 3-fold below the "
        "lowest dose, 1"
    )
    text = repr(points)
    assert "ntp_2018: < 0.1 in liver (2 of 2 cell types compared)" in text
    assert "etap_2024: no value: in liver, the lowest median BMD, 0.05" in text
    # Sets that never hold 3 entered genes: no cell type to compare.
    none = points_of_departure(
        found,
        gene_sets={"thin": [liver[0], kidney[3]]},
        rules=["ntp_2018"],
        study_rule="lowest",
        n_random_collections=0,
    ).study
    assert none is not None and none["status"].tolist() == [NO_VALUE]
    assert none["reason"][0] == (
        "no cell type has a gene set that meets the rule's criteria"
    )
    assert none["n_cell_types_compared"].tolist() == [0]


def test_cell_types_without_a_gate_or_benchmark_doses_say_why() -> None:
    # A rebuilt result whose liver lacks its gate's table, and one whose liver lacks
    # its benchmark doses: not analysed, with the result's own reason.
    result = analysis()
    rebuild, args = result.__reduce__()
    summary, tables, fits, report, provenance, curves, doses, cube, design = args
    no_gate = rebuild(
        summary,
        {key: t for key, t in tables.items() if key != ("liver", "gate")},
        fits,
        report,
        provenance,
        curves,
        doses,
        cube,
        design,
    )
    found = points_of_departure(no_gate, rules="25th_gene").summary
    assert found["status"].tolist() == ["not analysed"]
    with pytest.raises(KeyError) as error:
        no_gate.table("liver", "gate")
    assert found["reason"][0] == str(error.value.args[0])
    no_doses = rebuild(
        summary, tables, fits, report, provenance, curves, {}, cube, design
    )
    found = points_of_departure(no_doses, rules="25th_gene").summary
    assert found["status"].tolist() == ["not analysed"]
    with pytest.raises(KeyError) as error:
        no_doses.benchmark_doses("liver")
    assert found["reason"][0] == str(error.value.args[0])


def test_features_that_entered_without_an_id_say_so() -> None:
    # Every feature that enters lacks a symbol: no gene entered, and the reason says
    # why.
    result, _ = craft_sets(analysis(), "liver")
    cube = result.cube
    assert cube is not None
    rebuild, args = result.__reduce__()
    *head, _, design = args
    unnamed = cube.with_columns(features={"symbol": [None] * len(cube.features)})
    found = points_of_departure(
        rebuild(*head, unnamed, design), rules="25th_gene", id_column="symbol"
    ).summary
    assert found["status"].tolist() == ["no value"]
    assert found["reason"][0] == (
        "no gene entered: the 28 features that entered have no id in 'symbol'"
    )


def test_a_spline_df_the_doses_left_cannot_hold_says_why() -> None:
    # The vehicle is a group of its own, so the axis holds the 4 treated doses, and
    # spline_df 3 needs them all; without the top dose 3 remain.
    cube = series()
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="epa",
        bmr=BenchmarkResponse.sd(1.349),
        spline_df=3,
        rng=1,
    )
    without = points_of_departure(
        result, rules="25th_gene", without_top_dose=True
    ).without_top_dose
    assert without is not None
    assert without.summary["status"].tolist() == ["not analysed"]
    assert without.summary["reason"][0] == (
        "the analysis's spline_df of 3 needs 4 doses on the axis, and 3 remain "
        "without the top dose"
    )


def test_without_the_top_dose_is_a_run_without_it() -> None:
    result = analysis()
    genes = genes_of(result, "liver")
    sets = {f"s{k}": genes[k * 10 : k * 10 + 20] for k in range(10)}
    points = points_of_departure(
        result, gene_sets=sets, without_top_dose=True, n_random_collections=0, rng=1
    )
    without = points.without_top_dose
    assert without is not None and without.without_top_dose is None
    cube, design = result.cube, result.design
    assert cube is not None and design is not None
    kept = np.flatnonzero(np.asarray(design.samples["dose"]) < 30.0)
    again = dose_response(
        cube,
        Design(design.samples.take(kept), "~ 1"),
        dose=AXIS,
        models="epa",
        bmr=BenchmarkResponse.sd(1.349),
        rng=1,
    )
    expected = points_of_departure(again, gene_sets=sets, n_random_collections=0, rng=1)
    for name in (
        "point_of_departure",
        "status",
        "n_genes_entered",
        "gene_set",
        "top_dose",
    ):
        assert_array_equal(without.summary[name], expected.summary[name])
    assert without.summary["top_dose"][0] == 10.0
    assert without.table("liver", "genes").equals(expected.table("liver", "genes"))


def test_without_the_top_dose_drops_each_cell_type_s_own_top_dose() -> None:
    # The kidney keeps a tenth of its cells at 30 mg/kg, too few for a profile, so
    # its curves end at 10: without its top dose it ends at 3, and the liver at 10,
    # in one run for each top dose.
    cube, _ = simulate_dose_series(
        DOSES,
        replicates=3,
        cell_types=["liver", "kidney"],
        cells=[300.0, 60.0],
        n_genes=120,
        responsive=0.4,
        composition={"kidney": [1, 1, 1, 1, 0.1]},
        rng=11,
    )
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="epa",
        bmr=BenchmarkResponse.sd(1.349),
        rng=1,
    )
    points = points_of_departure(result, rules="25th_gene", without_top_dose=True)
    without = points.without_top_dose
    assert without is not None
    assert points.summary["top_dose"].tolist() == [30.0, 10.0]
    assert without.summary["top_dose"].tolist() == [10.0, 3.0]
    runs = without.provenance["runs"]
    assert [(run["top_dose"], run["groups"]) for run in runs] == [
        (30.0, ["liver"]),
        (10.0, ["kidney"]),
    ]
    assert [run["n_samples"] for run in runs] == [12, 9]


def test_without_the_top_dose_needs_3_treated_doses() -> None:
    cube, _ = simulate_dose_series(
        [0.0, 1.0, 3.0],
        replicates=3,
        cell_types=["liver"],
        cells=300.0,
        n_genes=60,
        rng=2,
    )
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="epa",
        bmr=BenchmarkResponse.sd(1.0),
        rng=1,
    )
    points = points_of_departure(result, without_top_dose=True)
    without = points.without_top_dose
    assert without is not None
    assert (without.summary["status"] == "not analysed").all()
    assert without.summary["reason"][0] == (
        "the cell type compares 2 treated doses; a run without the top dose needs 3"
    )


def test_cell_types_not_analysed_say_why() -> None:
    # Profiles of about 3 cells fall below min_cells, so the cell type is not tested:
    # not analysed, with the design check's reason, and no genes.
    cube, _ = simulate_dose_series(
        DOSES,
        replicates=3,
        cell_types=["liver", "rare"],
        cells=[300.0, 3.0],
        n_genes=60,
        rng=3,
    )
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="epa",
        bmr=BenchmarkResponse.sd(1.0),
        rng=1,
    )
    row = list(result.groups).index("rare")
    assert not result.summary["tested"][row]
    points = points_of_departure(result, rules="25th_gene")
    rare = points.summary.filter(group_id="rare")
    assert rare["status"][0] == "not analysed"
    assert rare["reason"][0] == result.summary["reason"][row]
    assert math.isnan(rare["n_genes_entered"][0])
    assert math.isnan(rare["lowest_dose"][0])
    with pytest.raises(KeyError, match="'rare' was not analysed"):
        points.table("rare", "genes")
    assert "rare: not analysed" in repr(points)


def test_a_cell_type_the_anova_test_stops_has_no_value() -> None:
    # Without responsive genes, ETAP's ANOVA pre-modelling test passes no gene, so the
    # cell type is inactive: no value under each rule, not "not analysed".
    cube, _ = simulate_dose_series(
        DOSES,
        replicates=3,
        cell_types=["liver"],
        cells=300.0,
        n_genes=60,
        responsive=0.0,
        rng=5,
    )
    result = dose_response(
        cube, Design(cube.samples, "~ 1"), dose=AXIS, rules="etap_2024", rng=1
    )
    assert result.summary["rule_set_status"][0].startswith("inactive")
    points = points_of_departure(
        result, gene_sets={"s": cube.features["feature_id"].tolist()[:10]}
    )
    assert (points.summary["status"] == NO_VALUE).all()
    assert set(points.summary["reason"].tolist()) == {
        "no gene entered: no gene passes the ANOVA pre-modelling test"
    }


def test_points_of_departure_refuses_what_it_cannot_read() -> None:
    result = analysis()
    cube = series()
    plain = dose_response(cube, Design(cube.samples, "~ 1"), dose=AXIS, rng=1)
    with pytest.raises(TypeError, match="result must be a DoseResponseResult"):
        points_of_departure(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="the result has no benchmark doses"):
        points_of_departure(plain)
    with pytest.raises(ValueError, match="unknown rule 'first_modes'.*first_mode"):
        points_of_departure(result, rules="first_modes")
    with pytest.raises(ValueError, match="chooses among gene sets; pass gene_sets"):
        points_of_departure(result, rules="etap_2024")
    with pytest.raises(ValueError, match="more than once"):
        points_of_departure(result, rules=["25th_gene", "25th_gene"])
    with pytest.raises(ValueError, match="rules is empty"):
        points_of_departure(result, rules=[])
    with pytest.raises(TypeError, match="rules must name rules as text"):
        points_of_departure(result, rules=[1])
    with pytest.raises(TypeError, match="rules must name a rule or list several"):
        points_of_departure(result, rules=3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="study_rule must be one of 'lowest', got 1"):
        points_of_departure(result, study_rule=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="id_column must be a str"):
        points_of_departure(result, id_column=3)  # type: ignore[arg-type]
    rebuild, args = result.__reduce__()
    with pytest.raises(ValueError, match="keeps no cube"):
        points_of_departure(rebuild(*args[:7], None, None))
    numbered = cube.with_columns(features={"rank": np.arange(len(cube.features))})
    with pytest.raises(TypeError, match="must hold gene ids as text, got dtype"):
        points_of_departure(rebuild(*args[:7], numbered, args[8]), id_column="rank")
    with pytest.raises(ValueError, match="no column 'symbols'.*symbol"):
        points_of_departure(result, id_column="symbols")
    with pytest.raises(ValueError) as error:
        points_of_departure(result, gene_sets={"s": ["nothing"]})
    assert str(error.value) == (
        "no gene of any set is among the cube's features column 'feature_id' (such as "
        "'gene_001', 'gene_002' and 'gene_003'), and the sets name genes such as "
        "'nothing'; pass id_column, the features column that names genes as the sets do"
    )
    with pytest.raises(
        ValueError, match="study_rule must be one of 'lowest', got 'lowest_cell_type'"
    ):
        points_of_departure(result, study_rule="lowest_cell_type")
    with pytest.raises(ValueError, match="n_random_collections must be at least 0"):
        points_of_departure(result, n_random_collections=-1)
    with pytest.raises(TypeError, match="n_random_collections must be an integer"):
        points_of_departure(result, n_random_collections=1.5)
    with pytest.raises(TypeError, match="without_top_dose must be True or False"):
        points_of_departure(result, without_top_dose="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        points_of_departure(result, rng=-1)
    with pytest.raises(TypeError, match="masked"):
        points_of_departure(
            result, rules=np.ma.masked_array(["25th_gene"], mask=[False])
        )
    with pytest.raises(TypeError, match="masked"):
        points_of_departure(
            result, n_random_collections=np.ma.masked_array(5, mask=False)
        )


def test_points_of_departure_read_back_and_pickle() -> None:
    result, sets = craft_sets(analysis(), "liver")
    points = points_of_departure(
        result, gene_sets=sets, study_rule="lowest", n_random_collections=20, rng=4
    )
    again = pickle.loads(pickle.dumps(points))
    assert again.summary.equals(points.summary)
    assert again.study is not None and points.study is not None
    assert again.study.equals(points.study)
    assert again.provenance == points.provenance
    assert again.table("liver", "gene_sets").equals(points.table("liver", "gene_sets"))
    assert again.gene_sets == points.gene_sets and again.result is not None
    rebuilt = PointsOfDeparture(points.summary, {}, points.provenance)
    assert rebuilt.result is None and rebuilt.study is None
    with pytest.raises(AttributeError, match="immutable"):
        points.summary = points.summary  # type: ignore[misc]
    with pytest.raises(TypeError, match="summary must be a Table"):
        PointsOfDeparture({}, {}, {})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="keyed by"):
        PointsOfDeparture(points.summary, {"liver": points.summary}, {})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="tables must be a mapping"):
        PointsOfDeparture(points.summary, [], {})  # type: ignore[arg-type]
    with pytest.raises(
        TypeError, match=r"tables\[\('liver', 'genes'\)\] must be a Table"
    ):
        PointsOfDeparture(points.summary, {("liver", "genes"): {}}, {})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="provenance must be a mapping"):
        PointsOfDeparture(points.summary, {}, [])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="result must be a DoseResponseResult or None"):
        PointsOfDeparture(points.summary, {}, {}, result=points.summary)  # type: ignore[arg-type]
    with pytest.raises(AttributeError, match="immutable"):
        del points.summary  # type: ignore[misc]
    with pytest.raises(TypeError, match="name must be a str"):
        points.table("liver", 1)  # type: ignore[arg-type]
    without_sets = points_of_departure(
        result, rules="25th_gene", n_random_collections=0
    )
    with pytest.raises(KeyError, match="no gene sets were given"):
        without_sets.table("liver", "gene_sets")
    with pytest.raises(ValueError, match="Out of range float"):
        PointsOfDeparture(points.summary, {}, {"x": math.nan})
    with pytest.raises(KeyError, match="no table 'gene_set'"):
        points.table("liver", "gene_set")
    with pytest.raises(KeyError, match="no cell type 'livr'.*liver"):
        points.table("livr", "genes")
    settings = points.settings
    assert settings["seed"] == 4 and settings["n_random_collections"] == 20
    assert json.loads(json.dumps(points.provenance)) == points.provenance


def test_the_printout_names_each_rule_s_value() -> None:
    result, sets = craft_sets(analysis(), "liver")
    text = repr(
        points_of_departure(result, gene_sets=sets, n_random_collections=0, rng=1)
    )
    assert "doses in mg/kg" in text
    assert "ntp_2018: 3 (set low)" in text and "etap_2024: 1.5 (set low)" in text
    assert "5th_percentile: 3" in text


def test_a_result_of_scores_is_refused() -> None:
    result = analysis()
    rebuild, args = result.__reduce__()
    provenance = dict(args[4]) | {"scores": {"type": "PathwayScores"}}
    scored = rebuild(*args[:4], provenance, *args[5:])
    with pytest.raises(
        ValueError, match="tests gene-set scores, whose curves are one per gene set"
    ):
        points_of_departure(scored)


def with_scaled_doses(
    result: DoseResponseResult, group: str, factor: float
) -> DoseResponseResult:
    """The result with one cell type's curve doses and BMD search limits scaled."""
    rebuild, args = result.__reduce__()
    summary, tables, fits, report, provenance, curves, doses, cube, design = args
    genes_table, fits_ = curves[group]
    curves = dict(curves)
    curves[group] = (
        genes_table,
        dataclasses.replace(fits_, doses=fits_.doses * factor),
    )
    doses = dict(doses)
    doses[group] = dataclasses.replace(
        doses[group],
        lowest_dose=doses[group].lowest_dose * factor,
        top_dose=doses[group].top_dose * factor,
    )
    rebuilt: DoseResponseResult = rebuild(
        summary, tables, fits, report, provenance, curves, doses, cube, design
    )
    return rebuilt


def test_the_study_rule_reads_the_chosen_cell_type_s_own_lowest_dose() -> None:
    # Liver's lowest dose 1, kidney's 10. Kidney's set has the lowest median BMD, 0.5:
    # below a tenth of kidney's lowest dose, so NTP reports kidney's limit 1, and more
    # than 3-fold below it, so ETAP has no value. Read against liver's lowest dose,
    # 0.5 would be a value under both.
    result = analysis(("liver", "kidney"))
    liver, kidney = genes_of(result, "liver"), genes_of(result, "kidney")
    found = crafted(
        result, "liver", {liver[i]: (4.0, 2.0, 8.0, 0.5, True) for i in range(3)}
    )
    found = crafted(
        found, "kidney", {kidney[i]: (0.5, 0.25, 1.0, 0.5, True) for i in range(3, 6)}
    )
    points = points_of_departure(
        with_scaled_doses(found, "kidney", 10.0),
        gene_sets={"a": liver[:3], "b": kidney[3:6]},
        rules=["ntp_2018", "etap_2024"],
        study_rule="lowest",
        n_random_collections=0,
    )
    assert points.summary["lowest_dose"].tolist() == [1.0, 1.0, 10.0, 10.0]
    study = points.study
    assert study is not None
    assert study["group_id"].tolist() == ["kidney", "kidney"]
    assert study["status"].tolist() == [CENSORED, NO_VALUE]
    assert study["point_of_departure"][0] == 1.0
    assert study["reason"][1] == (
        "in kidney, the lowest median BMD, 0.5, lies more than 3-fold below the lowest "
        "dose, 10"
    )


def test_the_study_rule_takes_the_first_of_tied_cell_types() -> None:
    # Liver and kidney with the same 30 genes and BMDs: every rule ties, and the study
    # takes liver, the first cell type of the result.
    result = analysis(("liver", "kidney"))
    shared = [
        g for g in genes_of(result, "liver") if g in set(genes_of(result, "kidney"))
    ]
    assert len(shared) >= 30
    values = {
        g: (1.0 + i, 0.5 + i / 2, 2.0 + 2 * i, 0.5, True)
        for i, g in enumerate(shared[:30])
    }
    found = crafted(crafted(result, "liver", values), "kidney", values)
    study = points_of_departure(
        found,
        gene_sets={"a": shared[:3], "b": shared[10:15]},
        study_rule="lowest",
        n_random_collections=0,
    ).study
    assert study is not None and study["rule"].tolist() == list(RULES)
    assert np.isfinite(study["point_of_departure"]).all()
    assert study["group_id"].tolist() == ["liver"] * len(RULES)
    assert study["n_cell_types_compared"].tolist() == [2] * len(RULES)


def test_random_collections_leave_out_entered_genes_in_no_set() -> None:
    # As the test of the measured genes of the sets, plus 5 genes that enter with BMDs
    # of 0.002 but lie in no set: the real sets never hold them, so the random
    # collections must not either, or their median would fall.
    result = analysis()
    genes = genes_of(result, "liver")[:40]
    bmds = {g: float(10 ** (-1 + 2 * i / 29)) for i, g in enumerate(genes[:30])}
    values = {g: (b, b / 2, b * 2, 0.5, True) for g, b in bmds.items()}
    for g in genes[35:40]:
        values[g] = (0.002, 0.001, 0.004, 0.5, True)
    sets = {"a": genes[:12], "b": genes[11:23], "c": genes[23:35]}
    universe = sorted({g for members in sets.values() for g in members})
    runs = 1000
    summary = points_of_departure(
        crafted(result, "liver", values),
        gene_sets=sets,
        rules=["ntp_2018"],
        n_random_collections=runs,
        rng=5,
    ).summary
    theirs = direct_draws(
        [len(m) for m in sets.values()],
        universe,
        bmds,
        {g: b / 2 for g, b in bmds.items()},
        1.0,
        runs,
        6,
    )["ntp_2018"]
    held = theirs[np.isfinite(theirs)]
    boot = np.random.default_rng(7)
    medians = [np.median(boot.choice(held, held.size)) for _ in range(400)]
    se = float(np.std(medians, ddof=1)) * math.sqrt(2)
    ours = float(summary["random_collections_point_of_departure"][0])
    assert abs(ours - float(np.median(held))) <= 4 * se
    assert summary["n_genes_entered"][0] == 35.0


def test_a_real_set_below_a_third_of_the_lowest_dose_is_compared_with_random_ones() -> (
    None
):
    # Set a holds 3 genes of BMD 0.05, below a third of the lowest dose 1, and set b 3
    # of BMD 4; every measured gene of the sets entered. ETAP has no value, and its
    # p-value counts the random collections in the same case, every collection
    # without a value: p = (1 + R (1 - share)) / (1 + R). NTP's limit, 0.1, is also
    # the median of the collections, printed as a limit.
    result = analysis()
    genes = genes_of(result, "liver")
    values = {g: (0.05, 0.02, 0.1, 0.5, True) for g in genes[:3]}
    values |= {g: (4.0, 2.0, 8.0, 0.5, True) for g in genes[3:6]}
    runs = 200
    points = points_of_departure(
        crafted(result, "liver", values),
        gene_sets={"a": genes[:3], "b": genes[3:6]},
        rules=["ntp_2018", "etap_2024"],
        n_random_collections=runs,
        rng=3,
    )
    summary = points.summary
    share = float(summary["share_of_random_collections_with_a_value"][1])
    assert summary["status"][1] == NO_VALUE and 0.1 < share < 0.5
    assert summary["random_collections_p_value"][1] == (1 + runs * (1 - share)) / (
        1 + runs
    )
    assert summary["random_collections_point_of_departure"][0] == 0.1
    text = " ".join(repr(points).split())
    assert "ntp_2018: < 0.1 (set a); random collections < 0.1," in text
    assert (
        "etap_2024: no value: the lowest median BMD, 0.05, lies more than 3-fold below "
        "the lowest dose, 1; random collections none in half"
    ) in text


def test_distribution_rules_give_statuses_against_the_lowest_dose() -> None:
    # 30 genes, lowest dose 1. BMDs 0.5, then 1.0 to 3.8: the 5th percentile (index
    # 1) and the lowest consistent response dose (a ratio of 2 splits 0.5 off) lie
    # exactly at the lowest dose, a value within the doses. Halved, they lie below it.
    result = analysis()
    genes = genes_of(result, "liver")
    for factor, status in ((1.0, "within the doses"), (0.5, "below the lowest dose")):
        bmds = factor * np.array([0.5, *(1.0 + 0.1 * np.arange(29))])
        values = {genes[i]: (b, b / 2, b * 2, 0.5, True) for i, b in enumerate(bmds)}
        summary = points_of_departure(
            crafted(result, "liver", values),
            rules=["5th_percentile", "lowest_consistent_response_dose"],
        ).summary
        assert summary["point_of_departure"].tolist() == [factor, factor]
        assert summary["status"].tolist() == [status, status]


def test_the_gate_path_reads_the_first_bmr() -> None:
    # The analysis asks for 1.349 SD, and its benchmark doses add the 1 SD
    # comparison; the genes enter at their 1.349 SD BMDs.
    result = analysis()
    genes = points_of_departure(result, rules="25th_gene").table("liver", "genes")
    first = result.table("liver", "benchmark_doses").filter(bmr="1.349 SD")
    at = dict(
        zip(
            first["feature_id"].tolist(), np.asarray(first["bmd"]).tolist(), strict=True
        )
    )
    assert len(genes) >= 3
    assert_array_equal(genes["bmd"], [at[f] for f in genes["feature_id"].tolist()])


def test_the_tenth_column_marks_sets_below_a_tenth_of_the_lowest_dose() -> None:
    # Lowest dose 1: a median of 0.05 lies below a tenth, 0.2 does not, though it lies
    # more than 3-fold below.
    result = analysis()
    genes = genes_of(result, "liver")
    values = {genes[i]: (0.05, 0.02, 0.1, 0.5, True) for i in range(3)}
    values |= {genes[i]: (0.2, 0.1, 0.4, 0.5, True) for i in range(3, 6)}
    table = points_of_departure(
        crafted(result, "liver", values),
        gene_sets={"low": genes[:3], "high": genes[3:6]},
        rules=["ntp_2018"],
        n_random_collections=0,
    ).table("liver", "gene_sets")
    marks = dict(
        zip(
            table["gene_set"].tolist(),
            table["below_a_tenth_of_lowest_dose"].tolist(),
            strict=True,
        )
    )
    assert marks == {"low": True, "high": False}


def test_rows_of_three_features_in_any_order_give_the_same_means() -> None:
    # Three rows of one gene, 0.1, 0.2 and 0.3: summed in row order their mean is
    # 0.19999999999999998 or 0.20000000000000004.
    def roll(order: list[int]) -> Table:
        bmd = np.array([0.1, 0.2, 0.3, 5.0, 6.0])[order]
        genes = Table(
            {
                "feature_id": np.array(["a", "a", "a", "b", "c"], dtype=object)[order],
                "bmd": bmd,
                "bmdl": bmd / 2,
                "bmdu": bmd * 2,
            }
        )
        return gene_set_benchmark_doses(
            genes, {"s": ["a", "b", "c"], "t": ["a"]}, measured_genes=["a", "b", "c"]
        )

    first = roll([0, 1, 2, 3, 4])
    for order in ([2, 1, 0, 3, 4], [1, 2, 0, 4, 3], [2, 0, 1, 3, 4]):
        assert roll(order).equals(first), order


@pytest.mark.parametrize(
    "options",
    [
        {
            "variance": "weighted",
            "bmr": [BenchmarkResponse.absolute(0.5), BenchmarkResponse.sd(1.349)],
            "flags": "ntp_2018",
        },
        {"bmr": BenchmarkResponse.sd(1.349), "selection": "bmds_2026"},
    ],
)
def test_the_run_without_the_top_dose_keeps_the_analysis_s_settings(
    options: dict[str, Any],
) -> None:
    # A result with a batch and weighted curves, two BMRs and NTP's flags, or BMDS's
    # model choice, against the series without its top dose run with the same options.
    cube = series()
    samples = cube.samples.with_columns({"lane": ["a", "b", "c"] * 5})
    options = options | {"models": "epa", "batch": "lane"}
    result = dose_response(cube, Design(samples, "~ 1"), dose=AXIS, rng=1, **options)
    without = points_of_departure(
        result, rules="25th_gene", without_top_dose=True
    ).without_top_dose
    assert without is not None
    kept = np.flatnonzero(np.asarray(samples["dose"]) < 30.0)
    reduced = Design(samples.take(kept), "~ 1")
    again = dose_response(cube, reduced, dose=AXIS, rng=1, **options)
    expected = points_of_departure(again, rules="25th_gene").table("liver", "genes")
    assert without.table("liver", "genes").equals(expected)
    # The options change the genes or their BMDs, so a run that lost them differs.
    plain = dose_response(
        cube, reduced, dose=AXIS, models="epa", bmr=BenchmarkResponse.sd(1.349), rng=1
    )
    assert len(expected) >= 1
    assert not expected.equals(
        points_of_departure(plain, rules="25th_gene").table("liver", "genes")
    )


def test_the_order_of_the_samples_leaves_the_points_of_departure() -> None:
    # The cube's samples in another order give the same genes, statuses, sets and
    # random collections, and values equal up to rounding, also without the top dose.
    cube = series()
    order = np.random.default_rng(8).permutation(len(cube.samples))
    sets = {
        f"s{k}": genes_of(analysis(), "liver")[k * 10 : k * 10 + 20] for k in range(10)
    }

    def points(data: Any) -> PointsOfDeparture:
        result = dose_response(
            data,
            Design(data.samples, "~ 1"),
            dose=AXIS,
            models="epa",
            bmr=BenchmarkResponse.sd(1.349),
            rng=1,
        )
        return points_of_departure(
            result,
            gene_sets=sets,
            without_top_dose=True,
            n_random_collections=200,
            rng=2,
        )

    one, other = points(cube), points(cube.select(samples=order))
    for found, again in ((one, other), (one.without_top_dose, other.without_top_dose)):
        assert found is not None and again is not None
        for name in (
            "status",
            "gene_set",
            "n_genes_entered",
            "random_collections_p_value",
        ):
            assert_array_equal(again.summary[name], found.summary[name])
        assert_allclose(
            again.summary["point_of_departure"],
            found.summary["point_of_departure"],
            rtol=1e-12,
        )
        assert again.table("liver", "genes")["feature_id"].tolist() == (
            found.table("liver", "genes")["feature_id"].tolist()
        )


def test_the_printout_says_whose_genes_entered_and_how() -> None:
    # An absolute BMR reads "at a change of", and flags the gate's path does not read
    # are named.
    cube = series()
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        models="epa",
        bmr=BenchmarkResponse.absolute(0.5),
        flags="ntp_2018",
        rng=1,
    )
    points = points_of_departure(result, rules="25th_gene")
    assert points.settings["genes"] == (
        "passing the gate with a BMD at a change of 0.5 below the top dose, a fit "
        "p-value above 0.1 and a BMDL above 0, the result's flags not applied"
    )
    # 28 features enter (BMDs 2 to 29 below the top dose 30): the first two share a
    # symbol and the third has none, which leaves 26 genes.
    result, _ = craft_sets(analysis(), "liver")
    genes = genes_of(result, "liver")
    cube = result.cube
    assert cube is not None
    symbols: dict[str, str | None] = {
        g: g for g in cube.features["feature_id"].tolist()
    }
    symbols[genes[1]], symbols[genes[2]] = genes[0], None
    rebuild, args = result.__reduce__()
    *head, _, design = args
    named = cube.with_columns(features={"symbol": list(symbols.values())})
    points = points_of_departure(
        rebuild(*head, named, design), rules="25th_gene", id_column="symbol"
    )
    assert (
        "liver: 26 genes (28 features entered; 1 without an id in 'symbol' left out; 1 "
        "averaged from several features)"
    ) in " ".join(repr(points).split())


def test_the_runs_without_the_top_dose_say_what_they_left_out() -> None:
    points = points_of_departure(analysis(), rules="25th_gene", without_top_dose=True)
    without = points.without_top_dose
    assert without is not None
    assert points.settings["top_dose_left_out"] is None
    assert without.settings["top_dose_left_out"] == {"liver": 30.0}
    assert "runs without each cell type's top dose: .without_top_dose" in repr(points)
    assert "without each cell type's top dose: 30 mg/kg in liver" in repr(without)


def test_tables_and_bounds_name_what_is_wrong() -> None:
    points = points_of_departure(analysis(), rules="25th_gene", n_random_collections=0)
    with pytest.raises(ValueError, match="the result has 2 tables; name one with name"):
        points.table("liver")
    genes = Table(
        {
            "feature_id": ["a", "b", "c"],
            "bmd": [1.0, 2.0, 3.0],
            "bmdl": [0.5, 0.0, 0.0],
            "bmdu": [2.0, 4.0, 6.0],
        }
    )
    with pytest.raises(ValueError) as error:
        gene_set_benchmark_doses(
            genes, {"s": ["a", "b"]}, measured_genes=["a", "b", "c"]
        )
    assert str(error.value) == (
        "a BMDL must be finite, above 0 and at most the BMD; a BMDL of 0 marks a bound "
        "not estimated: leave such genes out, as NTP and ETAP do; 2 rows fail, such as "
        "'b' and 'c'"
    )
    with pytest.raises(ValueError, match="1 row fails, such as 'a'$"):
        gene_set_benchmark_doses(
            genes.with_columns({"bmdl": [0.5, 1.0, 1.5], "bmdu": [0.5, 4.0, 6.0]}),
            {"s": ["a"]},
            measured_genes=["a", "b", "c"],
        )


def r_number(text: Any) -> float:
    """A number R wrote as text, NA as NaN."""
    return math.nan if text is None or text == "NA" else float(text)


def r_list(value: Any) -> list[Any]:
    """A vector R wrote: a list, one unboxed value, or nothing."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


@functools.cache
def fixture(name: str) -> Any:
    return json.loads((DATA / f"{name}.json").read_text())


def test_the_rules_against_r() -> None:
    # Gene tables at the rules' edges, written by validation/points_of_departure.py
    # with R's values of each rule coded from the texts: the roll-up by
    # gene_set_benchmark_doses and the documents' choice on the sets in the
    # collection's order, or the four rules on the distribution of BMDs.
    for case in fixture("rules")["cases"]:
        given, theirs = case["input"], case["r"]
        (cell,) = given["cells"]
        bmd = np.array([r_number(v) for v in cell["bmd"]])
        lowest = float(cell["lowest_dose"])
        if given["sets"] is None:
            for rule, their in theirs["values"].items():
                value, _, _ = distribution_value(rule, np.sort(bmd))
                expected = r_number(their["value"])
                assert math.isnan(value) == math.isnan(expected), (given["name"], rule)
                status = NO_VALUE if math.isnan(value) else status_of(value, lowest)
                assert status == their["status"], (given["name"], rule)
                if not math.isnan(value):
                    assert value == pytest.approx(expected, rel=1e-10), (
                        given["name"],
                        rule,
                    )
            continue
        genes = Table(
            {
                "feature_id": cell["ids"],
                "bmd": bmd,
                "bmdl": [r_number(v) for v in cell["bmdl"]],
                "bmdu": [r_number(v) for v in cell["bmdu"]],
            }
        )
        table = gene_set_benchmark_doses(
            genes, given["sets"], measured_genes=cell["measured"]
        )
        their_table = theirs["table"]
        held = {
            name: i
            for i, name in enumerate(r_list(their_table["set"]))
            if r_number(r_list(their_table["n"])[i]) > 0
        }
        assert sorted(held) == sorted(table["gene_set"].tolist()), given["name"]
        for j, name in enumerate(table["gene_set"].tolist()):
            i = held[name]
            assert table["n_genes"][j] == r_number(r_list(their_table["n"])[i])
            assert table["n_genes_measured"][j] == r_number(r_list(their_table["m"])[i])
            for column in ("median_bmd", "median_bmdl", "median_bmdu"):
                assert table[column][j] == pytest.approx(
                    r_number(r_list(their_table[column])[i]), rel=1e-10
                )
        position = {name: i for i, name in enumerate(table["gene_set"].tolist())}
        names = [name for name in given["sets"] if name in position]
        rows = [position[name] for name in names]
        for rule, their in theirs["values"].items():
            choice = choose_set(
                rule,
                *(
                    np.asarray(table[c])[rows]
                    for c in (
                        "n_genes",
                        "n_genes_measured",
                        "median_bmd",
                        "median_bmdl",
                        "median_bmdu",
                    )
                ),
                lowest,
            )
            assert choice.status == their["status"], (given["name"], rule)
            assert [names[i] for i in choice.sets] == r_list(their.get("sets"))
            expected = r_number(their["value"])
            assert math.isnan(choice.value) == math.isnan(expected)
            if not math.isnan(expected):
                assert choice.value == pytest.approx(expected, rel=1e-10)


def test_the_first_mode_against_r() -> None:
    # R's bw.nrd0 of the log10 BMDs, the first local maximum of R's density on its
    # grid, uniroot on the slope of the exact density next to it, and the genes
    # below the root of that slope at the next minimum.
    modes = fixture("rules")["modes"]
    assert len(modes) >= 10
    peaks = set()
    for mode in modes:
        bmds = np.sort([r_number(v) for v in mode["bmd"]])
        x = np.log10(bmds)
        found, genes = first_mode(bmds)
        assert silverman_bandwidth(x) == pytest.approx(
            r_number(mode["bandwidth"]), rel=1e-12
        )
        assert abs(math.log10(found) - r_number(mode["peak"])) <= r_number(mode["step"])
        assert found == pytest.approx(r_number(mode["value"]), rel=1e-9)
        assert genes == int(r_number(mode["peak_genes"]))
        peaks.add(genes == bmds.size)
    # Some vectors have a next minimum and some do not.
    assert peaks == {True, False}


@pytest.mark.parametrize("document", ["ntp_2018", "etap_2024"])
def test_the_roll_up_against_bmdexpress(document: str) -> None:
    # DE-71's probes that BMDExpress 2.30.520's filters passed, by GO's sets for rat:
    # BMDExpress's genes, All Genes (Platform), Percentage (printed to 2 decimals,
    # half to even) and medians of each set.
    found = fixture("bmdexpress")
    given = found["documents"][document]
    genes = Table(
        {
            "symbol": given["genes"]["symbol"],
            **{
                c: [r_number(v) for v in given["genes"][c]]
                for c in ("bmd", "bmdl", "bmdu")
            },
        }
    )
    table = gene_set_benchmark_doses(
        genes, given["sets"], measured_genes=found["platform"], id_column="symbol"
    )
    position = {name: i for i, name in enumerate(table["gene_set"].tolist())}
    assert len(given["bmdexpress"]) == 40
    for row in given["bmdexpress"]:
        i = position[row["set"]]
        assert sorted(table["genes"][i].split("; ")) == row["genes"]
        assert (
            table["n_genes"][i] == row["n"] and table["n_genes_measured"][i] == row["m"]
        )
        assert round(float(table["percent_coverage"][i]), 2) == r_number(row["percent"])
        ours = [table[c][i] for c in ("median_bmd", "median_bmdl", "median_bmdu")]
        assert_allclose(ours, [r_number(v) for v in row["medians"]], rtol=1e-12)


# The chapter's examples.


def chapter_section(label: str) -> str:
    return CHAPTER.read_text().split(f"({label})=")[1].split("\n(")[0]


def code_blocks(section: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", section, re.S)


def test_the_chapter_s_examples_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chapter's points of departure on the ETAP run of its rule sets' example:
    what it prints, and every number its text reads from the summary, the run without
    the top dose, the permutation check, the study's values and the records."""
    import cytepool

    series = code_blocks(CHAPTER.read_text())[0]
    namespace: dict[str, Any] = {"cp": cytepool}
    exec(series[: series.index("bmr = [")], namespace)  # noqa: S102
    exec(code_blocks(chapter_section("rule-sets"))[0], namespace)  # noqa: S102
    (roll_up,) = code_blocks(chapter_section("gene-set-benchmark-doses"))
    exec(roll_up, namespace)  # noqa: S102
    section = chapter_section("points-of-departure")
    blocks = code_blocks(section)
    assert len(blocks) == 2
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(blocks[0], namespace)  # noqa: S102
    pods = namespace["pods"]
    assert output.getvalue() == repr(pods) + "\n"
    assert "```text\n" + repr(pods) + "\n```" in section
    # The roll-up of the accepted genes is the cell type's table of gene sets.
    table = pods.table("hepatocyte", "gene_sets")
    kept = [c for c in table.columns if c != "below_a_tenth_of_lowest_dose"]
    assert namespace["sets"].equals(table.select(kept))
    prose = " ".join(section.split())
    summary = pods.summary

    def value(group: str, rule: str, column: str = "point_of_departure") -> float:
        rows = (summary["group_id"] == group) & (summary["rule"] == rule)
        return float(summary[column][int(np.flatnonzero(rows)[0])])

    def text(number: float) -> str:
        return f"{number:.3g}"

    hepatocyte = {rule: value("hepatocyte", rule) for rule in RULES}
    lowest, highest = min(hepatocyte.values()), max(hepatocyte.values())
    assert hepatocyte["etap_2024"] == lowest and hepatocyte["first_mode"] == highest
    genes = int(value("hepatocyte", "ntp_2018", "n_genes_entered"))
    sets = pods.table("hepatocyte", "gene_sets")
    chosen = summary["gene_set"][
        int(np.flatnonzero(summary["group_id"] == "hepatocyte")[0])
    ]
    row = int(np.flatnonzero(sets["gene_set"] == chosen)[0])
    assert (
        f"{genes} genes entered, and the six values span "
        f"{math.log10(highest / lowest):.1f} log10 units, from {text(lowest)} ug/kg "
        "under ETAP's rule, a median BMDL below the lowest dose of 0.01 ug/kg, to "
        f"{text(highest)} ug/kg under the first mode. The 5th percentile, "
        f"{text(hepatocyte['5th_percentile'])}, and NTP's rule, "
        f"{text(hepatocyte['ntp_2018'])}, read the low end of the BMDs; the lowest "
        "consistent response dose, "
        f"{text(hepatocyte['lowest_consistent_response_dose'])}, the 25th gene, "
        f"{text(hepatocyte['25th_gene'])}, and the first mode read their bulk. Both "
        f"gene-set rules chose `{chosen}`, one of the random sets, which holds "
        f"{int(sets['n_genes'][row])} of the {genes} genes, "
        f"{sets['percent_coverage'][row]:.0f}% of its {int(sets['n_genes_measured'][row])} "
        f"genes, among the {int(value('hepatocyte', 'etap_2024', 'n_active_gene_sets'))} sets "
        "that hold 3 genes or more"
    ) in prose
    assert chosen.startswith("random_")
    assert value("hepatocyte", "etap_2024") < value(
        "hepatocyte", "ntp_2018", "lowest_dose"
    )
    # Random gene sets.
    random_prose = " ".join(chapter_section("random-gene-sets").split())
    ntp_p = value("hepatocyte", "ntp_2018", "random_collections_p_value")
    etap_p = value("hepatocyte", "etap_2024", "random_collections_p_value")
    assert (
        f"random collections gave NTP's value of {text(hepatocyte['ntp_2018'])} or lower "
        "in about a quarter of draws (median "
        f"{text(value('hepatocyte', 'ntp_2018', 'random_collections_point_of_departure'))}, "
        f"p = {ntp_p:.2g}), as expected of a set drawn at random; ETAP's value, the same "
        f"set's median BMDL of {text(hepatocyte['etap_2024'])}, lay below most draws' "
        "(median "
        f"{text(value('hepatocyte', 'etap_2024', 'random_collections_point_of_departure'))}"
        f", p = {etap_p:.2g})"
    ) in random_prose
    assert 0.2 <= ntp_p <= 0.3 and etap_p < 0.05
    # The study's values.
    study_prose = " ".join(chapter_section("study-point-of-departure").split())
    study = pods.study
    by_rule = dict(zip(study["rule"].tolist(), range(len(study)), strict=True))
    assert set(study["n_cell_types_compared"].tolist()) == {2}
    assert set(study["n_cell_types"].tolist()) == {3}
    took = {rule: study["group_id"][i] for rule, i in by_rule.items()}
    assert [r for r in RULES if took[r] == "hepatocyte"] == [
        "ntp_2018",
        "etap_2024",
        "25th_gene",
    ]
    stellate = [
        text(float(study["point_of_departure"][by_rule[r]]))
        for r in ("5th_percentile", "first_mode", "lowest_consistent_response_dose")
    ]
    assert (
        "so each rule compared 2 of the 3 cell types: the gene-set rules and the 25th "
        "gene took the hepatocytes' values, and the 5th percentile, the first mode and "
        "the lowest consistent response dose the stellate cells', at "
        f"{stellate[0]}, {stellate[1]} and {stellate[2]} ug/kg"
    ) in study_prose
    # The figure.
    pytest.importorskip("matplotlib")
    exec(blocks[1], namespace)  # noqa: S102
    ax = namespace["ax"]
    assert ax.get_title() == "hepatocyte"
    ax.figure.clf()
    # The run without the top dose and the permutation check.
    checks = chapter_section("point-of-departure-checks")
    top_block, check_block = code_blocks(checks)
    exec(top_block, namespace)  # noqa: S102
    moved = namespace["moved"]

    def without(rule: str, column: str = "point_of_departure") -> float:
        rows = (moved["group_id"] == "hepatocyte") & (moved["rule"] == rule)
        return float(moved[column][int(np.flatnonzero(rows)[0])])

    assert value("stellate", "ntp_2018", "top_dose") == 10.0
    checks_prose = " ".join(checks.split())
    assert (
        f"without 30 ug/kg the hepatocytes' {int(without('ntp_2018', 'n_genes_entered'))} genes "
        f"moved the 25th gene from {text(hepatocyte['25th_gene'])} to "
        f"{text(without('25th_gene'))}, the first mode from "
        f"{text(hepatocyte['first_mode'])} to {text(without('first_mode'))} and the "
        "lowest consistent response dose from "
        f"{text(hepatocyte['lowest_consistent_response_dose'])} to "
        f"{text(without('lowest_consistent_response_dose'))}, while NTP's rule moved "
        f"from {text(hepatocyte['ntp_2018'])} to {text(without('ntp_2018'))}"
    ) in checks_prose
    peak = int(value("hepatocyte", "first_mode", "n_genes_in_first_mode"))
    assert (
        peak == genes
        and (
            f"The first mode's peak held all {peak} genes with the top dose and "
            f"{int(without('first_mode', 'n_genes_in_first_mode'))} of the "
            f"{int(without('ntp_2018', 'n_genes_entered'))} without it"
        )
        in checks_prose
    )
    exec(check_block, namespace)  # noqa: S102
    stage = namespace["check"].points_of_departure
    shares = dict(
        zip(
            stage["rule"].tolist(),
            stage["share_of_runs_with_a_point_of_departure"].tolist(),
            strict=True,
        )
    )
    assert shares["ntp_2018"] == shares["etap_2024"] == 1 / 20
    assert all(shares[rule] == 0.0 for rule in RULES[2:])
    assert stage["p_value"].tolist() == [1 / 21] * len(RULES)
    runs = namespace["check"].table("hepatocyte")
    for rule in ("ntp_2018", "etap_2024"):
        held = np.asarray(runs[f"point_of_departure_{rule}"])
        held = held[np.isfinite(held)]
        assert held.size == 1 and held[0] > hepatocyte[rule]
    assert (
        "the gene-set rules gave a value in 1 of the 20 runs, above the true one, and "
        "the other rules in none, so each p-value is 1/21, the smallest that 20 runs "
        "can give"
    ) in checks_prose
    # The records, written where the test runs.
    monkeypatch.chdir(tmp_path)
    records = chapter_section("dose-response-records")
    (record_block,) = code_blocks(records)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(record_block, namespace)  # noqa: S102
    etap = namespace["etap"]
    assert output.getvalue() == etap.methods_text(points_of_departure=pods) + "\n"
    manifest = namespace["manifest"]
    files = manifest["file"].tolist()
    tables = [f for f in files if f.endswith(".tsv")]
    rows = dict(zip(files, manifest["n_rows"].tolist(), strict=True))
    samples = etap.design_report.samples
    assert rows["samples.tsv"] == len(samples) and rows["rule_set.tsv"] == sum(
        len(etap.table(g, "rule_set")) for g in ("hepatocyte", "stellate")
    )
    records_prose = " ".join(records.split())
    assert (
        f"the directory holds {len(files)} files besides the manifest: the methods "
        f"paragraph, the records of the {len(etap.groups)} cell types, and "
        f"{len(tables)} tab-separated tables, from the {len(samples)} rows of "
        f"`samples.tsv`, one per sample and cell type, to the "
        f"{int(rows['rule_set.tsv']):,} of `rule_set.tsv`"
    ) in records_prose
    items = namespace["record"]["oecd_2023"]["items"]
    assert [n for n, item in items.items() if item["report"] == "NA"] == ["4.3.5.4"]
    refused = etap.record("cholangiocyte")["oecd_2023"]["items"]
    assert {n for n, item in refused.items() if item["report"] == "NA"} == {
        n for n in items if n.startswith(("4.3.4.", "4.3.5.", "4.3.6."))
    } - {"4.3.4.5"}
    filters = ("relevance", "spurious spike", "third quartile")
    statements = {
        group: {
            row["rule"]: row
            for row in etap.record(group, points_of_departure=pods)["r_odaf"]["rules"]
        }
        for group in ("hepatocyte", "stellate")
    }
    passing = {
        group: int(np.sum(etap.table(group, "rule_set")["passes_prefilter"]))
        for group in statements
    }
    hepatocyte_rows = statements["hepatocyte"]
    assert all(hepatocyte_rows[rule]["status"] == "met" for rule in filters)
    spikes = statements["stellate"]["spurious spike"]["n_selected_failing"]
    assert (
        f"In the hepatocytes all {passing['hepatocyte']} genes that pass ETAP's "
        "prefilter meet the three filters; in the stellate cells, "
        f"{spikes} of the {passing['stellate']} fail the spike rule"
    ) in records_prose
    assert statements["stellate"]["relevance"]["status"] == "met"
    assert statements["stellate"]["third quartile"]["status"] == "met"
    departures = " ".join(namespace["record"]["rule_set"]["departures"])
    assert (
        "animals_per_sex_and_dose (Sec. 3.4.2): required: 4 in each dose group"
    ) in departures
    assert "3 animals per dose group where ETAP asks for 4" in records_prose
    assert (tmp_path / "records" / "manifest.json").is_file()
