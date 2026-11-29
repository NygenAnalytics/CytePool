"""Transcriptomic points of departure on arrays: the rules that read one potency from the
benchmark doses (BMDs) of a cell type's genes, the roll-up of gene BMDs into gene sets,
and collections of random gene sets of the same sizes.

The rules (https://docs.nygen.io/CytePool/statistics/potency#points-of-departure), on
the BMDs b_1 <= ... <= b_n of the n genes that entered, with d the lowest positive dose:

- ``"ntp_2018"``: among the gene sets of at least 3 genes holding at least 5% of their
  annotated genes, the median BMD of the set of lowest median BMD; below d / 10 it is
  reported as d / 10, a limit, without BMDL or BMDU (NTP 2018, pp. 3 and 9).
- ``"etap_2024"``: among the gene sets of at least 3 genes, the median BMDL of the set
  of lowest median BMD, ties broken by the lowest median BMDL, then the most genes,
  then the highest coverage; no value when that median BMD lies below d / 3 (US EPA
  2024, Sec. 3.4.5.4 and 3.4.5.5).
- ``"5th_percentile"``: b at the 0-based index floor(0.05 n), CytePool's reading of
  Reardon et al.'s (2023) index floor(0.05 n), which does not say where counting
  starts.
- ``"25th_gene"``: b_25 (Reardon et al. 2023).
- ``"first_mode"``: the first local maximum of the Gaussian kernel density of the
  log10 BMDs, with Silverman's bandwidth (R's ``bw.nrd0``) (Reardon et al. 2023); the
  genes of its peak are those below the density's next minimum.
- ``"lowest_consistent_response_dose"``: the BMDs split where one is at least 1.66
  times the one below it (Crizer et al. 2021); the lowest BMD of the largest group, the
  lower group on a tie (Reardon et al. 2023).

The four rules without gene sets need at least 25 genes, the minimum Costa et al.
(2024) set for their first mode and percentiles, which CytePool extends to the lowest
consistent response dose.

Random collections (Costa et al. 2024) keep the number of sets and each set's number of
measured genes, and map genes to sets at random: each set draws its measured genes
from the measured genes of any set, CytePool's choice of pool, which Costa et al. do
not name, so it holds a hypergeometric number of the genes that entered, drawn
uniformly among them.

References:
    NTP (2018). NTP research report on National Toxicology Program approach to
    genomic dose-response modeling. NTP Research Report 5. National Institute of
    Environmental Health Sciences. doi:10.22427/ntp-rr-5

    US EPA (2024). Standard Methods for Development of EPA Transcriptomic Assessment
    Products (ETAPs). EPA/600/X-23/083, US Environmental Protection Agency, Office of
    Research and Development. doi:10.23645/epacomptox.25365496

    Reardon AJF, Farmahin R, Williams A, Meier MJ, Addicks GC, Yauk CL, Matteo G,
    Atlas E, Harrill J, Everett LJ, Shah I, Judson R, Ramaiahgari S, Ferguson SS,
    Barton-Maclaren TS (2023). From vision toward best practices: evaluating in vitro
    transcriptomic points of departure for application in risk assessment using a
    uniform workflow. Frontiers in Toxicology 5, 1194895. doi:10.3389/ftox.2023.1194895

    Crizer DM, Ramaiahgari SC, Ferguson SS, Rice JR, Dunlap PE, Sipes NS, Auerbach
    SS, Merrick BA, DeVito MJ (2021). Benchmark concentrations for untargeted
    metabolomics versus transcriptomics for liver injury compounds in in vitro liver
    models. Toxicological Sciences 181, 175-186. doi:10.1093/toxsci/kfab036

    Costa E, Johnson KJ, Walker CA, O'Brien JM (2024). Transcriptomic point of
    departure determination: a comparison of distribution-based and gene set-based
    approaches. Frontiers in Genetics 15, 1374791. doi:10.3389/fgene.2024.1374791
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from cytepool._jit import jit
from cytepool._rule_sets import (
    ETAP_2024,
    ETAP_NO_VALUE,
    NTP_2018,
    NTP_CENSORING,
    NTP_COVERAGE,
    SET_GENES,
)
from cytepool.stats._kernel_density import kernel_density_slope, silverman_bandwidth
from cytepool.stats.potency import BELOW, WITHIN

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

FIFTH_PERCENTILE = "5th_percentile"
TWENTY_FIFTH_GENE = "25th_gene"
FIRST_MODE = "first_mode"
CONSISTENT_RESPONSE = "lowest_consistent_response_dose"
SET_RULES = (NTP_2018, ETAP_2024)
"""The rules that read gene sets."""
DISTRIBUTION_RULES = (
    FIFTH_PERCENTILE,
    TWENTY_FIFTH_GENE,
    FIRST_MODE,
    CONSISTENT_RESPONSE,
)
"""The rules that read the distribution of the genes' BMDs."""
RULES = (*SET_RULES, *DISTRIBUTION_RULES)

MIN_GENES = 25
"""The genes a rule without gene sets needs (Costa et al. 2024)."""
CONSISTENT_RATIO = 1.66
"""A BMD at least this many times the one below it starts a new group (Crizer et al.
2021)."""
_MODE_STEPS = 50  # grid points per bandwidth that bracket the first mode
_MODE_REACH = 3.0  # bandwidths around each log10 BMD that the scan covers
_SMALL_SET = 32  # sets of up to this many genes are sorted by insertion
_MODE_TOLERANCE = 1e-12  # the first mode's location, in log10 units

CENSORED = "below a tenth of the lowest dose"
NO_VALUE = "no value"
NOT_ANALYSED = "not analysed"


def status_of(value: float, lowest_dose: float) -> str:
    """Where a value lies against the lowest positive dose."""
    return WITHIN if value >= lowest_dose else BELOW


# ---------------------------------------------------------------------------------------
# Genes
# ---------------------------------------------------------------------------------------


def averaged_by_gene(
    genes: IntArray, n_genes: int, bmd: FloatArray, bmdl: FloatArray, bmdu: FloatArray
) -> tuple[IntArray, FloatArray, FloatArray, FloatArray]:
    """The features' BMD, BMDL and BMDU averaged over each gene's features, as US EPA
    (2024, Sec. 3.4.5.4) and BMDExpress average a gene's probes.

    Args:
        genes: The gene of each feature, 0 to ``n_genes`` - 1.
        n_genes: The number of genes.
        bmd, bmdl, bmdu: Each feature's values.

    Returns:
        Each gene's number of features and its mean BMD, BMDL and BMDU; a gene without
        features gets 0 and NaN. The sums run in an order fixed by the values, so that
        the order of the features does not change them.
    """
    order = np.lexsort((bmdu, bmdl, bmd, genes))
    counts = np.bincount(genes, minlength=n_genes).astype(np.int64)
    means = []
    for values in (bmd, bmdl, bmdu):
        sums = np.zeros(n_genes)
        np.add.at(sums, genes[order], values[order])
        with np.errstate(invalid="ignore", divide="ignore"):
            means.append(sums / counts)
    return counts, means[0], means[1], means[2]


# ---------------------------------------------------------------------------------------
# Gene sets
# ---------------------------------------------------------------------------------------


def set_medians(offsets: IntArray, members: IntArray, values: FloatArray) -> FloatArray:
    """The median of each set's values, NaN for a set without members.

    Args:
        offsets: ``(n_sets + 1,)`` where each set's members start in ``members``.
        members: The positions in ``values`` of each set's members, set after set.
        values: The values of the genes.
    """
    sizes = np.diff(offsets)
    found = values[members]
    sets = np.repeat(np.arange(sizes.size), sizes)
    ordered = found[np.lexsort((found, sets))]
    medians = np.full(sizes.size, np.nan)
    held = sizes > 0
    low = offsets[:-1][held] + (sizes[held] - 1) // 2
    high = offsets[:-1][held] + sizes[held] // 2
    medians[held] = (ordered[low] + ordered[high]) / 2.0
    return medians


def eligible_sets(rule: str, n_genes: IntArray, n_measured: IntArray) -> BoolArray:
    """The sets that meet a document's criteria: at least 3 genes, and for NTP at least
    5% of the set's measured genes, tested in integers."""
    enough = n_genes >= SET_GENES
    if rule == NTP_2018:
        return np.asarray(enough & (100 * n_genes >= NTP_COVERAGE * n_measured))
    return np.asarray(enough)


def lowest_sets(
    eligible: BoolArray,
    median_bmd: FloatArray,
    median_bmdl: FloatArray,
    n_genes: IntArray,
    n_measured: IntArray,
) -> IntArray:
    """The eligible set of lowest median BMD, ties broken by the lowest median BMDL,
    then the most genes, then the highest coverage, with the sets still tied after it,
    in the collection's order."""
    found = np.flatnonzero(eligible)
    for key in (median_bmd, median_bmdl):
        values = key[found]
        found = found[values == values.min()]
    genes = n_genes[found]
    found = found[genes == genes.max()]
    coverage = n_genes[found] / n_measured[found]
    tied: IntArray = found[coverage == coverage.max()]
    return tied


@dataclass(frozen=True)
class SetChoice:
    """A document's choice among gene sets: the point of departure (NaN without one),
    its status and the reason for no value, the chosen set with the sets tied with it
    (empty without), the sets that met the criteria, and the chosen set's medians as
    the document reports them (NaN where it does not)."""

    value: float
    status: str
    reason: str
    sets: IntArray
    n_eligible: int
    median_bmd: float
    median_bmdl: float
    median_bmdu: float

    @property
    def compared(self) -> float:
        """The value as random collections and permuted runs compare it: -inf for
        ETAP's no value of a lowest median BMD more than 3-fold below the lowest dose,
        a potency below every value; else the value, NaN without one."""
        return -math.inf if math.isnan(self.value) and self.sets.size else self.value


def compared_values(
    values: FloatArray,
    statuses: npt.NDArray[np.object_],
    gene_sets: npt.NDArray[np.object_],
) -> FloatArray:
    """Points of departure as :attr:`SetChoice.compared` gives them, from rows of a
    summary: -inf where a rule chose a set but has no value, ETAP's case of a lowest
    median BMD more than 3-fold below the lowest dose."""
    found = np.array(values, dtype=np.float64)
    found[(statuses == NO_VALUE) & (gene_sets != "")] = -math.inf
    return found


def choose_set(
    rule: str,
    n_genes: IntArray,
    n_measured: IntArray,
    median_bmd: FloatArray,
    median_bmdl: FloatArray,
    median_bmdu: FloatArray,
    lowest_dose: float,
) -> SetChoice:
    """The point of departure of NTP 2018 or ETAP from the sets' genes and medians.

    NTP states no tie rule; its sets are ordered as ETAP orders them, which leaves the
    value unchanged, since tied sets share their median BMD.
    """
    eligible = eligible_sets(rule, n_genes, n_measured)
    count = int(np.count_nonzero(eligible))
    nan = math.nan
    if count == 0:
        needs = f"{SET_GENES} genes or more"
        if rule == NTP_2018:
            needs += f" and {NTP_COVERAGE}% of its measured genes"
        reason = f"no gene set holds {needs}"
        return SetChoice(nan, NO_VALUE, reason, np.zeros(0, np.int64), 0, nan, nan, nan)
    tied = lowest_sets(eligible, median_bmd, median_bmdl, n_genes, n_measured)
    first = int(tied[0])
    bmd, bmdl, bmdu = (
        float(median_bmd[first]),
        float(median_bmdl[first]),
        float(median_bmdu[first]),
    )
    if rule == NTP_2018:
        limit = lowest_dose / NTP_CENSORING
        if bmd < limit:
            return SetChoice(limit, CENSORED, "", tied, count, nan, nan, nan)
        return SetChoice(
            bmd, status_of(bmd, lowest_dose), "", tied, count, bmd, bmdl, bmdu
        )
    if bmd < lowest_dose / ETAP_NO_VALUE:
        reason = (
            f"the lowest median BMD, {bmd:.3g}, lies more than {ETAP_NO_VALUE}-fold "
            f"below the lowest dose, {lowest_dose:.3g}"
        )
        return SetChoice(nan, NO_VALUE, reason, tied, count, bmd, bmdl, bmdu)
    return SetChoice(
        bmdl, status_of(bmdl, lowest_dose), "", tied, count, bmd, bmdl, bmdu
    )


# ---------------------------------------------------------------------------------------
# Rules on the distribution of BMDs
# ---------------------------------------------------------------------------------------


def distribution_value(rule: str, bmds: FloatArray) -> tuple[float, str, float]:
    """A rule without gene sets on the genes' BMDs, sorted ascending: the value, or NaN
    and the reason for no value; and for the first mode the genes of its peak, NaN
    for the other rules and without a value."""
    n = bmds.size
    if n < MIN_GENES:
        genes = "no gene" if n == 0 else f"{n:,} gene{'' if n == 1 else 's'}"
        return math.nan, f"{genes} entered; the rule needs {MIN_GENES}", math.nan
    if rule == FIFTH_PERCENTILE:
        return float(bmds[n // 20]), "", math.nan
    if rule == TWENTY_FIFTH_GENE:
        return float(bmds[MIN_GENES - 1]), "", math.nan
    if rule == FIRST_MODE:
        value, peak = first_mode(bmds)
        return value, "", float(peak)
    return lowest_consistent_response_dose(bmds), "", math.nan


def first_mode(bmds: FloatArray) -> tuple[float, int]:
    """The first local maximum of the Gaussian kernel density of the log10 BMDs, sorted
    ascending, with Silverman's bandwidth, and the genes of its peak: those below the
    density's next minimum, every gene without one.

    Each turn of the density's slope is bracketed on a grid of a fiftieth of the
    bandwidth and found by bisection on the slope's sign. The grid covers three
    bandwidths around each gene, where every local maximum lies: at one, the
    density's second derivative is at most 0, so the kernel-weighted mean of the
    squared distances to the genes is at most the squared bandwidth, and some gene
    lies within one bandwidth. A grid over the whole range would hold billions of
    points where most BMDs nearly tie and the bandwidth shrinks with their spread.
    """
    x = np.log10(bmds)
    if x[-1] == x[0]:
        return float(bmds[0]), int(bmds.size)
    bandwidth = silverman_bandwidth(x)
    grid = _scan_grid(x, bandwidth)
    slope = kernel_density_slope(x, grid, bandwidth)
    peak = int(np.flatnonzero((slope[:-1] > 0.0) & (slope[1:] <= 0.0))[0])
    mode = _turn(x, float(grid[peak]), float(grid[peak + 1]), bandwidth, rising=True)
    troughs = np.flatnonzero((slope[:-1] <= 0.0) & (slope[1:] > 0.0))
    troughs = troughs[troughs > peak]
    if troughs.size == 0:
        return float(10.0**mode), int(x.size)
    k = int(troughs[0])
    trough = _turn(x, float(grid[k]), float(grid[k + 1]), bandwidth, rising=False)
    return float(10.0**mode), int(np.count_nonzero(x < trough))


def _scan_grid(x: FloatArray, bandwidth: float) -> FloatArray:
    """The points of a grid of a fiftieth of the bandwidth, from three bandwidths below
    the lowest log10 BMD, that lie within three bandwidths of a gene, in order."""
    step = bandwidth / _MODE_STEPS
    reach = _MODE_REACH * bandwidth
    start = x[0] - reach
    # Genes further apart than twice the reach split the grid into intervals.
    split = np.flatnonzero(np.diff(x) > 2.0 * reach)
    lows = np.concatenate(([x[0]], x[split + 1])) - reach
    highs = np.concatenate((x[split], [x[-1]])) + reach
    first = np.floor((lows - start) / step).astype(np.int64)
    last = np.ceil((highs - start) / step).astype(np.int64)
    points = np.unique(
        np.concatenate([np.arange(a, b + 1) for a, b in zip(first, last, strict=True)])
    )
    grid: FloatArray = start + step * points
    return grid


def _turn(
    x: FloatArray, low: float, high: float, bandwidth: float, *, rising: bool
) -> float:
    """The log10 dose in [low, high] where the density's slope changes sign, by
    bisection: from rising to falling (a maximum) or from falling to rising."""
    # Doubles are spaced below 1e-12 for every log10 dose a double holds (|x| < 309),
    # so the halving reaches the tolerance.
    while high - low > _MODE_TOLERANCE:
        middle = 0.5 * (low + high)
        if (kernel_density_slope(x, np.array([middle]), bandwidth)[0] > 0.0) == rising:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def lowest_consistent_response_dose(bmds: FloatArray) -> float:
    """The lowest BMD of the largest group of BMDs, sorted ascending, that no ratio of
    1.66 or more between neighbours splits; the lower group on a tie of sizes."""
    breaks = np.flatnonzero(bmds[1:] / bmds[:-1] >= CONSISTENT_RATIO) + 1
    starts = np.concatenate(([0], breaks))
    sizes = np.diff(np.concatenate((starts, [bmds.size])))
    return float(bmds[starts[int(np.argmax(sizes))]])


# ---------------------------------------------------------------------------------------
# Random collections
# ---------------------------------------------------------------------------------------


def random_collections(
    rules: tuple[str, ...],
    n_measured: IntArray,
    n_universe: int,
    bmd: FloatArray,
    bmdl: FloatArray,
    lowest_dose: float,
    n_collections: int,
    generator: np.random.Generator,
) -> dict[str, FloatArray]:
    """Each rule's point of departure in random collections of the sets' sizes: each
    collection's value, NaN without one, and -inf for ETAP's no value of a lowest
    median BMD more than 3-fold below the lowest dose (:attr:`SetChoice.compared`).

    Each set of a collection draws its ``n_measured`` genes from the ``n_universe``
    measured genes of any set, so it holds a hypergeometric number k of the K genes
    that entered among them, and those k are drawn uniformly from the K: the law of
    drawing the set's genes and keeping those that entered, at the cost of the k
    alone. The rules then read the collection as they read the real sets.

    Args:
        rules: Rules among ``SET_RULES``.
        n_measured: Each set's measured genes.
        n_universe: The measured genes of any set.
        bmd, bmdl: The BMD and BMDL of the K genes that entered among them, in a fixed
            order (by gene id), so that the draws do not depend on the features'.
        lowest_dose: The lowest positive dose.
        n_collections: The random collections.
        generator: The collections' random numbers.
    """
    found = {rule: np.full(n_collections, np.nan) for rule in rules}
    entered = bmd.size
    # A set of fewer than 3 measured genes never holds 3 genes.
    kept = np.flatnonzero(n_measured >= SET_GENES)
    if entered < SET_GENES or kept.size == 0:
        return found
    measured = n_measured[kept].astype(np.int64)
    median_bmd = np.empty(kept.size)
    median_bmdl = np.empty(kept.size)
    for run in range(n_collections):
        k = generator.hypergeometric(entered, n_universe - entered, measured).astype(
            np.int64
        )
        drawn = np.where(k >= SET_GENES, k, 0)
        starts = np.concatenate(([0], np.cumsum(drawn)[:-1])).astype(np.int64)
        total = int(drawn.sum())
        within = np.arange(total, dtype=np.int64) - np.repeat(starts, drawn)
        steps = generator.integers(0, entered - within).astype(np.int64)
        _random_medians(k, starts, steps, bmd, bmdl, median_bmd, median_bmdl)
        for rule in rules:
            choice = choose_set(
                rule, k, measured, median_bmd, median_bmdl, median_bmdl, lowest_dose
            )
            found[rule][run] = choice.compared
    return found


@jit
def _random_medians(
    k: IntArray,
    starts: IntArray,
    steps: IntArray,
    bmd: FloatArray,
    bmdl: FloatArray,
    median_bmd: FloatArray,
    median_bmdl: FloatArray,
) -> None:  # pragma: no cover - compiled; traced with NUMBA_DISABLE_JIT=1
    """The median BMD and BMDL of each set's k genes, drawn without replacement by a
    partial Fisher-Yates shuffle whose step i swaps position i with position i +
    ``steps``; NaN for a set of fewer than 3 genes. Starting from any order, the
    shuffle's first k positions are a uniform draw, so the order carries over."""
    order = np.arange(bmd.size)
    largest = 0
    for s in range(k.size):
        largest = max(largest, k[s])
    first = np.empty(largest)
    second = np.empty(largest)
    for s in range(k.size):
        size = k[s]
        if size < 3:
            median_bmd[s] = np.nan
            median_bmdl[s] = np.nan
            continue
        base = starts[s]
        for i in range(size):
            j = i + steps[base + i]
            held = order[i]
            order[i] = order[j]
            order[j] = held
            first[i] = bmd[order[i]]
            second[i] = bmdl[order[i]]
        median_bmd[s] = _median_of_first(first, size)
        median_bmdl[s] = _median_of_first(second, size)


@jit
def _median_of_first(
    values: FloatArray, size: int
) -> float:  # pragma: no cover - compiled; traced with NUMBA_DISABLE_JIT=1
    """The median of the first ``size`` values, which it sorts in place: by insertion
    for a small set, which most sets of random collections are, else by numpy's sort;
    the mean of the two middle values for an even size."""
    if size <= _SMALL_SET:
        for i in range(1, size):
            held = values[i]
            j = i - 1
            while j >= 0 and values[j] > held:
                values[j + 1] = values[j]
                j -= 1
            values[j + 1] = held
    else:
        values[:size].sort()
    return float((values[(size - 1) // 2] + values[size // 2]) / 2.0)


def random_summary(value: float, values: FloatArray) -> tuple[float, float, float]:
    """What random collections, or permuted runs, say of a point of departure, given as
    :attr:`SetChoice.compared` gives it: the median of their values where at least half
    of them have one (Costa et al. 2024), else NaN; the share with a value; and the
    p-value (1 + b) / (1 + R), b the R collections whose value is at most the real one.
    A collection without a value counts as above every value, and ETAP's case of a
    lowest median BMD more than 3-fold below the lowest dose (-inf) as below every
    value, the real one in that case included; NaN when the real rule has no value
    otherwise."""
    runs = values.size
    held = values[np.isfinite(values)]
    share = held.size / runs
    median = float(np.median(held)) if 2 * held.size >= runs else math.nan
    if math.isnan(value):
        return median, share, math.nan
    return median, share, (1 + int(np.count_nonzero(values <= value))) / (1 + runs)
