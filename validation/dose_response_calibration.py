"""Error rates and power of the dose tests at the designs of dose series, and the
coverage of the curves' bands, on series simulated from known curves.

A grid of designs simulated by ``simulate_dose_series``: dose groups K = 4 (the
vehicle and 0.1, 1 and 10 ug/kg) and 9 (the vehicle and 0.01 to 30 ug/kg in half-log
steps), 2 and 3 replicates per dose, a median of 100 cells per profile, one animal
per profile, 2 cell types of 1,000 genes, and the composition unchanged.
``dose_response`` runs with its defaults on each series: limma-voom, the tests the
design supports and the spline's default size.

- Null rows: 1,000 null datasets per design cell, in which no gene responds. For each
  test, the Kolmogorov-Smirnov distance between its p-values and the uniform
  distribution, the shares of p-values below 0.05 and 0.01, and the share of cell
  types with any call at 5% FDR within the cell type, the error a gate on the test
  would make. Then what the calls share: the share of cell types whose prior degrees
  of freedom are infinite, with a call by any test in those and in the others, and
  where the dose-group test's calls fall among the genes' true SDs between vehicle
  replicates (``expression_sd``).
- Power rows: 10 datasets per design cell, in which a fifth of the genes respond with
  the simulator's default shapes and maximal changes (0.5, 1 and 2 log2 units). For
  each test, the share of the responsive genes it calls at 5% FDR, by shape; the mean
  false discovery proportion, the share of calls that are flat genes, within and
  across cell types; and the spline's power by its number of columns, from 1 to the
  most the treated doses allow.
- Shape rows: the curves of named models on the power datasets of K = 9: for
  ``"epa"`` under constant, weighted and moderated variance and for ``"ll4"`` and
  ``"dromics"`` under weighted variance, among the responsive genes, the share whose
  best model by AICc contains the true shape (hill: hill and ll4; exponential:
  exponential_4 and exponential_5, and DRomics' exponential; linear: linear,
  polynomial_2 and power; power: power; log_gauss_probit: the log-Gauss-probit forms;
  frechet and step: none), the share whose best fit has the true direction or, for
  bells, turns, and the mean Akaike weight on the models that contain the true
  shape; for ``"dromics"``, the share of best fits that turn among the true bells, the
  other responsive genes and the flat ones, and the share of those turns that one
  dose group drives.
- Potency rows: the benchmark doses of the same ``"epa"`` curves under constant,
  weighted and moderated variance at a 1.1-fold change, ``bmr`` of a change of
  log2(1.1), among the genes whose true shape a model fitted at the cell type's doses
  contains (hill, exponential, linear and power curves, at 4 dose groups no Hill curve
  and at 3 only lines, since a model of p parameters needs K - p of at least 1) and
  whose true benchmark dose at that change (``bmd_fold_change``) lies within the
  doses: the share with a BMD, the median and interquartile range of log10 of the
  estimated over the true BMD, and one-sided BMDL and BMDU coverage of the true BMD,
  also by the gene's expected counts per profile at the vehicle (below 10, 10 to 100,
  100 or more), since the prior counts of log-CPM values compress the observed
  changes of genes with few counts, and by whether the best model contains the true
  shape; and log10 of the 1 SD BMD over the true BMD at one SD of true
  expression (``bmd_expression_sd``), as bias only, since the observed SD includes
  counting noise.
- Averaging rows: the same genes, datasets and change as the potency rows, under
  constant variance, read as curves averaged over the ``"epa"`` models by their Akaike
  weights (``model="average"``): the share with an averaged BMD within the doses, the
  median and interquartile range of log10 of the averaged over the true BMD, and the
  one-sided coverage of its bootstrap BMDL and BMDU from 100 resamples over the potency
  row's genes, a gene without an averaged BMD or a bound counting as not covered, and
  among the genes with an averaged BMD, beside the bootstrap bounds of the best model
  chosen again in each resample (``bounds="bootstrap"``) from the same resamples, by
  whether the best model contains the true shape and by expected counts per profile;
  the profile bounds are the potency row's.
- Target-dose rows: the ``"dosefinding"`` curves under weighted variance on the power
  datasets of K = 9, 25 genes per cell type and dataset whose true shape the set
  holds, Hill curves with an EC50 within the ED50's bounds and a slope from 0.5 to 10,
  and lines, with a true 1.1-fold change within the doses: the target dose of a change
  of log2(1.1) in each gene's true direction, whose true value is the gene's
  ``bmd_fold_change``, with its two-sided 95% bootstrap interval from 100 resamples, of
  the averaged curve and of the best model chosen again in each resample: the share
  found within the doses, the median log10 of the estimated over the true target dose,
  the coverage of each end and of the interval, and the share of open upper ends.
- Straight-line rows: lines with normal errors simulated directly at K = 9 x 3, whose
  one-sided BMDLs have exact references: Fieller's t-based bound for a change of 0.4
  and the noncentral t bound for 1.349 SD, each of which must cover the true BMD in 95%
  of datasets within 4 standard errors (calibrated), beside the coverage of
  ``benchmark_doses``'s profile-likelihood BMDL and BMDU of the line, and of the
  bound of a change held at 1.349 times the vehicle replicates' sample SD, which
  ignores that SD's error.
- Named-model rows: Hill curves with normal errors simulated directly at K = 9 x 3 and
  9 x 8, fitted with the ``"epa"`` set and read with the true model named
  (``model="hill"``), so that no model is chosen: one-sided BMDL and BMDU coverage of
  the true BMD at a change of 0.5 and at 1.349 SD, and how often BMDL to BMDU holds it,
  which shows what the chi-square threshold gives at few replicates when the model is
  right.
- EC50 rows: the ``"ll4"`` curves under constant variance on the power datasets of
  K = 9, read as EC50s (``table(group, "ec50s")``), among the genes whose true shape
  is a Hill curve with a true EC50 within the doses: the share with an EC50, the median
  and interquartile range of log10 of the estimated over the true EC50, and the
  coverage of the two-sided 95% interval, also among the genes whose true curve has
  two positive doses beyond each bend, at Sebaugh and McCray's (2003) bend points,
  and by expected counts per profile. And ll4 curves with normal errors simulated
  directly at K = 9 x 2 and 9 x 3, where the curve is the true model: the coverage of
  the interval for changes of 1 and 0.5 midway, a shallow change and a change near the
  top dose.
- Band rows: 12 datasets of K = 9 x 3 replicates, one cell type of 600 genes of which
  30% respond, with 3,000 cells per profile, so that counting compresses no change.
  At each treated dose, the share of the curves' pointwise 95% bands that hold the
  true change, for flat and responsive genes and by shape, against the band's own
  target, the spline fitted by least squares to the true means of the dose groups,
  and against each dose's 95% interval from the table of each dose.
- Multiple contrast rows: ``dunnett``, ``williams`` and ``mcp``, which take about a
  millisecond per gene, on the first 200 null datasets of each design cell
  (``--contrast-datasets``) and on the power datasets, with the rows of the other tests.
  A control row on the same null datasets: calls of each dose at an unadjusted p-value
  below 0.05, which must call a dose in most null cell types.
- Gate rows: the share of null cell types in which a gate passes any gene at 5% FDR:
  the default gate, the spline test, and the dose-group gate, counted on the null
  datasets above, and the gate of a 1.5-fold change by TREAT, on the same datasets.
  Each against 5% plus 4 binomial standard errors of the cell types it counts, 6.95%
  for the 2,000 cell types of 1,000 datasets: a check of the spline and fold-change
  gates at 3 replicates, and a known limit, printed with the bound, for the
  dose-group gate and at 2 replicates. Then ``permutation_check`` with 100 runs of the
  default gate on the first 100 null datasets of each design cell
  (``--check-datasets``): the mean share of its runs that pass genes against the
  default gate's share on the other null datasets, within 4 standard errors of the
  difference, and the share of cell types whose p-value is at most 0.05, at most 5%
  plus 4 binomial standard errors. A control row: the unadjusted Williams-type gate,
  any gene at a p-value below 0.05 with no adjustment across genes, on the multiple
  contrast tests' null datasets, must exceed 5% by more than 4 binomial standard
  errors of the cell types it counts. On the
  power datasets, the 1.5-fold gate's power by maximal change and its false discovery
  proportion, a false call being a gene whose true change never exceeds 1.5-fold at
  the cell type's doses, and the check's p-values. And the design of Lee et al.
  (2024), vehicle-only data placed in 4 mock dose groups of 6 samples, 200 datasets:
  the default gate's share, and the share with a gene at an unadjusted Williams-type
  p-value below 0.05 and a change of 1.5-fold at a dose, the prefilter of their
  study (information).
- Stage-wise rows: the calls of ``lowest_effective_doses`` with the spline as gate,
  on the power datasets. The overall false discovery proportion, the share of the genes
  called with a false call, a flat gene's or a call at a dose where the true change is
  exactly 0, as below a step's dose; the share of false gene-dose calls among all of
  them; the share of the genes the screen calls that get a lowest effective dose; and
  the lowest effective dose against the gene's true 1.1-fold benchmark dose.

The release grid (``--full``) reads each default against the decision rules of the
validation plan. It crosses the dose ladders K = 3 (the vehicle with 0.1 and 10
ug/kg), 4 (0.1, 1 and 10), 6 (0.1 to 10 in half-log steps) and 9 (the ladder above),
2, 3 and 4 replicates per dose, a median of 30, 100 and 500 cells per profile, one
animal per profile or donors whose cells take every dose (``donor_sd=0.25``, the design
``~ donor``), and the composition unchanged or the first cell type halved at the top
dose: 144 design cells, numbered from 100. Each runs the null rows on 417 null
datasets, ``permutation_check`` on the first 20 and the one-sided default gate, the
Williams-type test of a rise (``direction="up"``), on the first 200; and the power,
gate and shape rows on 10 power datasets, with ``"epa"`` under constant variance in the
cells of one animal per profile, which has no design with donor terms, under weighted
and moderated variance everywhere, ``"ll4"`` and ``"dromics"`` under weighted variance
at 6 and 9 dose groups, and the bootstrap bounds of the averaged curves and of the best
model chosen again on the first 20 admitted genes of each cell type and dataset. The
multiple contrast, target-dose, EC50 and other rows of the grid above do not run. The
twelve design cells of one K and one number of replicates make a design, and the
decision rows that pool them follow its cells: per gate, the share of null cell types
with a gene passing, and for the spline and dose-group gates the mean false discovery
proportion on the power datasets, each the mean of one value per dataset with its
standard error between datasets (SD / sqrt(N)), met when the one-sided 95% bound, the
mean plus t(0.95, N - 1) standard errors, is at most 6%; and per variance mode and
kind of bound, BMDL coverage of the true 1.1-fold benchmark dose over the genes the
potency rows admit, a gene without a benchmark dose covering nothing, met when the mean
less t(0.95, N - 1) standard errors is at least 93%, the donor cells' coverage standing
beside as information. Every other row of the release grid is information, and the
decision rows print "met" or "not met" without failing the run. The vehicle-only
design runs after the first design at 30 and 500 cells per profile, 100 datasets each.

Seeds: ``numpy.random.default_rng([20261201, kind, design_cell, dataset])``, with kind 0
for power, 1 for null, 2 for the band's and 4 for the vehicle-only datasets, the design
cells numbered in the order of the grid, as each row prints (from 100 in the release
grid, so that no seed meets the grid above), the band's and the vehicle-only design
numbered 0, and the release grid's vehicle-only designs 1 and 2; the multiple contrast
tests of a dataset take their seed from kind 3, the permutation checks theirs from
kind 5, the straight lines from kind 6 with the true BMD's case, the named Hill curves
from kind 7 with the replicates, and the ll4 curves with normal errors from kind 8
with the design and the curve. Each estimate comes with its Monte Carlo standard
error between datasets and, for shares of p-values and coverages, the binomial bound
of that error, which p-values that a dataset's moderation ties together exceed. In the
grid above every row is information but the spline and fold-change gates' rows at 3
replicates, the permutation check's rows, the control rows and the straight lines'
exact references, which fail the run when they fail.

Requirements:
    Python 3.13 with numpy and numba, and scipy for the straight lines' references,
    run from the repository root.

Usage:
    PYTHONPATH=. python validation/dose_response_calibration.py
    PYTHONPATH=. python validation/dose_response_calibration.py --null-datasets 100
    PYTHONPATH=. python validation/dose_response_calibration.py --contrast-datasets 50
    PYTHONPATH=. python validation/dose_response_calibration.py --check-datasets 20
    PYTHONPATH=. python validation/dose_response_calibration.py --full --designs 9x3
"""

import argparse
import sys
import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cytepool.benchmark_responses import BenchmarkResponse
from cytepool.design import Design
from cytepool.dose_axes import DoseAxis
from cytepool.dose_responses import dose_response
from cytepool.permutation_checks import permutation_check
from cytepool.simulated_dose_series import simulate_dose_series
from cytepool.stats.distributions import t_ppf
from cytepool.stats.multiple_contrasts import stage_wise_adjusted_p_values
from cytepool.stats.potency import _benchmark_doses, _target_doses

SEED = 20261201
POWER, NULL, BAND, CONTRASTS, VEHICLE_ONLY, CHECKS, LINES, NAMED, EC50_CURVES = range(9)
FDR = 0.05
AXIS = DoseAxis("dose", unit="ug/kg", metric="administered")
DOSES = {
    3: [0.0, 0.1, 10.0],
    4: [0.0, 0.1, 1.0, 10.0],
    6: [0.0, 0.1, 0.3, 1.0, 3.0, 10.0],
    9: [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
}
GROUPS = (4, 9)
REPLICATES = (2, 3)
CELLS = 100.0
CELL_TYPES = 2
GENES = 1000
RESPONSIVE = 0.2
POWER_DATASETS = 10
TESTS = ("spline", "nonlinearity", "linear_trend", "dose_groups")
CONTRAST_TESTS = ("dunnett", "williams", "mcp")
BAND_DATASETS = 12
BAND_CELLS = 3000.0
BAND_GENES = 600
BAND_RESPONSIVE = 0.3
FOLD_CHANGE = 1.5
CHECK_RUNS = 100
# The vehicle-only design of Lee et al. (2024): 4 mock dose groups of 6 samples.
VEHICLE_ONLY_DOSES = [0.0, 0.1, 1.0, 10.0]
VEHICLE_ONLY_REPLICATES = 6
VEHICLE_ONLY_DATASETS = 200
# The benchmark response of the truth's bmd_fold_change, a 1.1-fold change.
POTENCY_CHANGE = float(np.log2(1.1))
# The resamples of the averaging and target-dose rows, and the genes of each cell type
# of the target-dose rows.
AVERAGING_RESAMPLES = 100
TARGET_GENES = 25
COUNT_STRATA = ((0.0, 10.0), (10.0, 100.0), (100.0, np.inf))
LINE_DATASETS = 4000
LINE_SD = 0.3
LINE_CHANGE = 0.4
LINE_SD_MULTIPLE = 1.349
LINE_BMDS = (1.0, 10.0)
# Hill curves g + v x^n / (k^n + x^n), the model named, with normal errors.
NAMED_HILL = {"g": 6.0, "v": 1.0, "k": 1.0, "n": 1.5}
NAMED_CHANGE = 0.5
NAMED_DATASETS = 2000
NAMED_REPLICATES = (3, 8)
BEND = 4.6805  # Sebaugh and McCray's (2003) bend points, at EC50 BEND^(+-1/slope)
# ll4 curves with normal errors of SD 0.25 from a level of 6 at dose 0: (label, slope,
# change, EC50), the curve the true model.
EC50_CURVES_TRUE = (
    ("a change of 1 midway", 1.5, 1.0, 0.3),
    ("a change of 0.5 midway", 1.5, 0.5, 0.3),
    ("a shallow change of 1", 0.8, 1.0, 0.3),
    ("a change of 1 near the top dose", 1.5, 1.0, 5.0),
)
EC50_SD = 0.25
EC50_GENES = 2000
# The release grid (--full): every dose ladder, 2 to 4 replicates, three cell counts,
# one animal per profile or donors whose cells take every dose, and the composition
# unchanged or the first cell type halved at the top dose. Its design cells are
# numbered from 100, so that no seed meets the grid above.
FULL_REPLICATES = (2, 3, 4)
FULL_CELLS = (30.0, 100.0, 500.0)
FULL_DONOR_SD = 0.25
DEPLETED = 0.5  # the factor on the first cell type's cells at the top dose
FULL_NUMBER = 100
FULL_NULL_DATASETS = 417  # 5,004 per design of one K and one number of replicates
FULL_CHECK_DATASETS = 20
FULL_VEHICLE_ONLY_CELLS = (30.0, 500.0)
FULL_VEHICLE_ONLY_DATASETS = 100
# The genes per cell type and dataset that the bootstrap bounds of the release grid
# read, the most costly rows per gene.
FULL_BOOTSTRAP_GENES = 20
# The decision rules of the validation plan: the upper one-sided 95% bound of a false
# discovery rate at a nominal 5% is at most 6%, and the lower one-sided 95% bound of
# BMDL coverage at a nominal 95% at least 93%.
DECISION_RATE = 0.06
DECISION_COVERAGE = 0.93


@dataclass(frozen=True)
class DesignCell:
    number: int
    groups: int  # K, the vehicle included
    replicates: int
    cells: float = CELLS
    donors: bool = False  # donors whose cells take every dose, in place of one animal
    depleted: bool = False  # the first cell type halved at the top dose

    @property
    def in_release_grid(self) -> bool:
        """Whether the cell belongs to the release grid (``--full``), whose rows are
        information and whose designs the decision rows read."""
        return self.number >= FULL_NUMBER

    @property
    def label(self) -> str:
        if not self.in_release_grid:
            return f"K = {self.groups}, {self.replicates} replicates (design cell {self.number})"
        return (
            f"{self.design}, {self.cells:g} cells, "
            + ("donors crossed with dose" if self.donors else "one animal per profile")
            + (", the first cell type halved at the top dose" if self.depleted else "")
            + f" (design cell {self.number})"
        )

    @property
    def design(self) -> str:
        """The design that pools the cells of one K and one number of replicates."""
        return f"K = {self.groups}, {self.replicates} replicates"

    @property
    def formula(self) -> str:
        return "~ donor" if self.donors else "~ 1"


def grid(full: bool = False) -> list[DesignCell]:
    if not full:
        return [
            DesignCell(number, groups, replicates)
            for number, (groups, replicates) in enumerate(
                (k, r) for k in GROUPS for r in REPLICATES
            )
        ]
    return [
        DesignCell(FULL_NUMBER + number, groups, replicates, cells, donors, depleted)
        for number, (groups, replicates, cells, donors, depleted) in enumerate(
            (k, r, c, d, p)
            for k in sorted(DOSES)
            for r in FULL_REPLICATES
            for c in FULL_CELLS
            for d in (False, True)
            for p in (False, True)
        )
    ]


def designs(cells: list[DesignCell]) -> dict[str, list[DesignCell]]:
    """The design cells by the design they pool, in the order of the grid."""
    pooled: dict[str, list[DesignCell]] = {}
    for cell in cells:
        pooled.setdefault(cell.design, []).append(cell)
    return pooled


def series(cell: DesignCell, kind: int, dataset: int) -> tuple[Any, Any]:
    rng = np.random.default_rng([SEED, kind, cell.number, dataset])
    composition = None
    if cell.depleted:
        composition = {"cell_type_1": [1.0] * (cell.groups - 1) + [DEPLETED]}
    return simulate_dose_series(
        DOSES[cell.groups],
        replicates=cell.replicates,
        cell_types=CELL_TYPES,
        cells=cell.cells,
        n_genes=GENES,
        responsive=RESPONSIVE if kind == POWER else 0.0,
        donor_sd=FULL_DONOR_SD if cell.donors else None,
        composition=composition,
        rng=rng,
    )


def analyse(cube: Any, formula: str = "~ 1", **options: Any) -> Any:
    return dose_response(cube, Design(cube.samples, formula), dose=AXIS, **options)


# The curves' shapes: which models of each set contain each true shape.
CONTAINING = {
    "epa": {
        "hill": ("hill",),
        "exponential": ("exponential_4", "exponential_5"),
        "linear": ("linear", "polynomial_2", "power"),
        "power": ("power",),
    },
    "ll4": {"hill": ("ll4",)},
    "dromics": {
        "hill": ("ll4",),
        "exponential": ("exponential",),
        "linear": ("linear",),
        "log_gauss_probit": (
            "log_gauss_probit",
            "log_gauss_probit_monotone",
            "log_gauss_probit_symmetric",
        ),
    },
}
CURVE_RUNS = (
    ("epa", "constant"),
    ("epa", "weighted"),
    ("epa", "moderated"),
    ("ll4", "constant"),
    ("ll4", "weighted"),
    ("dromics", "weighted"),
)


# The decision rows of the release grid.


@dataclass
class Decisions:
    """What the decision rows of one design read, the design that pools the design
    cells of one K and one number of replicates per dose.

    ``null`` holds, per gate, each null dataset's share of its 2 cell types in which
    the gate passes a gene at 5% FDR, and ``fdp``, per gate, each power dataset's
    mean false discovery proportion over its cell types. ``coverage`` holds, per
    variance mode or kind of bound and whether the cells come from donors crossed
    with dose, each power dataset's counts of the genes the coverage rule admits
    (their true shape contained in a model fitted at the cell type's doses and their
    true benchmark dose within the doses) and of those whose BMDL holds the true
    BMD, beside the same among the genes with a benchmark dose and among the genes
    that pass the default gate.
    """

    null: dict[str, list[float]] = field(default_factory=dict)
    fdp: dict[str, list[float]] = field(default_factory=dict)
    coverage: dict[tuple[str, bool], list[tuple[int, ...]]] = field(
        default_factory=dict
    )


def count_shares(counts: list[tuple[int, ...]], column: int) -> list[float]:
    """Per dataset, the share of a pair of counts of ``Decisions.coverage``, over the
    datasets with any."""
    return [
        found / total
        for found, total in ((c[column], c[column + 1]) for c in counts)
        if total
    ]


# The structures of the replicates, which name the coverage rows: constant variance
# refits each gene against dose alone, so it has no design with donor terms.
ONE_ANIMAL = "one animal per profile"
DONORS = "donors crossed with dose"
# The gates whose error rate the null and power rows read, in the order they print.
GATE_LABELS = {
    "spline": "the default gate, the spline test,",
    "williams_up": "the one-sided default gate, the Williams-type test of a rise,",
    "dose_groups": "the dose-group gate",
    "fold_change": f"the {FOLD_CHANGE:g}-fold gate, by TREAT,",
}
# The null datasets of each design cell on which the release grid runs the one-sided
# default gate, whose Williams-type test costs about a millisecond per gene.
FULL_DIRECTION_DATASETS = 200


def decision_rows(design: str, found: Decisions) -> list[tuple[str, ...]]:
    """The decision rows of one design: the null share and the false discovery
    proportion of each gate, and BMDL coverage of each variance mode and kind of
    bound. Every row prints "met" or "not met", but the coverage rows of donors'
    cells, which are information, and none fails the run."""
    rows = []
    for values_of, kind, what in (
        (
            found.null,
            NULL,
            "under the null, the share of cell types with a gene passing",
        ),
        (
            found.fdp,
            POWER,
            "on the power datasets, the mean false discovery proportion",
        ),
    ):
        for gate, label in GATE_LABELS.items():
            if gate not in values_of:
                continue
            text, rule, outcome = decision(values_of[gate], DECISION_RATE, "at most")
            rows.append(
                (
                    f"{design}, every cell count, structure and composition: {label} at "
                    f"5% FDR {what}",
                    f"seed [{SEED}, {kind}, design cell, dataset]",
                    text,
                    rule,
                    outcome,
                )
            )
    for (kind, donors), counts in found.coverage.items():
        text, rule, outcome = decision(
            count_shares(counts, 0), DECISION_COVERAGE, "at least"
        )
        with_bmd = np.mean(count_shares(counts, 2))
        gated = count_shares(counts, 4)
        admitted = sum(c[1] for c in counts)
        reached = sum(c[3] for c in counts)
        # Constant variance refits against dose alone, so it runs on the design cells
        # of one animal per profile; the donor cells' rows stand beside it.
        rows.append(
            (
                f"{design}, every cell count and composition, {kind}, "
                f"{DONORS if donors else ONE_ANIMAL}: one-sided BMDL coverage of the "
                "true 1.1-fold benchmark dose, a gene without a benchmark dose "
                "covering nothing",
                f"seed [{SEED}, {POWER}, design cell, dataset]",
                f"{text}; among the genes with a benchmark dose {with_bmd:.4f} "
                f"({reached:,} of {admitted:,} admitted genes reached the benchmark "
                f"response); among the genes that pass the default gate "
                + (f"{np.mean(gated):.4f}" if gated else "no genes")
                + f" ({len(counts)} datasets)",
                "n/a" if donors else rule,
                "info" if donors else outcome,
            )
        )
    return rows


# The null rows.


@dataclass
class Null:
    """The p-values of each test over the null datasets of a design cell, and per
    dataset and cell type, the shares below the thresholds and any call."""

    p_values: dict[str, list[np.ndarray]] = field(default_factory=dict)
    shares: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    any_call: dict[str, list[bool]] = field(default_factory=dict)
    # Per cell type: infinite prior degrees of freedom, and a call by any test; per
    # call of the dose-group test, the quantile of the gene's true SD among the genes
    # tested in its cell type.
    infinite_prior: list[bool] = field(default_factory=list)
    called_by_any: list[bool] = field(default_factory=list)
    sd_quantiles: list[float] = field(default_factory=list)
    # Per dataset and gate, whether each cell type's gate passes a gene; per cell
    # type of the checked datasets, the share of the check's runs that pass genes
    # and its p-value.
    gates: dict[str, list[list[bool]]] = field(default_factory=dict)
    check_shares: list[list[float]] = field(default_factory=list)
    check_p_values: list[float] = field(default_factory=list)


def null_rows(
    cell: DesignCell,
    datasets: int,
    checked: int,
    decisions: Decisions | None = None,
) -> list[tuple[str, ...]]:
    found = Null()
    for dataset in range(datasets):
        cube, truth = series(cell, NULL, dataset)
        result = analyse(cube, cell.formula)
        changes = analyse(
            cube, cell.formula, tests="dose_groups", gate={"fold_change": FOLD_CHANGE}
        )
        for gate, source in (
            ("spline", result),
            ("dose_groups", result),
            ("fold_change", changes),
        ):
            # With the vehicle and 2 doses the spline test asks the dose groups'
            # question and runs in its place, so that gate has no row in a design of
            # 3 dose groups; elsewhere a cell type that keeps 3 is left out alone.
            if gate == "dose_groups" and all(
                (group, "dose_groups") not in result.tables for group in result.groups
            ):
                continue
            found.gates.setdefault(gate, []).append(
                [gate_calls(source, group, gate) for group in result.groups]
            )
        if cell.in_release_grid and dataset < FULL_DIRECTION_DATASETS:
            # The default gate with a direction is the one-sided Williams-type test.
            rise = analyse(
                cube,
                cell.formula,
                tests=("williams",),
                direction="up",
                rng=contrast_seed(cell, dataset),
            )
            found.gates.setdefault("williams_up", []).append(
                [gate_calls(rise, group, "williams_up") for group in rise.groups]
            )
        if dataset < checked:
            check = permutation_check(
                result, n_permutations=CHECK_RUNS, rng=check_seed(cell, dataset)
            )
            found.check_shares.append(
                check.summary["share_of_runs_with_passing_genes"].tolist()
            )
            found.check_p_values += check.summary["p_value"].tolist()
        for (group, test), table in result.tables.items():
            if test in ("each_dose", "gate"):
                continue
            p = np.asarray(table["p_value"], dtype=float)
            found.p_values.setdefault(test, []).append(p)
            found.shares.setdefault(test, []).append(
                (float(np.mean(p < 0.05)), float(np.mean(p < 0.01)))
            )
            called = bool(np.any(np.asarray(table["adjusted_p_value"]) <= FDR))
            found.any_call.setdefault(test, []).append(called)
        for row, group in enumerate(result.groups):
            if (group, "dose_groups") not in result.tables:
                continue
            found.infinite_prior.append(bool(np.isinf(result.summary["df_prior"][row])))
            found.called_by_any.append(
                any(
                    bool(np.any(np.asarray(table["adjusted_p_value"]) <= FDR))
                    for (owner, test), table in result.tables.items()
                    if owner == group and test not in ("each_dose", "gate")
                )
            )
            tested = result.table(group, "dose_groups")
            genes = truth.table(group)
            sd = dict(
                zip(
                    genes["feature_id"].tolist(),
                    np.asarray(genes["expression_sd"], dtype=float).tolist(),
                    strict=True,
                )
            )
            values = np.array([sd[gene] for gene in tested["feature_id"].tolist()])
            quantile = (np.argsort(np.argsort(values)) + 0.5) / values.size
            calls = np.asarray(tested["adjusted_p_value"]) <= FDR
            found.sd_quantiles.extend(quantile[calls].tolist())
    if decisions is not None:
        for gate, calls in found.gates.items():
            decisions.null.setdefault(gate, []).extend(
                dataset_shares(np.array(calls, dtype=float)).tolist()
            )
    rows = summary_rows(cell, found, TESTS, datasets)
    rows.append(
        (
            f"{cell.label}: what the null calls share, {datasets:,} datasets",
            f"seed [{SEED}, {NULL}, {cell.number}, dataset]",
            null_calls(found),
            "n/a",
            "info",
        )
    )
    return rows + gate_null_rows(cell, found, datasets, checked)


def null_bound(cell_types: int) -> float:
    """The largest share of null cell types with a call that is in line with 5%: 5%
    plus 4 binomial standard errors of the cell types counted."""
    return float(0.05 + 4 * np.sqrt(0.05 * 0.95 / cell_types))


def decision(values: list[float], limit: float, side: str) -> tuple[str, str, str]:
    """A decision rule of the validation plan, read from one value per dataset: the
    mean, its standard error between datasets (SD / sqrt(N)), the one-sided 95% bound
    at t(0.95, N - 1) standard errors above the mean for a rate and below it for a
    coverage, and whether the rule is met. Datasets, not genes or cell types, are the
    unit, since moderation ties the genes of a dataset together."""
    array = np.asarray(values, dtype=float)
    if array.size < 2 or not np.all(np.isfinite(array)):
        raise ValueError(
            "a decision reads 2 or more finite values, one per dataset; got "
            f"{array.size} values, {int(np.count_nonzero(~np.isfinite(array)))} of "
            "them not finite"
        )
    mean = float(np.mean(array))
    error = float(np.std(array, ddof=1) / np.sqrt(array.size))
    reach = float(t_ppf(0.95, array.size - 1)) * error
    bound = mean + reach if side == "at most" else mean - reach
    met = bound <= limit if side == "at most" else bound >= limit
    text = (
        f"{mean:.4f} (SE between datasets {error:.4f}, {array.size:,} datasets); "
        f"one-sided 95% bound {bound:.4f}"
    )
    return text, f"{side} {limit:.2f}", "met" if met else "not met"


def tested_groups(result: Any) -> list[str]:
    """The cell types a result tested: samples that support only description get no
    test and no gate, which the release grid meets in its smallest design cells,
    where a dose group can lose its second profile."""
    return [
        group
        for group, tested in zip(
            result.groups, result.summary["tested"].tolist(), strict=True
        )
        if tested
    ]


def gate_calls(result: Any, group: str, gate: str) -> float:
    """Whether a gate passes a gene of a cell type at 5% FDR: the result's own gate,
    or the gate of the dose groups' test, whose adjusted p-values it calls. NaN in a
    cell type that was not tested, or whose gate did not run because its test needs
    more dose groups than the cell type keeps, which the shares leave out."""
    if gate == "dose_groups":
        if (group, "dose_groups") not in result.tables:
            return float("nan")
        table = result.table(group, "dose_groups")
        return float(np.any(np.asarray(table["adjusted_p_value"]) <= FDR))
    row = result.groups.index(group)
    passing = float(result.summary["n_genes_passing_gate"][row])
    return float(passing > 0) if np.isfinite(passing) else float("nan")


def check_seed(cell: DesignCell, dataset: int) -> np.random.Generator:
    """The generator from which a dataset's permutation check draws its seed."""
    return np.random.default_rng([SEED, CHECKS, cell.number, dataset])


def share_text(calls: np.ndarray) -> tuple[float, float, str]:
    """The share of cell types with a call over datasets x cell types, its standard
    error between datasets, and the text of both with the binomial bound. Cell types
    in which the gate's test did not run are NaN and count in neither."""
    counted = int(np.count_nonzero(~np.isnan(calls)))
    if not counted:
        raise ValueError(
            "the gate's test ran in no cell type of any dataset, so no share exists"
        )
    per_dataset = dataset_shares(calls)
    share = float(np.nanmean(calls))
    between = float(np.std(per_dataset, ddof=1) / np.sqrt(per_dataset.size))
    binomial = float(np.sqrt(share * (1 - share) / counted))
    text = (
        f"{share:.4f} (SE between datasets {between:.4f}; binomial {binomial:.4f}, "
        f"{counted:,} cell types)"
    )
    if counted < calls.size:
        text += (
            f"; {calls.size - counted:,} of {calls.size:,} cell types, in which the "
            "gate's test did not run, are left out"
        )
    return share, between, text


def dataset_shares(calls: np.ndarray) -> np.ndarray:
    """Per dataset, the share of its cell types with a call, over the cell types and
    datasets in which the gate's test ran."""
    rows = np.asarray(calls, dtype=float)
    kept = rows[~np.all(np.isnan(rows), axis=1)]
    return np.nanmean(kept, axis=1)


def gate_null_rows(
    cell: DesignCell, found: Null, datasets: int, checked: int
) -> list[tuple[str, ...]]:
    """The gates' shares of null cell types with a gene passing, and the permutation
    check's agreement with the default gate's share."""
    rows = []
    reference = f"seed [{SEED}, {NULL}, {cell.number}, dataset]"
    for gate, label in GATE_LABELS.items():
        if gate not in found.gates:
            continue
        calls = np.array(found.gates[gate], dtype=float)
        share, _, text = share_text(calls)
        bound = null_bound(calls.size)
        # The dose-group gate exceeds the bound at 3 replicates too.
        known = cell.replicates < 3 or gate == "dose_groups"
        if share <= bound:
            result = "pass"
        else:
            result = "known limit" if known else "FAIL"
        rows.append(
            (
                f"{cell.label}: {label} at 5% FDR under the null, {len(calls):,} "
                "datasets: cell types with a gene passing",
                reference,
                text,
                f"at most {bound:.4f}",
                result,
            )
        )
    if not checked:
        return rows
    per_cell_type = np.array(found.check_shares, dtype=float)
    mean = float(np.mean(per_cell_type))
    error = float(np.std(np.mean(per_cell_type, axis=1), ddof=1) / np.sqrt(checked))
    # The default gate's share on the datasets the check did not run on, which are
    # independent of the check's.
    others = np.array(found.gates["spline"][checked:], dtype=float)
    null, null_error, _ = share_text(others)
    bound = 4 * np.sqrt(error**2 + null_error**2)
    difference = abs(mean - null)
    rows.append(
        (
            f"{cell.label}: permutation_check, {CHECK_RUNS} runs of the default gate "
            f"on the first {checked:,} null datasets: the mean share of runs that pass "
            f"genes, against the default gate's share on the other {len(others):,}",
            f"seed [{SEED}, {CHECKS}, {cell.number}, dataset]",
            f"{mean:.4f} (SE {error:.4f}) against {null:.4f} (SE {null_error:.4f}); "
            f"difference {difference:.4f}",
            f"at most {bound:.4f}",
            "pass" if difference <= bound else "FAIL",
        )
    )
    p = np.array(found.check_p_values, dtype=float)
    share = float(np.mean(p <= 0.05))
    limit = null_bound(p.size)
    rows.append(
        (
            f"{cell.label}: permutation_check on the same datasets: cell types with a "
            "p-value at most 0.05",
            f"seed [{SEED}, {CHECKS}, {cell.number}, dataset]",
            f"{share:.4f} ({p.size:,} cell types); p-values of 1 in {np.mean(p == 1):.3f}",
            f"at most {limit:.4f}",
            "pass" if share <= limit else "FAIL",
        )
    )
    return rows


def summary_rows(
    cell: DesignCell, found: Null, tests: tuple[str, ...], datasets: int
) -> list[tuple[str, ...]]:
    """Per test: the Kolmogorov-Smirnov distance, the shares of p-values below 0.05
    and 0.01, and the share of cell types with a call."""
    rows = []
    for test in tests:
        if test not in found.p_values:
            continue
        p = np.sort(np.concatenate(found.p_values[test]))
        n = p.size
        cumulative = np.arange(1, n + 1) / n
        distance = float(max(np.max(cumulative - p), np.max(p - (cumulative - 1 / n))))
        shares = np.array(found.shares[test])
        calls = np.array(found.any_call[test], dtype=float)
        parts = [f"KS distance {distance:.4f} ({n:,} p-values)"]
        for column, threshold in enumerate((0.05, 0.01)):
            share = float(np.mean(p < threshold))
            between = float(np.std(shares[:, column], ddof=1) / np.sqrt(len(shares)))
            bound = float(np.sqrt(threshold * (1 - threshold) / n))
            parts.append(
                f"below {threshold:g}: {share:.4f} (SE {between:.4f}; binomial "
                f"{bound:.4f})"
            )
        share = float(np.mean(calls))
        error = float(np.sqrt(share * (1 - share) / calls.size))
        parts.append(
            f"cell types with a call at 5% FDR: {share:.3f} (SE {error:.3f}, "
            f"{calls.size:,} cell types)"
        )
        rows.append(
            (
                f"{cell.label}: {test} under the null, {datasets:,} datasets",
                f"seed [{SEED}, {NULL}, {cell.number}, dataset]",
                "; ".join(parts),
                "n/a",
                "info",
            )
        )
    return rows


def null_calls(found: Null) -> str:
    """The prior degrees of freedom of the cell types with a call, and where the
    dose-group test's calls fall among the genes' true SDs."""
    infinite = np.array(found.infinite_prior, dtype=bool)
    called = np.array(found.called_by_any, dtype=float)
    quantiles = np.array(found.sd_quantiles)
    with_infinite = f"{np.mean(called[infinite]):.3f}" if infinite.any() else "none"
    others = f"{np.mean(called[~infinite]):.3f}" if (~infinite).any() else "none"
    parts = [
        f"prior df infinite in {np.mean(infinite):.3f} of {infinite.size:,} cell "
        f"types, with a call by any test at 5% FDR in {with_infinite} of those and "
        f"{others} of the others",
        f"dose-group test: {quantiles.size:,} calls"
        + (
            f", {np.mean(quantiles >= 0.9):.2f} of them among the tenth of the genes "
            "tested of largest true SD between vehicle replicates"
            if quantiles.size
            else ""
        ),
    ]
    return "; ".join(parts)


def contrast_seed(cell: DesignCell, dataset: int) -> np.random.Generator:
    """The generator from which dose_response draws the seed of a dataset's multiple
    contrast tests."""
    return np.random.default_rng([SEED, CONTRASTS, cell.number, dataset])


def contrast_null_rows(cell: DesignCell, datasets: int) -> list[tuple[str, ...]]:
    """The multiple contrast tests on the first null datasets of a design cell, and
    the control row of each dose's calls at an unadjusted 0.05."""
    found = Null()
    any_dose = []
    unadjusted = []  # a gene at a Williams-type p-value below 0.05, unadjusted
    for dataset in range(datasets):
        cube, _ = series(cell, NULL, dataset)
        result = analyse(
            cube, cell.formula, tests=CONTRAST_TESTS, rng=contrast_seed(cell, dataset)
        )
        for group in result.groups:
            for test in CONTRAST_TESTS:
                table = result.table(group, test)
                p = np.asarray(table["p_value"], dtype=float)
                found.p_values.setdefault(test, []).append(p)
                found.shares.setdefault(test, []).append(
                    (float(np.mean(p < 0.05)), float(np.mean(p < 0.01)))
                )
                calls = np.asarray(table["adjusted_p_value"]) <= FDR
                found.any_call.setdefault(test, []).append(bool(np.any(calls)))
            each = np.asarray(result.table(group, "each_dose")["p_value"], dtype=float)
            any_dose.append(bool(np.any(each < 0.05)))
            williams = np.asarray(result.table(group, "williams")["p_value"])
            unadjusted.append(bool(np.any(williams < 0.05)))
    rows = summary_rows(cell, found, CONTRAST_TESTS, datasets)
    share = float(np.mean(any_dose))
    rows.append(
        (
            f"{cell.label}: a call of each dose at an unadjusted p-value below 0.05, "
            f"under the null, {datasets:,} datasets",
            f"seed [{SEED}, {NULL}, {cell.number}, dataset]",
            f"cell types with a call: {share:.3f} ({len(any_dose):,} cell types)",
            "above 0.5",
            "control" if share > 0.5 else "FAIL",
        )
    )
    share = float(np.mean(unadjusted))
    bound = null_bound(len(unadjusted))
    rows.append(
        (
            f"{cell.label}: the unadjusted Williams-type gate, a gene at a p-value below "
            f"0.05 with no adjustment across genes, under the null, {datasets:,} datasets",
            f"seed [{SEED}, {NULL}, {cell.number}, dataset]",
            f"cell types with a gene passing: {share:.3f} ({len(unadjusted):,} cell "
            "types)",
            f"above {bound:.4f}",
            "control" if share > bound else "FAIL",
        )
    )
    return rows


# The power rows.


def called(table: Any, column: str = "adjusted_p_value") -> set[str]:
    rows = np.asarray(table[column]) <= FDR
    return set(np.asarray(table["feature_id"])[rows].tolist())


def mean_text(values: list[float]) -> str:
    """The mean of one value per cell type and dataset, with its standard error."""
    if not values:
        return "no cell type was tested"
    array = np.asarray(values)
    error = np.std(array, ddof=1) / np.sqrt(array.size)
    return f"{np.mean(array):.3f} (SE {error:.3f})"


def power_rows(
    cell: DesignCell, decisions: Decisions | None = None
) -> list[tuple[str, ...]]:
    # Per test and shape: the share called in each cell type of each dataset.
    power: dict[tuple[str, str], list[float]] = {}
    within: dict[str, list[float]] = {}
    across: dict[str, list[float]] = {}
    by_size: dict[int, list[float]] = {}
    sizes: list[int] = []
    for dataset in range(POWER_DATASETS):
        cube, truth = series(cell, POWER, dataset)
        result = analyse(cube, cell.formula)
        calls_across: dict[str, tuple[int, int]] = {}
        per_dataset: dict[str, list[float]] = {}
        for group in tested_groups(result):
            table = truth.table(group)
            shape = dict(
                zip(table["feature_id"].tolist(), table["shape"].tolist(), strict=True)
            )
            change = dict(
                zip(
                    table["feature_id"].tolist(),
                    np.abs(table["max_log2_change"]).tolist(),
                    strict=True,
                )
            )
            for test in result.tests:
                if (group, test) not in result.tables:
                    continue
                tested = result.table(group, test)
                genes = tested["feature_id"].tolist()
                hits = called(tested)
                responsive = [g for g in genes if change[g] > 0]
                for name in sorted({shape[g] for g in responsive}):
                    members = [g for g in responsive if shape[g] == name]
                    power.setdefault((test, name), []).append(
                        sum(g in hits for g in members) / len(members)
                    )
                power.setdefault((test, "all"), []).append(
                    sum(g in hits for g in responsive) / len(responsive)
                )
                false = sum(change[g] == 0 for g in hits)
                within.setdefault(test, []).append(false / max(len(hits), 1))
                per_dataset.setdefault(test, []).append(false / max(len(hits), 1))
                hits_across = called(tested, "adjusted_p_value_across_groups")
                false_across = sum(change[g] == 0 for g in hits_across)
                total, wrong = calls_across.get(test, (0, 0))
                calls_across[test] = (total + len(hits_across), wrong + false_across)
            # The spline's power by its number of columns.
            treated = cell.groups - 1
            sizes = list(range(1, treated))
            for size in sizes:
                refitted = analyse(
                    cube, cell.formula, tests=["spline"], spline_df=size, groups=group
                )
                if (group, "spline") not in refitted.tables:
                    continue
                sized = refitted.table(group, "spline")
                genes = sized["feature_id"].tolist()
                hits = called(sized)
                responsive = [g for g in genes if change[g] > 0]
                by_size.setdefault(size, []).append(
                    sum(g in hits for g in responsive) / len(responsive)
                )
        for test, (total, wrong) in calls_across.items():
            across.setdefault(test, []).append(wrong / max(total, 1))
        if decisions is not None:
            # The gates' false discovery proportion: the spline test's calls are the
            # default gate's and the dose-group test's the dose-group gate's.
            for gate in ("spline", "dose_groups"):
                if gate in per_dataset:
                    decisions.fdp.setdefault(gate, []).append(
                        float(np.mean(per_dataset[gate]))
                    )
    rows = []
    for test in TESTS:
        if (test, "all") not in power:
            continue
        shapes = sorted(name for t, name in power if t == test and name != "all")
        by_shape = ", ".join(
            f"{name} {np.mean(power[test, name]):.2f}" for name in shapes
        )
        rows.append(
            (
                f"{cell.label}: {test}, power at 5% FDR, {POWER_DATASETS} datasets",
                f"seed [{SEED}, {POWER}, {cell.number}, dataset]",
                f"{mean_text(power[test, 'all'])}; by shape: {by_shape}",
                "n/a",
                "info",
            )
        )
        rows.append(
            (
                f"{cell.label}: {test}, the mean false discovery proportion at 5% FDR",
                f"seed [{SEED}, {POWER}, {cell.number}, dataset]",
                f"within cell types {mean_text(within[test])}; across cell types "
                f"{mean_text(across[test])}",
                "n/a",
                "info",
            )
        )
    rows.append(
        (
            f"{cell.label}: the spline's power at 5% FDR by its number of columns, "
            f"{POWER_DATASETS} datasets",
            f"seed [{SEED}, {POWER}, {cell.number}, dataset]",
            "; ".join(
                f"{size}: {mean_text(by_size[size])}"
                for size in sizes
                if size in by_size
            )
            or "no cell type was tested",
            "n/a",
            "info",
        )
    )
    return rows


def contrast_power_rows(cell: DesignCell) -> list[tuple[str, ...]]:
    """The multiple contrast tests and the stage-wise calls on the power datasets."""
    power: dict[tuple[str, str], list[float]] = {}
    within: dict[str, list[float]] = {}
    overall: list[float] = []  # per cell type, the false discovery proportion of genes
    pairs = [0, 0]  # gene-dose calls, and those false
    screened = [0, 0]  # genes the screen calls, and those with a dose called
    distance: list[float] = []  # log10 of the lowest effective dose over the BMD
    for dataset in range(POWER_DATASETS):
        cube, truth = series(cell, POWER, dataset)
        result = analyse(
            cube,
            cell.formula,
            tests=("spline", *CONTRAST_TESTS),
            rng=contrast_seed(cell, dataset),
        )
        for group in result.groups:
            table = truth.table(group)
            ids = table["feature_id"].tolist()
            shape = dict(zip(ids, table["shape"].tolist(), strict=True))
            change = dict(
                zip(ids, np.abs(table["max_log2_change"]).tolist(), strict=True)
            )
            for test in CONTRAST_TESTS:
                tested = result.table(group, test)
                genes = tested["feature_id"].tolist()
                hits = called(tested)
                responsive = [g for g in genes if change[g] > 0]
                for name in sorted({shape[g] for g in responsive}):
                    members = [g for g in responsive if shape[g] == name]
                    power.setdefault((test, name), []).append(
                        sum(g in hits for g in members) / len(members)
                    )
                power.setdefault((test, "all"), []).append(
                    sum(g in hits for g in responsive) / len(responsive)
                )
                false = sum(change[g] == 0 for g in hits)
                within.setdefault(test, []).append(false / max(len(hits), 1))
            # Every dose called in the genes the spline calls, from the building
            # block; a call is false where the true change at the dose is exactly 0.
            spline = result.table(group, "spline")
            each = result.table(group, "each_dose")
            genes = spline["feature_id"].tolist()
            entry = next(
                e for e in result.provenance["groups"] if e["group_id"] == group
            )
            doses = np.asarray(entry["doses"][1:], dtype=np.float64)
            p = np.asarray(each["p_value"], dtype=np.float64).reshape(doses.size, -1).T
            adjusted = stage_wise_adjusted_p_values(
                np.asarray(spline["p_value"]), p, alpha=FDR
            )
            dose_calls = np.nan_to_num(adjusted, nan=2.0) <= FDR
            true = truth.curve(group, genes, at=doses)
            lowest = result.lowest_effective_doses(group)
            responds = np.asarray(lowest["passes_gate"], dtype=bool)
            flat = np.array([change[g] == 0 for g in genes])
            wrong = dose_calls & (true == 0.0)
            false_genes = (responds & flat) | wrong.any(axis=1)
            overall.append(float(false_genes.sum() / max(responds.sum(), 1)))
            pairs[0] += int(dose_calls.sum())
            pairs[1] += int(wrong.sum())
            screened[0] += int(responds.sum())
            led = np.asarray(lowest["lowest_effective_dose"], dtype=np.float64)
            screened[1] += int(np.count_nonzero(responds & ~np.isnan(led)))
            bmd = np.asarray(table["bmd_fold_change"], dtype=np.float64)
            rows_ids = [ids.index(g) for g in genes]
            both = ~np.isnan(led) & np.isfinite(bmd[rows_ids]) & ~flat
            distance += np.log10(led[both] / bmd[rows_ids][both]).tolist()
    rows = []
    reference = f"seed [{SEED}, {POWER}, {cell.number}, dataset]"
    for test in CONTRAST_TESTS:
        shapes = sorted(name for t, name in power if t == test and name != "all")
        by_shape = ", ".join(
            f"{name} {np.mean(power[test, name]):.2f}" for name in shapes
        )
        rows.append(
            (
                f"{cell.label}: {test}, power at 5% FDR, {POWER_DATASETS} datasets",
                reference,
                f"{mean_text(power[test, 'all'])}; by shape: {by_shape}",
                "n/a",
                "info",
            )
        )
        rows.append(
            (
                f"{cell.label}: {test}, the mean false discovery proportion at 5% FDR",
                reference,
                f"within cell types {mean_text(within[test])}",
                "n/a",
                "info",
            )
        )
    rows.append(
        (
            f"{cell.label}: lowest_effective_doses, the overall false discovery "
            f"proportion at 5%, {POWER_DATASETS} datasets",
            reference,
            f"{mean_text(overall)}: genes the spline calls with a false call, a flat gene's "
            "or a dose's where the true change is 0",
            "n/a",
            "info",
        )
    )
    distance_text = (
        f"median {np.median(distance):.2f}, quartiles {np.quantile(distance, 0.25):.2f} "
        f"and {np.quantile(distance, 0.75):.2f}, {len(distance):,} genes"
        if distance
        else "no gene"
    )
    rows.append(
        (
            f"{cell.label}: lowest_effective_doses, calls and doses",
            reference,
            f"false gene-dose calls {pairs[1]:,} of {pairs[0]:,}; genes the spline calls "
            f"with a dose called {screened[1]:,} of {screened[0]:,}; log10 of the "
            f"lowest effective dose over the true 1.1-fold BMD: {distance_text}",
            "n/a",
            "info",
        )
    )
    return rows


def gate_power_rows(cell: DesignCell) -> list[tuple[str, ...]]:
    """The fold-change gate on the power datasets: its power by maximal change and
    its false discovery proportion, a false call a gene whose true change never
    exceeds the fold change at the cell type's doses; and the permutation check of
    the default gate there."""
    power: dict[float, list[float]] = {}
    false: list[float] = []
    p_values: list[float] = []
    shares: list[float] = []
    threshold = np.log2(FOLD_CHANGE)
    for dataset in range(POWER_DATASETS):
        cube, truth = series(cell, POWER, dataset)
        result = analyse(
            cube, cell.formula, tests="dose_groups", gate={"fold_change": FOLD_CHANGE}
        )
        for group in result.groups:
            # A cell type that was not tested, or whose gate's test needs more dose
            # groups than it keeps, has no gate.
            if (group, "gate") not in result.tables:
                continue
            gate = result.table(group, "gate")
            genes = gate["feature_id"].tolist()
            passed = np.asarray(gate["passes_gate"], dtype=bool)
            entry = next(
                e for e in result.provenance["groups"] if e["group_id"] == group
            )
            doses = np.asarray(entry["doses"][1:], dtype=float)
            beyond = np.abs(truth.curve(group, genes, at=doses)).max(axis=1) > threshold
            table = truth.table(group)
            change = dict(
                zip(
                    table["feature_id"].tolist(),
                    np.abs(table["max_log2_change"]).tolist(),
                    strict=True,
                )
            )
            sizes = np.array([change[gene] for gene in genes])
            for size in np.unique(sizes[sizes > 0]):
                members = sizes == size
                power.setdefault(float(size), []).append(
                    float(np.mean(passed[members]))
                )
            false.append(float(np.sum(passed & ~beyond) / max(np.sum(passed), 1)))
        default = analyse(cube, cell.formula)
        check = permutation_check(
            default, n_permutations=CHECK_RUNS, rng=check_seed(cell, dataset)
        )
        p_values += check.summary["p_value"].tolist()
        shares += check.summary["share_of_runs_with_passing_genes"].tolist()

    reference = f"seed [{SEED}, {POWER}, {cell.number}, dataset]"
    by_size = (
        ", ".join(f"{size:g} log2: {mean_text(v)}" for size, v in sorted(power.items()))
        or "no cell type was tested"
    )
    return [
        (
            f"{cell.label}: the {FOLD_CHANGE:g}-fold gate, power at 5% FDR by maximal "
            f"change, {POWER_DATASETS} datasets",
            reference,
            by_size,
            "n/a",
            "info",
        ),
        (
            f"{cell.label}: the {FOLD_CHANGE:g}-fold gate, the mean false discovery "
            f"proportion, a false call a gene never beyond {FOLD_CHANGE:g}-fold at the "
            "doses",
            reference,
            mean_text(false),
            "n/a",
            "info",
        ),
        (
            f"{cell.label}: permutation_check of the default gate on the power datasets",
            reference,
            (
                f"p-values at most 0.05 in {np.mean(np.asarray(p_values) <= 0.05):.3f} "
                f"of {len(p_values)} cell types; runs that pass genes: median share "
                f"{np.median(shares):.2f}"
            )
            if p_values
            else "no cell type was checked",
            "n/a",
            "info",
        ),
    ]


def vehicle_only_rows(
    datasets: int, cells: float = CELLS, number: int = 0
) -> list[tuple[str, ...]]:
    """The design of Lee et al. (2024), vehicle-only data in 4 mock dose groups of 6
    samples: the default gate, and their prefilter, a gene at an unadjusted
    Williams-type p-value below 0.05 and a 1.5-fold change at some dose."""
    gate: list[list[bool]] = []
    prefilter: list[list[bool]] = []
    threshold = np.log2(FOLD_CHANGE)
    for dataset in range(datasets):
        rng = np.random.default_rng([SEED, VEHICLE_ONLY, number, dataset])
        cube, _ = simulate_dose_series(
            VEHICLE_ONLY_DOSES,
            replicates=VEHICLE_ONLY_REPLICATES,
            cell_types=CELL_TYPES,
            cells=cells,
            n_genes=GENES,
            responsive=0.0,
            rng=rng,
        )
        result = analyse(
            cube,
            tests=("spline", "williams"),
            rng=np.random.default_rng([SEED, CONTRASTS, 99 + number, dataset]),
        )
        gate.append([gate_calls(result, group, "spline") for group in result.groups])
        found = []
        for group in result.groups:
            p = np.asarray(result.table(group, "williams")["p_value"])
            each = result.table(group, "each_dose")
            k = len(np.unique(each["dose"]))
            changes = np.abs(np.asarray(each["log2_fold_change"])).reshape(k, -1).T
            found.append(bool(np.any((p < 0.05) & (changes >= threshold).any(axis=1))))
        prefilter.append(found)
    reference = f"seed [{SEED}, {VEHICLE_ONLY}, {number}, dataset]"
    label = (
        f"vehicle-only data in 4 mock dose groups of {VEHICLE_ONLY_REPLICATES} "
        f"samples (Lee et al. 2024), {datasets} datasets"
    )
    if cells != CELLS:
        label += f", {cells:g} cells per profile"
    return [
        (
            f"{label}: the default gate, cell types with a gene passing",
            reference,
            share_text(np.array(gate, dtype=float))[2],
            "n/a",
            "info",
        ),
        (
            f"{label}: a gene at an unadjusted Williams-type p-value below 0.05 and a "
            f"{FOLD_CHANGE:g}-fold change at a dose, cell types with one",
            reference,
            share_text(np.array(prefilter, dtype=float))[2],
            "n/a",
            "info",
        ),
    ]


# The shape rows.


def curve_runs(cell: DesignCell) -> tuple[tuple[str, str], ...]:
    """The model sets and variance modes fitted to a design cell's power datasets.
    Constant variance refits each gene against dose alone, so it has no design with
    donor terms; the release grid leaves out the ll4 and dromics sets below 6 dose
    groups, where their forms have as many parameters as the design has groups, and
    the EC50 rows, which read the ll4 curves under constant variance."""
    if not cell.in_release_grid:
        return CURVE_RUNS
    runs = [("epa", "weighted"), ("epa", "moderated")]
    if not cell.donors:
        runs.insert(0, ("epa", "constant"))
    if cell.groups >= 6:
        runs += [("ll4", "weighted"), ("dromics", "weighted")]
    return tuple(runs)


def shape_rows(
    cell: DesignCell, decisions: Decisions | None = None
) -> list[tuple[str, ...]]:
    """How often the best curve of each set and mode finds the true shape, and the
    benchmark doses of the "epa" curves, on the power datasets of a design cell."""
    found: dict[tuple[str, str, str], list[float]] = {}
    potency = Potency(cell.number, cell.cells)
    ec50 = EC50Records()
    for dataset in range(POWER_DATASETS):
        cube, truth = series(cell, POWER, dataset)
        for model_set, variance in curve_runs(cell):
            options = (
                {"bmr": BenchmarkResponse.absolute(POTENCY_CHANGE)}
                if model_set == "epa"
                else {}
            )
            result = analyse(
                cube, cell.formula, models=model_set, variance=variance, **options
            )
            for group in tested_groups(result):
                if model_set == "epa":
                    potency.add(
                        variance,
                        dataset,
                        result,
                        group,
                        truth,
                        FULL_BOOTSTRAP_GENES if cell.in_release_grid else None,
                    )
                if (model_set, variance) == ("ll4", "constant"):
                    ec50.add(dataset, result, group, truth)
                fits = result.curve_fits(group)
                table = truth.table(group)
                info = {
                    gene: (shape, change)
                    for gene, shape, change in zip(
                        table["feature_id"].tolist(),
                        table["shape"].tolist(),
                        table["max_log2_change"].tolist(),
                        strict=True,
                    )
                }
                genes = result.table(group, "curves")["feature_id"][
                    :: len(fits.models)
                ].tolist()
                # Each best curve's change from dose 0 to the top dose.
                ends = result.curve(
                    group, model="best", at=[0.0, float(fits.doses[-1])]
                )
                change_of = dict(
                    zip(
                        ends["feature_id"][::2].tolist(),
                        np.diff(
                            np.asarray(ends["log2_fold_change"]).reshape(-1, 2), axis=1
                        )[:, 0].tolist(),
                        strict=True,
                    )
                )
                key = (model_set, variance)
                for g, gene in enumerate(genes):
                    shape, change = info[gene]
                    best = fits.best[g]
                    if best < 0:
                        continue
                    turns = bool(np.isfinite(fits.turn_dose[g, best]))
                    alone = bool(np.isfinite(fits.turn_driven_by_dose[g]))
                    kind = (
                        "bell"
                        if shape == "log_gauss_probit"
                        else "flat"
                        if change == 0
                        else "monotone"
                    )
                    if model_set == "dromics":
                        found.setdefault((*key, f"turns {kind}"), []).append(turns)
                        if turns:
                            found.setdefault((*key, f"alone {kind}"), []).append(alone)
                    if change == 0:
                        continue
                    members = CONTAINING[model_set].get(shape, ())
                    found.setdefault((*key, "contains"), []).append(
                        fits.models[best] in members
                    )
                    weight = sum(
                        fits.akaike_weight[g, fits.models.index(m)]
                        for m in members
                        if m in fits.models
                        and np.isfinite(fits.akaike_weight[g, fits.models.index(m)])
                    )
                    found.setdefault((*key, "weight"), []).append(weight)
                    # The direction of the best fit: the sign of its change from the
                    # vehicle's mean to the top dose, or a turn for a bell.
                    if kind == "bell":
                        right = turns
                    else:
                        right = (
                            np.sign(change_of[gene]) == np.sign(change) and not turns
                        )
                    found.setdefault((*key, "direction"), []).append(bool(right))
    rows = []
    source = f"seed [{SEED}, {POWER}, {cell.number}, dataset]"
    for model_set, variance in curve_runs(cell):
        key = (model_set, variance)
        text = (
            f"best model contains the true shape {np.mean(found[(*key, 'contains')]):.3f}, "
            f"direction or turn right {np.mean(found[(*key, 'direction')]):.3f}, mean "
            f"Akaike weight on the true family {np.mean(found[(*key, 'weight')]):.3f}"
        )
        if model_set == "dromics":
            turning = "; ".join(
                f"{kind}: turn {np.mean(found[(*key, f'turns {kind}')]):.3f}, of which driven "
                f"by one dose group {np.mean(found.get((*key, f'alone {kind}'), [np.nan])):.3f}"
                for kind in ("bell", "monotone", "flat")
            )
            text += f"; best fits that turn, {turning}"
        rows.append(
            (
                f"{cell.label}: curves of {model_set!r}, {variance} variance, "
                f"{len(found[(*key, 'contains')]):,} responsive genes of "
                f"{POWER_DATASETS} datasets",
                source,
                text,
                "n/a",
                "info",
            )
        )
    if decisions is not None:
        for variance, datasets in potency.records.items():
            add_coverage(decisions, cell, f"{variance} variance", datasets)
            if variance == "constant":
                for kind, prefix in (
                    ("averaged curves, bootstrap bounds", "average_"),
                    ("the best model chosen again in each resample", "again_"),
                ):
                    add_coverage(
                        decisions, cell, kind, datasets, prefix, resampled=True
                    )
    return rows + potency.rows(cell) + ec50.rows(cell)


# The potency rows.


@dataclass
class Potency:
    """Per variance mode, one record per dataset of the genes whose true shape a
    model of the "epa" set fitted at the cell type's doses contains (a model of p
    parameters is fitted with K - p of at least 1, so 3 dose groups fit the line and
    the 2-parameter exponential, which contain only lines, and 4 fit no Hill curve)
    and whose true BMD at a 1.1-fold change lies within the doses: their expected
    counts per profile at the vehicle, whether the gene passes the default gate,
    whether the best model contains the true shape, the estimated BMD, BMDL and BMDU,
    the true BMD, and the 1 SD BMD with the true BMD at one SD of true expression."""

    cell: int = 0
    cells: float = CELLS
    records: dict[str, list[dict[str, np.ndarray]]] = field(default_factory=dict)

    def add(
        self,
        variance: str,
        dataset: int,
        result: Any,
        group: str,
        truth: Any,
        bootstrap_genes: int | None = None,
    ) -> None:
        fits = result.curve_fits(group)
        doses = result.benchmark_doses(group)
        table = truth.table(group)
        genes = result.table(group, "curves")["feature_id"][
            :: len(fits.models)
        ].tolist()
        position = {gene: i for i, gene in enumerate(table["feature_id"].tolist())}
        rows = np.array([position[gene] for gene in genes], dtype=np.int64)
        shape = np.asarray(table["shape"])[rows]
        true = np.asarray(table["bmd_fold_change"], dtype=float)[rows]
        positive = fits.doses[fits.doses > 0.0]
        fitted = [
            name
            for name, models in CONTAINING["epa"].items()
            if any(model in fits.models for model in models)
        ]
        with np.errstate(invalid="ignore"):
            kept = (
                np.isin(shape, fitted)
                & (true >= positive[0])
                & (true <= fits.doses[-1])
            )
        best = [fits.models[b] if b >= 0 else "" for b in fits.best]
        contains = np.array(
            [best[g] in CONTAINING["epa"].get(shape[g], ()) for g in range(len(genes))]
        )
        counts = np.asarray(table["counts_per_cell"], dtype=float)[rows] * self.cells
        if (group, "gate") in result.tables:
            gate = result.table(group, "gate")
            passes = dict(
                zip(
                    gate["feature_id"].tolist(),
                    np.asarray(gate["passes_gate"], dtype=bool).tolist(),
                    strict=True,
                )
            )
            gated = np.array([passes[gene] for gene in genes])
        else:
            # The gate's test needs more dose groups than this cell type keeps.
            gated = np.zeros(len(genes), dtype=bool)
        # The 1 SD comparison is the last BMR.
        record = {
            "counts": counts[kept],
            "gated": gated[kept],
            "contains": contains[kept],
            "true": true[kept],
            "bmd": doses.bmd[0][kept],
            "bmdl": doses.bmdl[0][kept],
            "bmdu": doses.bmdu[0][kept],
            "bmd_sd": doses.bmd[-1][kept],
            "true_sd": np.asarray(table["bmd_expression_sd"], dtype=float)[rows][kept],
        }
        if variance == "constant":
            # The averaged curves' bounds and the best model chosen again in each
            # resample, from the same resamples of the genes kept.
            seed = int(
                np.random.default_rng(
                    [SEED, POWER, self.cell, dataset, zlib.crc32(group.encode())]
                ).integers(0, 2**63)
            )
            bmr = BenchmarkResponse.absolute(POTENCY_CHANGE)
            positions = np.flatnonzero(kept)
            if bootstrap_genes is not None:
                positions = positions[:bootstrap_genes]
            averaged = _benchmark_doses(
                fits, bmr, "average", True, AVERAGING_RESAMPLES, seed, positions, None
            )
            again = _benchmark_doses(
                fits,
                bmr,
                "best",
                "bootstrap",
                AVERAGING_RESAMPLES,
                seed,
                positions,
                None,
            )
            bootstrapped = np.zeros(kept.size, dtype=bool)
            bootstrapped[positions] = True
            record |= {
                "bootstrapped": bootstrapped[kept],
                "average_bmd": averaged.bmd[0][kept],
                "average_bmdl": averaged.bmdl[0][kept],
                "average_bmdu": averaged.bmdu[0][kept],
                "again_bmd": again.bmd[0][kept],
                "again_bmdl": again.bmdl[0][kept],
                "again_bmdu": again.bmdu[0][kept],
            }
        per_dataset = self.records.setdefault(variance, [])
        if len(per_dataset) <= dataset:
            per_dataset.append(record)
        else:
            per_dataset[dataset] = {
                key: np.concatenate([per_dataset[dataset][key], value])
                for key, value in record.items()
            }

    def rows(self, cell: DesignCell) -> list[tuple[str, ...]]:
        out = []
        source = f"seed [{SEED}, {POWER}, {cell.number}, dataset]"
        for variance, datasets in self.records.items():
            every = {
                key: np.concatenate([d[key] for d in datasets]) for key in datasets[0]
            }
            found = np.isfinite(every["bmd"])

            def coverage(select: Any) -> str:
                """One-sided BMDL and BMDU coverage of the genes with a BMD, with the
                SE between datasets and the binomial bound."""
                parts = []
                for bound, holds in (
                    ("BMDL", lambda d: d["bmdl"] <= d["true"]),
                    ("BMDU", lambda d: d["bmdu"] >= d["true"]),
                ):
                    hits, shares = [], []
                    for d in datasets:
                        mask = select(d) & np.isfinite(d["bmd"])
                        if mask.any():
                            hits.append(holds(d)[mask])
                            shares.append(float(np.mean(holds(d)[mask])))
                    pooled = np.concatenate(hits) if hits else np.zeros(0)
                    if pooled.size == 0:
                        return "no genes"
                    share = float(np.mean(pooled))
                    between = (
                        float(np.std(shares, ddof=1) / np.sqrt(len(shares)))
                        if len(shares) > 1
                        else float("nan")
                    )
                    binomial = float(np.sqrt(0.95 * 0.05 / pooled.size))
                    parts.append(
                        f"{bound} {share:.3f} (SE {between:.3f}; binomial {binomial:.3f})"
                    )
                count = int(
                    sum(
                        np.count_nonzero(select(d) & np.isfinite(d["bmd"]))
                        for d in datasets
                    )
                )
                return ", ".join(parts) + f", {count:,} genes"

            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.log10(every["bmd"][found] / every["true"][found])
                ok_sd = np.isfinite(every["bmd_sd"]) & np.isfinite(every["true_sd"])
                ratio_sd = np.log10(every["bmd_sd"][ok_sd] / every["true_sd"][ok_sd])
            strata = "; ".join(
                f"counts per profile {low:g} to {high:g}: "
                + coverage(
                    lambda d, low=low, high=high: (
                        (d["counts"] >= low) & (d["counts"] < high)
                    )
                )
                if np.isfinite(high)
                else f"counts per profile {low:g} or more: "
                + coverage(lambda d, low=low: d["counts"] >= low)
                for low, high in COUNT_STRATA
            )
            text = (
                f"BMD found {np.mean(found):.3f}; log10(BMD / true BMD) "
                f"{spread_text(ratio)}; coverage "
                f"{coverage(lambda d: np.ones(d['bmd'].size, dtype=bool))}; {strata}; "
                "best model contains the true shape: "
                f"{coverage(lambda d: d['contains'])}; it does not: "
                f"{coverage(lambda d: ~d['contains'])}; 1 SD BMD against the true BMD at "
                f"one SD of true expression, log10 {spread_text(ratio_sd)} (bias only)"
            )
            out.append(
                (
                    f"{cell.label}: benchmark doses of 'epa', {variance} variance, at a "
                    f"1.1-fold change, {every['bmd'].size:,} genes of the set's shapes "
                    f"with a true BMD within the doses, {len(datasets)} datasets",
                    source,
                    text,
                    "n/a",
                    "info",
                )
            )
            if variance == "constant":
                out.append(averaging_row(cell, source, datasets))
        return out


def spread_text(ratios: np.ndarray) -> str:
    """The median and interquartile range of log10 ratios, or that no gene has one,
    which the smallest design cells can meet."""
    if ratios.size == 0:
        return "no genes"
    q1, median, q3 = np.quantile(ratios, [0.25, 0.5, 0.75])
    return f"median {median:+.3f}, interquartile range {q1:+.3f} to {q3:+.3f}"


def add_coverage(
    decisions: Decisions,
    cell: DesignCell,
    kind: str,
    datasets: list[dict[str, np.ndarray]],
    prefix: str = "",
    resampled: bool = False,
) -> None:
    """Per dataset, the genes the coverage rule admits and those whose BMDL holds the
    true BMD, counted over all admitted genes, over those whose curve reached the
    benchmark response, and over those that pass the default gate. A gene without a
    benchmark dose or a bound covers nothing, the reading the decision rows take.
    ``prefix`` names the record's BMD and BMDL of the kind of bound, and a
    ``resampled`` kind admits only the genes the bootstrap resampled."""
    counts = []
    for record in datasets:
        bmd = record[f"{prefix}bmd"]
        admitted = record["bootstrapped"] if resampled else np.ones(bmd.size, bool)
        holds = (
            admitted & np.isfinite(bmd) & (record[f"{prefix}bmdl"] <= record["true"])
        )
        found, gated = admitted & np.isfinite(bmd), admitted & record["gated"]
        counts.append(
            (
                int(np.count_nonzero(holds)),
                int(np.count_nonzero(admitted)),
                int(np.count_nonzero(holds & found)),
                int(np.count_nonzero(found)),
                int(np.count_nonzero(holds & gated)),
                int(np.count_nonzero(gated)),
            )
        )
    decisions.coverage.setdefault((kind, cell.donors), []).extend(counts)


def averaging_row(
    cell: DesignCell, source: str, datasets: list[dict[str, np.ndarray]]
) -> tuple[str, ...]:
    """The averaged curves' BMDs and bootstrap bounds, and the bootstrap bounds of the
    best model chosen again in each resample, on the potency row's genes: those with
    a best model's BMD. A gene without an averaged BMD or a bound counts as not
    holding the truth; the share among the genes with an averaged BMD stands beside."""
    every = {key: np.concatenate([d[key] for d in datasets]) for key in datasets[0]}

    def coverage(prefix: str, select: Any, bmd: str = "bmd") -> str:
        """The share of the genes of ``select`` with a BMD of ``bmd`` whose bounds
        hold the truth, a missing bound holding nothing."""
        parts = []
        for bound, holds in (
            ("BMDL", lambda d: d[f"{prefix}bmdl"] <= d["true"]),
            ("BMDU", lambda d: d[f"{prefix}bmdu"] >= d["true"]),
        ):
            hits, shares = [], []
            for d in datasets:
                mask = select(d) & np.isfinite(d[bmd])
                if mask.any():
                    hits.append(holds(d)[mask])
                    shares.append(float(np.mean(holds(d)[mask])))
            pooled = np.concatenate(hits) if hits else np.zeros(0)
            if pooled.size == 0:
                return "no genes"
            between = (
                float(np.std(shares, ddof=1) / np.sqrt(len(shares)))
                if len(shares) > 1
                else float("nan")
            )
            parts.append(f"{bound} {np.mean(pooled):.3f} (SE {between:.3f})")
        count = sum(
            int(np.count_nonzero(select(d) & np.isfinite(d[bmd]))) for d in datasets
        )
        both = []
        for d in datasets:
            mask = select(d) & np.isfinite(d[bmd])
            both.append(
                (d[f"{prefix}bmdl"] <= d["true"])[mask]
                & (d[f"{prefix}bmdu"] >= d["true"])[mask]
            )
        return (
            ", ".join(parts)
            + f", both {np.mean(np.concatenate(both)):.3f}, {count:,} genes"
        )

    resampled = every["bootstrapped"]
    found = resampled & np.isfinite(every["average_bmd"])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.log10(every["average_bmd"][found] / every["true"][found])
        width = np.log10(every["average_bmdu"] / every["average_bmdl"])[found]
        width_again = np.log10(every["again_bmdu"] / every["again_bmdl"])[
            resampled & np.isfinite(every["bmd"])
        ]
    finite = width[np.isfinite(width)]
    finite_again = width_again[np.isfinite(width_again)]
    every_gene = lambda d: d["bootstrapped"]  # noqa: E731
    strata = "; ".join(
        f"counts per profile {low:g}"
        + (f" to {high:g}" if np.isfinite(high) else " or more")
        + ": "
        + coverage(
            "average_",
            lambda d, low=low, high=high: (
                d["bootstrapped"] & (d["counts"] >= low) & (d["counts"] < high)
            ),
        )
        for low, high in COUNT_STRATA
    )
    text = (
        f"averaged BMD found {np.mean(found[resampled]):.3f}; log10(averaged BMD / true "
        f"BMD) {spread_text(ratio)}; averaged bootstrap "
        f"bounds, a gene without them holding nothing, "
        f"{coverage('average_', every_gene)}; among the genes with an averaged BMD "
        f"{coverage('average_', every_gene, 'average_bmd')}, median log10 "
        f"width of closed intervals {np.median(finite):.2f}, BMDU infinite "
        f"{np.mean(np.isinf(every['average_bmdu'][found])):.3f}; best model chosen "
        f"again in each resample {coverage('again_', every_gene)}, median log10 "
        f"width {np.median(finite_again):.2f}, BMDU infinite "
        f"{np.mean(np.isinf(every['again_bmdu'][resampled & np.isfinite(every['bmd'])])):.3f}; "
        f"averaged, best model contains the true shape: "
        f"{coverage('average_', lambda d: d['bootstrapped'] & d['contains'])}; it does not: "
        f"{coverage('average_', lambda d: d['bootstrapped'] & ~d['contains'])}; {strata}"
    )
    return (
        f"{cell.label}: averaged curves of 'epa', constant variance, at a 1.1-fold "
        f"change, bootstrap bounds from {AVERAGING_RESAMPLES} resamples, "
        f"{int(np.count_nonzero(resampled)):,} genes of the potency row, "
        f"{len(datasets)} datasets",
        source,
        text,
        "n/a",
        "info",
    )


# The target-dose rows.

# The shapes of the simulator that the "dosefinding" set holds: Hill curves, its
# sigmoid Emax model, and lines, its quadratic with b2 = 0.
IN_DOSEFINDING_SET = ("hill", "linear")


def target_dose_rows(cell: DesignCell) -> list[tuple[str, ...]]:
    """Target doses of a 1.1-fold change in each gene's true direction on the
    "dosefinding" curves under weighted variance, with their bootstrap intervals."""
    found: dict[str, dict[str, list[np.ndarray]]] = {}
    for dataset in range(POWER_DATASETS):
        cube, truth = series(cell, POWER, dataset)
        result = analyse(cube, cell.formula, models="dosefinding", variance="weighted")
        for group in result.groups:
            fits = result.curve_fits(group)
            table = truth.table(group)
            genes = result.table(group, "curves")["feature_id"][
                :: len(fits.models)
            ].tolist()
            position = {gene: i for i, gene in enumerate(table["feature_id"].tolist())}
            rows = np.array([position[gene] for gene in genes], dtype=np.int64)
            shape = np.asarray(table["shape"])[rows]
            true = np.asarray(table["bmd_fold_change"], dtype=float)[rows]
            ec50 = np.asarray(table["ec50"], dtype=float)[rows]
            slope = np.asarray(table["slope"], dtype=float)[rows]
            sign = np.sign(np.asarray(table["max_log2_change"], dtype=float)[rows])
            positive = fits.doses[fits.doses > 0.0]
            with np.errstate(invalid="ignore"):
                held = (shape == "linear") | (
                    (shape == "hill")
                    & (ec50 >= positive[0] / 100.0)
                    & (ec50 <= 5.0 * fits.doses[-1])
                    & (slope >= 0.5)
                    & (slope <= 10.0)
                )
                kept = held & (true >= positive[0]) & (true <= fits.doses[-1])
            chosen = np.flatnonzero(kept)[:TARGET_GENES]
            seed = int(
                np.random.default_rng(
                    [SEED, POWER, cell.number, dataset, zlib.crc32(group.encode()), 1]
                ).integers(0, 2**63)
            )
            for model in ("average", "best"):
                record = found.setdefault(model, {})
                for direction in (1.0, -1.0):
                    mine = chosen[sign[chosen] == direction]
                    if mine.size == 0:
                        continue
                    doses = _target_doses(
                        fits,
                        direction * POTENCY_CHANGE,
                        model,
                        True,
                        AVERAGING_RESAMPLES,
                        seed,
                        mine,
                        None,
                    )
                    for key, values in (
                        ("dose", doses.target_dose[0]),
                        ("lower", doses.target_dose_lower[0]),
                        ("upper", doses.target_dose_upper[0]),
                        ("true", true[mine]),
                        ("dataset", np.full(mine.size, dataset)),
                    ):
                        record.setdefault(key, []).append(
                            np.asarray(values, dtype=float)
                        )
    out = []
    source = f"seed [{SEED}, {POWER}, {cell.number}, dataset]"
    for model, record in found.items():
        d = {key: np.concatenate(values) for key, values in record.items()}
        within = np.isfinite(d["dose"])
        lower_holds = d["lower"] <= d["true"]
        upper_holds = d["upper"] >= d["true"]
        both = lower_holds & upper_holds
        shares = [
            float(np.mean(both[d["dataset"] == k]))
            for k in range(POWER_DATASETS)
            if np.any(d["dataset"] == k)
        ]
        between = float(np.std(shares, ddof=1) / np.sqrt(len(shares)))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.log10(d["dose"][within] / d["true"][within])
        text = (
            f"target dose found within the doses {np.mean(within):.3f}; log10(target "
            f"dose / true) median {np.median(ratio):+.3f}; lower end holds the truth "
            f"{np.mean(lower_holds):.3f}, upper end {np.mean(upper_holds):.3f}, the "
            f"interval {np.mean(both):.3f} (SE {between:.3f}; binomial "
            f"{np.sqrt(0.95 * 0.05 / both.size):.3f}); upper end infinite "
            f"{np.mean(np.isinf(d['upper'])):.3f}"
        )
        label = "averaged curves" if model == "average" else "best models chosen again"
        out.append(
            (
                f"{cell.label}: target doses of 'dosefinding', weighted variance, "
                f"{label}, two-sided 95% bootstrap intervals from "
                f"{AVERAGING_RESAMPLES} resamples, {d['true'].size:,} genes of "
                f"{POWER_DATASETS} datasets",
                source,
                text,
                "n/a",
                "info",
            )
        )
    return out


# The straight-line rows.


def line_rows() -> list[tuple[str, ...]]:
    """Coverage of one-sided BMDLs of straight lines with normal errors against their
    exact references: Fieller's t-based bound for an absolute change, and for a
    multiple of the SD the bound that inverts the noncentral t of the slope over its
    standard error; with benchmark_doses's profile-likelihood bounds beside."""
    from scipy.stats import chi2, nct
    from scipy.stats import t as student_t

    from cytepool.stats.dose_curves import fit_dose_curves
    from cytepool.stats.potency import benchmark_doses

    doses = np.repeat(np.array(DOSES[9]), 3)
    n = doses.size
    sxx = float(np.sum((doses - doses.mean()) ** 2))
    quantile = float(student_t.ppf(0.95, n - 2))
    rows = []
    for case, true_bmd in enumerate(LINE_BMDS):
        rng = np.random.default_rng([SEED, LINES, case, 0])
        slope = LINE_CHANGE / true_bmd
        values = (
            6.0 + slope * doses[:, None] + rng.normal(0.0, LINE_SD, (n, LINE_DATASETS))
        )
        estimate = (doses - doses.mean()) @ (values - values.mean(axis=0)) / sxx
        residuals = (
            values - values.mean(axis=0) - np.outer(doses - doses.mean(), estimate)
        )
        s = np.sqrt(np.sum(residuals**2, axis=0) / (n - 2))
        error = s / np.sqrt(sxx)
        # Fieller: the slope's upper t bound gives the BMDL of a change R.
        fieller = LINE_CHANGE / (estimate + quantile * error)
        # The SD-based BMD is v / (b1 / sigma); the slope over its standard error has
        # a noncentral t distribution on n - 2 degrees of freedom with noncentrality
        # (b1 / sigma) sqrt(Sxx), whose upper 95% bound gives the BMDL.
        t_observed = estimate / error
        low, high = np.full(LINE_DATASETS, -50.0), np.full(LINE_DATASETS, 200.0)
        for _ in range(100):
            middle = 0.5 * (low + high)
            above = nct.cdf(t_observed, n - 2, middle) > 0.05
            low = np.where(above, middle, low)
            high = np.where(above, high, middle)
        noncentral = LINE_SD_MULTIPLE * np.sqrt(sxx) / (0.5 * (low + high))
        true_sd_bmd = LINE_SD_MULTIPLE * LINE_SD / slope
        # The bound of a change held at 1.349 times the vehicle replicates' sample SD,
        # which ignores that SD's error: the line's profile bound of a fixed change R
        # is R / (b1 + sqrt((exp(chi2 / n) - 1) RSS / Sxx)).
        vehicle_sd = np.std(values[doses == 0.0], axis=0, ddof=1)
        rss = np.sum(residuals**2, axis=0)
        widening = np.sqrt(np.expm1(float(chi2.ppf(0.90, 1)) / n) * rss / sxx)
        held = LINE_SD_MULTIPLE * vehicle_sd / (estimate + widening)
        fits = fit_dose_curves(doses, values, models="epa")
        found = benchmark_doses(
            fits,
            [
                BenchmarkResponse.absolute(LINE_CHANGE),
                BenchmarkResponse.sd(LINE_SD_MULTIPLE),
            ],
            model="linear",
        )
        for label, reference, truth, row in (
            (f"a change of {LINE_CHANGE:g}", fieller, true_bmd, 0),
            (f"{LINE_SD_MULTIPLE:g} SD", noncentral, true_sd_bmd, 1),
        ):
            share = float(np.mean(reference <= truth))
            standard = float(np.sqrt(0.95 * 0.05 / LINE_DATASETS))
            ours_low = float(np.mean(found.bmdl[row] <= truth))
            ours_high = float(np.mean(found.bmdu[row] >= truth))
            ours_both = float(
                np.mean((found.bmdl[row] <= truth) & (found.bmdu[row] >= truth))
            )
            exact = "Fieller's t-based bound" if row == 0 else "the noncentral t bound"
            rows.append(
                (
                    f"Straight lines with normal errors, K = 9 x 3, SD {LINE_SD:g}, true "
                    f"BMD {truth:g} at {label}, {LINE_DATASETS:,} datasets: {exact}",
                    f"seed [{SEED}, {LINES}, {case}, 0]",
                    f"BMDL coverage {share:.4f} (SE {standard:.4f})",
                    "0.95 within 4 SE",
                    "pass" if abs(share - 0.95) <= 4 * standard else "FAIL",
                )
            )
            rows.append(
                (
                    f"Straight lines, true BMD {truth:g} at {label}: benchmark_doses's "
                    "profile-likelihood bounds of the line",
                    f"seed [{SEED}, {LINES}, {case}, 0]",
                    f"BMDL coverage {ours_low:.4f}, BMDU coverage {ours_high:.4f} (SE "
                    f"{standard:.4f}); BMDL to BMDU {ours_both:.4f}",
                    "n/a",
                    "info",
                )
            )
        rows.append(
            (
                f"Straight lines, true BMD {true_sd_bmd:g} at {LINE_SD_MULTIPLE:g} SD: "
                f"the bound of a change held at {LINE_SD_MULTIPLE:g} times the vehicle "
                "replicates' sample SD, which benchmark_doses does not compute",
                f"seed [{SEED}, {LINES}, {case}, 0]",
                f"BMDL coverage {float(np.mean(held <= true_sd_bmd)):.4f} (SE "
                f"{np.sqrt(0.95 * 0.05 / LINE_DATASETS):.4f})",
                "n/a",
                "info",
            )
        )
    return rows


# The named-model rows.


def named_model_rows() -> list[tuple[str, ...]]:
    """Coverage of the profile-likelihood bounds of Hill curves with normal errors,
    the Hill model named, at 3 and 8 replicates: with the model right and chosen by
    no one, what remains is the chi-square threshold's approximation."""
    from cytepool.stats.dose_curves import fit_dose_curves
    from cytepool.stats.potency import benchmark_doses

    g, v, k, n = (NAMED_HILL[name] for name in ("g", "v", "k", "n"))
    rows = []
    for replicates in NAMED_REPLICATES:
        rng = np.random.default_rng([SEED, NAMED, replicates, 0])
        doses = np.repeat(np.array(DOSES[9]), replicates)
        positive = np.where(doses > 0, doses, 1.0)
        mean = g + v * (doses > 0) / (1.0 + (k / positive) ** n)
        values = mean[:, None] + rng.normal(0.0, LINE_SD, (doses.size, NAMED_DATASETS))
        found = benchmark_doses(
            fit_dose_curves(doses, values, models="epa"),
            [
                BenchmarkResponse.absolute(NAMED_CHANGE),
                BenchmarkResponse.sd(LINE_SD_MULTIPLE),
            ],
            model="hill",
        )
        for row, (label, change) in enumerate(
            (
                (f"a change of {NAMED_CHANGE:g}", NAMED_CHANGE),
                (f"{LINE_SD_MULTIPLE:g} SD", LINE_SD_MULTIPLE * LINE_SD),
            )
        ):
            truth = k / (v / change - 1.0) ** (1.0 / n)
            bounded = np.isfinite(found.bmd[row]) & ~np.isnan(found.bmdl[row])
            low = found.bmdl[row][bounded] <= truth
            high = found.bmdu[row][bounded] >= truth
            standard = float(np.sqrt(0.95 * 0.05 / max(int(bounded.sum()), 1)))
            rows.append(
                (
                    f"Hill curves with normal errors, the model named, K = 9 x "
                    f"{replicates}, SD {LINE_SD:g}, true BMD {truth:.4g} at {label}, "
                    f"{int(bounded.sum()):,} of {NAMED_DATASETS:,} datasets with "
                    "bounds: benchmark_doses's profile-likelihood bounds",
                    f"seed [{SEED}, {NAMED}, {replicates}, 0]",
                    f"BMDL coverage {float(np.mean(low)):.4f}, BMDU coverage "
                    f"{float(np.mean(high)):.4f} (SE {standard:.4f}); BMDL to BMDU "
                    f"{float(np.mean(low & high)):.4f}",
                    "n/a",
                    "info",
                )
            )
    return rows


# The band rows.


@dataclass
class Coverage:
    """Per dataset and kind of gene, whether each gene's band, and its dose's
    interval, holds the true change at each treated dose."""

    band: dict[str, list[np.ndarray]] = field(default_factory=dict)
    interval: dict[str, list[np.ndarray]] = field(default_factory=dict)
    target: list[np.ndarray] = field(default_factory=list)

    def add(self, kind: str, band: np.ndarray, interval: np.ndarray) -> None:
        self.band.setdefault(kind, []).append(band.ravel())
        self.interval.setdefault(kind, []).append(interval.ravel())


def band_rows() -> list[tuple[str, ...]]:
    doses = np.array(DOSES[9])
    treated = doses[1:]
    found = Coverage()
    for dataset in range(BAND_DATASETS):
        rng = np.random.default_rng([SEED, BAND, 0, dataset])
        cube, truth = simulate_dose_series(
            doses.tolist(),
            replicates=3,
            cell_types=1,
            cells=BAND_CELLS,
            n_genes=BAND_GENES,
            responsive=BAND_RESPONSIVE,
            rng=rng,
        )
        result = analyse(cube)
        group = result.groups[0]
        curve = result.curve(group, at=treated)
        genes = curve["feature_id"].tolist()[:: treated.size]
        true = truth.curve(group, genes, at=treated)  # genes x treated doses
        lower = np.asarray(curve["ci_lower"]).reshape(len(genes), -1)
        upper = np.asarray(curve["ci_upper"]).reshape(len(genes), -1)
        band = (lower <= true) & (true <= upper)
        # The band's own target: the spline that least squares fits to the true means
        # of the dose groups, each weighted by its samples, as a change from the
        # vehicle's mean.
        (entry,) = result.provenance["groups"]
        root = np.sqrt(np.asarray(entry["samples"], dtype=float))[:, None]
        columns = AXIS.design_columns({"dose": doses}, result.spline_basis)
        z = np.column_stack([np.ones(doses.size), *columns.values()])
        means = np.column_stack([np.zeros(len(genes)), true]).T  # doses x genes
        beta = np.linalg.lstsq(z * root, means * root, rcond=None)[0]
        fitted = (z @ beta).T
        target = fitted[:, 1:] - fitted[:, :1]
        # Each dose's 95% interval, on the degrees of freedom of the gene's t-tests.
        each = result.table(group, "each_dose")
        estimate = np.asarray(each["log2_fold_change"]).reshape(treated.size, -1).T
        error = np.asarray(each["standard_error"]).reshape(treated.size, -1).T
        quantile = np.asarray(t_ppf(0.975, result.fit(group).moderated.df_total))
        interval = np.abs(estimate - true) <= quantile[:, None] * error
        table = truth.table(group)
        shape_of = dict(
            zip(table["feature_id"].tolist(), table["shape"].tolist(), strict=True)
        )
        shapes = np.array([shape_of[gene] for gene in genes])
        responsive = shapes != "flat"
        found.add("flat", band[~responsive], interval[~responsive])
        found.add("responsive", band[responsive], interval[responsive])
        for shape in np.unique(shapes[responsive]):
            rows = shapes == shape
            found.add(shape, band[rows], interval[rows])
        found.target.append(((lower <= target) & (target <= upper))[responsive].ravel())

    def share(values: list[np.ndarray]) -> str:
        """The share over every gene and dose, with the SE between datasets."""
        per_dataset = np.array([np.mean(v) for v in values if v.size])
        error = np.std(per_dataset, ddof=1) / np.sqrt(per_dataset.size)
        return f"{np.mean(np.concatenate(values)):.3f} (SE {error:.3f})"

    label = (
        f"K = 9, 3 replicates, {BAND_CELLS:,.0f} cells: the 95% band at the treated "
        f"doses, {BAND_DATASETS} datasets"
    )
    seed = f"seed [{SEED}, {BAND}, 0, dataset]"
    shapes = sorted(set(found.band) - {"flat", "responsive"})
    by_shape = ", ".join(
        f"{shape} {np.mean(np.concatenate(found.band[shape])):.3f}" for shape in shapes
    )
    count = sum(v.size for v in found.band["flat"])
    rows = [
        (
            f"{label}: flat genes ({count:,} gene-doses)",
            seed,
            f"band {share(found.band['flat'])}; each dose's interval "
            f"{share(found.interval['flat'])}",
            "n/a",
            "info",
        ),
        (
            f"{label}: responsive genes "
            f"({sum(v.size for v in found.band['responsive']):,} gene-doses)",
            seed,
            f"band {share(found.band['responsive'])}, by shape: {by_shape}; each "
            f"dose's interval {share(found.interval['responsive'])}",
            "n/a",
            "info",
        ),
        (
            f"{label}: responsive genes, the band against the spline fitted to the "
            "true means of the dose groups",
            seed,
            share(found.target),
            "n/a",
            "info",
        ),
    ]
    return rows


# The EC50 rows.


@dataclass
class EC50Records:
    """One record per dataset of the genes whose true shape is a Hill curve with a true
    EC50 within the doses: their expected counts per profile at the vehicle, whether the
    true curve has two positive doses beyond each bend, the true EC50, the EC50 and
    interval of their "ll4" curve under constant variance, and whether the gene passes
    the gate with two doses beyond each bend of its fitted curve, the EC50s the potency
    chapter advises reading."""

    records: list[dict[str, np.ndarray]] = field(default_factory=list)

    def add(self, dataset: int, result: Any, group: str, truth: Any) -> None:
        found = result.table(group, "ec50s")
        table = truth.table(group)
        position = {gene: i for i, gene in enumerate(table["feature_id"].tolist())}
        rows = np.array(
            [position[gene] for gene in found["feature_id"].tolist()], dtype=np.int64
        )
        shape = np.asarray(table["shape"])[rows]
        true = np.asarray(table["ec50"], dtype=float)[rows]
        slope = np.asarray(table["slope"], dtype=float)[rows]
        doses = np.asarray(result.curve_fits(group).doses)
        positive = doses[doses > 0.0]
        with np.errstate(invalid="ignore", divide="ignore"):
            kept = (shape == "hill") & (true >= positive[0]) & (true <= doses[-1])
            spread = BEND ** (1.0 / slope)
            below = np.sum(positive[None, :] < (true / spread)[:, None], axis=1)
            above = np.sum(positive[None, :] > (true * spread)[:, None], axis=1)
        counts = np.asarray(table["counts_per_cell"], dtype=float)[rows] * CELLS
        gate = (
            np.asarray(found["passes_gate"], dtype=bool)
            if "passes_gate" in found.columns
            else np.zeros(len(found), dtype=bool)
        )
        readable = gate & np.asarray(found["two_doses_beyond_each_bend"], dtype=bool)
        record = {
            "counts": counts[kept],
            "bends": ((below >= 2) & (above >= 2))[kept],
            "true": true[kept],
            "ec50": np.asarray(found["ec50"], dtype=float)[kept],
            "lower": np.asarray(found["ec50_lower"], dtype=float)[kept],
            "upper": np.asarray(found["ec50_upper"], dtype=float)[kept],
            "readable": readable[kept],
        }
        if len(self.records) <= dataset:
            self.records.append(record)
        else:
            self.records[dataset] = {
                key: np.concatenate([self.records[dataset][key], value])
                for key, value in record.items()
            }

    def rows(self, cell: DesignCell) -> list[tuple[str, ...]]:
        if not self.records:
            return []
        datasets = self.records

        def coverage(select: Any) -> str:
            """The share of the genes with an interval whose interval holds the true
            EC50, with the SE between datasets and the binomial bound."""
            hits, shares = [], []
            for d in datasets:
                mask = select(d) & np.isfinite(d["lower"])
                if mask.any():
                    holds = (d["lower"] <= d["true"]) & (d["true"] <= d["upper"])
                    hits.append(holds[mask])
                    shares.append(float(np.mean(holds[mask])))
            pooled = np.concatenate(hits) if hits else np.zeros(0)
            if pooled.size == 0:
                return "no genes"
            between = (
                float(np.std(shares, ddof=1) / np.sqrt(len(shares)))
                if len(shares) > 1
                else float("nan")
            )
            binomial = float(np.sqrt(0.95 * 0.05 / pooled.size))
            return (
                f"{float(np.mean(pooled)):.3f} (SE {between:.3f}; binomial "
                f"{binomial:.3f}), {pooled.size:,} genes"
            )

        def closed(d: dict[str, np.ndarray]) -> np.ndarray:
            """Intervals with both ends finite and above 0: an open end holds every
            EC50 beyond it, so an open interval covers by construction."""
            return (d["lower"] > 0.0) & np.isfinite(d["upper"])

        every = {key: np.concatenate([d[key] for d in datasets]) for key in datasets[0]}
        found = np.isfinite(every["ec50"])
        computed = np.isfinite(every["lower"])
        open_share = float(np.mean(~closed(every)[computed]))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.log10(every["ec50"][found] / every["true"][found])
        q1, median, q3 = np.quantile(ratio, [0.25, 0.5, 0.75])
        strata = "; ".join(
            f"counts per profile {low:g} to {high:g}: "
            + coverage(
                lambda d, low=low, high=high: (
                    (d["counts"] >= low) & (d["counts"] < high)
                )
            )
            if np.isfinite(high)
            else f"counts per profile {low:g} or more: "
            + coverage(lambda d, low=low: d["counts"] >= low)
            for low, high in COUNT_STRATA
        )
        text = (
            f"EC50 found {np.mean(found):.3f}; log10(EC50 / true EC50) median "
            f"{median:+.3f}, interquartile range {q1:+.3f} to {q3:+.3f}; coverage of "
            "the 95% interval "
            f"{coverage(lambda d: np.ones(d['ec50'].size, dtype=bool))}; intervals "
            f"open at an end {open_share:.3f}; closed intervals: {coverage(closed)}; "
            "closed, of genes that pass the gate with two doses beyond each bend of "
            f"the fitted curve: {coverage(lambda d: closed(d) & d['readable'])}; true "
            f"curve with two doses beyond each bend: {coverage(lambda d: d['bends'])}; "
            f"without: {coverage(lambda d: ~d['bends'])}; {strata}"
        )
        return [
            (
                f"{cell.label}: EC50s of 'll4', constant variance, "
                f"{every['ec50'].size:,} Hill genes with a true EC50 within the doses, "
                f"{len(datasets)} datasets",
                f"seed [{SEED}, {POWER}, {cell.number}, dataset]",
                text,
                "n/a",
                "info",
            )
        ]


def ec50_curve_rows() -> list[tuple[str, ...]]:
    """The coverage of the EC50 interval on ll4 curves with normal errors of constant
    variance, where the curve is the true model, at K = 9 x 2 and 9 x 3."""
    from cytepool.stats.dose_curves import fit_dose_curves
    from cytepool.stats.potency import ec50s

    out = []
    for d, replicates in enumerate(REPLICATES):
        x = np.repeat(DOSES[9], replicates)
        for c, (label, slope, change, ec50) in enumerate(EC50_CURVES_TRUE):
            rng = np.random.default_rng([SEED, EC50_CURVES, d, c])
            with np.errstate(divide="ignore"):
                share = np.where(x > 0, (x / ec50) ** slope, 0.0)
            mean = 6.0 + change * share / (1.0 + share)
            values = mean[:, None] + rng.normal(0.0, EC50_SD, (x.size, EC50_GENES))
            found = ec50s(fit_dose_curves(x, values, models="ll4"))
            ok = np.isfinite(found.ec50_lower)
            holds = (found.ec50_lower[ok] <= ec50) & (ec50 <= found.ec50_upper[ok])
            share_held = float(np.mean(holds))
            error = float(np.sqrt(share_held * (1.0 - share_held) / holds.size))
            median = float(np.median(np.log10(found.ec50[ok] / ec50)))
            out.append(
                (
                    f"EC50 intervals of ll4 curves with normal errors, K = 9 x "
                    f"{replicates}, {label}",
                    f"seed [{SEED}, {EC50_CURVES}, {d}, {c}]",
                    f"coverage {share_held:.3f} (SE {error:.3f}) of {holds.size:,} genes; "
                    f"median log10(EC50 / true EC50) {median:+.3f}",
                    "n/a",
                    "info",
                )
            )
    return out


def core_rows(
    null: int, contrasts: int, checked: int, vehicle_only: int
) -> list[tuple[str, ...]]:
    """The rows of the grid that every statistical pull request adds to."""
    rows = []
    for cell in grid():
        rows += null_rows(cell, null, checked)
        rows += power_rows(cell)
        rows += gate_power_rows(cell)
        rows += contrast_null_rows(cell, contrasts)
        rows += contrast_power_rows(cell)
        if cell.groups == 9:
            rows += shape_rows(cell)
            rows += target_dose_rows(cell)
    rows += vehicle_only_rows(vehicle_only)
    rows += band_rows()
    rows += line_rows()
    rows += named_model_rows()
    rows += ec50_curve_rows()
    return rows


def full_rows(
    chosen: list[DesignCell], null: int, checked: int
) -> list[tuple[str, ...]]:
    """The rows of the release grid: each design cell's null, power and curve rows,
    all information, since the decision rows that pool the cells of each design and
    come after them carry the outcomes; then the vehicle-only design, with the
    smallest design, so that one run holds it when the grid is split by design."""
    rows = []
    for design, cells in designs(chosen).items():
        found = Decisions()
        cell_rows = []
        for cell in cells:
            cell_rows += null_rows(cell, null, checked, found)
            cell_rows += power_rows(cell, found)
            cell_rows += gate_power_rows(cell)
            cell_rows += shape_rows(cell, found)
        rows += [(c, r, v, "n/a", "info") for c, r, v, _, _ in cell_rows]
        rows += decision_rows(design, found)
        if cells[0].number == FULL_NUMBER:
            for number, cells_per_profile in enumerate(FULL_VEHICLE_ONLY_CELLS, 1):
                rows += vehicle_only_rows(
                    FULL_VEHICLE_ONLY_DATASETS, cells_per_profile, number
                )
    return rows


def chosen_designs(wanted: str | None) -> list[DesignCell]:
    """The design cells of the release grid that ``--designs`` names, as ``9x3,4x2``
    for 9 dose groups with 3 replicates and 4 with 2."""
    cells = grid(full=True)
    if wanted is None:
        return cells
    names = {f"{cell.groups}x{cell.replicates}": cell.design for cell in cells}
    unknown = [name.strip() for name in wanted.split(",") if name.strip() not in names]
    if unknown:
        raise ValueError(
            f"--designs takes designs among {', '.join(sorted(names))}, got "
            f"{', '.join(repr(name) for name in unknown)}"
        )
    designs_wanted = {names[name.strip()] for name in wanted.split(",")}
    return [cell for cell in cells if cell.design in designs_wanted]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--full",
        action="store_true",
        help="the release grid: K = 3, 4, 6 and 9, 2 to 4 replicates, 30, 100 and "
        "500 cells per profile, one animal per profile or donors crossed with dose, "
        "the composition unchanged or the first cell type halved at the top dose, "
        "with the decision rows of each design",
    )
    parser.add_argument(
        "--designs",
        help="the designs of the release grid to run, such as 9x3,4x2 (default all 12)",
    )
    parser.add_argument(
        "--null-datasets",
        type=int,
        help="null datasets per design cell (1,000 in the core grid, "
        f"{FULL_NULL_DATASETS} in the release grid)",
    )
    parser.add_argument(
        "--contrast-datasets",
        type=int,
        default=200,
        help="null datasets per design cell of the multiple contrast tests (200), "
        "which the release grid does not run",
    )
    parser.add_argument(
        "--check-datasets",
        type=int,
        help="null datasets per design cell of the permutation checks (100 in the "
        f"core grid, {FULL_CHECK_DATASETS} in the release grid)",
    )
    parser.add_argument(
        "--vehicle-only-datasets",
        type=int,
        default=VEHICLE_ONLY_DATASETS,
        help="datasets of the vehicle-only design (200)",
    )
    arguments = parser.parse_args()
    if arguments.designs is not None and not arguments.full:
        parser.error("--designs names designs of the release grid, which needs --full")
    null = arguments.null_datasets
    checked = arguments.check_datasets
    if null is None:
        null = FULL_NULL_DATASETS if arguments.full else 1000
    if checked is None:
        checked = FULL_CHECK_DATASETS if arguments.full else 100
    if checked >= null:
        parser.error(
            "--check-datasets must be below --null-datasets: the checks are compared "
            "with the null datasets they did not run on"
        )
    if arguments.full:
        try:
            chosen = chosen_designs(arguments.designs)
        except ValueError as error:
            parser.error(str(error))
        rows = full_rows(chosen, null, checked)
    else:
        rows = core_rows(
            null,
            arguments.contrast_datasets,
            checked,
            arguments.vehicle_only_datasets,
        )
    print("| check | reference | value | tolerance | result |")
    print("| --- | --- | --- | --- | --- |")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    failed = sum(row[4] == "FAIL" for row in rows)
    print(f"{len(rows)} checks, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
