"""The points of departure of a cell type's analysis run again, as the checks of points
of departure read them: :func:`~cytepool.permutation_check` runs each cell type on
permuted doses, and :func:`~cytepool.leave_one_out_check` without each of its
samples. Each run reads the rules of the points of departure checked, with their gene
sets and id column, and the values compare as random collections compare them.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._rule_sets import SET_GENES
from .dose_responses import DoseResponseResult
from ._reruns import dose_response_arguments
from .stats._points_of_departure import (
    MIN_GENES,
    NOT_ANALYSED,
    SET_RULES,
    compared_values,
)
from .transcriptomic_points_of_departure import PointsOfDeparture, points_of_departure

ROUNDING = 1e-9
"""The relative difference within which two runs' p-values or points of departure are
the same up to rounding: runs of one analysis on other machines, or with other tests
beside the gate's, differ by about 1e-13."""


@dataclass(frozen=True)
class RunValues:
    """What a run's rules read in a cell type: the genes that entered (NaN where the
    run read none, or stopped at the gate), each rule's point of departure as random
    collections compare it (NaN without a value, -inf for ETAP's no value more than
    3-fold below the lowest dose), status and reason for no value, and the dose
    groups, the vehicle included, the lowest positive and the top dose of the run's
    curves (NaN without)."""

    n_genes: float
    points: np.ndarray
    statuses: tuple[str, ...]
    reasons: tuple[str, ...] = ()
    lowest_dose: float = math.nan
    top_dose: float = math.nan
    n_dose_groups: float = math.nan

    def same(self, other: "RunValues") -> bool:
        """Whether two runs give the same number of genes entered, statuses and values
        up to rounding."""
        return (
            self.statuses == other.statuses
            and bool(
                np.allclose(
                    self.points, other.points, rtol=ROUNDING, atol=0.0, equal_nan=True
                )
            )
            and self.n_genes == other.n_genes
        )

    @property
    def not_analysed(self) -> str:
        """Why the run's rules read no genes in the cell type, or ''."""
        if self.statuses and self.statuses[0] == NOT_ANALYSED:
            return self.reasons[0]
        return ""


def values_of(points: PointsOfDeparture, group: str) -> RunValues:
    """A cell type's genes, values, statuses, reasons and doses in points of
    departure."""
    summary = points.summary
    rows = np.flatnonzero(summary["group_id"] == group)
    first = int(rows[0])
    entry = next(e for e in points.provenance["groups"] if e["group_id"] == group)
    return RunValues(
        float(summary["n_genes_entered"][first]),
        compared_values(
            summary["point_of_departure"][rows],
            summary["status"][rows],
            summary["gene_set"][rows],
        ),
        tuple(summary["status"][rows].tolist()),
        tuple(summary["reason"][rows].tolist()),
        float(summary["lowest_dose"][first]),
        float(summary["top_dose"][first]),
        float(len(entry["doses"])) if entry["doses"] else math.nan,
    )


@dataclass(frozen=True)
class PointsRerun:
    """How the points of departure of an analysis are read again in its runs: the
    analysis, the arguments that run it again whole, the rules, the fewest genes a rule
    needs, and whether a rule set chooses the genes."""

    points: PointsOfDeparture
    analysis: DoseResponseResult
    arguments: dict[str, Any]
    rules: tuple[str, ...]
    fewest_genes: int
    rule_set: bool

    @classmethod
    def of(cls, points: PointsOfDeparture) -> "PointsRerun":
        analysis = points.result
        if analysis is None:
            raise ValueError(
                "the points of departure keep no analysis to run again: they are the "
                "runs without the top dose, or were rebuilt without it; check the "
                "PointsOfDeparture that points_of_departure returned"
            )
        rules = tuple(points.settings["rules"])
        return cls(
            points=points,
            analysis=analysis,
            arguments=dose_response_arguments(analysis, potency=True),
            rules=rules,
            fewest_genes=min(SET_GENES if r in SET_RULES else MIN_GENES for r in rules),
            rule_set=analysis.settings["rules"] is not None,
        )

    def values(self, run: DoseResponseResult, group: str) -> RunValues:
        """The genes that entered a run's rules, and each rule's value and status."""
        found = points_of_departure(
            run,
            gene_sets=self.points.gene_sets,
            rules=list(self.rules),
            id_column=self.points.settings["id_column"],
            n_random_collections=0,
            rng=0,
        )
        return values_of(found, group)

    def unchecked(self, group: str) -> str:
        """Why a cell type's points of departure cannot be checked, or ''."""
        summary = self.points.summary
        rows = np.flatnonzero(summary["group_id"] == group)
        if rows.size and summary["status"][rows[0]] == NOT_ANALYSED:
            return f"its points of departure were not analysed: {summary['reason'][rows[0]]}"
        return ""

    def true_values(self, group: str) -> RunValues:
        """A cell type's values in the points of departure checked."""
        return values_of(self.points, group)

    def record(self) -> dict[str, Any]:
        """The rules, genes, id column and gene sets, for the provenance."""
        settings = self.points.settings
        return {
            "rules": list(self.rules),
            "genes": settings["genes"],
            "id_column": settings["id_column"],
            "gene_sets": self.points.provenance["gene_sets"],
        }
