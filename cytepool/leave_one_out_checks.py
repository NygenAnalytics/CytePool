"""Does one sample drive a point of departure? Each cell type's analysis run again
without each of its samples.

Genes enter a cell type's point of departure through a gate and the checks of its
curves, so the value can rest on genes that one animal's profile pushes through, and
bounds computed from the genes that survived, as if they had been chosen at random,
are too narrow (Webster et al. 2015; O'Brien et al. 2025).
:func:`~cytepool.leave_one_out_check` runs each cell type's whole analysis again
without each sample it used, with every setting of the result, reads the same rules,
and gives how far each point of departure moves and without which sample
(https://docs.nygen.io/CytePool/statistics/potency#leave-one-out-check).

References:
    Webster AF, Chepelev N, Gagné R, Kuo B, Recio L, Williams A, Yauk CL (2015).
    Impact of genomics platform and statistical filtering on transcriptional benchmark
    doses (BMD) and multiple approaches for selection of chemical point of departure
    (PoD). PLOS ONE 10, e0136764. doi:10.1371/journal.pone.0136764

    O'Brien JM, Mitchell CA, Auerbach SS, et al. (2025). Bioinformatic workflows for
    deriving transcriptomic points of departure: current status, data gaps, and
    research priorities. Toxicological Sciences 203, 147-159.
    doi:10.1093/toxsci/kfae145

    Ewald JD, Basu N, Crump D, Boulanger E, Head J (2022). Characterizing variability
    and uncertainty associated with transcriptomic dose-response modeling.
    Environmental Science & Technology 56, 15960-15968. doi:10.1021/acs.est.2c04665
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ._analysis_records import only_key, software_versions
from ._columns import text_column
from ._masked_arrays import reject_masked
from ._messages import close_matches, fitted_lines, listing
from ._point_of_departure_runs import ROUNDING, PointsRerun, RunValues
from ._reruns import dose_shortfall, run_on_samples
from ._rule_sets import NTP_2018, NTP_CENSORING
from ._run_environment import RunTimes
from .dose_responses import GATE, DoseResponseResult
from .permutation_checks import checked_result
from .table import Table
from .transcriptomic_points_of_departure import PointsOfDeparture

__all__ = ["LeaveOneOutCheck", "leave_one_out_check"]

BELOW_THE_DOSES = "below the doses, where ETAP gives no value"
"""How the printout gives ETAP's case of no value, a lowest median BMD more than
3-fold below the lowest dose, which the tables give as -inf."""
_LISTED = 5  # samples a printout names at one end, before "or n more"


class LeaveOneOutCheck:
    """How far each cell type's points of departure move when its analysis runs again
    without each of its samples, from :func:`leave_one_out_check`.

    ``summary`` has one row per cell type asked for and rule, cell types in the
    result's order and rules in the order of the points of departure: ``group_id``;
    ``rule``; ``checked``, whether the cell type ran without its samples; ``reason``,
    why not, empty when checked; ``point_of_departure``, the value of the points of
    departure checked; ``n_runs``, the samples left out, one run each (0 where not
    checked); ``share_of_runs_with_a_point_of_departure``;
    ``lowest_point_of_departure`` and ``highest_point_of_departure``, the lowest and
    the highest value over the runs; and ``samples_left_out_at_lowest`` and
    ``samples_left_out_at_highest``, the sample left out in the run of that value,
    several joined by "; " in the order of the runs where runs tie, empty without.

    Values follow one convention in both tables: NaN without a value, and -inf where
    ETAP gives no value because the lowest median BMD of its sets lies more than
    3-fold below the lowest dose, a potency below the doses that random collections
    and permutation runs count below every value, so that it is the lowest value of a
    cell type. The :class:`~cytepool.PointsOfDeparture` give that case as NaN with
    the status ``"no value"`` and the reason; the printout writes it in words. The
    share counts the runs with a finite value; the ends read every run that is not
    NaN; statistics of cell types not checked are NaN.

    :meth:`table` gives a cell type's runs, one row per sample left out, in the order
    of the cube's samples, as the fit orders them: ``sample_id``; ``dose``;
    ``n_genes_passing_gate``, NaN where the run's gate did not run;
    ``n_genes_entered``, the genes that entered the run's rules, NaN where they read
    none; ``lowest_dose`` and ``top_dose``, the lowest positive and the highest dose
    of the run's curves, which differ from the analysis's where the run left out a
    dose's only sample, or ETAP left a level of fewer than 2 samples out; ``reason``,
    why the run's rules read no genes, or why the run was not made, empty otherwise;
    and ``point_of_departure_<rule>`` for each rule. Built by
    :func:`leave_one_out_check`; immutable.

    Raises:
        TypeError: If ``summary`` is not a ``Table``, ``tables`` not a mapping of cell
            type to ``Table``, or ``provenance`` not a mapping that JSON can write.
        ValueError: If ``provenance`` holds a NaN or an infinity.
    """

    __slots__ = ("_summary", "_tables", "_record")

    _summary: Table
    _tables: Mapping[str, Table]
    _record: str

    def __init__(
        self,
        summary: Table,
        tables: Mapping[str, Table],
        provenance: Mapping[str, Any],
    ) -> None:
        if not isinstance(summary, Table):
            raise TypeError(f"summary must be a Table, got {type(summary).__name__}")
        if not isinstance(tables, Mapping):
            raise TypeError(
                "tables must be a mapping of cell type to Table, got "
                f"{type(tables).__name__}"
            )
        for key, table in tables.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"tables must be keyed by cell type, got the key {key!r}"
                )
            if not isinstance(table, Table):
                raise TypeError(
                    f"tables[{key!r}] must be a Table, got {type(table).__name__}"
                )
        if not isinstance(provenance, Mapping):
            raise TypeError(
                f"provenance must be a mapping, got {type(provenance).__name__}"
            )
        state = {
            "_summary": summary,
            "_tables": MappingProxyType(dict(tables)),
            # JSON holds no arrays: json.dumps raises TypeError for one.
            "_record": json.dumps(provenance, allow_nan=False),
        }
        for name, value in state.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("LeaveOneOutCheck is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("LeaveOneOutCheck is immutable")

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (LeaveOneOutCheck, (self._summary, dict(self._tables), self.provenance))

    @property
    def summary(self) -> Table:
        """One row per cell type and rule, with the value checked, the runs, how often
        they give a value, and the lowest and highest value with the samples whose
        runs gave them."""
        return self._summary

    @property
    def settings(self) -> dict[str, Any]:
        """The settings ``groups`` and ``samples``, as given, as a new dict, also in
        the provenance."""
        settings: dict[str, Any] = json.loads(self._record)["settings"]
        return settings

    @property
    def provenance(self) -> dict[str, Any]:
        """A JSON-serialisable record of what produced every number, as a new dict.

        It holds the versions of the software; the settings; the result checked
        (``result``): its cube's fingerprint, its gate and its seed, which every run
        takes, and its settings and the analysis's settings; the rules, the genes
        that enter them, the id column, the gene sets and the doses' unit of the
        points of departure (``points_of_departure``); for every cell type asked for
        (``groups``), whether it was checked and why not, and for one whose points
        of departure were analysed, the samples it used (``samples``); for a cell
        type checked, the samples left out (``left_out``), the lowest positive and
        the top dose of its curves, each run's reason for each rule without a value
        (``reasons``, by run and rule, empty for a value), and the seconds of the run
        with every sample and of the runs without one (``run_time``); and the
        check's ``run_time``.
        """
        record: dict[str, Any] = json.loads(self._record)
        return record

    def table(self, group: str | None = None) -> Table:
        """Return the runs of a cell type, one row per sample left out.

        Args:
            group: A cell type that was checked; it may be left out when one cell
                type was asked for.

        Raises:
            ValueError: If ``group`` is left out and several cell types were asked
                for.
            TypeError: If ``group`` is not a string.
            KeyError: If the cell type was not asked for or not checked; the message
                says why.
        """
        groups = list(dict.fromkeys(self._summary["group_id"].tolist()))
        name = only_key(group, groups, "group", "cell types")
        if not isinstance(name, str):
            reject_masked(name, "group")
            raise TypeError(
                f"group must be a cell type (str), got {type(name).__name__}"
            )
        found = self._tables.get(name)
        if found is not None:
            return found
        if name not in groups:
            raise KeyError(
                f"no cell type {name!r} was asked for; cell types are: "
                f"{listing(groups) or '(none)'}{close_matches(name, groups)}"
            )
        reason = self._summary["reason"][self._summary["group_id"].tolist().index(name)]
        raise KeyError(f"cell type {name!r} was not checked: {reason}")

    def __repr__(self) -> str:
        record = self.provenance
        stage = record["points_of_departure"]
        entries = record["groups"]
        n = len(entries)
        checked = sum(1 for entry in entries if entry["checked"])
        lines = [
            f"LeaveOneOutCheck of points of departure, genes {stage['genes']}: "
            f"{n:,} cell type{'' if n == 1 else 's'}, {checked:,} checked; each run "
            "leaves out one sample"
        ]
        summary = self._summary
        for entry in entries:
            group = entry["group_id"]
            if not entry["checked"]:
                lines.append(f"  {group}: not checked: {entry['reason']}")
                continue
            runs = len(entry["left_out"])
            lines.append(
                f"  {group}: {runs:,} run{'' if runs == 1 else 's'}, each without one "
                "sample"
            )
            for row in np.flatnonzero(summary["group_id"] == group).tolist():
                rule = str(summary["rule"][row])
                text = _rule_text(
                    summary,
                    row,
                    _Runs.of(self._tables[group], rule, entry, stage["rules"]),
                    stage["unit"],
                )
                lines.append(f"    {rule}: {text}")
        return fitted_lines("\n".join(lines))


# The printout.


@dataclass(frozen=True)
class _Runs:
    """A cell type's runs as the printout reads one rule: each run's sample, dose,
    value, the lowest and top dose of its curves and its reason for no value; and
    the analysis's lowest and top dose."""

    samples: list[str]
    doses: list[float]
    values: np.ndarray
    lowest_doses: list[float]
    top_doses: list[float]
    reasons: list[str]
    lowest_dose: float
    top_dose: float

    @classmethod
    def of(
        cls, table: Table, rule: str, entry: Mapping[str, Any], rules: list[str]
    ) -> "_Runs":
        i = rules.index(rule)
        return cls(
            samples=table["sample_id"].tolist(),
            doses=np.asarray(table["dose"], dtype=np.float64).tolist(),
            values=np.asarray(table[f"point_of_departure_{rule}"], dtype=np.float64),
            lowest_doses=np.asarray(table["lowest_dose"], dtype=np.float64).tolist(),
            top_doses=np.asarray(table["top_dose"], dtype=np.float64).tolist(),
            reasons=[reasons[i] for reasons in entry["reasons"]],
            lowest_dose=_number(entry["lowest_dose"]),
            top_dose=_number(entry["top_dose"]),
        )


def _number(value: float | None) -> float:
    return math.nan if value is None else float(value)


def _rule_text(summary: Table, row: int, runs: _Runs, unit: str) -> str:
    """One rule of a checked cell type: the value checked, the lowest and the highest
    value without one sample, with the change in log10 units and the samples left
    out, and, where the analysis has a value, the runs that lose it, by reason."""
    rule = str(summary["rule"][row])
    true = float(summary["point_of_departure"][row])
    text = _value_text(true, rule, runs.lowest_dose)
    values = runs.values
    if not np.isnan(values).all():
        lowest = float(summary["lowest_point_of_departure"][row])
        highest = float(summary["highest_point_of_departure"][row])
        text += (
            f"; without one sample, lowest {_end_text(lowest, true, rule, runs, unit)}"
            f", highest {_end_text(highest, true, rule, runs, unit)}"
        )
    finite = int(np.count_nonzero(np.isfinite(values)))
    text += f"; a value in {finite:,} of {values.size:,} runs"
    if math.isnan(true):
        return text
    without: dict[str, list[int]] = {}
    for j in np.flatnonzero(np.isnan(values)).tolist():
        without.setdefault(runs.reasons[j], []).append(j)
    for reason, which in without.items():
        text += f"; no value without {_samples_text(which, runs, unit)}: {reason}"
    return text


def _value_text(value: float, rule: str, lowest_dose: float) -> str:
    """A point of departure rounded to 3 significant digits, "< x" for NTP's limit of
    a tenth of the lowest dose, and ETAP's case of no value in words."""
    if math.isnan(value):
        return "no value"
    if value == -math.inf:
        return BELOW_THE_DOSES
    text = f"{value:.3g}"
    if rule == NTP_2018 and value == lowest_dose / NTP_CENSORING:
        return f"< {text}"
    return text


def _end_text(value: float, true: float, rule: str, runs: _Runs, unit: str) -> str:
    """One end of a rule's values: the value, its change from the value checked in
    log10 units, the samples whose runs gave it, and the dose range of those runs'
    curves where it differs from the analysis's."""
    at = [j for j, found in enumerate(runs.values.tolist()) if found == value]
    text = _value_text(value, rule, runs.lowest_doses[at[0]])
    if math.isfinite(value) and math.isfinite(true):
        text += f" ({math.log10(value / true):+.2f})"
    who = _samples_text(at, runs, unit)
    text += f" in {len(at):,} runs, without {who}" if len(at) > 1 else f" without {who}"
    moved = []
    for name, doses, full in (
        ("lowest dose", runs.lowest_doses, runs.lowest_dose),
        ("top dose", runs.top_doses, runs.top_dose),
    ):
        found = sorted({doses[j] for j in at if math.isfinite(doses[j])} - {full})
        if found:
            moved.append(f"{name} is {_either([f'{d:g}' for d in found])} {unit}")
    if moved:
        text += f", whose curves' {' and '.join(moved)}"
    return text


def _samples_text(runs_at: list[int], runs: _Runs, unit: str) -> str:
    """The samples left out in some runs, with their doses; for many, the first few
    and how many more."""
    samples = [runs.samples[j] for j in runs_at]
    if len(samples) > _LISTED:
        return _either(samples)
    doses = [runs.doses[j] for j in runs_at]
    if len(set(doses)) == 1:
        return f"{_either(samples)} at {doses[0]:g} {unit}"
    return _either([f"{s} at {d:g}" for s, d in zip(samples, doses, strict=True)]) + (
        f" {unit}"
    )


def _either(items: list[str]) -> str:
    """Items as "a", "a or b", "a, b or c", or the first few and how many more."""
    if len(items) > _LISTED:
        return ", ".join(items[:_LISTED]) + f" or {len(items) - _LISTED:,} more"
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f" or {items[-1]}"


# The check.


def leave_one_out_check(
    points_of_departure: PointsOfDeparture,
    *,
    groups: str | Sequence[str] | None = None,
    samples: str | Sequence[str] | None = None,
) -> LeaveOneOutCheck:
    """Run each cell type's analysis again without each of its samples, and give how
    far its points of departure move and without which sample.

    The genes that enter a point of departure pass a gate and the checks of their
    curves, and the rules read the few of them with the lowest benchmark doses, so a
    value can rest on genes that one animal's profile pushes through: bounds computed
    from the genes that survived a filter, as if they had been chosen at random, are
    too narrow (Webster et al. 2015; O'Brien et al. 2025). For each cell type, the
    check runs :func:`~cytepool.dose_response` again on the design's samples without
    one of the samples the cell type used, with every setting of the result (its
    gate, its curves, benchmark responses and averaging, or its rule set, and its
    seed and batch), reads the same rules with the same gene sets and id column,
    without random collections, and does so for each sample in turn
    (https://docs.nygen.io/CytePool/statistics/potency#leave-one-out-check). The
    summary gives, for each cell type and rule, the lowest and the highest value of
    the runs and the samples whose runs gave them, and how often the runs give a
    value. Before the runs, each cell type runs once with every sample and must give
    its points of departure again: the same genes, values equal up to a relative
    1e-9 and the same statuses, so that the runs are the analysis the points record.

    Each run is the analysis of real samples, so a run whose remaining samples alias a
    dose with the batch, lose the vehicle, or fall short of a rule set's minimums
    reads as the analysis would: under ETAP, a run without one of 3 vehicle samples
    is not modelled, and a run without one sample of a pair at a dose leaves that dose
    out, so the runs without either sample of the pair are the same analysis. Such
    runs show how close the design sits to the minimums, which
    :func:`~cytepool.check_dose_design` reports without any run, and the table gives
    each run's lowest and top dose. A run whose remaining doses cannot hold a recorded
    setting (a ``spline_df``, or the gate's spline or MCP test) is not made, and
    counts as a run without a value, with the reason.

    The range of the runs is not a confidence interval: leaving out one sample
    measures each sample's influence through every stage, the gate's calls included,
    and not the spread of repeated studies. A sample whose run moves a value more
    than the others, or removes it, is one to inspect, with its cells and counts and
    its profile in :func:`~cytepool.plotting.plot_dose_response`, and to leave out
    only for a reason recorded apart from the value: choosing the samples by the
    value they give moves the value towards the end chosen. Each sample is taken as
    one replicate, a profile of one animal or well; several libraries of one animal
    would each be left out alone, which understates the animal's influence.

    A cell type of n samples costs n + 1 analyses of it: on two threads about 40 s
    per 10,000 genes for the curves and bounds of the gate's genes, and about 90 s
    for a cell type of the TCDD livers of the guide under ETAP's rule set, whose
    Williams' permutations and, under ``averaging="akaike"``, the bootstrap of each
    gene that passes the gate, about 3 minutes for 200 genes with ``"epa"``, run
    again in each run. ``samples`` runs the samples named alone.

    Args:
        points_of_departure: The :class:`~cytepool.PointsOfDeparture` of a result
            of :func:`~cytepool.dose_response`, as :func:`~cytepool.points_of_departure`
            returned them, keeping their analysis.
        groups: A cell type of the points of departure or a list of them; all by
            default. A cell type whose points of departure were not analysed is not
            checked, with the reason.
        samples: A sample id of the analysis's design or a list of them, each left out
            in a run of its own; None (default) for every sample each cell type
            used. A cell type that used none of the samples named is not checked,
            with the reason.

    Returns:
        The summary of each cell type and rule, each cell type's runs, and a
        provenance record.

    Raises:
        TypeError: If ``points_of_departure`` is not a
            :class:`~cytepool.PointsOfDeparture`, or ``groups`` or ``samples`` is
            not text or a list of text, or is or holds a numpy masked array.
        ValueError: If the points of departure keep no analysis, ``groups`` or
            ``samples`` is empty or names one twice, or a cell type run with every
            sample does not give its points of departure again.
        KeyError: If ``groups`` names a cell type the points of departure do not
            hold, or ``samples`` a sample that is not in the analysis's design.
    """
    if isinstance(points_of_departure, DoseResponseResult):
        raise TypeError(
            "points_of_departure must be the PointsOfDeparture of a result, whose "
            "rules the runs read, got a DoseResponseResult; pass "
            "points_of_departure(result, ...)"
        )
    if not isinstance(points_of_departure, PointsOfDeparture):
        raise TypeError(
            "points_of_departure must be a PointsOfDeparture, from "
            f"points_of_departure, got {type(points_of_departure).__name__}"
        )
    stage = PointsRerun.of(points_of_departure)
    result = stage.analysis
    held = list(dict.fromkeys(points_of_departure.summary["group_id"].tolist()))
    asked = _asked_groups(groups, held)
    named = _asked_samples(samples, result)
    clock = RunTimes()
    records: list[dict[str, Any]] = []
    tables: dict[str, Table] = {}
    for group in asked:
        record, runs = _check_cell_type(stage, group, named, clock)
        if record["checked"]:
            tables[group] = _runs_table(runs, stage.rules)
            record["run_time"] = clock.group_record(group)
        records.append(record)
    provenance = {
        "method": "leave_one_out_check",
        "versions": software_versions(),
        "settings": {"groups": None if groups is None else asked, "samples": named},
        "result": checked_result(result),
        "points_of_departure": stage.record() | {"unit": result.dose.unit},
        "groups": records,
        "run_time": clock.record(),
    }
    return LeaveOneOutCheck(_summary(stage, records, tables), tables, provenance)


def _names(value: Any, argument: str, what: str) -> list[str]:
    """A name or a list of names, each once."""
    reject_masked(value, argument)
    if isinstance(value, str):
        return [value]
    if not isinstance(value, Sequence | np.ndarray):
        raise TypeError(
            f"{argument} must be {what} or a list of them, got {type(value).__name__}"
        )
    names = list(value)
    if not names:
        raise ValueError(f"{argument} is empty; name one, or pass None for all")
    for name in names:
        if not isinstance(name, str):
            raise TypeError(
                f"{argument} must name each as text, got {type(name).__name__} {name!r}"
            )
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"{argument} names {listing(repeated)} more than once")
    return names


def _asked_groups(groups: Any, held: list[str]) -> list[str]:
    """The cell types asked for, in the result's order."""
    if groups is None:
        return held
    names = _names(groups, "groups", "a cell type")
    for name in names:
        if name not in held:
            raise KeyError(
                f"no cell type {name!r} in the points of departure; they hold "
                f"{listing(held) or '(none)'}{close_matches(name, held)}"
            )
    return [group for group in held if group in names]


def _asked_samples(samples: Any, result: DoseResponseResult) -> list[str] | None:
    """The samples named, each a sample of the analysis's design, as given."""
    if samples is None:
        return None
    names = _names(samples, "samples", "a sample id")
    assert result.design is not None  # a result keeps a design with its cube
    ids = result.design.samples["sample_id"].tolist()
    for name in names:
        if name not in ids:
            raise KeyError(
                f"no sample {name!r} in the analysis's design; its samples are "
                f"{listing(ids)}{close_matches(name, ids)}"
            )
    return names


@dataclass(frozen=True)
class _Run:
    """A run without one sample: the sample and its dose, the genes the run's gate
    passes (NaN where it did not run), what its rules read, and why it was not made,
    empty when made."""

    sample: str
    dose: float
    passing: float
    values: RunValues
    not_made: str = ""

    @property
    def reason(self) -> str:
        """Why the run's rules read no genes, or why it was not made, or ''."""
        return self.not_made or self.values.not_analysed

    def rule_reasons(self) -> list[str]:
        """Each rule's reason for no value, empty for a value."""
        if self.reason:
            return [self.reason] * len(self.values.points)
        return [
            "" if math.isfinite(value) else reason
            for value, reason in zip(
                self.values.points.tolist(), self.values.reasons, strict=True
            )
        ]


def _check_cell_type(
    stage: PointsRerun,
    group: str,
    named: list[str] | None,
    clock: RunTimes,
) -> tuple[dict[str, Any], list[_Run]]:
    """Run a cell type's analysis again with every sample and without each sample
    asked for, or say why not: the cell type's record and its runs."""
    result = stage.analysis
    record: dict[str, Any] = {
        "group_id": group,
        "checked": False,
        "reason": stage.unchecked(group),
    }
    if record["reason"]:
        return record, []
    report = result.design_report.samples
    mine = np.flatnonzero(report["group_id"] == group)
    used = [
        str(report["sample_id"][i]) for i in mine.tolist() if bool(report["used"][i])
    ]
    record["samples"] = used
    left_out = used if named is None else [s for s in used if s in named]
    if not left_out:
        record["reason"] = (
            f"the cell type uses none of the samples named; it uses {listing(used)}"
        )
        return record, []
    assert result.design is not None  # a result keeps a design with its cube
    design = result.design.samples
    position = {sample: i for i, sample in enumerate(design["sample_id"].tolist())}
    every = list(range(len(position)))
    true = stage.true_values(group)
    with clock.stage("full_series", group):
        again = stage.values(run_on_samples(result, every, [group]), group)
    if not again.same(true):
        raise ValueError(
            f"{group!r} run again with every sample does not give its points of "
            f"departure, the same genes, values equal up to a relative {ROUNDING:g} "
            "and the same statuses: the cube's values, the options or CytePool "
            "changed since the analysis; compute the points of departure again and "
            "check them"
        )
    doses = np.asarray(design[result.dose.column], dtype=np.float64)
    runs = []
    with clock.stage("without_each_sample", group):
        for sample in left_out:
            rows = [i for i in every if i != position[sample]]
            runs.append(
                _run(stage, group, sample, float(doses[position[sample]]), rows)
            )
    record |= {
        "checked": True,
        "left_out": left_out,
        "lowest_dose": true.lowest_dose if math.isfinite(true.lowest_dose) else None,
        "top_dose": true.top_dose if math.isfinite(true.top_dose) else None,
        "reasons": [run.rule_reasons() for run in runs],
    }
    return record, runs


def _run(
    stage: PointsRerun, group: str, sample: str, dose: float, rows: list[int]
) -> _Run:
    """The analysis of a cell type on the design's rows without one sample, or why
    the remaining doses cannot hold the result's settings."""
    shortfall = dose_shortfall(stage.analysis, rows)
    n_rules = len(stage.rules)
    if shortfall:
        return _Run(
            sample,
            dose,
            math.nan,
            RunValues(math.nan, np.full(n_rules, math.nan), (), ()),
            f"{shortfall} without {sample}",
        )
    run = run_on_samples(stage.analysis, rows, [group])
    gate = run.tables.get((group, GATE))
    passing = math.nan if gate is None else float(np.count_nonzero(gate["passes_gate"]))
    return _Run(sample, dose, passing, stage.values(run, group))


def _runs_table(runs: list[_Run], rules: tuple[str, ...]) -> Table:
    """A cell type's runs, one row per sample left out."""

    def numbers(values: list[float]) -> np.ndarray:
        return np.array(values, dtype=np.float64)

    columns: dict[str, Any] = {
        "sample_id": text_column([run.sample for run in runs]),
        "dose": numbers([run.dose for run in runs]),
        "n_genes_passing_gate": numbers([run.passing for run in runs]),
        "n_genes_entered": numbers([run.values.n_genes for run in runs]),
        "lowest_dose": numbers([run.values.lowest_dose for run in runs]),
        "top_dose": numbers([run.values.top_dose for run in runs]),
        "reason": text_column([run.reason for run in runs]),
    }
    for i, rule in enumerate(rules):
        columns[f"point_of_departure_{rule}"] = numbers(
            [float(run.values.points[i]) for run in runs]
        )
    return Table(columns)


def _ends(values: np.ndarray, samples: list[str]) -> dict[str, Any]:
    """What a rule's runs give: the share with a finite value, and the lowest and the
    highest value that is not NaN, -inf included, with the samples left out in the
    runs that gave each, joined by "; " in the order of the runs."""
    held = ~np.isnan(values)
    found: dict[str, Any] = {
        "share_of_runs_with_a_point_of_departure": float(
            np.count_nonzero(np.isfinite(values)) / values.size
        )
    }
    if not held.any():
        return found
    for end, value in (("lowest", values[held].min()), ("highest", values[held].max())):
        found[f"{end}_point_of_departure"] = float(value)
        found[f"samples_left_out_at_{end}"] = "; ".join(
            sample
            for sample, run in zip(samples, values.tolist(), strict=True)
            if run == value
        )
    return found


def _summary(
    stage: PointsRerun, records: list[dict[str, Any]], tables: Mapping[str, Table]
) -> Table:
    """One row per cell type asked for and rule: the value checked, the runs, the
    share with a value and the two ends; NaN and empty where a cell type was not
    checked."""
    rows: list[dict[str, Any]] = []
    for record in records:
        group = record["group_id"]
        true = stage.true_values(group).points
        found = tables.get(group)
        for i, rule in enumerate(stage.rules):
            row: dict[str, Any] = {
                "group_id": group,
                "rule": rule,
                "checked": record["checked"],
                "reason": record["reason"],
                "point_of_departure": float(true[i]),
                "n_runs": 0,
            }
            if found is not None:
                values = np.asarray(found[f"point_of_departure_{rule}"])
                row |= {"n_runs": int(values.size)}
                row |= _ends(values, found["sample_id"].tolist())
            rows.append(row)

    def numbers(name: str) -> np.ndarray:
        return np.array([row.get(name, math.nan) for row in rows], dtype=np.float64)

    def text(name: str) -> np.ndarray:
        return text_column([row.get(name, "") for row in rows])

    return Table(
        {
            "group_id": text("group_id"),
            "rule": text("rule"),
            "checked": np.array([row["checked"] for row in rows], dtype=bool),
            "reason": text("reason"),
            "point_of_departure": numbers("point_of_departure"),
            "n_runs": np.array([row["n_runs"] for row in rows], dtype=np.int64),
            "share_of_runs_with_a_point_of_departure": numbers(
                "share_of_runs_with_a_point_of_departure"
            ),
            "lowest_point_of_departure": numbers("lowest_point_of_departure"),
            "highest_point_of_departure": numbers("highest_point_of_departure"),
            "samples_left_out_at_lowest": text("samples_left_out_at_lowest"),
            "samples_left_out_at_highest": text("samples_left_out_at_highest"),
        }
    )
