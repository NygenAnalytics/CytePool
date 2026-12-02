"""Does one sample drive a point of departure? Each cell type's analysis run again
without each of its samples.

Genes enter a cell type's point of departure through a gate and the checks of its
curves, so the value can rest on genes that one animal's profile pushes through.
Filtering genes on significance before modelling shifted benchmark doses lower, and
filters after the fit can bias the distribution of benchmark doses that the rules
read (Webster et al. 2015; O'Brien et al. 2025), so bounds computed from the genes
that survived, as if they had been chosen at random, are too narrow.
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
from ._group_fits import group_positions
from ._masked_arrays import reject_masked
from ._messages import close_matches, fitted_lines, listing
from ._point_of_departure_runs import ROUNDING, PointsRerun, RunValues
from ._reruns import dose_shortfall, run_on_samples
from ._rule_sets import NTP_2018, NTP_CENSORING
from ._run_environment import RunTimes
from .dose_responses import GATE, DoseResponseResult
from .permutation_checks import checked_result
from .stats._points_of_departure import NOT_ANALYSED
from .table import Table
from .transcriptomic_points_of_departure import PointsOfDeparture

__all__ = ["LeaveOneOutCheck", "leave_one_out_check"]

_LISTED = 5  # samples a printout names at one end, before "or n more"


class LeaveOneOutCheck:
    """How far each cell type's points of departure move when its analysis runs again
    without each of its samples, from :func:`leave_one_out_check`.

    ``summary`` has one row per cell type asked for and rule, cell types in the
    result's order and rules in the order of the points of departure: ``group_id``;
    ``rule``; ``checked``, whether the cell type ran without its samples; ``reason``,
    why not, empty when checked; ``point_of_departure``, the value checked, as the
    summary of the :class:`~cytepool.PointsOfDeparture` gives it; ``n_dose_groups``,
    the dose groups of the analysis's curves, the vehicle included, and
    ``lowest_dose`` and ``top_dose``, their lowest positive and highest dose;
    ``n_runs``, the samples left out, one run each (0 where not checked);
    ``share_of_runs_with_a_point_of_departure``, the runs with a finite value over
    all runs; ``lowest_point_of_departure`` and ``highest_point_of_departure``, the
    lowest and the highest value of the runs; and ``samples_left_out_at_lowest`` and
    ``samples_left_out_at_highest``, the sample left out in the run of that value,
    several joined by "; " in the order of the runs where runs tie, empty without.

    A value is NaN without one. Where ETAP gives no value because the lowest median
    BMD of its sets lies more than 3-fold below the lowest dose, ``point_of_departure``
    is NaN, as in the points of departure, while the runs and the two ends give -inf:
    a potency below the doses, which random collections and permutation runs count
    below every value, so that such a run is a cell type's lowest. The ends read
    every run that is not NaN; statistics of cell types not checked are NaN.

    :meth:`table` gives a cell type's runs, one row per sample left out, in the order
    of the cube's samples, as the fit orders them: ``sample_id``; ``dose``;
    ``n_genes_passing_gate``, NaN where the run's gate did not run;
    ``n_genes_entered``, the genes that entered the run's rules, NaN where they read
    none; ``n_dose_groups``, ``lowest_dose`` and ``top_dose`` of the run's curves,
    whose dose groups lack the dose of the sample left out where it was that dose's
    only sample, or where ETAP leaves out a dose of fewer than 2 samples;
    ``reason``, why no rule of the run has a value: why the run was not made, why
    its rules read no genes, or why no gene entered them, empty otherwise; and for
    each rule, ``point_of_departure_<rule>`` and ``reason_<rule>``, why the rule has
    no value in the run, ETAP's case of -inf included, empty for a value. Built by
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
        """One row per cell type and rule, with the value checked, the analysis's
        doses, the runs, how often they give a value, and the lowest and highest value
        with the samples whose runs gave them."""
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
        takes, and its settings and the analysis's settings, the dose axis and its
        unit among them; the rules, the genes that enter them, the id column and the
        gene sets of the points of departure (``points_of_departure``); for every
        cell type asked for (``groups``), whether it was checked and why not, and
        for one whose points of departure were analysed, the samples it used
        (``samples``); for a cell type checked, the samples left out (``left_out``)
        and the seconds of the run with every sample and of the runs without one
        (``run_time``); and the check's ``run_time``.
        """
        record: dict[str, Any] = json.loads(self._record)
        return record

    def table(self, group: str | None = None) -> Table:
        """Return the runs of a cell type, one row per sample left out, with the
        columns the class documentation lists.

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
        name = only_key(group, groups, "group", "cell types", "check")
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
        summary = self._summary
        groups = list(dict.fromkeys(summary["group_id"].tolist()))
        n, checked = len(groups), sum(group in self._tables for group in groups)
        unit = record["result"]["settings"]["dose"]["unit"]
        lines = [
            f"LeaveOneOutCheck of {n:,} cell type{'' if n == 1 else 's'}, "
            f"{checked:,} checked, doses in {unit}; each run leaves out one sample; "
            f"points of departure of genes {record['points_of_departure']['genes']}"
        ]
        for group in groups:
            rows = np.flatnonzero(summary["group_id"] == group).tolist()
            table = self._tables.get(group)
            if table is None:
                lines.append(f"  {group}: not checked: {summary['reason'][rows[0]]}")
                continue
            runs = len(table)
            lost = [j for j in range(runs) if table["reason"][j]]
            lines.append(
                f"  {group}: {runs:,} run{'' if runs == 1 else 's'}"
                + _losses_text(table, lost, table["reason"])
            )
            for row in rows:
                lines.append(
                    f"    {summary['rule'][row]}: {_rule_text(summary, row, table)}"
                )
        return fitted_lines("\n".join(lines))


# The printout.


def _rule_text(summary: Table, row: int, table: Table) -> str:
    """One rule of a checked cell type: the value checked, the lowest and the highest
    value of the runs, with the change in log10 units and the samples left out, and,
    where the analysis has a value, the runs that lose it for a reason of the rule's
    own, by reason; the cell type's line gives the runs that lose every value."""
    rule = str(summary["rule"][row])
    true = float(summary["point_of_departure"][row])
    values = np.asarray(table[f"point_of_departure_{rule}"], dtype=np.float64)
    text = _value_text(true, rule, float(summary["lowest_dose"][row]))
    if not np.isnan(values).all():
        lowest = float(summary["lowest_point_of_departure"][row])
        highest = float(summary["highest_point_of_departure"][row])
        n_dose_groups = float(summary["n_dose_groups"][row])
        ends = [("lowest and highest", lowest)]
        if lowest != highest:
            ends = [("lowest", lowest), ("highest", highest)]
        for end, value in ends:
            text += f"; {end} {_end_text(value, true, rule, table, n_dose_groups)}"
    finite = int(np.count_nonzero(np.isfinite(values)))
    text += f"; a value in {finite:,} of {values.size:,} runs"
    if math.isnan(true):
        return text
    lost = [
        j for j in np.flatnonzero(np.isnan(values)).tolist() if not table["reason"][j]
    ]
    return text + _losses_text(table, lost, table[f"reason_{rule}"])


def _value_text(value: float, rule: str, lowest_dose: float) -> str:
    """A point of departure rounded to 3 significant digits, "< x" for NTP's limit of
    a tenth of the lowest dose, and "no value" for NaN."""
    if math.isnan(value):
        return "no value"
    text = f"{value:.3g}"
    if rule == NTP_2018 and value == lowest_dose / NTP_CENSORING:
        return f"< {text}"
    return text


def _end_text(
    value: float, true: float, rule: str, table: Table, n_dose_groups: float
) -> str:
    """One end of a rule's values: the value, its change from the value checked in
    log10 units, the samples whose runs gave it, and the doses those runs' curves
    lack."""
    values = np.asarray(table[f"point_of_departure_{rule}"], dtype=np.float64)
    at = [j for j, found in enumerate(values.tolist()) if found == value]
    if value == -math.inf:
        # ETAP's case of no value, which the tables give as -inf.
        text = "no value, a set's median BMD more than 3-fold below the lowest dose,"
    else:
        text = _value_text(value, rule, float(table["lowest_dose"][at[0]]))
    if math.isfinite(value) and math.isfinite(true):
        # Rounded first, so that a change of less than 0.005 prints as +0.00.
        text += f" ({round(math.log10(value / true), 2) + 0.0:+.2f})"
    who = _samples_text(table, at)
    text += f" in {len(at):,} runs, without {who}" if len(at) > 1 else f" without {who}"
    lacked = sorted(
        {
            float(table["dose"][j])
            for j in at
            if table["n_dose_groups"][j] < n_dose_groups
        }
    )
    if lacked:
        doses = listing([f"{dose:g}" for dose in lacked], conjunction="or")
        text += f", whose curves lack {doses}"
    return text


def _losses_text(table: Table, runs: list[int], reasons: Any) -> str:
    """Runs without a value, with their samples, grouped by reason in the order of
    the runs."""
    by_reason: dict[str, list[int]] = {}
    for j in runs:
        by_reason.setdefault(str(reasons[j]), []).append(j)
    return "".join(
        f"; no value without {_samples_text(table, which)}: {reason}"
        for reason, which in by_reason.items()
    )


def _samples_text(table: Table, runs: list[int]) -> str:
    """The samples left out in some runs, with their doses; for many, the first few
    and how many more."""
    samples = [str(table["sample_id"][j]) for j in runs]
    if len(samples) > _LISTED:
        return listing(samples, limit=_LISTED, conjunction="or")
    doses = [float(table["dose"][j]) for j in runs]
    if len(set(doses)) == 1:
        return f"{listing(samples, conjunction='or')} {_dose_text(doses[0])}"
    return listing(
        [f"{s} {_dose_text(d)}" for s, d in zip(samples, doses, strict=True)],
        conjunction="or",
    )


def _dose_text(dose: float) -> str:
    return "(vehicle)" if dose == 0.0 else f"at {dose:g}"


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
    value can rest on genes that one animal's profile pushes through. Filtering genes
    on significance before modelling shifted benchmark doses lower, and filters
    after the fit can bias the distribution of benchmark doses that the rules read
    (Webster et al. 2015; O'Brien et al. 2025), so bounds computed from the genes that
    survived, as if they had been chosen at random, are too narrow. For each cell
    type, the check runs :func:`~cytepool.dose_response` again on the design's
    samples without one of the samples the cell type used, with every setting of the
    result (its gate, its curves, benchmark responses and averaging, or its rule
    set, and its seed and batch), reads the same rules with the same gene sets and
    id column, without random collections, and does so for each sample in turn
    (https://docs.nygen.io/CytePool/statistics/potency#leave-one-out-check). The
    summary gives, for each cell type and rule, the lowest and the highest value of
    the runs and the samples whose runs gave them, and how often the runs give a
    value. Before the runs, each cell type runs once with every sample and must give
    its points of departure again: the same number of genes entered, values equal up
    to a relative 1e-9 and the same statuses, so that the runs are the analysis the
    points record.

    Each run is the analysis of real samples, so a run whose remaining samples alias a
    dose with the batch, lose the vehicle, or fall short of a rule set's minimums
    reads as the analysis would: under ETAP, a run without one of 3 vehicle samples
    is not modelled, and a run without one sample of a pair at a dose leaves that dose
    out, so the runs without either sample of the pair are the same analysis. Such
    runs show how close the design sits to the minimums, which
    :func:`~cytepool.check_dose_design` reports without any run, and the table gives
    each run's dose groups, lowest and top dose, so that a run whose curves lack a
    dose shows it. A run whose remaining doses cannot hold a recorded setting (a
    ``spline_df``, or the gate's spline or MCP test) is not made, and counts as a run
    without a value, with the reason.

    The range of the runs is not a confidence interval: leaving out one sample
    measures each sample's influence through every stage, the gate's calls included,
    and not the spread of repeated studies. A sample whose run moves a value more
    than the others, or removes it, is one to inspect, with its cells and counts and
    its profile in :func:`~cytepool.plotting.plot_dose_response`, and to leave out
    only for a reason recorded apart from the value: choosing the samples by the
    value they give moves the value towards the end chosen. Under a rule set
    Williams' permutations, and under ``averaging="akaike"`` the bootstrap of bounds,
    add Monte Carlo error to each run's values: run the analysis at another ``rng``
    to see how far that alone moves a value before reading a move as a sample's. Each
    sample is taken as one replicate, a profile of one animal or well; several
    libraries of one animal would each be left out alone, which understates the
    animal's influence.

    A cell type of n samples costs n + 1 analyses of it. On two threads one analysis
    takes about 40 s per 10,000 genes on the gate's path; about 90 s per cell type of
    the guide's TCDD livers under ETAP, whose Williams' permutations run again in
    each run; and about 3 minutes per 200 genes through the gate with
    ``averaging="akaike"`` and ``"epa"``, whose bootstrap runs again. ``samples``
    runs the samples named alone.

    Args:
        points_of_departure: The :class:`~cytepool.PointsOfDeparture` of a result
            of :func:`~cytepool.dose_response`, as :func:`~cytepool.points_of_departure`
            returned them, keeping their analysis.
        groups: A cell type of the points of departure or a list of them; all by
            default. A cell type whose points of departure were not analysed is not
            checked, with the reason.
        samples: A sample id of the analysis's design or a list of them, each left out
            in a run of its own; None (default) for every sample each cell type
            used. A sample named that a cell type did not use is skipped there, and
            a cell type that used none of the samples named is not checked, with the
            reason.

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
    asked = _asked_groups(groups, result)
    named = _asked_samples(samples, result)
    analyses = {group: stage.true_values(group) for group in asked}
    clock = RunTimes()
    records: list[dict[str, Any]] = []
    tables: dict[str, Table] = {}
    for group in asked:
        record, runs = _check_cell_type(stage, group, analyses[group], named, clock)
        if record["checked"]:
            tables[group] = _runs_table(runs, stage.rules)
            record["run_time"] = clock.group_record(group)
        records.append(record)
    provenance = {
        "method": "leave_one_out_check",
        "versions": software_versions(),
        "settings": {"groups": None if groups is None else asked, "samples": named},
        "result": checked_result(result),
        "points_of_departure": stage.record(),
        "groups": records,
        "run_time": clock.record(),
    }
    summary = _summary(stage.rules, analyses, records, tables)
    return LeaveOneOutCheck(summary, tables, provenance)


def _asked_groups(groups: Any, result: DoseResponseResult) -> list[str]:
    """The cell types asked for, in the result's order; each one named must be a cell
    type of the result, whose points of departure hold every one."""
    reject_masked(groups, "groups")
    if groups is None:
        return list(result.groups)
    assert result.cube is not None  # a result keeps a cube with its design
    ids = result.cube.groups["group_id"].tolist()
    named = [ids[position] for position in group_positions(result.cube, groups)]
    for name in named:
        if name not in result.groups:
            raise KeyError(
                f"no cell type {name!r} in the points of departure; they hold "
                f"{listing(list(result.groups))}"
            )
    return [group for group in result.groups if group in named]


def _asked_samples(samples: Any, result: DoseResponseResult) -> list[str] | None:
    """The samples named, each once and each a sample of the analysis's design, as
    given."""
    reject_masked(samples, "samples")
    if samples is None:
        return None
    if isinstance(samples, str):
        samples = [samples]
    if not isinstance(samples, Sequence | np.ndarray):
        raise TypeError(
            "samples must be a sample id or a list of them, got "
            f"{type(samples).__name__}"
        )
    names = list(samples)
    if not names:
        raise ValueError("samples is empty; name one, or pass None for every sample")
    for name in names:
        if not isinstance(name, str):
            raise TypeError(
                f"samples must name each as text, got {type(name).__name__} {name!r}"
            )
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"samples names {listing(repeated)} more than once")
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
    passes (NaN where it did not run), and what its rules read."""

    sample: str
    dose: float
    passing: float
    values: RunValues

    @property
    def reason(self) -> str:
        """Why no rule of the run has a value: why it was not made, why its rules
        read no genes, or why no gene entered them; or ''."""
        if self.values.not_analysed:
            return self.values.not_analysed
        return self.values.reasons[0] if self.values.n_genes == 0 else ""

    def rule_reasons(self) -> list[str]:
        """Each rule's reason for no value, ETAP's case of -inf included, empty for a
        value."""
        return [
            "" if math.isfinite(value) else reason
            for value, reason in zip(
                self.values.points.tolist(), self.values.reasons, strict=True
            )
        ]


def _check_cell_type(
    stage: PointsRerun,
    group: str,
    true: RunValues,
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
    with clock.stage("with_every_sample", group):
        again = stage.values(run_on_samples(result, every, [group]), group)
    if not again.same(true):
        raise ValueError(
            f"{group!r} run again with every sample does not give its points of "
            "departure, the same number of genes entered, values equal up to a "
            f"relative {ROUNDING:g} and the same statuses: the cube's values, the "
            "options or CytePool changed since the analysis; compute the points of "
            "departure again and check them"
        )
    doses = np.asarray(design[result.dose.column], dtype=np.float64)
    runs = []
    with clock.stage("without_each_sample", group):
        for sample in left_out:
            rows = [i for i in every if i != position[sample]]
            runs.append(
                _run(stage, group, sample, float(doses[position[sample]]), rows)
            )
    record |= {"checked": True, "left_out": left_out}
    return record, runs


def _run(
    stage: PointsRerun, group: str, sample: str, dose: float, rows: list[int]
) -> _Run:
    """The analysis of a cell type on the design's rows without one sample, or why
    the remaining doses cannot hold the result's settings."""
    shortfall = dose_shortfall(stage.analysis, rows)
    if shortfall:
        n_rules = len(stage.rules)
        reason = f"{shortfall} without {sample}"
        # A run not made reads no genes, as one whose cell type is not analysed.
        values = RunValues(
            math.nan,
            np.full(n_rules, math.nan),
            (NOT_ANALYSED,) * n_rules,
            (reason,) * n_rules,
        )
        return _Run(sample, dose, math.nan, values)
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
        "n_dose_groups": numbers([run.values.n_dose_groups for run in runs]),
        "lowest_dose": numbers([run.values.lowest_dose for run in runs]),
        "top_dose": numbers([run.values.top_dose for run in runs]),
        "reason": text_column([run.reason for run in runs]),
    }
    reasons = [run.rule_reasons() for run in runs]
    for i, rule in enumerate(rules):
        columns[f"point_of_departure_{rule}"] = numbers(
            [float(run.values.points[i]) for run in runs]
        )
        columns[f"reason_{rule}"] = text_column([found[i] for found in reasons])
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
    rules: tuple[str, ...],
    analyses: Mapping[str, RunValues],
    records: list[dict[str, Any]],
    tables: Mapping[str, Table],
) -> Table:
    """One row per cell type asked for and rule: the value checked and the analysis's
    doses, the runs, the share with a value and the two ends; NaN and empty where a
    cell type was not checked."""
    rows: list[dict[str, Any]] = []
    for record in records:
        group = record["group_id"]
        analysis = analyses[group]
        found = tables.get(group)
        for i, rule in enumerate(rules):
            value = float(analysis.points[i])
            row: dict[str, Any] = {
                "group_id": group,
                "rule": rule,
                "checked": record["checked"],
                "reason": record["reason"],
                # The points of departure give ETAP's case of -inf as no value.
                "point_of_departure": math.nan if value == -math.inf else value,
                "n_dose_groups": analysis.n_dose_groups,
                "lowest_dose": analysis.lowest_dose,
                "top_dose": analysis.top_dose,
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
            "n_dose_groups": numbers("n_dose_groups"),
            "lowest_dose": numbers("lowest_dose"),
            "top_dose": numbers("top_dose"),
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
