"""Whether a dose series supports tests in each cell type, checked before anything is
fitted.

A dose analysis compares each dose with the vehicle, the samples given no dose, and
judges each difference against the variation between replicates given the same dose.
:func:`~cytepool.check_dose_design` says what each cell type (group) of a cube
supports, and returns a :class:`~cytepool.DoseDesignReport`
(https://docs.nygen.io/CytePool/statistics/dose-response#dose-design-check):

1. Samples. A design sample enters a cell type as it enters the cell type's fit in
   limma_voom: with at least ``min_cells`` cells there, when the cube records cells,
   some counts, and at least ``min_counts`` counts summed over all features. For the
   pathway scores or activities of one cell type's samples, a design sample enters
   when the scores hold it with a score that is not missing, and for the
   composition of a cube's cell types, when it has cells.
   Filtering can leave a dose group without a sample in some cell types, as
   dreamlet's documentation warns for the time points of an ordered covariate
   (Hoffman et al. 2026).
2. Dose groups. The distinct doses of the design's samples, the vehicle (dose 0)
   first. In a cell type, a dose group that keeps no sample is dropped. The
   replicates of a dose group are its samples or, when the design has random
   intercepts, the fewest levels of a random intercept's grouping among them, such
   as the animals whose samples it holds.
3. The dose-group model. The design's terms, an intercept, and an indicator of each
   treated dose group that keeps a sample, on the samples used. Its rank, by R's
   ``qr()`` rule, gives the residual degrees of freedom. A dose group is estimable,
   comparable with the vehicle apart from the design's other terms, when its column
   lies outside the span of the other columns (Searle 1971), which R's ``qr()`` and
   limma's ``nonEstimable`` report with the column placed last. The indicators of
   the dose groups are disjoint, so the rule is read without placing each column
   last: dose group c is estimable when zbar_c, the mean row of the other columns
   over its samples, lies in the row space of those columns with each treated
   sample's row centred within its dose group (the vehicle's rows as they are), and
   its column's part outside the span is more than R's tolerance of 1e-7 of its
   norm, 1 / (1 + n_c zbar_c' V zbar_c) > 1e-14 for its n_c samples and V the
   inverse cross-product of the centred rows. Random intercepts are checked on these
   samples as ``Design.check`` checks them.
4. The batch. A dose group is confounded with a processing batch, such as a lane or
   a plate, when its difference from the vehicle is also a difference between
   batches: it is estimable, and not once the batches join the model. Batches of a
   single sample are pooled into one first, since such a batch cannot be told apart
   from its sample's own deviation; a sample alone in its batch, when it is the only
   one, joins no batch. A batch that coincides with the condition breaks the
   control of false positives, which summing the counts within each batch restores
   (Lun and Marioni 2017). The rule finds exact confounding only: a batch that is
   unbalanced across the doses without confounding them belongs in the design too.

Series crossed with dose:
    With ``by``, a column of the sample table such as the time, genotype or drug,
    each of its values holds a dose series of its own, with its own vehicle. The
    dose groups are then each series' doses, and the model of a cell type is one
    model of all its samples: the design's terms, an intercept, an indicator of each
    series after the first, and an indicator of each treated dose group of each
    series that keeps a sample. Estimable dose groups, replicates, the batch and
    random intercepts are checked on that one model, so that an animal sampled in two
    series replicates its doses jointly, and each series gets its own status by the
    rules below, read on its own dose groups.

A shared vehicle:
    In a compound screen, the vehicle wells of a plate serve every compound on it.
    With ``shared_vehicle``, the value of ``by`` that marks those samples, the series
    are the other values, each compared with the one vehicle: the model has no
    indicator of each series, only the design's terms (such as the plate), an
    intercept and an indicator of each treated dose group of each series, and each
    series' statuses are read on its dose groups with the shared vehicle as its own.

Statuses:
    - ``"refused"``: no dose analysis. Every sample was left out; the design, or the
      cell type, has no vehicle sample; no treated sample is left; no treated dose
      group is estimable; or the random intercepts cannot be estimated beside the
      dose groups.
    - ``"descriptive"``: curves that describe the means of the dose groups, without
      p-values or bounds. No estimable treated dose group has two replicates, so no
      dose has a replicate; the model leaves no residual degrees of freedom; or a
      batch is confounded with an estimable dose group, unless the design has the
      batch as a random intercept and the vehicle and each such group span two or
      more batches.
    - ``"inferential"``: tests with p-values, and curves with bounds.

ETAP's design minimums:
    With ``rules="etap_2024"``, the report lists the design minimums of EPA's
    Transcriptomic Assessment Products (US EPA 2024) that samples show, each met or
    not: at least eight doses and a vehicle, spaced by half a log10 down from the
    highest dose, the lowest a full log10 below the second lowest (Sec. 3.4.1.3); at
    least four animals of each sex in each dose group (Sec. 3.4.2); and, per cell
    type and sex, at least two passing samples at each dose level and three passing
    vehicle samples (Sec. 3.4.5.2), passing being the cell type's filter of samples.
    Without a column of each sample's sex, the design's samples are checked as one
    data set of one sex, as ETAP analyses each sex apart and as
    ``dose_response(rules="etap_2024")`` checks each call, and the sexes are not
    checked.
    A step counts as half a log10 within 0.05 of 0.5, and as a full log10 within
    0.05 of 1. ETAP excludes a dose level with fewer than two passing samples and
    goes on, so such a level is listed without changing the rules' status; any other
    unmet minimum makes the status a deviation.

References:
    Hoffman GE, Lee D, Bendl J, Prashant NM, Hong A, Casey C, Alvia M, Shao Z,
    Argyriou S, Therrien K, Venkatesh S, Voloudakis G, Haroutunian V, Fullard JF,
    Roussos P (2026). Efficient differential expression analysis of large-scale
    single-cell transcriptomics data using Dreamlet. Nature Communications 17, 9597.
    doi:10.1038/s41467-026-75680-8

    Lun ATL, Marioni JC (2017). Overcoming confounding plate effects in differential
    expression analyses of single-cell RNA-seq data. Biostatistics 18, 451-464.
    doi:10.1093/biostatistics/kxw055

    Searle SR (1971). Linear Models. Wiley, New York.

    US EPA (2024). Standard Methods for Development of EPA Transcriptomic Assessment
    Products (ETAPs). EPA/600/X-23/083, US Environmental Protection Agency, Office of
    Research and Development. doi:10.23645/epacomptox.25365496
"""

import json
import numbers
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ._analysis_records import cube_samples, only_key
from ._columns import missing_mask, text_column
from ._dose_series import series_key, series_labels, shared_vehicle_label
from ._doses import column_doses, distinct_doses, dose_text, is_axis_column
from ._expression_values import MIN_CELLS
from ._group_fits import (
    group_positions,
    group_samples,
    min_cells_setting,
    min_counts_setting,
    no_samples_reason,
)
from ._linear_algebra import column_space
from ._masked_arrays import reject_masked
from ._messages import fitted_lines, listing, quoted
from ._options import checked_choice
from ._rule_sets import (
    ETAP_2024,
    ETAP_ANIMALS,
    ETAP_DOSES,
    ETAP_LOWEST_STEP,
    ETAP_PASSING_SAMPLES,
    ETAP_STEP,
    ETAP_STEP_TOLERANCE,
    ETAP_VEHICLE_SAMPLES,
)
from ._sample_scores import (
    VALUE_KINDS,
    SampleScores,
    checked_sample_column,
    design_rows,
    sample_scores,
)
from .activity import Activities
from .cube import Cube
from .design import Design
from .design._design_matrices import refuse_random_effects
from .design.checks import DesignReport, _aliasing, _relation, _same_partition
from .design.formula import RandomEffect
from .dose_axes import DoseAxis
from .normalization import library_sizes
from .pathway_scores import PathwayScores
from .stats._mixed_model_designs import mixed_design_of_samples, random_intercepts
from .stats._swept_least_squares import group_sums
from .table import Table

__all__ = ["DoseDesignReport", "check_dose_design"]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]

INFERENTIAL, DESCRIPTIVE, REFUSED = "inferential", "descriptive", "refused"
RULE_SETS = (ETAP_2024,)
"""The rule sets with design minimums; NTP 2018 states none."""
MET, DEVIATION = "met", "deviation"
# What ETAP does when a minimum is unmet.
DESIGN_DEVIATION = "deviation from the design"
LEVEL_EXCLUDED = "dose level excluded"
NOT_MODELLED = "dose response not modelled"


class DoseDesignReport:
    """What each cell type of a dose series supports, from :func:`check_dose_design`.

    Tables, one row per cell type checked, or per cell type and dose group or sample,
    in the order of the cube's groups (or of ``groups``), doses ascending. With
    ``by``, the column ``series`` holds each row's series, the value of ``by`` as a
    label, after ``group_id`` in ``summary`` and ``doses`` and after ``sample_id`` in
    ``samples``, and ``summary`` has one row per cell type and series and ``doses``
    one per cell type, series and dose of that series, the series in order. With a
    shared vehicle, the value of ``by`` that marks it is no series: its label marks
    the vehicle's samples in ``samples``, its row starts each series' rows of
    ``doses``, and each series' ``n_samples_used`` counts the shared vehicle's samples
    with its own:

    - ``summary``: ``group_id``; ``status``, ``"inferential"``, ``"descriptive"`` or
      ``"refused"``; ``reason``, why the cell type is not inferential, empty when it
      is; ``n_dose_groups``, the dose groups that keep a sample, the vehicle
      included, and ``n_dose_groups_dropped``, those that keep none;
      ``n_dose_groups_estimable``, the treated dose groups that the design can
      compare with the vehicle, which with the vehicle are the dose groups a curve
      can use; ``n_samples_used`` and ``n_samples_left_out``; ``df_residual``, the
      residual degrees of freedom of the dose-group model, NaN when no sample is
      used, with ``by`` the cell type's one model, repeated for each series; and,
      with a rule set, ``rules_status``, ``"met"`` or ``"deviation"``.
    - ``doses``: ``group_id``; ``dose``, in the axis's unit; ``n_samples_used`` and
      ``n_samples_left_out``; ``n_cells_min``, when the cube records cells, and
      ``total_counts_min``, over the samples used (NaN for a group that keeps no
      sample), neither for scores; ``estimable``, whether the design can compare
      the treated dose group with the vehicle apart from its other terms (False for
      the vehicle, the reference, and for groups that keep no sample); and, with a
      batch, ``confounded_with_batch``, whether the group's difference from the
      vehicle is also a difference between batches (False for groups that are not
      estimable). A design that has the batch as a random intercept compares such
      groups against the variance between batches, so they do not make the cell type
      descriptive when the vehicle and each of them span two or more batches.
    - ``samples``: ``group_id``; ``sample_id``; ``dose``; ``n_cells``, when the cube
      records cells; ``total_counts``, the counts summed over all features, which
      ``min_counts`` reads, neither for scores; ``used``; and ``reason``, why the
      sample was left out, empty when used.
    - ``minimums``: with a rule set, one row per minimum, met or not, and None
      without: ``group_id``, None for a minimum of the design; ``sex``, None for a
      minimum of the doses and for every row of one data set checked without sexes;
      ``minimum``, ``"dose_levels"``, ``"dose_spacing"``, ``"sexes"`` (only with
      sexes), ``"animals_per_sex_and_dose"``, ``"passing_samples_per_dose"`` or
      ``"passing_vehicle_samples"``; ``section``, of the rule set's document;
      ``required`` and ``observed``, as text; ``met``; and ``when_unmet``, what the
      rule set does when the minimum is unmet.

    ``design_check`` is :meth:`Design.check` of the design given, and ``settings``
    the settings of the check, the dose axis as :meth:`DoseAxis.to_dict` gives it,
    with None for ``min_cells`` and ``min_counts`` for scores, and ``values``, the
    kind of values of samples checked, as a result's ``provenance["scores"]["type"]``
    names it, or None for a cube.
    https://docs.nygen.io/CytePool/statistics/dose-response#dose-design-check
    explains how to read the report, and
    https://docs.nygen.io/CytePool/statistics/dose-response#dose-crossed-factors
    a report of series crossed with dose.

    Built by :func:`check_dose_design`. Immutable.

    Raises:
        TypeError: If ``summary``, ``doses`` or ``samples`` is not a ``Table``,
            ``minimums`` is neither a ``Table`` nor None, ``design_check`` is not a
            ``DesignReport``, or ``settings`` is not a mapping that JSON can write.
        ValueError: If ``settings`` holds a NaN or an infinity.
    """

    __slots__ = (
        "_summary",
        "_doses",
        "_samples",
        "_minimums",
        "_design_check",
        "_settings",
    )

    _summary: Table
    _doses: Table
    _samples: Table
    _minimums: Table | None
    _design_check: DesignReport
    _settings: str

    def __init__(
        self,
        summary: Table,
        doses: Table,
        samples: Table,
        minimums: Table | None,
        design_check: DesignReport,
        settings: Mapping[str, Any],
    ) -> None:
        for label, table in (
            ("summary", summary),
            ("doses", doses),
            ("samples", samples),
        ):
            if not isinstance(table, Table):
                raise TypeError(f"{label} must be a Table, got {type(table).__name__}")
        if minimums is not None and not isinstance(minimums, Table):
            raise TypeError(
                f"minimums must be a Table or None, got {type(minimums).__name__}"
            )
        if not isinstance(design_check, DesignReport):
            raise TypeError(
                "design_check must be a DesignReport, got "
                f"{type(design_check).__name__}"
            )
        if not isinstance(settings, Mapping):
            raise TypeError(
                f"settings must be a mapping, got {type(settings).__name__}"
            )
        state = {
            "_summary": summary,
            "_doses": doses,
            "_samples": samples,
            "_minimums": minimums,
            "_design_check": design_check,
            # JSON holds no arrays: json.dumps raises TypeError for one.
            "_settings": json.dumps(settings, allow_nan=False),
        }
        for name, value in state.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("DoseDesignReport is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("DoseDesignReport is immutable")

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (
            DoseDesignReport,
            (
                self._summary,
                self._doses,
                self._samples,
                self._minimums,
                self._design_check,
                self.settings,
            ),
        )

    @property
    def summary(self) -> Table:
        """One row per cell type, with its status, the reason, its dose groups and its
        samples."""
        return self._summary

    @property
    def doses(self) -> Table:
        """One row per cell type and dose group, with its samples, cells and counts, and
        whether it is estimable."""
        return self._doses

    @property
    def samples(self) -> Table:
        """One row per cell type and design sample, used or left out, and why."""
        return self._samples

    @property
    def minimums(self) -> Table | None:
        """One row per minimum of the rule set checked, met or not, or None without
        one."""
        return self._minimums

    @property
    def design_check(self) -> DesignReport:
        """:meth:`Design.check` of the design given."""
        return self._design_check

    @property
    def settings(self) -> dict[str, Any]:
        """The settings of the check as a new dict, with ``dose``, the axis as
        :meth:`DoseAxis.to_dict` gives it, which ``DoseAxis(**settings["dose"])``
        rebuilds, ``by``, ``batch``, ``rules``, ``sex``, ``min_cells``, ``min_counts``
        and ``groups``, as given, and ``values``, the kind of values of samples checked,
        None for a cube."""
        settings: dict[str, Any] = json.loads(self._settings)
        return settings

    def status(self, group: str | None = None, series: Any = None) -> str:
        """The status of a cell type: ``"inferential"``, ``"descriptive"`` or
        ``"refused"``; of a series in it with ``by``.

        Args:
            group: A group id; may be left out when the report checked one group.
            series: With ``by``, the series, as the report's column ``series`` names it
                or as the value of the sample table's column; refused without ``by``.

        Raises:
            ValueError: If ``group`` is left out and the report checked several,
                ``series`` is left out with ``by`` or given without it.
            KeyError: If the report did not check ``group`` or ``series``.
        """
        reject_masked(series, "series")
        return str(self._summary["status"][self._row(group, series)])

    def rules_status(self, group: str | None = None) -> str:
        """Whether a cell type meets the minimums of the rule set checked:
        ``"met"`` or ``"deviation"``.

        A deviation means that a minimum of the design, or the minimum of passing
        vehicle samples of the cell type, is unmet; dose levels that the rule set
        excludes for want of passing samples are listed in ``minimums`` and leave the
        status unchanged.

        Args:
            group: A group id; may be left out when the report checked one group.

        Raises:
            ValueError: If no rule set was checked, or ``group`` is left out and the
                report checked several groups.
            KeyError: If the report did not check ``group``.
        """
        if "rules_status" not in self._summary:
            raise ValueError(
                "no rule set was checked; pass rules='etap_2024' to check_dose_design"
            )
        return str(self._summary["rules_status"][self._row(group)])

    def _row(self, group: str | None, series: Any = None) -> int:
        ids = list(dict.fromkeys(self._summary["group_id"].tolist()))
        key = only_key(group, ids, "group", "groups")
        if key not in ids:
            raise KeyError(
                f"the report did not check {key!r}; it checked {quoted(ids)}"
            )
        rows = np.flatnonzero(self._summary["group_id"] == key)
        by = self.settings["by"]
        if by is None:
            if series is not None:
                raise ValueError(
                    "series names a series of a check with by, and this one ran "
                    "without; leave series out"
                )
            return int(rows[0])
        labels = self._summary["series"][rows].tolist()
        return int(rows[labels.index(series_key(series, labels, by))])

    def __repr__(self) -> str:
        settings = self.settings
        unit = settings["dose"]["unit"]
        doses = np.unique(self._doses["dose"])
        by = settings["by"]
        # The one group of a composition is its cell types, not a cell type.
        kind = None if settings["values"] is None else VALUE_KINDS[settings["values"]]
        n_groups = len(dict.fromkeys(self._summary["group_id"].tolist()))
        checked = (
            kind.description
            if kind is not None and kind.rows_are_cell_types
            else _count(n_groups, "cell type")
        )
        # With by, the dose groups are each series' doses.
        noun = "dose group" if by is None else "dose"
        header = (
            f"DoseDesignReport: {checked}, {_count(doses.size, noun)} from "
            f"{doses[0]:g} to {doses[-1]:g} {unit}"
        )
        vehicle = settings.get("shared_vehicle")
        if vehicle is not None:
            series = list(dict.fromkeys(self._summary["series"].tolist()))
            header += (
                f", {len(series)} series of {by} against the shared vehicle {vehicle!r}"
            )
        elif by is not None:
            series = list(dict.fromkeys(self._summary["series"].tolist()))
            header += f", {len(series)} series of {by} ({listing(series)})"
        if settings["batch"] is not None:
            header += f", batch {settings['batch']!r}"
        if settings["rules"] is not None:
            header += f", rules {settings['rules']}"
        lines = [header]
        if vehicle is not None:
            for group in dict.fromkeys(self._summary["group_id"].tolist()):
                lines += self._screen_lines(group)
        else:
            for row in range(len(self._summary)):
                lines.append(self._cell_type_line(row, unit, settings["batch"], by))
        check = self._design_check
        if check.errors or check.warnings:
            found = [
                _count(len(issues), kind)
                for kind, issues in (
                    ("error", check.errors),
                    ("warning", check.warnings),
                )
                if issues
            ]
            lines.append(
                f"  design check: {' and '.join(found)} ({', '.join(check.kinds())}); "
                "print report.design_check for the messages"
            )
        return fitted_lines("\n".join(lines))

    def _screen_lines(self, group: str) -> list[str]:
        """A cell type of a screen: its series counted by status, at most five of
        each status other than inferential named with the reason, and the residual
        df of its one model."""
        mine = self._summary.filter(self._summary["group_id"] == group)
        statuses = mine["status"].tolist()
        counts = Counter(statuses)
        found = [
            f"{counts[status]} {status}"
            for status in (INFERENTIAL, DESCRIPTIVE, REFUSED)
            if counts[status]
        ]
        line = f"  {group}: {len(statuses)} series, {listing(found)}"
        df = float(mine["df_residual"][0])
        if not np.isnan(df):
            line += f"; {df:g} residual df"
        lines = [line]
        for status in (DESCRIPTIVE, REFUSED):
            rows = [row for row, found in enumerate(statuses) if found == status]
            if not rows:
                continue
            named = [
                f"{mine['series'][row]} ({mine['reason'][row]})" for row in rows[:5]
            ]
            more = f"; and {len(rows) - 5} more" if len(rows) > 5 else ""
            lines.append(f"    {status}: " + "; ".join(named) + more)
        return lines

    def _cell_type_line(
        self, row: int, unit: str, batch: str | None, by: str | None
    ) -> str:
        summary = self._summary
        group = summary["group_id"][row]
        mine = self._doses["group_id"] == group
        name = group
        if by is not None:
            label = summary["series"][row]
            mine &= self._doses["series"] == label
            name = f"{group}, {by} {label}"
        doses = self._doses.filter(mine)
        parts = [str(summary["status"][row])]
        samples = doses["n_samples_used"]
        kept = samples[samples > 0]
        if kept.size:
            low, high = int(kept.min()), int(kept.max())
            each = f"{low}" if low == high else f"{low} to {high}"
            parts.append(
                f"{kept.size} of {samples.size} dose groups keep a sample, {each} each"
            )
        df = float(summary["df_residual"][row])
        if not np.isnan(df):
            parts.append(f"{df:g} residual df")
        if summary["reason"][row]:
            parts.append(str(summary["reason"][row]))
        # Kept treated dose groups that the design's other terms absorb, beside
        # others that it can compare with the vehicle.
        estimable = doses["estimable"]
        absorbed = (doses["dose"] > 0.0) & (samples > 0) & ~estimable
        if estimable.any() and absorbed.any():
            parts.append(
                f"{dose_text(doses['dose'][absorbed], unit)} cannot be compared with "
                "the vehicle apart from the design's other terms"
            )
        # Confounded dose groups of an inferential cell type are those that a random
        # intercept of the batch compares with the vehicle.
        if batch is not None and summary["status"][row] == INFERENTIAL:
            confounded = doses["confounded_with_batch"]
            if confounded.any():
                parts.append(
                    f"{dose_text(doses['dose'][confounded], unit)} confounded with "
                    f"{batch}, which a random intercept of the design models"
                )
        if self._minimums is not None:
            text = f"rules: {summary['rules_status'][row]}"
            if self.settings["sex"] is None:
                text += " for one data set, the sexes not checked"
            excluded = _excluded_levels(self._minimums, group)
            if excluded:
                text += f", ETAP excludes {excluded}"
            parts.append(text)
        return f"  {name}: " + "; ".join(parts)


def check_dose_design(
    data: Cube | PathwayScores | Activities,
    design: Design,
    *,
    dose: DoseAxis,
    by: str | None = None,
    shared_vehicle: Any = None,
    batch: str | None = None,
    rules: str | None = None,
    sex: str | None = None,
    min_cells: int = MIN_CELLS,
    min_counts: float = 0,
    groups: str | Sequence[str] | None = None,
) -> DoseDesignReport:
    """Check what a dose series supports in every cell type of a cube, or in the
    scores of one cell type's samples.

    For every cell type (group), before anything is fitted: the samples that the
    cell type's fit in :func:`~cytepool.limma_voom` would use, with the same
    ``min_cells`` and ``min_counts``; the samples, cells and counts each dose group
    keeps; the dose groups that the design's other terms, or a processing batch,
    make impossible to compare with the vehicle; the residual degrees of freedom;
    and a status, inferential, descriptive or refused, with the reason (the module
    documentation gives the rules). With ``rules="etap_2024"``, the design minimums
    of EPA's Transcriptomic Assessment Products, each met or not (US EPA 2024).
    https://docs.nygen.io/CytePool/statistics/dose-response#dose-design-check
    explains the check. For pathway scores or activities, the samples are those the
    scores hold with a score that is not missing, and the cell type is the scores'
    (https://docs.nygen.io/CytePool/statistics/dose-response#dose-response-signatures).

    Args:
        data: A cube with a ``counts`` layer, as :func:`~cytepool.limma_voom` takes;
            or the :class:`~cytepool.PathwayScores` or :class:`~cytepool.Activities`
            of the samples of one cell type, as :func:`~cytepool.dose_response`
            takes them, matched to the design's rows by ``sample_id``.
        design: A :class:`~cytepool.Design` of the terms other than dose, such as
            ``Design(cube.samples, "~ 1")`` or ``"~ sex"``, with random intercepts if
            the analysis has them, whose sample table has a ``sample_id`` column with
            cube sample ids and the dose column; its rows may be some of the cube's
            samples, in any order. The check adds the dose groups itself, so a design
            whose terms use the dose column or the axis's columns
            (``{column}_treated``, ``{column}_s1``, ...) is refused. A screen of
            several compounds is checked with ``by`` and ``shared_vehicle``.
        dose: The :class:`~cytepool.DoseAxis` whose ``column`` holds each sample's
            dose, 0 for the vehicle. The dose groups are the distinct doses of the
            design's samples.
        by: A column of the design's samples, such as the time, genotype or drug,
            each of whose values holds a dose series with a vehicle of its own,
            crossed with dose; None (default) for one series. It holds numbers, True
            and False, or text, with two values or more, ordered as the design orders
            a factor's levels: by the levels the design was given for it or a pandas
            categorical's categories, else numbers ascending, False before True and
            text sorted by Unicode code point. The design's terms may not use it,
            since the check adds an indicator of each series itself
            (https://docs.nygen.io/CytePool/statistics/dose-response#dose-crossed-factors).
        shared_vehicle: With ``by``, the value of its column that marks the vehicle
            samples every series is compared with, such as ``"vehicle"`` in a
            compound screen whose vehicle wells serve every compound on their plates,
            by label or by value; None (default) gives each series a vehicle of its
            own. Every sample of that value has dose 0, no other sample has dose 0,
            and the value is not a series, so a screen of one compound is allowed
            (https://docs.nygen.io/CytePool/statistics/dose-response#dose-compound-screens).
        batch: A column of the design's samples that names each sample's processing
            batch, such as a lane, plate or run, read as labels whatever their type;
            None for none.
        rules: ``"etap_2024"`` to list the design minimums of EPA's Transcriptomic
            Assessment Products, each met or not, or None; refused with ``by``,
            since ETAP's minimums are those of one series.
        sex: With ``rules``, and only then: the column of the design's samples that
            holds each sample's sex, to check the minimums of each sex and the sexes
            of a study; a study of one sex has a single value there. Without it, the
            design's samples are checked as one data set of one sex, and the sexes
            are not checked.
        min_cells: The fewest cells a sample needs in a cell type, as in
            :func:`~cytepool.limma_voom`. Ignored when the cube does not record cell
            numbers.
        min_counts: The fewest counts, summed over all features, a sample needs in
            a cell type, as in :func:`~cytepool.limma_voom`.
        groups: A group id or a list of them; all groups by default. ``groups``,
            ``min_cells`` and ``min_counts`` stay at their defaults for scores,
            which chose their samples when they were computed.

    Returns:
        The tables of the cell types, their dose groups, samples and, with
        ``rules``, the minimums, with :meth:`Design.check` of the design.

    Raises:
        TypeError: If ``data`` is not a Cube, PathwayScores or Activities, ``design``
            not a Design, ``dose`` not a DoseAxis, an option has the wrong type, the
            dose column does not hold real numbers, ``shared_vehicle`` is not text,
            True or False, or a number, or ``groups`` or ``min_cells`` is or holds a
            numpy masked array.
        ValueError: If the design has random effects that are not random
            intercepts, has no ``sample_id`` column, names samples the cube does not
            have or names a sample twice; if its terms use the dose column, the axis's
            columns or the ``by`` column; if the dose, ``by``, ``batch`` or ``sex``
            column is missing or holds a missing value; if a dose is not finite or is
            negative, or two doses differ by less than 1e-8 of the dose; if ``by`` is
            the dose column, holds one series or values that would name the same series,
            or the design's levels for it leave out a value; if ``shared_vehicle`` is
            given without ``by`` or names no value of its column, a sample of that
            value has a dose above 0, or another sample has dose 0; if ``rules`` names
            no rule set, is given with ``by``, or ``sex`` is given without ``rules``;
            or if an option is out of range. For scores, if the activities are of contrasts, no
            design sample is among the scores' samples, the design has random effects,
            or ``groups``, ``min_cells`` or ``min_counts`` is given.
        KeyError: If a group is not in the cube.
    """
    inputs = _checked_inputs(
        data,
        design,
        dose,
        by,
        shared_vehicle,
        batch,
        rules,
        sex,
        min_cells,
        min_counts,
        groups,
    )
    checks = [_check_cell_type(inputs, k) for k in range(len(inputs.group_ids))]
    minimums = None
    if rules is not None:
        used = {check.group_id: check.used for check in checks}
        minimums = _etap_2024_minimums(inputs.doses, inputs.sexes, used, dose.unit)
    settings = {
        "dose": dose.to_dict(),
        "by": by,
        "shared_vehicle": inputs.vehicle,
        "batch": batch,
        "rules": rules,
        "sex": sex,
        "min_cells": inputs.min_cells,
        "min_counts": inputs.min_counts,
        "groups": None if groups is None else [check.group_id for check in checks],
        "values": None if inputs.scores is None else inputs.scores.record["type"],
    }
    return DoseDesignReport(
        _summary_table(inputs, checks, minimums),
        _dose_table(inputs, checks),
        _sample_table(inputs, checks),
        minimums,
        design.check(),
        settings,
    )


# The inputs.


@dataclass(frozen=True)
class _Inputs:
    """The checked inputs, with the design's samples in cube order, or in the
    design's order for scores."""

    cube: Cube | None  # None for scores
    scores: SampleScores | None  # None for a cube
    design: Design
    axis: DoseAxis
    group_ids: list[str]  # the cell types to check
    positions: list[int]  # their positions among the cube's groups; none for scores
    sample_ids: list[str]  # the id of each design sample, in the order of the check
    data_rows: IntArray  # its cube position, increasing, or its row of the scores (-1)
    model_rows: IntArray  # the design row of each
    doses: FloatArray  # the dose of each
    by: str | None  # the column of the series crossed with dose
    series: tuple[str | None, ...]  # the series in order; (None,) without by
    # The label of the value of by that marks the vehicle samples every series
    # shares, or None.
    vehicle: str | None
    series_of: IntArray  # the series of each design sample, -1 for a shared vehicle's
    # The cells, a series and a dose in it: the cells of a series together, in the
    # order of the series, doses ascending; without by, the distinct doses. A shared
    # vehicle is the first cell, of series -1.
    cell_series: IntArray
    cell_doses: FloatArray
    cell_of: IntArray  # the cell of each design sample
    batch: str | None  # the batch column
    batches: list[str] | None  # the batch of each, as a label
    batch_modelled: bool  # a random intercept groups the samples as the batch does
    sexes: list[str] | None  # the sex of each, as a label
    min_cells: int | None  # None for scores, which chose their samples
    min_counts: float | None


def _checked_inputs(
    data: Any,
    design: Any,
    axis: Any,
    by: Any,
    shared_vehicle: Any,
    batch: Any,
    rules: Any,
    sex: Any,
    min_cells: Any,
    min_counts: Any,
    groups: Any,
) -> _Inputs:
    reject_masked(groups, "groups")
    scored = isinstance(data, PathwayScores | Activities | SampleScores)
    if not scored and not isinstance(data, Cube):
        raise TypeError(
            "data must be a Cube, or the PathwayScores or Activities of the samples of "
            f"one cell type, got {type(data).__name__}"
        )
    if not isinstance(design, Design):
        raise TypeError(
            "design must be a Design of the terms other than dose, such as "
            "Design(cube.samples, '~ 1'), got " + type(design).__name__
        )
    if not isinstance(axis, DoseAxis):
        raise TypeError(
            "dose must be a DoseAxis, such as DoseAxis('dose', unit='ug/kg', "
            f"metric='administered'), got {type(axis).__name__}"
        )
    if scored:
        refuse_random_effects(design, "dose_response on scores")
    elif design.random:
        random_intercepts(design)
    if rules is not None:
        checked_choice(rules, "rules", RULE_SETS)
        if by is not None:
            raise ValueError(
                "rules lists ETAP's design minimums, which are those of one dose "
                "series; check each series alone, with a design of its samples, or "
                "leave rules out"
            )
    elif sex is not None:
        raise ValueError(
            "sex is read by a rule set's minimums; give rules='etap_2024' with it, or "
            "leave sex out"
        )
    _refuse_dose_terms(design, axis, by)
    cube: Cube | None
    scores: SampleScores | None
    if scored:
        # composition_dose_response passes the values it computed from cell numbers.
        scores = (
            data
            if isinstance(data, SampleScores)
            else sample_scores(data, "check_dose_design")
        )
        cube = None
        _refuse_cube_options(groups, min_cells, min_counts)
        cells, counts, positions = None, None, []
        group_ids = [scores.group]
        sample_ids, data_rows = design_rows(scores, design)
        model_rows = np.arange(len(sample_ids), dtype=np.intp)
    else:
        cube, scores = data, None
        cells, counts = min_cells_setting(min_cells), min_counts_setting(min_counts)
        positions = group_positions(cube, groups)
        group_ids = [str(cube.groups["group_id"][g]) for g in positions]
        data_rows, model_rows = cube_samples(cube, design)
        sample_ids = cube.samples["sample_id"][data_rows].tolist()
    doses = column_doses(design.samples, axis.column)[model_rows]
    # Refuses two doses that differ by rounding, which would make two dose groups.
    distinct_doses(doses, axis.unit)
    series: tuple[str | None, ...] = (None,)
    series_of = np.zeros(doses.size, dtype=np.intp)
    vehicle = None
    if shared_vehicle is not None and by is None:
        raise ValueError(
            "shared_vehicle names the value of by that marks the vehicle samples "
            "every series shares, and by is None; give by, the column of the "
            "compounds, such as by='compound'"
        )
    if by is not None:
        labels, series = series_labels(design, by)
        if shared_vehicle is not None:
            treated = {labels[row] for row, d in zip(model_rows, doses) if d != 0.0}
            untreated = [label for label in series if label not in treated]
            vehicle = shared_vehicle_label(shared_vehicle, series, by, untreated)
            series = tuple(label for label in series if label != vehicle)
        position = {label: s for s, label in enumerate(series)}
        if vehicle is not None:
            position[vehicle] = -1
        series_of = np.array(
            [position[labels[row]] for row in model_rows], dtype=np.intp
        )
        if vehicle is not None:
            _check_shared_vehicle(series_of, doses, sample_ids, by, vehicle)
    pairs = sorted(set(zip(series_of.tolist(), doses.tolist())))
    cell_index = {pair: c for c, pair in enumerate(pairs)}
    batches = None
    if batch is not None:
        labels = _labels(design.samples, batch, "batch")
        batches = [labels[row] for row in model_rows]
    sexes = None
    if sex is not None:
        labels = _labels(design.samples, sex, "sex")
        sexes = [labels[row] for row in model_rows]
    batch_modelled = batches is not None and any(
        _same_partition(_codes(batches), _codes(_levels(design, effect, model_rows)))
        for effect in design.random
    )
    return _Inputs(
        cube=cube,
        scores=scores,
        design=design,
        axis=axis,
        group_ids=group_ids,
        positions=positions,
        sample_ids=sample_ids,
        data_rows=data_rows,
        model_rows=model_rows,
        doses=doses,
        by=by,
        series=series,
        vehicle=vehicle,
        series_of=series_of,
        cell_series=np.array([s for s, _ in pairs], dtype=np.intp),
        cell_doses=np.array([dose for _, dose in pairs], dtype=np.float64),
        cell_of=np.array(
            [cell_index[pair] for pair in zip(series_of.tolist(), doses.tolist())],
            dtype=np.intp,
        ),
        batch=batch,
        batches=batches,
        batch_modelled=batch_modelled,
        sexes=sexes,
        min_cells=cells,
        min_counts=counts,
    )


def _check_shared_vehicle(
    series_of: IntArray,
    doses: FloatArray,
    sample_ids: list[str],
    by: str,
    vehicle: str,
) -> None:
    """Refuse a shared vehicle whose samples are not all of dose 0, or other samples
    of dose 0, which would be a vehicle of their own series."""
    shared = series_of == -1
    for wrong, what in (
        (
            shared & (doses != 0.0),
            f"of {by} {vehicle!r}, the shared vehicle, have a dose",
        ),
        (~shared & (doses == 0.0), f"of dose 0 are not of {by} {vehicle!r}"),
    ):
        if wrong.any():
            named = [sample_ids[i] for i in np.flatnonzero(wrong)]
            raise ValueError(
                f"the samples {quoted(named[:5])}"
                f"{f' and {len(named) - 5} more' if len(named) > 5 else ''} {what}; "
                f"with shared_vehicle, every vehicle sample has {by} {vehicle!r} and "
                "dose 0, and every other sample a dose above 0"
            )


def _refuse_cube_options(groups: Any, min_cells: Any, min_counts: Any) -> None:
    """Refuse the options that choose a cube's cell types and samples, given with
    scores, which are of one cell type and chose their samples when they were
    computed."""
    if groups is not None:
        raise ValueError(
            "groups chooses cell types of a cube, and scores are of the one cell type "
            "they were computed in; leave groups out"
        )
    # The defaults of check_dose_design and dose_response.
    for name, value, default in (
        ("min_cells", min_cells, MIN_CELLS),
        ("min_counts", min_counts, 0),
    ):
        reject_masked(value, name)
        given = isinstance(value, numbers.Real) and not isinstance(value, bool)
        if not (given and value == default):
            raise ValueError(
                f"{name} chooses the samples of a cube's cell type, and the scores "
                "chose theirs when they were computed, as gsva(cube, ..., "
                f"min_cells=...) does; leave {name} out"
            )


def _refuse_dose_terms(design: Design, axis: DoseAxis, by: Any) -> None:
    """Refuse a design whose fixed or random terms use the dose column or the
    columns of the axis, since the check adds the dose groups itself, and with
    ``by``, a column of series that is the dose column or that the terms use, since
    the check adds an indicator of each series itself."""
    names = list(design.model_matrix.variables)
    for effect in design.random:
        names += [*effect.effects.variables, *effect.grouping]
    used = sorted({name for name in names if is_axis_column(name, axis.column)})
    if used:
        raise ValueError(
            f"the design uses {quoted(used)}, but the dose groups are added from the "
            "dose axis; give the design of the other terms, such as "
            "Design(cube.samples, '~ 1'), or '~ sex' for a study of both sexes"
        )
    if by is None:
        return
    checked_sample_column(design.samples, by, "by")
    if by == axis.column:
        raise ValueError(
            f"by names the dose column, {by!r}; name the column that holds each "
            "sample's series, such as the time, genotype or drug"
        )
    if by in names:
        raise ValueError(
            f"the design uses {by!r}, the column of the series, and the check adds "
            "an indicator of each series itself, beside each series' vehicle; give "
            "the design of the other terms, such as Design(cube.samples, '~ 1')"
        )


def _labels(samples: Table, column: Any, argument: str) -> list[str]:
    """The values of a column of the design's samples, as labels."""
    values = checked_sample_column(samples, column, argument)
    missing = np.flatnonzero(missing_mask(values))
    if missing.size:
        # The design's samples were matched to the cube's by their text ids.
        ids = samples["sample_id"][missing].tolist()
        raise ValueError(
            f"the {argument} column {column!r} is missing for sample(s) "
            f"{quoted(ids)}; every sample needs a {argument}"
        )
    return [str(value) for value in values.tolist()]


def _levels(design: Design, effect: RandomEffect, rows: IntArray) -> list[tuple]:
    """The level of a random intercept's grouping for each design row in ``rows``."""
    return list(zip(*(design.samples[name][rows].tolist() for name in effect.grouping)))


def _codes(values: Sequence[Hashable]) -> IntArray:
    """Integer codes of values, one per distinct value, in the order they appear."""
    index: dict[Hashable, int] = {}
    return np.array([index.setdefault(value, len(index)) for value in values])


# One cell type: the facts of its dose-group model, then its status.


@dataclass(frozen=True)
class _Model:
    """The facts of a cell type's dose-group model, from which the status of each of
    its series follows. Arrays of cells hold one value per cell, a series and a dose
    in it, as ``_Inputs`` orders them; arrays of series one per series."""

    kept: IntArray  # the samples each cell keeps
    replicates: IntArray  # those samples, or the fewest levels of a grouping
    batch_spread: np.ndarray  # bool, per series: its vehicle and confounded cells span
    # two batches
    rank: int
    df_residual: float  # NaN without samples
    estimable: np.ndarray  # bool, per cell
    confounded: np.ndarray  # bool, per cell
    relations: list[str]  # per series, its dose columns' relations when none is
    # estimable
    random_error: str  # why the random intercepts cannot be estimated, or ""
    unit: str | None  # a random intercept's grouping nested in the dose groups


@dataclass(frozen=True)
class _CellType:
    """What one cell type keeps and supports, with the status of each series."""

    group_id: str
    used: np.ndarray  # bool, per design sample in the order of the check
    reasons: list[str]  # why each design sample was left out; "" when used
    cells: np.ndarray | None  # cells of each design sample, when the cube records them
    totals: FloatArray | None  # each design sample's counts over all features; a cube's
    model: _Model
    statuses: list[str]  # per series
    why: list[str]  # per series, why it is not inferential; "" when it is


class _Samples(NamedTuple):
    """The design samples a cell type uses, why the others are left out, their cells
    and total counts when the data are a cube, and why none of n samples is used when
    none is."""

    used: np.ndarray
    reasons: list[str]
    cells: np.ndarray | None
    totals: FloatArray | None
    none_used: Callable[[int], str]


def _check_cell_type(inputs: _Inputs, k: int) -> _CellType:
    found = _samples_of(inputs, k)
    model = _dose_group_model(inputs, found.used)
    statuses, why = [], []
    for s in range(len(inputs.series)):
        status, reason = _status(inputs, model, s, found)
        statuses.append(status)
        why.append(reason)
    return _CellType(
        inputs.group_ids[k],
        found.used,
        found.reasons,
        found.cells,
        found.totals,
        model,
        statuses,
        why,
    )


def _samples_of(inputs: _Inputs, k: int) -> _Samples:
    """The samples of the k-th cell type checked: for a cube, those its fit in
    limma_voom would use; for scores, those the scores hold with a score that is not
    missing."""
    scores = inputs.scores
    if scores is None:
        assert inputs.cube is not None and inputs.min_cells is not None
        assert inputs.min_counts is not None
        counts, cells, reasons, used = group_samples(
            inputs.cube,
            inputs.data_rows,
            inputs.positions[k],
            inputs.min_cells,
            inputs.min_counts,
        )
        totals = library_sizes(counts) if counts.size else np.zeros(used.size)
        min_cells, min_counts = inputs.min_cells, inputs.min_counts
        return _Samples(
            used,
            reasons,
            cells,
            totals,
            lambda n: no_samples_reason(n, min_cells, min_counts, cells is not None),
        )
    rows = inputs.data_rows
    held = rows >= 0
    used = np.zeros(rows.size, dtype=bool)
    used[held] = ~np.isnan(scores.values[rows[held]]).all(axis=1)
    reasons = [
        ""
        if seen
        else scores.kind.missing
        if kept
        else "the scores do not hold this sample"
        for kept, seen in zip(held.tolist(), used.tolist(), strict=True)
    ]
    return _Samples(
        used,
        reasons,
        None,
        None,
        lambda n: (
            f"every one of the {n} samples was left out: every score of each sample "
            "the scores hold is missing"
        ),
    )


def _dose_group_model(inputs: _Inputs, used: np.ndarray) -> _Model:
    """The dose-group model of the samples a cell type uses: the design's terms, an
    intercept, an indicator of each series after the first, with ``by``, and an
    indicator of each treated cell that keeps a sample."""
    design, cell_doses = inputs.design, inputs.cell_doses
    rows, cells = inputs.model_rows[used], inputs.cell_of[used]
    kept = np.bincount(cells, minlength=cell_doses.size)
    replicates = kept.copy()
    for effect in design.random:
        replicates = np.minimum(
            replicates, _levels_per_group(_levels(design, effect, rows), cells, kept)
        )
    n_series = len(inputs.series)
    estimable = np.zeros(cell_doses.size, dtype=bool)
    confounded = np.zeros(cell_doses.size, dtype=bool)
    spread = np.zeros(n_series, dtype=bool)
    relations = [""] * n_series
    if not rows.size:
        return _Model(
            kept,
            replicates,
            spread,
            0,
            float("nan"),
            estimable,
            confounded,
            relations=relations,
            random_error="",
            unit=None,
        )
    treated = np.flatnonzero((cell_doses > 0.0) & (kept > 0))
    series_of = inputs.series_of[used]
    # A shared vehicle leaves the series without indicators of their own.
    series_columns = n_series if inputs.vehicle is None else 1
    others = np.column_stack(
        [
            design.matrix[rows],
            np.ones(rows.size),
            (series_of[:, None] == np.arange(1, series_columns)).astype(np.float64),
        ]
    )
    indicators = (cells[:, None] == treated).astype(np.float64)
    x = np.column_stack([others, indicators])
    kept_columns = list(column_space(x).kept)
    # A series compares its doses when it keeps a vehicle sample and a treated one.
    compared = np.array([_compared(inputs, kept, s) for s in range(n_series)])
    of_treated = inputs.cell_series[treated]
    if compared.any():
        estimable[treated] = (
            _outside_span(others, cells, treated) & compared[of_treated]
        )
    aliasing = None
    for s in np.flatnonzero(compared).tolist():
        mine = of_treated == s
        if not estimable[treated[mine]].any():
            aliasing = _aliasing(x) if aliasing is None else aliasing
            relations[s] = _relations(
                inputs, x, aliasing, others.shape[1], treated, mine
            )
    if estimable.any() and inputs.batches is not None:
        labels = [inputs.batches[i] for i in np.flatnonzero(used)]
        with_batch = np.column_stack([others, _batch_columns(labels)])
        outside = _outside_span(with_batch, cells, treated)
        confounded[treated] = estimable[treated] & ~outside
        batches = _levels_per_group(labels, cells, kept)
        for s in range(n_series):
            vehicle = _vehicle_cell(inputs, s)
            mine = confounded & (inputs.cell_series == s)
            spread[s] = (
                vehicle is not None
                and batches[vehicle] >= 2
                and bool(np.all(batches[mine] >= 2))
            )
    random_error, unit = "", None
    if estimable.any() and design.random:
        names = (
            *design.columns,
            "(Intercept)",
            *_series_names(inputs),
            *_cell_names(inputs, treated),
        )
        try:
            mixed_design_of_samples(
                design, rows, x[:, kept_columns], tuple(names[j] for j in kept_columns)
            )
        except ValueError as error:
            random_error = str(error)
            unit = _unit_per_dose_group(design, rows, cells)
    rank = len(kept_columns)
    return _Model(
        kept,
        replicates,
        spread,
        rank,
        float(rows.size - rank),
        estimable,
        confounded,
        relations,
        random_error,
        unit,
    )


def _series_cells(inputs: _Inputs, s: int) -> IntArray:
    """The cells of series s, doses ascending: its own, or the shared vehicle's
    first and then its own."""
    own = np.flatnonzero(inputs.cell_series == s)
    if inputs.vehicle is None:
        return own
    return np.concatenate([[0], own]).astype(np.intp)


def _series_samples(inputs: _Inputs, s: int) -> np.ndarray:
    """Whether each design sample is one of series s's, the shared vehicle's
    included."""
    mine: np.ndarray = inputs.series_of == s
    if inputs.vehicle is not None:
        mine |= inputs.series_of == -1
    return mine


def _vehicle_cell(inputs: _Inputs, s: int) -> int | None:
    """The cell of a series' vehicle, or None when the design has no vehicle sample
    in the series."""
    cells = _series_cells(inputs, s)
    found = cells[inputs.cell_doses[cells] == 0.0]
    return int(found[0]) if found.size else None


def _compared(inputs: _Inputs, kept: IntArray, s: int) -> bool:
    """Whether series s keeps a vehicle sample and a treated sample."""
    vehicle = _vehicle_cell(inputs, s)
    treated = (inputs.cell_series == s) & (inputs.cell_doses > 0.0)
    return vehicle is not None and bool(kept[vehicle]) and bool(kept[treated].any())


def _status(inputs: _Inputs, model: _Model, s: int, found: _Samples) -> tuple[str, str]:
    """The status of a cell type's series s and the reason, from the facts of its
    dose-group model, by the rules of the module documentation in order."""
    mine = _series_cells(inputs, s)
    doses, kept = inputs.cell_doses[mine], model.kept[mine]
    estimable, replicates = model.estimable[mine], model.replicates[mine]
    of_series = _series_samples(inputs, s)
    n_used = int(kept.sum())
    if not n_used:
        return REFUSED, found.none_used(int(np.count_nonzero(of_series)))
    if doses[0] != 0.0:
        if inputs.by is not None:
            # A value of by whose samples all have dose 0 may be the vehicle of all.
            treated = np.bincount(
                inputs.series_of[inputs.doses != 0.0], minlength=len(inputs.series)
            )
            untreated = [inputs.series[t] for t in np.flatnonzero(treated == 0)]
            hint = (
                f"; if the samples of {inputs.by} {untreated[0]!r} are the vehicle of "
                f"every series, pass shared_vehicle={untreated[0]!r}"
                if untreated
                else ""
            )
            return REFUSED, (
                f"series {inputs.series[s]} of {inputs.by} has no sample of dose 0, "
                "a vehicle of its own, which each series' doses are compared with; "
                "add its vehicle samples, or compare its doses with each other with "
                f"limma_voom on its samples{hint}"
            )
        return REFUSED, (
            "the design has no sample of dose 0, the vehicle, which every dose "
            "analysis compares the doses with; compare the doses with each other "
            "with limma_voom"
        )
    if not kept[0]:
        n_vehicle = int(np.count_nonzero(of_series & (inputs.doses == 0.0)))
        return REFUSED, (
            f"no vehicle sample is left ({_count(n_vehicle, 'vehicle sample')} left "
            "out); compare the doses with each other with limma_voom"
        )
    if not kept[1:].any():
        n_treated = int(np.count_nonzero(of_series & (inputs.doses > 0.0)))
        if not n_treated:
            where = (
                "the design"
                if inputs.by is None
                else f"series {inputs.series[s]} of {inputs.by}"
            )
            return REFUSED, f"{where} has no treated sample, only the vehicle"
        return REFUSED, (
            f"no treated sample is left ({_count(n_treated, 'treated sample')} left "
            "out)"
        )
    if not estimable.any():
        return REFUSED, (
            "no treated dose group can be compared with the vehicle apart from the "
            f"design's other terms: {model.relations[s]}"
        )
    if model.random_error:
        unit = model.unit
        if unit is None:
            return REFUSED, model.random_error
        return REFUSED, (
            f"each dose group holds the samples of a single {unit}, so no dose has a "
            f"second {unit} to replicate it and the random intercept of {unit} "
            f"cannot be estimated beside the dose groups; pool the samples of each "
            f"{unit} at each dose, with cube.collapse_samples({unit!r}) when each "
            f"{unit} received one dose, and check the pooled cube"
        )
    if not np.any(replicates[estimable] >= 2):
        return DESCRIPTIVE, _replication_reason(inputs, kept[estimable])
    if model.df_residual == 0:
        return DESCRIPTIVE, (
            f"no residual degrees of freedom: the model has rank {model.rank} on the "
            f"{int(model.kept.sum())} samples left, so it fits them exactly"
        )
    # A random intercept of the batch compares the confounded dose groups with the
    # vehicle when the vehicle and each of them span two batches or more.
    if model.confounded[mine].any() and not (
        inputs.batch_modelled and model.batch_spread[s]
    ):
        return DESCRIPTIVE, _batch_reason(inputs, model, s)
    return INFERENTIAL, ""


def _replication_reason(inputs: _Inputs, kept: IntArray) -> str:
    """Why no estimable treated dose group has a replicate, from the samples each
    estimable one keeps: it keeps one sample, or its samples come from one level of a
    random intercept's grouping."""
    groupings = [effect.group for effect in inputs.design.random]
    if groupings and np.any(kept >= 2):
        second = " and a second ".join(groupings)
        return (
            "no treated dose group that can be compared with the vehicle keeps "
            f"samples of a second {second}, so no dose has a replicate"
        )
    return (
        "no treated dose group that can be compared with the vehicle keeps a second "
        "sample, so no dose has a replicate"
    )


def _batch_reason(inputs: _Inputs, model: _Model, s: int) -> str:
    """Why a confounded batch makes a series descriptive, and what can be done."""
    batch = inputs.batch
    mine = inputs.cell_series == s
    confounded = model.confounded & mine
    doses = dose_text(inputs.cell_doses[confounded], inputs.axis.unit)
    reason = (
        f"the difference of {doses} from the vehicle is also a difference between "
        f"values of {batch}"
    )
    fixed = bool(np.any(model.estimable & mine & ~model.confounded))
    if inputs.batch_modelled:
        reason += (
            f", which the random intercept of {batch} cannot separate unless the "
            f"vehicle and each of these doses span two or more values of {batch}"
        )
        if fixed:
            reason += f"; add {batch} as a fixed term instead, which sets them aside"
        return reason
    ways = []
    if model.batch_spread[s]:
        ways.append(f"as a random intercept, random='(1 | {batch})'")
    if fixed:
        ways.append("as a fixed term, which sets these doses aside")
    if ways:
        reason += f"; add {batch} to the design " + ", or ".join(ways)
    return reason


def _outside_span(base: FloatArray, cells: IntArray, treated: IntArray) -> np.ndarray:
    """Whether the indicator of each treated cell lies outside the span of ``base``
    and the other treated cells' indicators: whether R's ``qr()`` keeps it when it
    comes last, so that its coefficient is estimable whatever the order of the
    columns. ``cells`` gives each row's cell.

    The indicators are disjoint, so no column is placed last. With each treated
    row of ``base`` centred within its cell and the others as they are, Z~ = QR, and
    the indicator d_c of cell c, of n_c samples and mean row zbar_c, is orthogonal to
    Z~'s columns; its least-squares residual on the other columns is the smallest
    ||Z~u||^2 + n_c (1 - zbar_c'u)^2, the residual of (0, sqrt(n_c)) on the columns
    of [R; sqrt(n_c) zbar_c'], which R's rule compares with sqrt(n_c), the norm of
    d_c.
    """
    position = np.full(cells.max(initial=0) + 1, -1, dtype=np.intp)
    position[treated] = np.arange(treated.size)
    group = position[cells]
    members = group >= 0
    found_sizes, found_means = group_sums(None, base, group, np.arange(treated.size))
    sizes, means = found_sizes[0], found_means[0]
    swept = np.array(base, dtype=np.float64)
    swept[members] -= means[group[members]]
    r = np.linalg.qr(swept, mode="r")
    found = np.zeros(treated.size, dtype=bool)
    target = np.zeros(r.shape[0] + 1)
    for k in range(treated.size):
        root = np.sqrt(sizes[k])
        target[-1] = root
        x = np.column_stack([np.vstack([r, root * means[k]]), target])
        found[k] = x.shape[1] - 1 not in column_space(x).aliased
    return found


def _batch_columns(labels: list[str]) -> FloatArray:
    """Columns that, beside an intercept, span the batches of the samples used:
    contrasts of the batches that sum to zero. Batches of a single sample are pooled
    into one first; a sample alone in its batch, the only one, is 0 in every column,
    so that it joins no batch and its batch absorbs nothing."""
    sizes = Counter(labels)
    pooled = [label if sizes[label] > 1 else None for label in labels]
    alone = sum(size == 1 for size in sizes.values()) == 1
    batches = [b for b in dict.fromkeys(pooled) if b is not None or not alone]
    member = np.array([[p == b for b in batches] for p in pooled], dtype=np.float64)
    contrasts: FloatArray = member[:, :-1] - member[:, -1:]
    return contrasts


def _levels_per_group(
    labels: Sequence[Hashable], groups: IntArray, kept: IntArray
) -> IntArray:
    """The distinct labels among the samples of each dose group."""
    found: list[set[Hashable]] = [set() for _ in kept]
    for label, group in zip(labels, groups.tolist(), strict=True):
        found[group].add(label)
    return np.array([len(distinct) for distinct in found], dtype=np.intp)


def _relations(
    inputs: _Inputs,
    x: FloatArray,
    aliasing: Any,
    n_others: int,
    treated: IntArray,
    wanted: np.ndarray,
) -> str:
    """How the dose columns of a series (``wanted`` among the treated cells) that R's
    ``qr()`` pivots out of ``x`` depend on the columns before them, as
    ``Design.check`` writes it, from ``aliasing``, ``x``'s."""
    design, axis = inputs.design, inputs.axis
    series = _series_names(inputs)
    model = replace(
        design.model_matrix,
        matrix=x,
        columns=(
            *design.columns,
            "(Intercept)",
            *series,
            *_cell_names(inputs, treated),
        ),
        assign=(*design.assign, *[0] * (1 + len(series) + treated.size)),
        coding=(
            *design.model_matrix.coding,
            (),
            *[
                ((str(inputs.by), str(label)),)
                for label in (inputs.series[1:] if series else ())
            ],
            *[
                ((axis.column, f"{inputs.cell_doses[c]:g}"),)
                + _series_coding(inputs, int(inputs.cell_series[c]))
                for c in treated
            ],
        ),
    )
    columns = set((n_others + np.flatnonzero(wanted)).tolist())
    relations = [
        _relation(model, aliasing, j) for j in aliasing.aliased if j in columns
    ]
    return listing(relations, separator="; ")


def _series_coding(inputs: _Inputs, s: int) -> tuple[tuple[Any, Any], ...]:
    """The coding of a cell's series in a model matrix: none without by."""
    return () if inputs.by is None else ((inputs.by, inputs.series[s]),)


def _unit_per_dose_group(
    design: Design, rows: IntArray, groups: IntArray
) -> str | None:
    """The grouping of a random intercept of which every dose group holds the
    samples of a single level, with two levels or more and a level of two samples
    or more; or None."""
    for effect in design.random:
        keys = _levels(design, effect, rows)
        if not 1 < len(set(keys)) < len(keys):
            continue
        single = all(
            len({key for key, k in zip(keys, groups) if k == group}) == 1
            for group in set(groups.tolist())
        )
        if single:
            return effect.group
    return None


def _cell_names(inputs: _Inputs, cells: IntArray) -> list[str]:
    """Names of cells for messages, such as "dose 30 ug/kg", or with by "dose 30
    ug/kg, genotype KO"."""
    axis = inputs.axis
    names = []
    for c in cells.tolist():
        name = f"{axis.column} {inputs.cell_doses[c]:g} {axis.unit}"
        if inputs.by is not None:
            name += f", {inputs.by} {inputs.series[inputs.cell_series[c]]}"
        names.append(name)
    return names


def _series_names(inputs: _Inputs) -> list[str]:
    """Names of the indicators of the series after the first, for messages, such as
    "genotype KO"; none without by, or with a shared vehicle."""
    if inputs.vehicle is not None:
        return []
    return [f"{inputs.by} {label}" for label in inputs.series[1:]]


def _count(number: int, noun: str) -> str:
    """A count with its noun, as in "1 sample" and "2 samples"."""
    return f"{number} {noun}{'' if number == 1 else 's'}"


# Tables.


def _summary_table(
    inputs: _Inputs, checks: list[_CellType], minimums: Table | None
) -> Table:
    n_series = len(inputs.series)
    rows = [(check, s) for check in checks for s in range(n_series)]

    def per_cell(s: int, values: np.ndarray) -> int:
        return int(np.count_nonzero(values[_series_cells(inputs, s)]))

    def per_sample(s: int, values: np.ndarray) -> int:
        return int(np.count_nonzero(values & _series_samples(inputs, s)))

    columns: dict[str, Any] = {
        "group_id": text_column([check.group_id for check, _ in rows]),
        **_series_column(inputs, [s for _, s in rows]),
        "status": text_column([check.statuses[s] for check, s in rows]),
        "reason": text_column([check.why[s] for check, s in rows]),
        "n_dose_groups": np.array(
            [per_cell(s, c.model.kept > 0) for c, s in rows], dtype=np.int64
        ),
        "n_dose_groups_dropped": np.array(
            [per_cell(s, c.model.kept == 0) for c, s in rows], dtype=np.int64
        ),
        "n_dose_groups_estimable": np.array(
            [per_cell(s, c.model.estimable) for c, s in rows], dtype=np.int64
        ),
        "n_samples_used": np.array(
            [per_sample(s, c.used) for c, s in rows], dtype=np.int64
        ),
        "n_samples_left_out": np.array(
            [per_sample(s, ~c.used) for c, s in rows], dtype=np.int64
        ),
        "df_residual": np.array([check.model.df_residual for check, _ in rows]),
    }
    if minimums is not None:
        columns["rules_status"] = text_column(
            [_rules_status(minimums, check.group_id) for check, _ in rows]
        )
    return Table(columns)


def _series_column(inputs: _Inputs, series: list[int]) -> dict[str, Any]:
    """The column ``series`` of each row's series, the shared vehicle's label for its
    samples; none without by."""
    if inputs.by is None:
        return {}
    return {
        "series": text_column(
            [inputs.vehicle if s == -1 else inputs.series[s] for s in series]
        )
    }


def _dose_table(inputs: _Inputs, checks: list[_CellType]) -> Table:
    k, cell_of = inputs.cell_doses.size, inputs.cell_of
    # Each series' cells in turn: a shared vehicle's row starts every series.
    parts = [_series_cells(inputs, s) for s in range(len(inputs.series))]
    order = np.concatenate(parts)
    series = [s for s, part in enumerate(parts) for _ in part]
    columns: dict[str, Any] = {
        "group_id": text_column(
            [check.group_id for check in checks for _ in range(order.size)]
        ),
        **_series_column(inputs, series * len(checks)),
        "dose": np.tile(inputs.cell_doses[order], len(checks)),
        "n_samples_used": np.concatenate(
            [check.model.kept[order] for check in checks]
        ).astype(np.int64),
        "n_samples_left_out": np.concatenate(
            [np.bincount(cell_of[~check.used], minlength=k)[order] for check in checks]
        ).astype(np.int64),
    }
    if checks[0].cells is not None:
        columns["n_cells_min"] = np.concatenate(
            [_group_min(check.cells, check, cell_of)[order] for check in checks]
        )
    if checks[0].totals is not None:
        columns["total_counts_min"] = np.concatenate(
            [_group_min(check.totals, check, cell_of)[order] for check in checks]
        )
    columns["estimable"] = np.concatenate(
        [check.model.estimable[order] for check in checks]
    )
    if inputs.batches is not None:
        columns["confounded_with_batch"] = np.concatenate(
            [check.model.confounded[order] for check in checks]
        )
    return Table(columns)


def _group_min(values: Any, check: _CellType, cell_of: IntArray) -> FloatArray:
    """The fewest value of each dose group over the samples used, NaN where a group
    keeps none."""
    found = np.full(check.model.kept.size, np.inf)
    used = check.used
    np.minimum.at(found, cell_of[used], np.asarray(values, dtype=np.float64)[used])
    found[check.model.kept == 0] = np.nan
    return found


def _sample_table(inputs: _Inputs, checks: list[_CellType]) -> Table:
    ids = inputs.sample_ids
    columns: dict[str, Any] = {
        "group_id": text_column([check.group_id for check in checks for _ in ids]),
        "sample_id": text_column(ids * len(checks)),
        **_series_column(inputs, inputs.series_of.tolist() * len(checks)),
        "dose": np.tile(inputs.doses, len(checks)),
    }
    cells = [check.cells for check in checks if check.cells is not None]
    if cells:
        columns["n_cells"] = np.concatenate(cells)
    totals = [check.totals for check in checks if check.totals is not None]
    if totals:
        columns["total_counts"] = np.concatenate(totals)
    columns |= {
        "used": np.concatenate([check.used for check in checks]),
        "reason": text_column([reason for check in checks for reason in check.reasons]),
    }
    return Table(columns)


# ETAP's design minimums, checked on plain inputs: the dose and sex of each design
# sample, and the samples each cell type uses, which are those that pass.


class _Minimum(NamedTuple):
    """One minimum of a rule set, met or not."""

    group_id: str | None
    sex: str | None
    minimum: str
    section: str
    required: str
    observed: str
    met: bool
    when_unmet: str


def _etap_2024_minimums(
    doses: FloatArray,
    sexes: list[str] | None,
    used_by_group: Mapping[str, np.ndarray],
    unit: str,
) -> Table:
    """ETAP's minimums: one row per minimum of the design, then per cell type and sex.

    Args:
        doses: The dose of each design sample.
        sexes: The sex of each design sample, as a label; None for one data set of
            one sex, whose rows have no sex and whose sexes are not checked.
        used_by_group: For each cell type, whether each design sample passes there.
        unit: The doses' unit, for the text of the rows.
    """
    rows = _etap_design_minimums(doses, sexes, unit)
    for group_id, used in used_by_group.items():
        rows += _etap_cell_type_minimums(group_id, doses, sexes, used, unit)
    return Table(
        {
            "group_id": text_column([row.group_id for row in rows]),
            "sex": text_column([row.sex for row in rows]),
            "minimum": text_column([row.minimum for row in rows]),
            "section": text_column([row.section for row in rows]),
            "required": text_column([row.required for row in rows]),
            "observed": text_column([row.observed for row in rows]),
            "met": np.array([row.met for row in rows], dtype=bool),
            "when_unmet": text_column([row.when_unmet for row in rows]),
        }
    )


def _rules_status(minimums: Table, group_id: str) -> str:
    """Deviation when a minimum of the design, or a vehicle minimum of the cell type,
    is unmet; dose levels that the rule set excludes do not count."""
    mine = np.array([g is None or g == group_id for g in minimums["group_id"].tolist()])
    unmet = mine & ~minimums["met"] & (minimums["when_unmet"] != LEVEL_EXCLUDED)
    return DEVIATION if unmet.any() else MET


def _excluded_levels(minimums: Table, group_id: str) -> str:
    """The dose levels that the rule set excludes in a cell type, as "doses short of
    2 passing samples (M: 1 at 1 mg/kg)", or "" when it excludes none."""
    rows = (
        (minimums["group_id"] == group_id)
        & ~minimums["met"]
        & (minimums["when_unmet"] == LEVEL_EXCLUDED)
    )
    if not rows.any():
        return ""
    short = [
        f"{sex}: {observed}"
        for sex, observed in zip(
            minimums["sex"][rows].tolist(), minimums["observed"][rows].tolist()
        )
    ]
    return f"doses short of {ETAP_PASSING_SAMPLES} passing samples ({'; '.join(short)})"


def _by_sex(
    sexes: list[str] | None, n: int
) -> list[tuple[str | None, npt.NDArray[np.bool_]]]:
    """Each sex with its samples, or one data set of every sample without sexes."""
    if sexes is None:
        return [(None, np.ones(n, dtype=bool))]
    sex_of = np.array(sexes, dtype=object)
    return [(sex, sex_of == sex) for sex in sorted(set(sexes))]


def _etap_design_minimums(
    doses: FloatArray, sexes: list[str] | None, unit: str
) -> list[_Minimum]:
    """The minimums of Sec. 3.4.1.3 and 3.4.2 that the doses and sexes of the design's
    samples show: the dose levels, their spacing, the sexes and the animals of each
    sex in each dose group; without sexes, the animals in each dose group of one data
    set, and no row of the sexes."""
    levels = np.unique(doses)
    positive = levels[levels > 0.0]
    vehicle = bool(levels[0] == 0.0)
    rows = [
        _Minimum(
            None,
            None,
            "dose_levels",
            "3.4.1.3",
            f"{ETAP_DOSES} doses and a vehicle",
            f"{positive.size} dose{'' if positive.size == 1 else 's'} and "
            f"{'a' if vehicle else 'no'} vehicle",
            positive.size >= ETAP_DOSES and vehicle,
            DESIGN_DEVIATION,
        )
    ]
    spacing = (
        f"steps of {ETAP_STEP:g} log10 down from the highest dose, the lowest step "
        f"{ETAP_LOWEST_STEP:g} log10, each within {ETAP_STEP_TOLERANCE:g}"
    )
    if positive.size < 2:
        observed, met = "fewer than two doses", False
    else:
        steps = np.diff(np.log10(positive))  # from the lowest dose up
        observed = (
            f"steps of {', '.join(f'{step:.2f}' for step in steps[::-1])} log10 down "
            "from the highest dose"
        )
        met = bool(
            abs(steps[0] - ETAP_LOWEST_STEP) <= ETAP_STEP_TOLERANCE
            and np.all(np.abs(steps[1:] - ETAP_STEP) <= ETAP_STEP_TOLERANCE)
        )
    rows.append(
        _Minimum(
            None,
            None,
            "dose_spacing",
            "3.4.1.3",
            spacing,
            observed,
            met,
            DESIGN_DEVIATION,
        )
    )
    if sexes is not None:
        distinct = sorted(set(sexes))
        rows.append(
            _Minimum(
                None,
                None,
                "sexes",
                "3.4.2",
                "male and female",
                f"{len(distinct)} ({', '.join(distinct)})",
                len(distinct) >= 2,
                DESIGN_DEVIATION,
            )
        )
    for sex, of_sex in _by_sex(sexes, doses.size):
        counts = [int(np.sum((doses == level) & of_sex)) for level in levels]
        rows.append(
            _Minimum(
                None,
                sex,
                "animals_per_sex_and_dose",
                "3.4.2",
                f"{ETAP_ANIMALS} in each dose group",
                _shortfalls(levels, counts, ETAP_ANIMALS, unit, "in each dose group"),
                min(counts) >= ETAP_ANIMALS,
                DESIGN_DEVIATION,
            )
        )
    return rows


def _etap_cell_type_minimums(
    group_id: str,
    doses: FloatArray,
    sexes: list[str] | None,
    used: np.ndarray,
    unit: str,
) -> list[_Minimum]:
    """The minimums of Sec. 3.4.5.2 in one cell type, for each sex, or for one data
    set without sexes: passing samples at each dose level and passing vehicle
    samples."""
    levels = np.unique(doses)
    positive = levels[levels > 0.0]
    rows = []
    for sex, of_sex in _by_sex(sexes, doses.size):
        passing = used & of_sex
        counts = [int(np.sum(passing & (doses == level))) for level in positive]
        rows.append(
            _Minimum(
                group_id,
                sex,
                "passing_samples_per_dose",
                "3.4.5.2",
                f"{ETAP_PASSING_SAMPLES} at each dose",
                _shortfalls(
                    positive, counts, ETAP_PASSING_SAMPLES, unit, "at each dose"
                ),
                min(counts, default=ETAP_PASSING_SAMPLES) >= ETAP_PASSING_SAMPLES,
                LEVEL_EXCLUDED,
            )
        )
        vehicle = int(np.sum(passing & (doses == 0.0)))
        rows.append(
            _Minimum(
                group_id,
                sex,
                "passing_vehicle_samples",
                "3.4.5.2",
                f"{ETAP_VEHICLE_SAMPLES} passing vehicle samples",
                f"{vehicle}",
                vehicle >= ETAP_VEHICLE_SAMPLES,
                NOT_MODELLED,
            )
        )
    return rows


def _shortfalls(
    doses: FloatArray, counts: list[int], required: int, unit: str, where: str
) -> str:
    """The doses whose count falls short, as "3 at 1 ug/kg, 2 at 3 ug/kg", or the
    fewest count when none does, as "at least 4 in each dose group"."""
    short = [
        f"{count} at {dose:g} {unit}"
        for dose, count in zip(doses, counts, strict=True)
        if count < required
    ]
    if short:
        return ", ".join(short)
    if not counts:
        return "no doses"
    return f"at least {min(counts)} {where}"
