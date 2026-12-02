"""At what dose does a cell type respond? Transcriptomic points of departure (tPODs)
from the benchmark doses of its genes.

A dose series gives each responding gene a benchmark dose (BMD). A toxicologist reports
one potency per tissue, here per cell type, read from those BMDs by a rule: the most
sensitive gene set (NTP 2018; US EPA 2024), a percentile of the BMDs, their first mode
or their lowest consistent response dose (Reardon et al. 2023). Rules applied to the
same gene BMDs differed by a median of 0.84 to 1.87 log10 units per chemical (Reardon
et al. 2023), so :func:`~cytepool.points_of_departure` gives them side by side, with
random gene sets of the real sets' sizes beside the gene-set rules (Costa et al. 2024).
:func:`~cytepool.gene_set_benchmark_doses` rolls up any table of gene BMDs into gene
sets. The rules, the null and how to read them are in
https://docs.nygen.io/CytePool/statistics/potency#points-of-departure.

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

    Costa E, Johnson KJ, Walker CA, O'Brien JM (2024). Transcriptomic point of
    departure determination: a comparison of distribution-based and gene set-based
    approaches. Frontiers in Genetics 15, 1374791. doi:10.3389/fgene.2024.1374791
"""

import json
import math
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt

from ._analysis_records import absence, only_key, software_versions
from ._columns import is_data_frame, text_column
from ._dose_series import refuse_series
from ._gene_ids import gene_ids, is_missing
from ._masked_arrays import real_array, reject_masked
from ._messages import close_matches, fitted_lines, listing, quoted
from ._options import checked_choice, checked_flag, integral_number, recorded_seed
from ._ranked_genes import gene_set_collection
from ._reruns import design_of, dose_response_arguments
from ._sample_scores import value_kind
from .benchmark_responses import BenchmarkResponse
from ._run_environment import RunTimes
from .cube import Cube
from .dose_responses import (
    BENCHMARK_DOSES,
    GATE,
    RULE_SET,
    DoseResponseResult,
    dose_response,
)
from .gene_sets import GeneSets
from .stats._points_of_departure import (
    CENSORED,
    DISTRIBUTION_RULES,
    NO_VALUE,
    NOT_ANALYSED,
    RULES,
    SET_RULES,
    SetChoice,
    averaged_by_gene,
    choose_set,
    distribution_value,
    eligible_sets,
    lowest_sets,
    random_collections,
    random_summary,
    set_medians,
    status_of,
)
from ._rule_sets import ETAP_2024, FIT_P_VALUE, NTP_2018, NTP_CENSORING
from .table import Table

__all__ = ["PointsOfDeparture", "gene_set_benchmark_doses", "points_of_departure"]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

GENES = "genes"
"""The table of the genes that entered a cell type's rules."""
GENE_SETS = "gene_sets"
"""The table of a cell type's gene sets."""
LOWEST = "lowest"
STUDY_RULES = (LOWEST,)
"""The rules that read one value for the study from its cell types."""
_STREAM = 2000  # the third word of a cell type's seed for its random collections
_ANALYSED = "analysed"  # the rule-set status of a cell type the rule set analysed
_INACTIVE = "inactive"  # the start of the status of a cell type the ANOVA test stops
_RANDOM_COLUMNS = (
    "random_collections_point_of_departure",
    "share_of_random_collections_with_a_value",
    "random_collections_p_value",
)


class PointsOfDeparture:
    """Each cell type's transcriptomic points of departure (tPODs) under several rules,
    from :func:`points_of_departure`.

    ``summary`` has one row per cell type and rule, cell types in the result's order
    and rules as asked: ``group_id``; ``rule``; ``point_of_departure``, the dose,
    NaN without one; ``status``: ``"within the doses"``, ``"below the lowest dose"``,
    ``"below a tenth of the lowest dose"`` (NTP's report of a set whose median BMD
    lies below a tenth of the lowest dose, given as that tenth, a limit), ``"no
    value"`` or ``"not analysed"``; ``reason``, why there is no value, empty for a
    value; ``n_genes_entered``, the cell type's genes that entered the rules (NaN
    where not analysed); ``gene_set``, the set a gene-set rule chose, with the sets
    tied with it joined by "; ", also where ETAP has no value because its median BMD
    lies more than 3-fold below the lowest dose, empty otherwise;
    ``n_active_gene_sets``, the sets that met the rule's criteria (NaN for the other
    rules); ``median_bmd``, ``median_bmdl`` and ``median_bmdu``, the chosen set's
    medians as its document reports them (NaN under NTP's report of a limit, and for
    the other rules); ``n_genes_in_first_mode``, for the first mode, the genes of its
    peak, those below the density's next minimum (NaN for the other rules);
    ``lowest_dose`` and ``top_dose``, the lowest positive and the highest dose of the
    cell type's curves; ``random_collections_point_of_departure``, the median of the
    rule's value over random collections where at least half of them give one (Costa
    et al. 2024), which can be NTP's limit of a tenth of the lowest dose;
    ``share_of_random_collections_with_a_value``; and ``random_collections_p_value``,
    (1 + b) / (1 + R) for the b of the R collections whose value is at most the real
    one. A collection without a value counts as above every value, and one where ETAP
    finds the lowest median BMD more than 3-fold below the lowest dose as below every
    value, so the p-value of a real set in that case is the share of collections in
    it; the p-value is NaN where the real rule has no value otherwise. The random
    columns are NaN for the rules without gene sets and without random collections.

    :meth:`table` gives a cell type's genes and gene sets. ``study`` gives one value
    per rule for the study, with ``study_rule``, and ``without_top_dose`` the points
    of departure of runs without each cell type's top dose, when asked for. Built by
    :func:`points_of_departure`, which keeps the analysis (``result``) and the gene
    sets for :func:`~cytepool.permutation_check`; immutable.

    Raises:
        TypeError: If ``summary`` is not a ``Table``, ``tables`` not a mapping of
            (cell type, table name) to ``Table``, ``provenance`` not a mapping that
            JSON can write, ``result`` not a ``DoseResponseResult``, ``gene_sets``
            not a ``GeneSets``, ``study`` not a ``Table`` or ``without_top_dose`` not
            a ``PointsOfDeparture``.
        ValueError: If ``provenance`` holds a NaN or an infinity.
    """

    __slots__ = (
        "_summary",
        "_tables",
        "_record",
        "_result",
        "_gene_sets",
        "_study",
        "_without_top_dose",
    )

    _summary: Table
    _tables: Mapping[tuple[str, str], Table]
    _record: str
    _result: DoseResponseResult | None
    _gene_sets: GeneSets | None
    _study: Table | None
    _without_top_dose: "PointsOfDeparture | None"

    def __init__(
        self,
        summary: Table,
        tables: Mapping[tuple[str, str], Table],
        provenance: Mapping[str, Any],
        *,
        result: DoseResponseResult | None = None,
        gene_sets: GeneSets | None = None,
        study: Table | None = None,
        without_top_dose: "PointsOfDeparture | None" = None,
    ) -> None:
        if not isinstance(summary, Table):
            raise TypeError(f"summary must be a Table, got {type(summary).__name__}")
        if not isinstance(tables, Mapping):
            raise TypeError(
                "tables must be a mapping of (cell type, table name) to Table, got "
                f"{type(tables).__name__}"
            )
        for key, table in tables.items():
            if not (
                isinstance(key, tuple)
                and len(key) == 2
                and all(isinstance(part, str) for part in key)
            ):
                raise TypeError(
                    f"tables must be keyed by (cell type, table name), got {key!r}"
                )
            if not isinstance(table, Table):
                raise TypeError(
                    f"tables[{key!r}] must be a Table, got {type(table).__name__}"
                )
        if not isinstance(provenance, Mapping):
            raise TypeError(
                f"provenance must be a mapping, got {type(provenance).__name__}"
            )
        for name, value, kind in (
            ("result", result, DoseResponseResult),
            ("gene_sets", gene_sets, GeneSets),
            ("study", study, Table),
            ("without_top_dose", without_top_dose, PointsOfDeparture),
        ):
            if value is not None and not isinstance(value, kind):
                raise TypeError(
                    f"{name} must be a {kind.__name__} or None, got "
                    f"{type(value).__name__}"
                )
        state = {
            "_summary": summary,
            "_tables": MappingProxyType(dict(tables)),
            # JSON holds no arrays: json.dumps raises TypeError for one.
            "_record": json.dumps(provenance, allow_nan=False),
            "_result": result,
            "_gene_sets": gene_sets,
            "_study": study,
            "_without_top_dose": without_top_dose,
        }
        for name, part in state.items():
            object.__setattr__(self, name, part)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("PointsOfDeparture is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("PointsOfDeparture is immutable")

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (
            _rebuilt,
            (
                self._summary,
                dict(self._tables),
                self.provenance,
                self._result,
                self._gene_sets,
                self._study,
                self._without_top_dose,
            ),
        )

    @property
    def summary(self) -> Table:
        """One row per cell type and rule, holding the point of departure, its
        status, the genes and gene set it comes from and the random collections'
        values."""
        return self._summary

    @property
    def study(self) -> Table | None:
        """One row per rule, the value for the study by ``study_rule``, holding
        ``rule``, ``study_rule``, ``point_of_departure``, ``status``, ``reason``,
        ``group_id``, the cell type whose value it is, ``gene_set``,
        ``n_cell_types`` in the analysis and ``n_cell_types_compared``, the cell
        types whose chosen sets, or values for the other rules, the rule compared;
        None without a study rule."""
        return self._study

    @property
    def without_top_dose(self) -> "PointsOfDeparture | None":
        """The points of departure of the analysis run again without each cell
        type's top dose, with the same rules and gene sets and without random
        collections; None unless asked for."""
        return self._without_top_dose

    @property
    def result(self) -> DoseResponseResult | None:
        """The analysis whose benchmark doses the rules read; None for the runs
        without the top dose and for a rebuilt object that was given none."""
        return self._result

    @property
    def gene_sets(self) -> GeneSets | None:
        """The gene sets as given, None without."""
        return self._gene_sets

    @property
    def settings(self) -> dict[str, Any]:
        """The settings ``rules``, ``genes`` (whose genes entered),
        ``id_column``, ``study_rule``, ``without_top_dose`` (whether runs without
        the top dose were asked for), ``n_random_collections``, ``seed`` and
        ``top_dose_left_out``, None but in the runs without the top dose, where it
        gives each cell type's top dose that its run left out; as a new dict, also in
        the provenance."""
        settings: dict[str, Any] = json.loads(self._record)["settings"]
        return settings

    @property
    def provenance(self) -> dict[str, Any]:
        """A JSON-serialisable record of what produced every number, as a new dict.

        It holds the versions of the software; the settings; the gene sets (their
        collection's name, version, licence, file and SHA-256, the sets given, the
        sets with a measured gene, and the measured genes of any set); the analysis
        (its cube's fingerprint and settings); and, for each cell type
        (``groups``), whether it was analysed and why not, its doses, lowest and top
        dose, the features that entered, those without an id, the genes they gave,
        the genes of several features, the genes in a gene set, and the seconds the
        cell type took (``run_time``). It also holds the run's ``run_time``: its
        start (``started_at``, UTC), the seconds of the runs without the top dose
        (``without_top_dose``, when asked for) and of the whole call (``total``).
        """
        record: dict[str, Any] = json.loads(self._record)
        return record

    def table(self, group: str | None = None, name: str | None = None) -> Table:
        """Return a cell type's genes or gene sets.

        - ``"genes"``: the genes that entered the rules, sorted by BMD, then id: the
          id column (``feature_id`` by default), ``n_features`` (features averaged
          into the gene), ``bmd``, ``bmdl`` and ``bmdu``.
        - ``"gene_sets"``: the cell type's roll-up, as
          :func:`gene_set_benchmark_doses` gives it, with
          ``below_a_tenth_of_lowest_dose``, the sets whose median BMD NTP reports
          as "<" a tenth of the lowest dose.

        Args:
            group: A cell type; it may be left out when there is one.
            name: ``"genes"`` or ``"gene_sets"``.

        Raises:
            ValueError: If ``group`` is left out and there are several cell types, or
                ``name`` is left out.
            TypeError: If ``group`` or ``name`` is not a string.
            KeyError: If the cell type is not in the summary or was not analysed, the
                table is unknown, or ``"gene_sets"`` is asked for without gene sets.
        """
        groups = list(dict.fromkeys(self._summary["group_id"].tolist()))
        group = only_key(group, groups, "group", "cell types")
        name = only_key(name, [GENES, GENE_SETS], "name", "tables")
        for label, value in (("group", group), ("name", name)):
            if not isinstance(value, str):
                reject_masked(value, label)
                raise TypeError(f"{label} must be a str, got {type(value).__name__}")
        assert isinstance(group, str) and isinstance(name, str)
        if name not in (GENES, GENE_SETS):
            raise KeyError(
                f"no table {name!r}; the tables are 'genes' and 'gene_sets'"
                f"{close_matches(name, [GENES, GENE_SETS])}"
            )
        found = self._tables.get((group, name))
        if found is not None:
            return found
        if group not in groups:
            raise KeyError(
                f"no cell type {group!r}; the cell types are "
                f"{listing(groups) or '(none)'}{close_matches(group, groups)}"
            )
        entry = next(e for e in self.provenance["groups"] if e["group_id"] == group)
        if not entry["analysed"]:
            raise KeyError(f"{group!r} was not analysed: {entry['reason']}")
        raise KeyError("no gene sets were given; pass gene_sets to points_of_departure")

    def __repr__(self) -> str:
        record = self.provenance
        settings = record["settings"]
        summary = self._summary
        groups = record["groups"]
        n = len(groups)
        unit = record["result"]["unit"]
        lines = [
            f"PointsOfDeparture of {n:,} cell type{'' if n == 1 else 's'}, doses in "
            f"{unit}; genes {settings['genes']}"
        ]
        if settings["n_random_collections"] and record["gene_sets"] is not None:
            lines.append(
                f"  {settings['n_random_collections']:,} random collections of the "
                f"gene sets, seed {settings['seed']}"
            )
        if settings["top_dose_left_out"]:
            lines.append(
                f"  without each cell type's top dose: "
                f"{_left_out_text(settings['top_dose_left_out'], unit)}"
            )
        if self._without_top_dose is not None:
            lines.append("  runs without each cell type's top dose: .without_top_dose")
        for entry in groups:
            group = entry["group_id"]
            if not entry["analysed"]:
                lines.append(f"  {group}: not analysed: {entry['reason']}")
                continue
            lines.append(
                f"  {group}: {_genes_count_text(entry, settings['id_column'])}"
            )
            rows = np.flatnonzero(summary["group_id"] == group).tolist()
            for row in rows:
                lines.append(f"    {summary['rule'][row]}: " + _row_text(summary, row))
        if self._study is not None:
            study = self._study
            lines.append(f"  study, by the {study['study_rule'][0]} cell type:")
            for row in range(len(study)):
                lines.append(f"    {study['rule'][row]}: " + _study_text(study, row))
        return fitted_lines("\n".join(lines))


def _rebuilt(
    summary: Table,
    tables: Mapping[tuple[str, str], Table],
    provenance: Mapping[str, Any],
    result: DoseResponseResult | None,
    gene_sets: GeneSets | None,
    study: Table | None,
    without_top_dose: PointsOfDeparture | None,
) -> PointsOfDeparture:
    """A PointsOfDeparture from its parts, as pickles rebuild it."""
    return PointsOfDeparture(
        summary,
        tables,
        provenance,
        result=result,
        gene_sets=gene_sets,
        study=study,
        without_top_dose=without_top_dose,
    )


def _value_text(value: float, status: str) -> str:
    """A point of departure rounded to 3 significant digits, "< x" for a limit."""
    text = f"{value:.3g}"
    return f"< {text}" if status == CENSORED else text


def _genes_count_text(entry: Mapping[str, Any], id_column: str) -> str:
    """A cell type's genes that entered, with the features left out or averaged."""
    genes = entry["n_genes"]
    text = f"{genes:,} gene{'' if genes == 1 else 's'}"
    notes = []
    if entry["n_features_without_id"]:
        notes.append(
            f"{entry['n_features_without_id']:,} without an id in {id_column!r} left out"
        )
    if entry["n_genes_of_several_features"]:
        notes.append(
            f"{entry['n_genes_of_several_features']:,} averaged from several features"
        )
    if notes:
        text += (
            f" ({entry['n_features_entered']:,} features entered; "
            + "; ".join(notes)
            + ")"
        )
    return text


def _left_out_text(left_out: Mapping[str, float], unit: str) -> str:
    """Each top dose left out, with the cell types whose run left it out."""
    by_dose: dict[float, list[str]] = {}
    for group, dose in left_out.items():
        by_dose.setdefault(dose, []).append(group)
    return "; ".join(
        f"{dose:g} {unit} in {listing(groups)}" for dose, groups in by_dose.items()
    )


def _row_text(summary: Table, row: int) -> str:
    """One rule's value in a cell type, for the printout."""
    status = str(summary["status"][row])
    if status in (NO_VALUE, NOT_ANALYSED):
        text = f"{status}: {summary['reason'][row]}"
    else:
        text = _value_text(float(summary["point_of_departure"][row]), status)
        gene_set = str(summary["gene_set"][row])
        if gene_set:
            text += f" (set {gene_set})"
        peak = float(summary["n_genes_in_first_mode"][row])
        if math.isfinite(peak):
            text += f" ({peak:,.0f} gene{'' if peak == 1 else 's'} in its peak)"
    random = float(summary["random_collections_p_value"][row])
    if math.isfinite(random):
        median = float(summary["random_collections_point_of_departure"][row])
        share = float(summary["share_of_random_collections_with_a_value"][row])
        limit = (
            summary["rule"][row] == NTP_2018
            and median == float(summary["lowest_dose"][row]) / NTP_CENSORING
        )
        middle = (
            _value_text(median, CENSORED if limit else "")
            if math.isfinite(median)
            else "none in half"
        )
        text += (
            f"; random collections {middle}, {share:.0%} with a value, p = {random:.2g}"
        )
    return text


def _study_text(study: Table, row: int) -> str:
    """One rule's value for the study, for the printout."""
    status = str(study["status"][row])
    compared = int(study["n_cell_types_compared"][row])
    of = int(study["n_cell_types"][row])
    counts = f"{compared:,} of {of:,} cell types compared"
    if status == NO_VALUE:
        return f"no value: {study['reason'][row]} ({counts})"
    value = _value_text(float(study["point_of_departure"][row]), status)
    return f"{value} in {study['group_id'][row]} ({counts})"


# ---------------------------------------------------------------------------------------
# The roll-up of gene BMDs into gene sets
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Genes:
    """Genes and their BMDs averaged over their features, sorted by id."""

    ids: list[str]
    n_features: IntArray
    bmd: FloatArray
    bmdl: FloatArray
    bmdu: FloatArray

    @classmethod
    def of(
        cls, ids: Sequence[str], bmd: FloatArray, bmdl: FloatArray, bmdu: FloatArray
    ) -> "_Genes":
        names = sorted(set(ids))
        index = {name: i for i, name in enumerate(names)}
        codes = np.array([index[gene] for gene in ids], dtype=np.int64)
        counts, *means = averaged_by_gene(codes, len(names), bmd, bmdl, bmdu)
        return cls(names, counts, means[0], means[1], means[2])

    def table(self, id_column: str) -> Table:
        """The genes sorted by BMD, then id."""
        order = np.lexsort((np.arange(len(self.ids)), self.bmd))
        return Table(
            {
                id_column: text_column([self.ids[i] for i in order]),
                "n_features": self.n_features[order],
                "bmd": self.bmd[order],
                "bmdl": self.bmdl[order],
                "bmdu": self.bmdu[order],
            }
        )


@dataclass(frozen=True)
class _RollUp:
    """Each set's genes that entered and medians, in the collection's order."""

    names: list[str]
    n_genes: IntArray
    n_measured: IntArray
    median_bmd: FloatArray
    median_bmdl: FloatArray
    median_bmdu: FloatArray
    members: list[list[str]]

    @classmethod
    def of(cls, sets: GeneSets, genes: _Genes) -> "_RollUp":
        index = {gene: i for i, gene in enumerate(genes.ids)}
        members = [[g for g in measured if g in index] for measured in sets.values()]
        sizes = np.array([len(m) for m in members], dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        positions = np.array([index[g] for m in members for g in m], dtype=np.int64)
        return cls(
            names=list(sets),
            n_genes=sizes,
            n_measured=np.array([len(m) for m in sets.values()], dtype=np.int64),
            median_bmd=set_medians(offsets, positions, genes.bmd),
            median_bmdl=set_medians(offsets, positions, genes.bmdl),
            median_bmdu=set_medians(offsets, positions, genes.bmdu),
            members=members,
        )

    def choose(self, rule: str, lowest_dose: float) -> SetChoice:
        return choose_set(
            rule,
            self.n_genes,
            self.n_measured,
            self.median_bmd,
            self.median_bmdl,
            self.median_bmdu,
            lowest_dose,
        )

    def table(self) -> Table:
        """The sets holding a gene that entered, ordered by median BMD, then median
        BMDL, then more genes, then higher coverage, then the collection's order."""
        held = np.flatnonzero(self.n_genes > 0)
        coverage = 100.0 * self.n_genes[held] / self.n_measured[held]
        ranks = np.lexsort(
            (
                held,
                -coverage,
                -self.n_genes[held],
                self.median_bmdl[held],
                self.median_bmd[held],
            )
        )
        order = held[ranks]
        n_genes, n_measured = self.n_genes[order], self.n_measured[order]
        return Table(
            {
                "gene_set": text_column([self.names[i] for i in order]),
                "n_genes": n_genes,
                "n_genes_measured": n_measured,
                "percent_coverage": coverage[ranks],
                "median_bmd": self.median_bmd[order],
                "median_bmdl": self.median_bmdl[order],
                "median_bmdu": self.median_bmdu[order],
                "active_ntp_2018": eligible_sets(NTP_2018, n_genes, n_measured),
                "active_etap_2024": eligible_sets(ETAP_2024, n_genes, n_measured),
                "genes": text_column(["; ".join(self.members[i]) for i in order]),
            }
        )


def gene_set_benchmark_doses(
    genes: Any,
    gene_sets: Any,
    *,
    measured_genes: Any,
    id_column: str = "feature_id",
) -> Table:
    """Roll up gene benchmark doses into gene sets: each set's genes, coverage and
    median BMD, BMDL and BMDU, with NTP's and ETAP's criteria.

    Rows that share a gene id are averaged into one gene, as ETAP (US EPA 2024, Sec.
    3.4.5.4) and BMDExpress average a gene's probes. Each set counts its genes among
    ``measured_genes``, BMDExpress's "All Genes (Platform)", and the genes of the
    table among them; a set's coverage is the share of its measured genes in the
    table, NTP's "total annotated gene number" (NTP 2018, p. 9). Sets without a
    measured gene are left out.
    https://docs.nygen.io/CytePool/statistics/potency#gene-set-benchmark-doses
    explains the roll-up.

    Args:
        genes: A ``Table`` or pandas DataFrame of the genes whose BMDs roll up, one
            row per feature: the column ``id_column`` (gene ids as text), ``bmd``
            (finite, above 0), ``bmdl`` (finite, above 0 and at most the BMD) and
            ``bmdu`` (at least the BMD; infinity where the bound reaches the search's
            end).
        gene_sets: A :class:`~cytepool.GeneSets` or a mapping of set name to gene
            ids, named as the id column names genes.
        measured_genes: The ids of every gene measured, such as the features of a
            platform; every id of ``genes`` must be among them. Missing ids (None,
            NaN or empty) are ignored.
        id_column: The column of ``genes`` that holds the gene ids.

    Returns:
        One row per set holding a gene of the table, ordered by median BMD, then
        median BMDL, then more genes, then higher coverage, then the collection's
        order: ``gene_set``, ``n_genes`` (genes of the table), ``n_genes_measured``,
        ``percent_coverage`` (100 ``n_genes`` / ``n_genes_measured``),
        ``median_bmd``, ``median_bmdl``, ``median_bmdu`` (the mean of the two middle
        values for an even count), ``active_ntp_2018`` (at least 3 genes and at
        least 5% coverage), ``active_etap_2024`` (at least 3 genes) and ``genes``
        (the set's genes of the table, in the set's order, joined by "; ").

    Raises:
        TypeError: If ``genes`` is not a ``Table`` or DataFrame, ``gene_sets`` not a
            ``GeneSets`` or mapping, ``id_column`` not a str, an id not text, a value
            not a number, or an argument is or holds a numpy masked array.
        ValueError: If ``genes`` lacks a column or has no row, an id is missing, a
            value is out of range or out of order, an id is not among
            ``measured_genes``, no gene of any set is measured, or ``gene_sets`` is
            empty.
    """
    if not (isinstance(genes, Table) or is_data_frame(genes)):
        raise TypeError(
            "genes must be a Table or a pandas DataFrame of gene ids and their BMD, "
            f"BMDL and BMDU, got {type(genes).__name__}"
        )
    table = Table(genes)
    reject_masked(gene_sets, "gene_sets")
    collection = gene_set_collection(gene_sets)
    if not isinstance(id_column, str):
        reject_masked(id_column, "id_column")
        raise TypeError(f"id_column must be a str, got {type(id_column).__name__}")
    measured, _ = gene_ids(measured_genes, "measured_genes")
    ids, bmd, bmdl, bmdu = _gene_values(table, id_column)
    known = set(measured)
    outside = sorted({gene for gene in ids if gene not in known})
    if outside:
        raise ValueError(
            f"{len(outside):,} gene id{' is' if len(outside) == 1 else 's are'} not "
            f"among measured_genes, such as {listing(outside, limit=3)}; "
            "measured_genes must hold every gene measured, those of the table "
            "included"
        )
    sets = _restricted(
        collection,
        measured,
        "measured_genes",
        "; the sets and measured_genes must name genes the same way",
    )
    return _RollUp.of(sets, _Genes.of(ids, bmd, bmdl, bmdu)).table()


def _restricted(
    collection: GeneSets, ids: Sequence[str], where: str, advice: str
) -> GeneSets:
    """The sets with only their genes among the ids, refusing sets of which no gene is
    among them."""
    known = set(ids)
    if not any(gene in known for members in collection.values() for gene in members):
        named = list(
            dict.fromkeys(g for members in collection.values() for g in members)
        )
        raise ValueError(
            f"no gene of any set is among {where} (such as {quoted(list(ids[:3]))}), "
            f"and the sets name genes such as {quoted(named[:3])}{advice}"
        )
    return collection.restrict_to(ids)


def _gene_values(
    table: Table, id_column: str
) -> tuple[list[str], FloatArray, FloatArray, FloatArray]:
    """The ids, BMDs, BMDLs and BMDUs of a table of genes, checked."""
    needed = [id_column, "bmd", "bmdl", "bmdu"]
    missing = [name for name in needed if name not in table]
    if missing:
        raise ValueError(
            f"genes has no column {quoted(missing)}; it needs {quoted(needed)}, and "
            f"its columns are {quoted(list(table.columns))}"
        )
    if len(table) == 0:
        raise ValueError("genes has no row; give the genes whose BMDs roll up")
    column = table[id_column]
    if column.dtype.kind != "O":
        raise TypeError(
            f"the column {id_column!r} must hold gene ids as text, got dtype "
            f"{column.dtype}; convert numeric ids, such as Entrez ids, to text first"
        )
    ids, n_missing = gene_ids(column, f"the column {id_column!r}")
    if n_missing:
        raise ValueError(
            f"{n_missing:,} row{'' if n_missing == 1 else 's'} of genes "
            f"{'has' if n_missing == 1 else 'have'} no id in {id_column!r}; give each "
            "row the id of its gene"
        )
    values = []
    for name in ("bmd", "bmdl", "bmdu"):
        try:
            values.append(
                real_array(
                    table[name], f"the column {name!r}", boolean=False, objects=False
                )
            )
        except TypeError:
            raise TypeError(
                f"the column {name!r} must hold numbers, got dtype {table[name].dtype}"
            ) from None
    bmd, bmdl, bmdu = values
    _check_bounds(ids, bmd, bmdl, bmdu)
    return ids, bmd, bmdl, bmdu


def _check_bounds(
    ids: list[str], bmd: FloatArray, bmdl: FloatArray, bmdu: FloatArray
) -> None:
    """BMDs finite and above 0, BMDLs finite, above 0 and at most the BMD, BMDUs at
    least the BMD."""
    failures = (
        (~(np.isfinite(bmd) & (bmd > 0.0)), "a BMD must be finite and above 0"),
        (
            ~(np.isfinite(bmdl) & (bmdl > 0.0) & (bmdl <= bmd)),
            "a BMDL must be finite, above 0 and at most the BMD; a BMDL of 0 marks a "
            "bound not estimated: leave such genes out, as NTP and ETAP do",
        ),
        (
            ~(bmdu >= bmd),
            "a BMDU must be at least the BMD; give infinity where the upper bound was "
            "not reached",
        ),
    )
    for failed, text in failures:
        rows = np.flatnonzero(failed)
        if rows.size:
            count = f"{rows.size:,} row{' fails' if rows.size == 1 else 's fail'}"
            examples = quoted([ids[i] for i in rows[:3].tolist()])
            raise ValueError(f"{text}; {count}, such as {examples}")


# ---------------------------------------------------------------------------------------
# Points of departure
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Reading:
    """How a result's features read as genes: each feature's gene id (None where
    missing), the measured genes, the gene sets restricted to them and their
    measured genes of any set, sorted."""

    id_column: str
    id_of: dict[str, str | None]
    measured: list[str]
    sets: GeneSets | None
    universe: frozenset[str]

    @classmethod
    def of(cls, cube: Cube, id_column: str, collection: GeneSets | None) -> "_Reading":
        features = cube.features
        if id_column not in features:
            columns = list(features.columns)
            raise ValueError(
                f"the cube's features have no column {id_column!r}; its columns are "
                f"{listing(columns)}{close_matches(id_column, columns)}"
            )
        values = features[id_column]
        if values.dtype.kind != "O":
            raise TypeError(
                f"the features' column {id_column!r} must hold gene ids as text, got "
                f"dtype {values.dtype}"
            )
        # A text column of a Table holds str, or None where missing.
        id_of: dict[str, str | None] = {
            feature: None if is_missing(value) else value
            for feature, value in zip(
                features["feature_id"].tolist(), values.tolist(), strict=True
            )
        }
        measured = sorted({gene for gene in id_of.values() if gene is not None})
        sets = (
            None
            if collection is None
            else _restricted(
                collection,
                [value for value in id_of.values() if value is not None],
                f"the cube's features column {id_column!r}",
                "; pass id_column, the features column that names genes as the sets do",
            )
        )
        universe = (
            frozenset()
            if sets is None
            else frozenset(gene for members in sets.values() for gene in members)
        )
        return cls(id_column, id_of, measured, sets, universe)

    def record(self, collection: GeneSets | None) -> dict[str, Any] | None:
        """The gene sets, for the provenance."""
        if collection is None or self.sets is None:
            return None
        return {
            "name": collection.name,
            "version": collection.version,
            "licence": collection.licence,
            "file": collection.file,
            "sha256": collection.sha256,
            "n_sets": len(collection),
            "n_sets_with_a_measured_gene": len(self.sets),
            "n_genes_measured_in_sets": len(self.universe),
        }


@dataclass(frozen=True)
class _Entered:
    """The features that entered a cell type's rules, or why it was not analysed or
    none entered; and the cell type's doses."""

    features: list[str]
    bmd: FloatArray
    bmdl: FloatArray
    bmdu: FloatArray
    doses: list[float] | None
    not_analysed: str = ""
    none_entered: str = ""


def _entered(result: DoseResponseResult, group: str, rule_set: str | None) -> _Entered:
    """The features that enter a cell type's rules: the genes the rule set accepted,
    at its BMR; otherwise the genes the gate passes whose BMD at the first BMR lies
    below the top dose, whose fit p-value (BMDS's test 4) lies above 0.1 and whose
    BMDL lies above 0, the checks both documents make."""
    empty = np.zeros(0)
    entry = next(e for e in result.provenance["groups"] if e["group_id"] == group)
    row = list(result.groups).index(group)
    if rule_set is not None:
        status = str(result.summary["rule_set_status"][row])
        doses = _fit_doses(result, group) or entry.get("doses")
        if status.startswith(_INACTIVE):
            reason = status.split(": ", 1)[1]
            return _Entered([], empty, empty, empty, doses, none_entered=reason)
        if status != _ANALYSED:
            # "not analysed: <reason>" or "not modelled: <reason>"
            reason = status.removeprefix(f"{NOT_ANALYSED}: ")
            return _Entered([], empty, empty, empty, doses, not_analysed=reason)
        table = result.table(group, RULE_SET)
        kept = np.asarray(table["accepted"], dtype=bool)
        found = _Entered(
            np.asarray(table["feature_id"])[kept].tolist(),
            np.asarray(table["bmd"], dtype=np.float64)[kept],
            np.asarray(table["bmdl"], dtype=np.float64)[kept],
            np.asarray(table["bmdu"], dtype=np.float64)[kept],
            doses,
            none_entered=f"no gene is accepted by {rule_set}",
        )
        return found
    if not bool(result.summary["tested"][row]):
        reason = str(result.summary["reason"][row]) or "the cell type was not tested"
        return _Entered([], empty, empty, empty, None, not_analysed=reason)
    if (group, GATE) not in result.tables:
        reason = absence(result, group, GATE)
        return _Entered([], empty, empty, empty, None, not_analysed=reason)
    try:
        doses_of = result.benchmark_doses(group)
    except KeyError as error:
        return _Entered([], empty, empty, empty, None, not_analysed=str(error.args[0]))
    fits_doses = _fit_doses(result, group)
    n = doses_of.bmd.shape[1]
    table = result.table(group, BENCHMARK_DOSES)
    passes = np.asarray(table["passes_gate"], dtype=bool)[:n]
    bmd, bmdl, bmdu = doses_of.bmd[0], doses_of.bmdl[0], doses_of.bmdu[0]
    kept = (
        passes
        & (bmd < doses_of.top_dose)
        & (doses_of.fit_p_value > FIT_P_VALUE)
        & (bmdl > 0.0)
    )
    return _Entered(
        np.asarray(table["feature_id"])[:n][kept].tolist(),
        np.asarray(bmd[kept], dtype=np.float64),
        np.asarray(bmdl[kept], dtype=np.float64),
        np.asarray(bmdu[kept], dtype=np.float64),
        fits_doses,
        none_entered=(
            "no gene passes the gate"
            if not passes.any()
            else "no gene that passes the gate has a BMD below the top dose, a "
            "fit p-value above 0.1 and a BMDL above 0"
        ),
    )


def _fit_doses(result: DoseResponseResult, group: str) -> list[float] | None:
    """The doses of a cell type's curves, None without curves."""
    try:
        fits = result.curve_fits(group)
    except KeyError:
        return None
    return [float(d) for d in fits.doses]


@dataclass(frozen=True)
class _CellType:
    """A cell type's rows of the summary, its tables, its record and the gene-set
    rules' choices."""

    rows: list[dict[str, Any]]
    genes: Table | None
    gene_sets: Table | None
    record: dict[str, Any]
    roll: "_RollUp | None"
    choices: dict[str, SetChoice]


def _cell_type(
    result: DoseResponseResult,
    group: str,
    rule_set: str | None,
    reading: _Reading,
    rules: tuple[str, ...],
    n_collections: int,
    seed: int,
) -> _CellType:
    """A cell type's points of departure under each rule."""
    found = _entered(result, group, rule_set)
    if found.not_analysed:
        return _not_analysed(group, rules, found.not_analysed, found.doses)
    lowest, top = _dose_range(found.doses)
    record = _record(group, "", found.doses)
    base: dict[str, Any] = {"group_id": group, "lowest_dose": lowest, "top_dose": top}
    ids = [reading.id_of[feature] for feature in found.features]
    named = np.array([gene is not None for gene in ids], dtype=bool)
    kept_ids = [gene for gene in ids if gene is not None]
    genes = _Genes.of(kept_ids, found.bmd[named], found.bmdl[named], found.bmdu[named])
    in_sets = [i for i, gene in enumerate(genes.ids) if gene in reading.universe]
    record |= {
        "n_features_entered": len(found.features),
        "n_features_without_id": int(np.count_nonzero(~named)),
        "n_genes": len(genes.ids),
        "n_genes_of_several_features": int(np.count_nonzero(genes.n_features > 1)),
        "n_genes_in_gene_sets": len(in_sets) if reading.sets is not None else None,
    }
    n_genes = len(genes.ids)
    base["n_genes_entered"] = float(n_genes)
    none = f"no gene entered: {found.none_entered}" if n_genes == 0 else ""
    if n_genes == 0 and record["n_features_entered"]:
        none = (
            f"no gene entered: the {record['n_features_entered']:,} features that "
            f"entered have no id in {reading.id_column!r}"
        )
    roll = None if reading.sets is None else _RollUp.of(reading.sets, genes)
    choices = (
        {rule: roll.choose(rule, lowest) for rule in rules if rule in SET_RULES}
        if roll
        else {}
    )
    randoms: dict[str, FloatArray] = {}
    set_rules = tuple(rule for rule in rules if rule in SET_RULES)
    if roll is not None and set_rules and n_collections:
        generator = np.random.default_rng([seed, zlib.crc32(group.encode()), _STREAM])
        randoms = random_collections(
            set_rules,
            roll.n_measured,
            len(reading.universe),
            genes.bmd[in_sets],
            genes.bmdl[in_sets],
            lowest,
            n_collections,
            generator,
        )
    ordered = np.sort(genes.bmd)
    rows = []
    for rule in rules:
        row = base | {"rule": rule}
        if rule in SET_RULES:
            assert roll is not None
            choice = choices[rule]
            row |= {
                "point_of_departure": choice.value,
                "status": choice.status,
                "reason": none or choice.reason,
                "gene_set": "; ".join(roll.names[i] for i in choice.sets),
                "n_active_gene_sets": float(choice.n_eligible),
                "median_bmd": choice.median_bmd,
                "median_bmdl": choice.median_bmdl,
                "median_bmdu": choice.median_bmdu,
            }
            if rule in randoms:
                median, share, p = random_summary(choice.compared, randoms[rule])
                row |= dict(zip(_RANDOM_COLUMNS, (median, share, p), strict=True))
        else:
            value, reason, peak = distribution_value(rule, ordered)
            row |= {
                "point_of_departure": value,
                "status": NO_VALUE if math.isnan(value) else status_of(value, lowest),
                "reason": none or reason,
                "n_genes_in_first_mode": peak,
            }
        rows.append(row)
    tables = genes.table(reading.id_column)
    sets_table = None
    if roll is not None:
        sets_table = roll.table()
        sets_table = sets_table.with_columns(
            {
                "below_a_tenth_of_lowest_dose": np.asarray(
                    sets_table["median_bmd"] < lowest / NTP_CENSORING
                )
            }
        )
    return _CellType(rows, tables, sets_table, record, roll, choices)


def _dose_range(doses: list[float] | None) -> tuple[float, float]:
    """The lowest positive and the highest dose, NaN without doses."""
    if not doses:
        return math.nan, math.nan
    return float(min(d for d in doses if d > 0.0)), float(max(doses))


def _record(group: str, reason: str, doses: list[float] | None) -> dict[str, Any]:
    """A cell type's record: whether it was analysed and why not, and its doses."""
    lowest, top = _dose_range(doses)
    return {
        "group_id": group,
        "analysed": not reason,
        "reason": reason,
        "doses": doses,
        "lowest_dose": None if math.isnan(lowest) else lowest,
        "top_dose": None if math.isnan(top) else top,
    }


def _not_analysed(
    group: str, rules: tuple[str, ...], reason: str, doses: list[float] | None = None
) -> _CellType:
    """A cell type whose rules read no genes, and why."""
    lowest, top = _dose_range(doses)
    rows = [
        {
            "group_id": group,
            "rule": rule,
            "status": NOT_ANALYSED,
            "reason": reason,
            "lowest_dose": lowest,
            "top_dose": top,
        }
        for rule in rules
    ]
    return _CellType(rows, None, None, _record(group, reason, doses), None, {})


def _summary(rows: list[dict[str, Any]]) -> Table:
    """The summary of every cell type and rule, NaN and empty where a row has no
    entry."""

    def text(name: str) -> np.ndarray:
        return text_column([row.get(name, "") for row in rows])

    columns: dict[str, Any] = {
        "group_id": text("group_id"),
        "rule": text("rule"),
        "point_of_departure": _numbers(rows, "point_of_departure"),
        "status": text("status"),
        "reason": text("reason"),
        "n_genes_entered": _numbers(rows, "n_genes_entered"),
        "gene_set": text("gene_set"),
    }
    for name in (
        "n_active_gene_sets",
        "median_bmd",
        "median_bmdl",
        "median_bmdu",
        "n_genes_in_first_mode",
        "lowest_dose",
        "top_dose",
        *_RANDOM_COLUMNS,
    ):
        columns[name] = _numbers(rows, name)
    return Table(columns)


def _numbers(rows: list[dict[str, Any]], name: str) -> FloatArray:
    return np.array([row.get(name, math.nan) for row in rows], dtype=np.float64)


def _study(
    rules: tuple[str, ...],
    cells: list[_CellType],
    summary: Table,
) -> Table:
    """One value per rule for the study: the lowest cell type's value (ties to the
    result's order); for NTP and ETAP the cell type whose chosen set has the lowest
    median BMD, with that cell type's own value: NTP's limit of a tenth of its lowest
    dose, ETAP's no value more than 3-fold below it, else the set's median BMD or
    BMDL."""
    rows = []
    n_cell_types = len(cells)
    for rule in rules:
        if rule in SET_RULES:
            row = _study_of_sets(rule, cells)
        else:
            row = _study_of_values(rule, summary)
        rows.append(row | {"rule": rule, "n_cell_types": n_cell_types})
    return Table(
        {
            "rule": text_column([row["rule"] for row in rows]),
            "study_rule": text_column([LOWEST] * len(rows)),
            "point_of_departure": _numbers(rows, "point_of_departure"),
            "status": text_column([row["status"] for row in rows]),
            "reason": text_column([row["reason"] for row in rows]),
            "group_id": text_column([row["group_id"] for row in rows]),
            "gene_set": text_column([row["gene_set"] for row in rows]),
            "n_cell_types": np.array([row["n_cell_types"] for row in rows], np.int64),
            "n_cell_types_compared": np.array(
                [row["n_cell_types_compared"] for row in rows], np.int64
            ),
        }
    )


def _study_of_values(rule: str, summary: Table) -> dict[str, Any]:
    """The lowest value of a rule over the cell types, the first on a tie."""
    rows = np.flatnonzero(
        (summary["rule"] == rule) & np.isfinite(summary["point_of_departure"])
    )
    if rows.size == 0:
        return {
            "point_of_departure": math.nan,
            "status": NO_VALUE,
            "reason": "no cell type has a value",
            "group_id": "",
            "gene_set": "",
            "n_cell_types_compared": 0,
        }
    values = summary["point_of_departure"][rows]
    row = int(rows[np.flatnonzero(values == values.min())[0]])
    return {
        "point_of_departure": float(summary["point_of_departure"][row]),
        "status": str(summary["status"][row]),
        "reason": "",
        "group_id": str(summary["group_id"][row]),
        "gene_set": str(summary["gene_set"][row]),
        "n_cell_types_compared": int(rows.size),
    }


def _study_of_sets(rule: str, cells: list[_CellType]) -> dict[str, Any]:
    """A document's choice across cell types: each cell type's chosen set compared
    by its median BMD with the document's ties; the value of the cell type whose set
    is lowest, which its own lowest dose censors or leaves without a value."""
    held = [
        cell for cell in cells if cell.roll is not None and cell.choices[rule].sets.size
    ]
    if not held:
        return {
            "point_of_departure": math.nan,
            "status": NO_VALUE,
            "reason": "no cell type has a gene set that meets the rule's criteria",
            "group_id": "",
            "gene_set": "",
            "n_cell_types_compared": 0,
        }
    firsts = [int(cell.choices[rule].sets[0]) for cell in held]

    def chosen(name: str) -> np.ndarray:
        return np.array(
            [getattr(cell.roll, name)[i] for cell, i in zip(held, firsts, strict=True)]
        )

    median_bmd, median_bmdl = chosen("median_bmd"), chosen("median_bmdl")
    winner = int(
        lowest_sets(
            np.ones(len(held), dtype=bool),
            median_bmd,
            median_bmdl,
            chosen("n_genes"),
            chosen("n_measured"),
        )[0]
    )
    cell = held[winner]
    group = cell.record["group_id"]
    row = next(r for r in cell.rows if r["rule"] == rule)
    return {
        "point_of_departure": row["point_of_departure"],
        "status": row["status"],
        "reason": f"in {group}, {row['reason']}" if row["reason"] else "",
        "group_id": group,
        "gene_set": row["gene_set"],
        "n_cell_types_compared": len(held),
    }


def points_of_departure(
    result: DoseResponseResult,
    *,
    gene_sets: Any = None,
    rules: str | Sequence[str] | None = None,
    id_column: str = "feature_id",
    study_rule: str | None = None,
    without_top_dose: bool = False,
    n_random_collections: int = 1000,
    rng: np.random.Generator | int | None = None,
) -> PointsOfDeparture:
    """Read each cell type's transcriptomic point of departure (tPOD) from the
    benchmark doses of its genes, under several rules side by side.

    The genes that enter, per cell type: with a rule set (``dose_response(...,
    rules="ntp_2018")`` or ``"etap_2024"``), the genes its table ``"rule_set"``
    accepts, at the document's benchmark response; otherwise the genes that pass
    the gate whose BMD at the first benchmark response lies below the top dose,
    whose fit p-value (BMDS's test 4, ``fit_p_value``) lies above 0.1 and whose BMDL
    lies above 0, the checks both documents make (a BMDL of 0 marks a bound not
    estimated). The result's own flags (``flags=`` of ``dose_response``) are not
    read on that path: run ``dose_response`` with ``rules="ntp_2018"`` or
    ``"etap_2024"`` for a document's acceptance. Each gene's id comes from the cube's
    features column ``id_column``;
    features without an id are left out, and features sharing an id are averaged
    into one gene, as ETAP averages a gene's probes (US EPA 2024, Sec. 3.4.5.4).

    The rules (https://docs.nygen.io/CytePool/statistics/potency#points-of-departure):
    ``"ntp_2018"``, the median BMD of the active gene set of lowest median BMD
    (NTP 2018), reported as "<" a tenth of the lowest dose below it; ``"etap_2024"``,
    the median BMDL of the set of 3 genes or more of lowest median BMD, no value when
    that median BMD lies more than 3-fold below the lowest dose (US EPA 2024);
    ``"5th_percentile"``, ``"25th_gene"``, ``"first_mode"`` and
    ``"lowest_consistent_response_dose"`` (Reardon et al. 2023), which need 25
    genes (Costa et al. 2024). Beside the gene-set rules, random collections keep the
    number of sets and each set's measured genes and draw the genes at random
    (Costa et al. 2024): a real tPOD near theirs says little about the sets. Each
    cell type's 1,000 collections of 10,000 sets take about 9 s on one core.

    Args:
        result: A result of :func:`~cytepool.dose_response` with benchmark doses: run
            with ``rules``, or with ``models`` and ``bmr``. It must keep its cube.
        gene_sets: A :class:`~cytepool.GeneSets` or a mapping of set name to gene
            ids, named as ``id_column`` names genes; needed by the gene-set rules.
        rules: A rule or a list of them among ``"ntp_2018"``, ``"etap_2024"``,
            ``"5th_percentile"``, ``"25th_gene"``, ``"first_mode"`` and
            ``"lowest_consistent_response_dose"``; None for each rule the inputs
            allow, the gene-set rules only with ``gene_sets``.
        id_column: The cube's features column that names each feature's gene, as
            the sets name genes, such as ``"symbol"``.
        study_rule: None for no value for the study, or ``"lowest"`` (``study``):
            for ``"ntp_2018"`` and ``"etap_2024"``, the document's choice across
            cell types, the set of lowest median BMD in any cell type, with that cell
            type's limit or no value, as ETAP chooses across tissues; for the other
            rules, the lowest cell type's value. A minimum over more cell types is
            lower in expectation, so the table counts them.
        without_top_dose: True runs the analysis again without each cell type's top
            dose, with every setting of the result, and gives the points of
            departure of those runs (``without_top_dose``); a cell type needs 3
            treated doses.
        n_random_collections: The random collections per cell type, 0 for none.
        rng: A numpy random generator, an integer seed, or None, for the random
            collections. The seed, given or drawn, is recorded in
            ``settings["seed"]``; each cell type draws from it and the CRC-32 of its
            name, so that its collections depend neither on the other cell types nor
            on the order of the features.

    Returns:
        The points of departure, with each cell type's genes and gene sets.

    Raises:
        TypeError: If ``result`` is not a :class:`~cytepool.DoseResponseResult`, an
            argument has the wrong type, or is or holds a numpy masked array.
        ValueError: If the result tests pathway scores or activities, has no
            benchmark doses or keeps no cube; a rule is unknown or repeated, or a
            gene-set rule is asked for without ``gene_sets``; ``id_column`` is not a
            column of the cube's features; no gene of any set is measured;
            ``study_rule`` is unknown; or ``n_random_collections`` is negative.
    """
    rule_set = _checked_result(result)
    reject_masked(gene_sets, "gene_sets")
    collection = None if gene_sets is None else gene_set_collection(gene_sets)
    chosen = _checked_rules(rules, collection is not None)
    if not isinstance(id_column, str):
        reject_masked(id_column, "id_column")
        raise TypeError(f"id_column must be a str, got {type(id_column).__name__}")
    study_rule = _checked_study_rule(study_rule)
    top = checked_flag(without_top_dose, "without_top_dose")
    reject_masked(n_random_collections, "n_random_collections")
    collections = integral_number(n_random_collections, "n_random_collections")
    if collections < 0:
        raise ValueError(f"n_random_collections must be at least 0, got {collections}")
    seed = recorded_seed(rng)
    assert result.cube is not None
    clock = RunTimes()
    reading = _Reading.of(result.cube, id_column, collection)
    cells = []
    for group in result.groups:
        with clock.stage("points_of_departure", group):
            cells.append(
                _cell_type(result, group, rule_set, reading, chosen, collections, seed)
            )
    rows = [row for cell in cells for row in cell.rows]
    summary = _summary(rows)
    tables = _tables(cells)
    study = None if study_rule is None else _study(chosen, cells, summary)
    settings = {
        "rules": list(chosen),
        "genes": _genes_text(result, rule_set),
        "id_column": id_column,
        "study_rule": study_rule,
        "without_top_dose": top,
        "n_random_collections": collections,
        "seed": seed,
        "top_dose_left_out": None,
    }
    without = None
    if top:
        with clock.stage("without_top_dose"):
            without = _without_top_dose(
                result, rule_set, reading, collection, cells, settings
            )
    provenance = _provenance(result, settings, reading, collection, cells)
    for entry in provenance["groups"]:
        entry["run_time"] = clock.group_record(entry["group_id"])
    provenance["run_time"] = clock.record()
    return PointsOfDeparture(
        summary,
        tables,
        provenance,
        result=result,
        gene_sets=collection,
        study=study,
        without_top_dose=without,
    )


def _tables(cells: list[_CellType]) -> dict[tuple[str, str], Table]:
    tables: dict[tuple[str, str], Table] = {}
    for cell in cells:
        group = cell.record["group_id"]
        if cell.genes is not None:
            tables[(group, GENES)] = cell.genes
        if cell.gene_sets is not None:
            tables[(group, GENE_SETS)] = cell.gene_sets
    return tables


def _provenance(
    result: DoseResponseResult,
    settings: dict[str, Any],
    reading: _Reading,
    collection: GeneSets | None,
    cells: list[_CellType],
) -> dict[str, Any]:
    return {
        "method": "points_of_departure",
        "versions": software_versions(),
        "settings": settings,
        "gene_sets": reading.record(collection),
        "result": {
            "cube": result.provenance["cube"]["fingerprint"],
            "unit": result.dose.unit,
            "settings": result.settings,
        },
        "groups": [cell.record for cell in cells],
    }


def _genes_text(result: DoseResponseResult, rule_set: str | None) -> str:
    """Whose genes entered, for the settings and the printout."""
    if rule_set is not None:
        return f"accepted by the rule set {rule_set}"
    bmr = BenchmarkResponse(**result.settings["bmr"][0])
    text = (
        f"passing the gate with a BMD at {'' if bmr.kind == 'sd' else 'a '}"
        f"{bmr.label} below the top dose, a fit p-value above {FIT_P_VALUE:g} and a "
        "BMDL above 0"
    )
    if result.settings["flags"]:
        text += ", the result's flags not applied"
    return text


def _checked_result(result: Any) -> str | None:
    """The result's rule set, None on the gate's path; refusing results that have no
    benchmark doses to read."""
    if not isinstance(result, DoseResponseResult):
        raise TypeError(
            "result must be a DoseResponseResult, from dose_response, got "
            f"{type(result).__name__}"
        )
    refuse_series(
        result.settings,
        "points_of_departure",
        "run dose_response with models and bmr on one series' samples, with a "
        "design of them, and read the points of departure of that result",
    )
    kind = value_kind(result.provenance.get("scores"))
    if kind is not None:
        raise ValueError(
            "points_of_departure rolls up the benchmark doses of a cube's genes, and "
            f"this result tests {kind.description}, whose curves are one per "
            f"{kind.noun} already; read their benchmark doses with "
            "result.benchmark_doses(group)"
        )
    settings = result.settings
    rule_set: str | None = settings.get("rules")
    if rule_set is None and settings.get("bmr") is None:
        raise ValueError(
            "the result has no benchmark doses: run dose_response with rules="
            "'ntp_2018' or 'etap_2024', or with models and bmr, such as "
            "models='epa', bmr=BenchmarkResponse.sd(1)"
        )
    if result.cube is None:
        raise ValueError(
            "the result keeps no cube, whose features name the measured genes; "
            "dose_response keeps it"
        )
    return rule_set


def _checked_rules(rules: Any, with_sets: bool) -> tuple[str, ...]:
    if rules is None:
        return RULES if with_sets else DISTRIBUTION_RULES
    reject_masked(rules, "rules")
    if not isinstance(rules, str | list | tuple):
        raise TypeError(
            "rules must name a rule or list several, such as 'etap_2024' or "
            f"['etap_2024', '25th_gene'], got {type(rules).__name__}"
        )
    names = [rules] if isinstance(rules, str) else list(rules)
    if not names:
        raise ValueError("rules is empty; name a rule, or pass None for each rule")
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"rules must name rules as text, got {type(name).__name__}")
        if name not in RULES:
            raise ValueError(
                f"unknown rule {name!r}; the rules are {listing(RULES)}"
                f"{close_matches(name, RULES)}"
            )
        if name in SET_RULES and not with_sets:
            raise ValueError(
                f"the rule {name!r} chooses among gene sets; pass gene_sets"
            )
    if len(set(names)) != len(names):
        raise ValueError(f"rules names a rule more than once: {names}")
    return tuple(names)


def _checked_study_rule(study_rule: Any) -> str | None:
    reject_masked(study_rule, "study_rule")
    return (
        None
        if study_rule is None
        else checked_choice(study_rule, "study_rule", STUDY_RULES)
    )


# ---------------------------------------------------------------------------------------
# Without the top dose
# ---------------------------------------------------------------------------------------

_TREATED = 3  # the treated doses a cell type needs for a run without its top dose


def _without_top_dose(
    result: DoseResponseResult,
    rule_set: str | None,
    reading: _Reading,
    collection: GeneSets | None,
    cells: list[_CellType],
    settings: dict[str, Any],
) -> PointsOfDeparture:
    """The points of departure of runs without each cell type's top dose: one run of
    dose_response per distinct top dose, on the design's samples below it, with
    every setting of the result."""
    # A result keeps both or neither, and points_of_departure refuses neither.
    design, cube = result.design, result.cube
    assert design is not None and cube is not None
    rules = tuple(settings["rules"])
    by_top: dict[float, list[str]] = {}
    reasons: dict[str, str] = {}
    for cell in cells:
        group = cell.record["group_id"]
        doses = cell.record["doses"]
        if not cell.record["analysed"] or doses is None:
            reasons[group] = cell.record["reason"] or "the cell type has no curves"
            continue
        treated = sorted(d for d in doses if d > 0.0)
        if len(treated) < _TREATED:
            reasons[group] = (
                f"the cell type compares {len(treated)} treated "
                f"dose{'' if len(treated) == 1 else 's'}; a run without the top dose "
                f"needs {_TREATED}"
            )
            continue
        by_top.setdefault(treated[-1], []).append(group)
    values = np.asarray(design.samples[result.dose.column], dtype=np.float64)
    spline_df = result.settings["spline_df"]
    found: dict[str, _CellType] = {}
    runs: list[dict[str, Any]] = []
    left_out: dict[str, float] = {}
    for top, groups in by_top.items():
        rows = np.flatnonzero(values < top)
        # The doses on the axis, without the vehicle when it is a group of its own.
        positions = result.dose.positions(values[rows])
        distinct = np.unique(positions[~np.isnan(positions)]).size
        if spline_df is not None and spline_df > distinct - 1:
            for group in groups:
                reasons[group] = (
                    f"the analysis's spline_df of {spline_df} needs "
                    f"{spline_df + 1} doses on the axis, and {distinct} remain "
                    "without the top dose"
                )
            continue
        rerun = dose_response(
            cube,
            design_of(design, design.samples.take(rows)),
            dose=result.dose,
            groups=groups,
            rng=result.settings["seed"],
            batch=result.settings["batch"],
            **dose_response_arguments(result, potency=True),
        )
        runs.append({"top_dose": top, "groups": groups, "n_samples": int(rows.size)})
        for group in groups:
            found[group] = _cell_type(rerun, group, rule_set, reading, rules, 0, 0)
            left_out[group] = top
    out = [
        found.get(group) or _not_analysed(group, rules, reasons[group])
        for group in (cell.record["group_id"] for cell in cells)
    ]
    provenance = _provenance(
        result,
        settings
        | {
            "study_rule": None,
            "without_top_dose": False,
            "n_random_collections": 0,
            "seed": None,
            "top_dose_left_out": left_out,
        },
        reading,
        collection,
        out,
    )
    provenance["runs"] = runs
    summary = _summary([row for cell in out for row in cell.rows])
    return PointsOfDeparture(summary, _tables(out), provenance, gene_sets=collection)
