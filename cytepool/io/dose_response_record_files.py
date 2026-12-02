"""Write the dose-response records of a run into a directory, with the tables behind
them, a methods paragraph and a manifest of every file.

A regulator who receives a transcriptomic point of departure has to judge what was
done to the data and be able to run it again. The OECD Omics Reporting Framework lists
what a benchmark-dose analysis of omics data reports in the 31 items of its module
4.3, from the input data and the software to the models, the benchmark responses and
a manifest of the files handed over, with the meaning of each table's rows and
columns (OECD 2023); US EPA's ETAP reports carry it as an appendix (US EPA 2024, Sec.
3.7). :func:`~cytepool.write_dose_response_records` writes a record of each cell type
in the shape of module 4.3, keyed by the items' numbers, with what the module has no
field for: the cells pooled per profile, voom's weights, the moderation's prior,
random effects, the run time of each stage, the arguments that run the analysis
again, and which of the rules of R-ODAF, the Regulatory Omics Data Analysis
Framework (Verheijen et al. 2022), the genes the run selected meet. Beside the
records it writes the tables of samples, gate calls, benchmark doses, rule-set
verdicts, points of departure and permutation checks as tab-separated text, the
methods paragraph and ``manifest.json``.
https://docs.nygen.io/CytePool/reference/dose-response-records specifies the files
and keys, and
https://docs.nygen.io/CytePool/statistics/potency#dose-response-records shows how to
use them.

References:
    OECD (2023). OECD Omics Reporting Framework (OORF): Guidance on reporting
    elements for the regulatory use of omics data from laboratory-based toxicology
    studies. OECD Series on Testing and Assessment 390. OECD Publishing.
    doi:10.1787/6bb2e6ce-en

    US EPA (2024). Standard Methods for Development of EPA Transcriptomic Assessment
    Products (ETAPs). EPA/600/X-23/083, US Environmental Protection Agency, Office of
    Research and Development. doi:10.23645/epacomptox.25365496

    Verheijen MCT, Meier MJ, Asensio JO, Gant TW, Tong W, Yauk CL, Caiment F (2022).
    R-ODAF: omics data analysis framework for regulatory application. Regulatory
    Toxicology and Pharmacology 131, 105143. doi:10.1016/j.yrtph.2022.105143
"""

import csv
import hashlib
import io
import json
import math
import os
from collections.abc import Mapping
from typing import Any

import numpy as np

from .._dose_response_records import (
    checked_extras,
    dose_response_record,
    gate_words,
    methods_text,
)
from ..dose_responses import BENCHMARK_DOSES, GATE, RULE_SET, DoseResponseResult
from ..permutation_checks import PermutationCheck
from ..table import Table
from ..transcriptomic_points_of_departure import PointsOfDeparture
from ._files import local_path
from ._writes import portable_names, rename_into_place, staging_directory

__all__ = ["write_dose_response_records"]

FORMAT = "cytepool.dose_response_records"
"""The ``format`` of ``manifest.json``."""

FORMAT_VERSION = 1
"""The ``format_version`` of ``manifest.json``."""

MANIFEST = "manifest.json"
CELL_TYPES = "cell_types"
MISSING = "NA"

# What each column of the tables means, by name; a file's own descriptions come first.
_COLUMNS = {
    "group_id": "the cell type",
    "feature_id": "the gene, as the cube's feature id",
    "symbol": "the gene's symbol, from the cube's features",
    "sample_id": "the sample",
    "dose": "the dose, in the axis's unit",
    "n_cells": "the sample's cells of the cell type",
    "total_counts": "the counts of the sample's profile, summed over all features",
    "used": "whether the sample entered the cell type's analysis",
    "reason": "why not, empty otherwise",
    "p_value": "the p-value of the gate's test; with a fold change, the smallest of "
    "the gene's TREAT p-values times the doses, capped at 1",
    "adjusted_p_value": "the p-value adjusted by Benjamini-Hochberg over the cell "
    "type's genes",
    "passes_gate": "whether the gene passes the gate: its adjusted p-value at most "
    "the gate's FDR",
    "bmr": "the benchmark response",
    "model": "the gene's chosen model, empty without one",
    "model_choice": "why the model was chosen",
    "fit_p_value": "BMDS's test 4: the likelihood ratio of the curve against a mean "
    "for each dose group",
    "direction": "whether the gene rises (up) or falls (down) with dose",
    "bmr_change": "the change from the curve's level at dose 0 that the BMR sets, in "
    "log2 units",
    "bmd": "the benchmark dose, in the axis's unit",
    "bmdl": "the lower one-sided 95% profile-likelihood bound of the BMD",
    "bmdu": "the upper one-sided 95% profile-likelihood bound of the BMD",
    "bmd_status": "where the BMD lies: within the doses, below the lowest dose, below "
    "a hundredth of it, above the top dose, or why there is none",
    "anova_p_value": "the p-value of the ANOVA pre-modelling test",
    "anova_adjusted_p_value": "the ANOVA p-value adjusted by Benjamini-Hochberg over "
    "the cell type's genes",
    "williams_trend_p_value": "the p-value of Williams' trend test, by permutation",
    "max_log2_fold_change": "the largest change from the vehicle's mean, signed, in "
    "log2 units",
    "passes_prefilter": "whether the gene passes Williams' trend test and the fold "
    "change",
    "bmd_vehicle_sd": "the BMD at 1.349 times the vehicle replicates' SD",
    "failed_checks": "the document's checks the BMD fails, joined by '; '",
    "accepted": "whether the gene's BMD passes the document's acceptance",
    "rule": "the rule that reads the point of departure",
    "point_of_departure": "the point of departure, in the axis's unit",
    "status": "the value's status: within the doses, below the lowest dose, below a "
    "tenth of the lowest dose, no value or not analysed",
    "n_genes_entered": "the cell type's genes that entered the rules",
    "gene_set": "the gene set that gives the value, with the sets tied with it, "
    "joined by '; '",
    "n_active_gene_sets": "the gene sets that met the rule's criteria",
    "median_bmd": "the median BMD of the set's genes",
    "median_bmdl": "the median BMDL of the set's genes",
    "median_bmdu": "the median BMDU of the set's genes",
    "n_genes_in_first_mode": "the genes of the first mode's peak, below the "
    "density's next minimum",
    "lowest_dose": "the lowest positive dose of the cell type's curves",
    "top_dose": "the highest dose of the cell type's curves",
    "random_collections_point_of_departure": "the median value of the rule over "
    "random collections of gene sets, where at least half give one",
    "share_of_random_collections_with_a_value": "the share of random collections "
    "that give a value",
    "random_collections_p_value": "(1 + b) / (1 + R) for the b of the R random "
    "collections whose value is at most the real one",
    "n_features": "the gene's features averaged",
    "n_genes": "the set's genes that entered",
    "n_genes_measured": "the set's genes that the cube measures",
    "percent_coverage": "the set's genes that entered, in percent of those measured",
    "genes": "the set's genes that entered, joined by '; '",
    "below_a_tenth_of_lowest_dose": "whether the set's median BMD lies below a tenth "
    "of the lowest dose",
    "study_rule": "how the study's value is chosen among the cell types",
    "n_cell_types": "the cell types of the analysis",
    "n_cell_types_compared": "the cell types whose values the rule compared",
    "checked": "whether the cell type was checked",
    "n_assignments": "the distinct assignments of the doses to the samples the design "
    "treats alike",
    "exhaustive": "whether every other assignment ran",
    "n_runs": "the runs with permuted doses",
    "n_genes_passing_gate": "the genes the gate passes with the true doses",
    "share_of_runs_with_passing_genes": "the share of runs whose gate passes a gene",
    "mean_passing_genes_per_run": "the mean number of genes the gate passes per run",
    "smallest_possible_p_value": "the smallest p-value these runs can give",
    "share_of_runs_with_a_point_of_departure": "the share of runs with the doses "
    "permuted that give a point of departure",
}
_PATTERNS = {
    "flags_": "the checks of the set {} that the BMD fails, joined by '; '",
    "active_": "whether the set is active under the rule {}",
}
_OWN = {
    "samples.tsv": {"reason": "why the sample was left out, empty when used"},
    "gene_sets.tsv": {"gene_set": "the gene set"},
    "points_of_departure.tsv": {"reason": "why there is no value, empty for a value"},
    "points_of_departure_without_top_dose.tsv": {
        "reason": "why there is no value, empty for a value"
    },
    "study_point_of_departure.tsv": {
        "reason": "why there is no value, empty for a value",
        "group_id": "the cell type whose value it is",
    },
    "points_of_departure_genes.tsv": {
        "bmd": "the mean BMD of the gene's features",
        "bmdl": "the mean BMDL of the gene's features",
        "bmdu": "the mean BMDU of the gene's features",
    },
    "permutation_check_points_of_departure.tsv": {
        "point_of_departure": "the point of departure of the true doses",
        "p_value": "(1 + b) / (1 + B) for the b of the B runs whose point of "
        "departure is at most the true one",
    },
    "permutation_check.tsv": {
        "reason": "why the cell type was not checked, empty when checked",
        "p_value": "(1 + b) / (1 + B) for the b of the B runs that pass at least as "
        "many genes as the true doses",
    },
}


def write_dose_response_records(
    result: DoseResponseResult,
    directory: str | os.PathLike[str],
    *,
    points_of_departure: PointsOfDeparture | None = None,
    permutation_check: PermutationCheck | None = None,
    study_conditions: Mapping[str, str] | None = None,
) -> Table:
    """Write the dose-response record of every cell type a run checked into a new
    directory, with the tables behind them, a methods paragraph and a manifest.

    A reviewer of a transcriptomic point of departure receives one directory: the
    record of each cell type (:meth:`DoseResponseResult.record
    <cytepool.DoseResponseResult.record>`, in the shape of OECD's reporting module for
    benchmark-dose analyses of omics data), the tables they summarize as
    tab-separated text, the methods paragraph (:meth:`DoseResponseResult.methods_text
    <cytepool.DoseResponseResult.methods_text>`) and ``manifest.json``, which lists
    each file with its description and the meaning of its rows and columns, as OECD
    (2023) asks of the files handed over (item 4.3.7.1), and with its row count and
    its SHA-256. Each test's table, the curves and the EC50s are not written, since
    module 4.3 has no item for them: ``result.table(group, name)`` gives them, as
    does a run again from a record's ``rerun``. The directory appears only once it
    is complete: a write that fails leaves nothing at ``directory``.
    https://docs.nygen.io/CytePool/reference/dose-response-records specifies the
    files.

    Args:
        result: The result of :func:`~cytepool.dose_response`.
        directory: The directory to create; its parent must exist.
        points_of_departure: The :class:`~cytepool.PointsOfDeparture` of ``result``,
            for its items and tables.
        permutation_check: The :class:`~cytepool.PermutationCheck` of ``result``.
        study_conditions: What the samples cannot show, as
            :meth:`DoseResponseResult.record <cytepool.DoseResponseResult.record>`
            takes it.

    Returns:
        A table of the files other than ``manifest.json``, as the manifest lists
        them: ``file``, ``description``, ``group_id`` (None for a file of every
        cell type), ``n_rows`` (NaN for a file that is not a table) and ``sha256``.

    Raises:
        TypeError: If ``result`` is not a ``DoseResponseResult``, or an argument has
            the wrong type.
        ValueError: If ``directory`` is a URL, ``points_of_departure`` or
            ``permutation_check`` come from another run, or ``study_conditions``
            names an unknown key.
        FileExistsError: If ``directory`` exists.
        FileNotFoundError: If its parent does not exist.
    """
    stated = checked_extras(
        result,
        points_of_departure,
        permutation_check,
        study_conditions,
        "write_dose_response_records",
    )
    target = local_path(directory)
    if not target.parent.is_dir():
        raise FileNotFoundError(f"the directory {target.parent} does not exist")
    if os.path.lexists(target):
        raise FileExistsError(
            f"{target} already exists; write the records into a new directory"
        )
    files = _files(result, points_of_departure, permutation_check, stated)
    with staging_directory(target) as staging:
        (staging / CELL_TYPES).mkdir()
        for entry in files:
            (staging / entry["file"]).write_bytes(entry.pop("content"))
        manifest = {"format": FORMAT, "format_version": FORMAT_VERSION, "files": files}
        (staging / MANIFEST).write_bytes(_json_bytes(manifest))
        rename_into_place(staging, target, "the records")
    return Table(
        {
            "file": [entry["file"] for entry in files],
            "description": [entry["description"] for entry in files],
            "group_id": [entry["group_id"] for entry in files],
            "n_rows": [float(entry.get("n_rows", math.nan)) for entry in files],
            "sha256": [entry["sha256"] for entry in files],
        }
    )


def _files(
    result: DoseResponseResult,
    pods: PointsOfDeparture | None,
    check: PermutationCheck | None,
    stated: dict[str, str] | None,
) -> list[dict[str, Any]]:
    """Each file's entry of the manifest, with its content as bytes."""
    files = [
        _entry(
            "methods.txt",
            "the methods paragraph of the run, then its references",
            None,
            (
                methods_text(result, points_of_departure=pods, permutation_check=check)
                + "\n"
            ).encode("utf-8"),
        )
    ]
    groups = list(result.groups)
    names = portable_names(groups, "cell_type_", 1)
    for group, name in zip(groups, names, strict=True):
        record = dose_response_record(
            result,
            group,
            points_of_departure=pods,
            permutation_check=check,
            study_conditions=stated,
        )
        files.append(
            _entry(
                f"{CELL_TYPES}/{name}.json",
                f"the dose-response record of the cell type {group!r}",
                group,
                _json_bytes(record),
            )
        )
    files.append(
        _table_entry(
            "samples.tsv",
            "each sample of each cell type: its dose, cells and counts, and whether the analysis used it",
            "a sample in a cell type",
            result.design_report.samples,
        )
    )
    gate = (
        "each gene's call by the gate, the test that decides which genes count as "
        f"responding ({gate_words(result.settings)})"
    )
    if result.settings["rules"] is not None:
        gate += ", beside the rule set, which does not read it"
    for name, kind, description, rows in (
        (GATE, "gate.tsv", gate, "a gene tested in a cell type"),
        (
            BENCHMARK_DOSES,
            "benchmark_doses.tsv",
            "the benchmark doses of each gene's best curve",
            "a gene at a benchmark response in a cell type",
        ),
        (
            RULE_SET,
            "rule_set.tsv",
            "the rule set's verdicts on each gene it kept",
            "a gene the rule set kept in a cell type",
        ),
    ):
        tables = _per_cell_type(result, name)
        if tables:
            files.append(_table_entry(kind, description, rows, _stacked(tables)))
    if pods is not None:
        files.append(
            _table_entry(
                "points_of_departure.tsv",
                "each cell type's points of departure under each rule",
                "a rule in a cell type",
                pods.summary,
            )
        )
        for name, kind, description, rows in (
            (
                "genes",
                "points_of_departure_genes.tsv",
                "the genes that entered the points of departure, with their BMDs",
                "a gene in a cell type",
            ),
            (
                "gene_sets",
                "gene_sets.tsv",
                "each gene set's BMDs and activity",
                "a gene set in a cell type",
            ),
        ):
            tables = _per_cell_type(pods, name)
            if tables:
                files.append(_table_entry(kind, description, rows, _stacked(tables)))
        if pods.without_top_dose is not None:
            files.append(
                _table_entry(
                    "points_of_departure_without_top_dose.tsv",
                    "the points of departure of a run without the top dose",
                    "a rule in a cell type",
                    pods.without_top_dose.summary,
                )
            )
        if pods.study is not None:
            files.append(
                _table_entry(
                    "study_point_of_departure.tsv",
                    "the study's point of departure under each rule",
                    "a rule",
                    pods.study,
                )
            )
    if check is not None:
        files.append(
            _table_entry(
                "permutation_check.tsv",
                "how often the gate passes genes with the doses permuted",
                "a cell type",
                check.summary,
            )
        )
        if check.points_of_departure is not None:
            files.append(
                _table_entry(
                    "permutation_check_points_of_departure.tsv",
                    "how often runs with the doses permuted give a point of departure "
                    "at or below the true one",
                    "a rule in a cell type",
                    check.points_of_departure,
                )
            )
    return files


def _per_cell_type(source: Any, name: str) -> list[tuple[str, Table]]:
    """The tables of each cell type that has one, in the result's order."""
    found = []
    groups = source.summary["group_id"].tolist()
    for group in dict.fromkeys(groups):
        try:
            found.append((group, source.table(group, name)))
        except KeyError:
            continue
    return found


def _stacked(tables: list[tuple[str, Table]]) -> dict[str, tuple[str, list[str]]]:
    """The tables of several cell types as one, as each column's type and fields:
    ``group_id`` first, then the union of their columns in the order first met, NA
    where a cell type's table has no such column."""
    encoded = [(group, _columns(table), len(table)) for group, table in tables]
    names: dict[str, str] = {}
    for _, columns, _ in encoded:
        for name, (kind, _) in columns.items():
            names.setdefault(name, kind)
    stacked: dict[str, tuple[str, list[str]]] = {
        "group_id": ("text", [g for g, _, n in encoded for _ in range(n)])
    }
    for name, kind in names.items():
        fields = [
            field
            for _, columns, n in encoded
            for field in (columns[name][1] if name in columns else [MISSING] * n)
        ]
        stacked[name] = (kind, fields)
    return stacked


def _columns(table: Table) -> dict[str, tuple[str, list[str]]]:
    """Each column of a table as its type and fields."""
    return {
        name: (_column_type(table[name]), _fields(table[name]))
        for name in table.columns
    }


def _entry(
    file: str, description: str, group: str | None, content: bytes
) -> dict[str, Any]:
    return {
        "file": file,
        "description": description,
        "group_id": group,
        "sha256": hashlib.sha256(content).hexdigest(),
        "content": content,
    }


def _table_entry(
    file: str,
    description: str,
    rows: str,
    table: Table | dict[str, tuple[str, list[str]]],
) -> dict[str, Any]:
    columns = _columns(table) if isinstance(table, Table) else table
    entry = _entry(file, description, None, _tsv_bytes(columns))
    entry["rows"] = rows
    entry["n_rows"] = len(next(iter(columns.values()))[1])
    entry["columns"] = [
        {"name": name, "type": kind, "description": _describe(file, name)}
        for name, (kind, _) in columns.items()
    ]
    return entry


def _describe(file: str, name: str) -> str:
    own = _OWN.get(file, {})
    if name in own:
        return own[name]
    if name in _COLUMNS:
        return _COLUMNS[name]
    for prefix, text in _PATTERNS.items():
        if name.startswith(prefix):
            return text.format(name[len(prefix) :])
    raise KeyError(f"no description of the column {name!r} of {file}")


def _column_type(values: np.ndarray) -> str:
    kind = values.dtype.kind
    return {"b": "logical", "i": "integer", "u": "integer", "f": "number"}.get(
        kind, "text"
    )


def _json_bytes(value: Any) -> bytes:
    """JSON as UTF-8, one key per line, without NaN or infinities."""
    return (
        json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")


def _tsv_bytes(columns: dict[str, tuple[str, list[str]]]) -> bytes:
    """Columns, as their types and fields, as tab-separated UTF-8 text, as R's
    ``write.table`` writes it and R and pandas read it: a header row, ``\\n`` line
    ends; floats as the shortest text that reads back as the same float, NaN as
    ``NA``, infinities as ``Inf`` and ``-Inf``; integers as digits; booleans as
    ``TRUE`` and ``FALSE``; missing text as ``NA``; a field that holds a tab, a line
    end or a double quote quoted, its quotes doubled."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(
        buffer, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_MINIMAL
    )
    writer.writerow(list(columns))
    writer.writerows(zip(*(fields for _, fields in columns.values()), strict=True))
    return buffer.getvalue().encode("utf-8")


def _fields(values: np.ndarray) -> list[str]:
    kind = values.dtype.kind
    if kind == "b":
        return ["TRUE" if value else "FALSE" for value in values.tolist()]
    if kind in "iu":
        return [str(value) for value in values.tolist()]
    if kind == "f":
        return [_float_field(value) for value in values.tolist()]
    if kind == "O":
        return [MISSING if value is None else str(value) for value in values.tolist()]
    raise TypeError(f"a column of dtype {values.dtype} has no tab-separated form")


def _float_field(value: float) -> str:
    if math.isnan(value):
        return MISSING
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    return repr(value)
