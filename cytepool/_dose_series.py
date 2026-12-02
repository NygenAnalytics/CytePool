"""The series of a dose design crossed with another factor, which the design check and
the dose tests share.

A dose series crossed with time, genotype or drug holds one series of doses per value
of a column of the sample table, ``by``, each with a vehicle of its own. Each sample's
series is a label: text as it is, True and False as ``"True"`` and ``"False"``, and a
number with 12 significant digits, as dose labels are written. The series are ordered
as a design orders the levels of a factor: numbers ascending, False before True, and
text sorted. The model of a series names the indicator of each series after the first
``{by}_{label}`` and the indicator of each treated dose of a series
``{column}_{dose}_{by}_{label}``, such as ``dose_0.1_genotype_KO``.
"""

import numbers
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._columns import missing_mask
from ._doses import dose_group_column, dose_label
from ._masked_arrays import reject_masked
from ._messages import close_matches, listing, quoted
from .table import Table

INTERACTION_SUFFIX = "_interaction"
"""The suffix of the name of a test of whether the series' responses differ."""


def series_labels(samples: Table, by: str) -> tuple[list[str], tuple[str, ...]]:
    """Each sample's series as a label, and the series in order.

    Raises:
        TypeError: If the column holds values other than numbers, True and False, or
            text, or several of these kinds.
        ValueError: If a value is missing, two values have the same label, a text
            value is empty or holds a backtick, or the column holds one series.
    """
    values = samples[by]
    missing = np.flatnonzero(missing_mask(values))
    if missing.size:
        ids = samples["sample_id"][missing].tolist() if "sample_id" in samples else []
        named = f" for sample(s) {quoted(ids)}" if ids else ""
        raise ValueError(
            f"the by column {by!r} is missing{named}; every sample needs a series"
        )
    found = values.tolist()
    kinds = {_kind(value) for value in found}
    if None in kinds or len(kinds) > 1:
        raise TypeError(
            f"the by column {by!r} must hold numbers, True and False, or text, one "
            f"kind only, got {listing(sorted({type(v).__name__ for v in found}))}"
        )
    if kinds == {"number"} and not np.all(np.isfinite(np.array(found, dtype=float))):
        raise ValueError(f"the by column {by!r} holds an infinite value")
    ordered = sorted(set(found))
    labels = [series_label(value) for value in ordered]
    alike = sorted({label for label in labels if labels.count(label) > 1})
    if alike:
        raise ValueError(
            f"the by column {by!r} holds several values written {quoted(alike)}, "
            "which would be one series; make the values distinct"
        )
    bad = [label for label in labels if not label.strip() or "`" in label]
    if bad:
        raise ValueError(
            f"the by column {by!r} holds {quoted(bad)}; a series needs a name that is "
            "not empty and holds no backtick"
        )
    if len(labels) < 2:
        raise ValueError(
            f"the by column {by!r} holds one series, {quoted(labels)}, so there is "
            "nothing to cross with dose; leave by out"
        )
    label_of = dict(zip(ordered, labels, strict=True))
    return [label_of[value] for value in found], tuple(labels)


def series_label(value: Any) -> str:
    """A value of the by column as series are named: text as it is, ``"True"`` or
    ``"False"``, or a number with 12 significant digits."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool | np.bool_):
        return str(bool(value))
    return dose_label(float(value))


def series_column(by: str, label: str) -> str:
    """The name of the design column that is 1 for the samples of a series."""
    return f"{by}_{label}"


def cell_column(column: str, dose: float, by: str, label: str) -> str:
    """The name of the design column that is 1 for the samples of a series given a
    treated dose, such as ``dose_0.1_genotype_KO``."""
    return f"{dose_group_column(column, dose)}_{by}_{label}"


def series_suffix(by: str, label: str) -> str:
    """What the names of a series' contrasts and tests end with in a fit of several
    series, such as ``_genotype_KO``."""
    return f"_{by}_{label}"


def _kind(value: Any) -> str | None:
    """The kind of a value of the by column: number, flag or text; None for others."""
    if isinstance(value, bool | np.bool_):
        return "flag"
    if isinstance(value, numbers.Real):
        return "number"
    if isinstance(value, str):
        return "text"
    return None


def series_key(value: Any, labels: Sequence[str], by: str) -> str:
    """The label of the series that ``value`` names, by its label or by its value in
    the by column, which must be one of ``labels``.

    Raises:
        TypeError: If ``value`` is not text, True or False, or a number.
        ValueError: If ``value`` is None.
        KeyError: If no series has that label.
    """
    if value is None:
        raise ValueError(
            f"with by={by!r}, name the series with series=, one of "
            f"{quoted(list(labels))}"
        )
    if not isinstance(value, str | numbers.Real | np.bool_):
        reject_masked(value, "series")
        raise TypeError(
            f"series must name a series of {by!r} as text, or be its value, got "
            f"{type(value).__name__}"
        )
    label = series_label(value)
    if label not in labels:
        raise KeyError(
            f"no series {label!r} of {by!r}; the series are "
            f"{quoted(list(labels))}{close_matches(label, list(labels))}"
        )
    return label


def refuse_series(settings: Mapping[str, Any], what: str) -> None:
    """Refuse the result of a run with ``by``, from its settings, in a step that
    reads the result of one dose series.

    Raises:
        ValueError: If the run had a column of series.
    """
    by = settings.get("by")
    if by is not None:
        raise ValueError(
            f"{what} reads the result of one dose series, and this result tests a "
            f"series per value of {by!r}; run dose_response on one series' samples, "
            f"with a design of them, for {what}"
        )
