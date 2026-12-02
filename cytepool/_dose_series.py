"""The series of a dose design crossed with another factor, which the design check and
the dose tests share.

A dose series crossed with time, genotype or drug holds one series of doses per value
of a column of the sample table, ``by``, each with a vehicle of its own; in a compound
screen, one value of ``by`` instead marks the vehicle samples that every series
shares (``shared_vehicle``), and is not a series itself. Each sample's
series is a label: text as it is, True and False as ``"True"`` and ``"False"``, and a
number with 12 significant digits, as dose labels are written. The series are ordered
as the design orders the levels of a factor: by the levels the design was given for
``by``, or the categories of a pandas categorical, else numbers ascending, False
before True, and text sorted by Unicode code point. The first series is the reference
that the interaction tests compare the others with.
"""

import numbers
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._columns import missing_mask
from ._doses import dose_label
from ._masked_arrays import reject_masked
from ._messages import close_matches, quoted
from .design import Design


def series_labels(design: Design, by: str) -> tuple[list[str], tuple[str, ...]]:
    """Each design sample's series as a label, and the series in order.

    Raises:
        TypeError: If the column holds values other than numbers, True and False, or
            text.
        ValueError: If a value is missing or infinite, the column holds one series,
            two values have the same label, a text value is empty or holds a
            backtick, or the levels the design was given for the column leave out
            one of its values.
    """
    samples = design.samples
    values = samples[by]
    missing = np.flatnonzero(missing_mask(values))
    if missing.size:
        ids = samples["sample_id"][missing].tolist() if "sample_id" in samples else []
        named = f" for sample(s) {quoted(ids)}" if ids else ""
        raise ValueError(
            f"the by column {by!r} is missing{named}; every sample needs a series"
        )
    kind = values.dtype.kind
    if kind not in "biufO":
        raise TypeError(
            f"the by column {by!r} must hold numbers, True and False, or text, got "
            f"values of dtype {values.dtype}"
        )
    if kind in "iuf" and not np.all(np.isfinite(values.astype(np.float64))):
        raise ValueError(f"the by column {by!r} holds an infinite value")
    found = values.tolist()
    labels = [series_label(value) for value in found]
    distinct = sorted(set(found))
    if len(distinct) < 2:
        raise ValueError(
            f"the by column {by!r} holds one series, {quoted(labels[:1])}, so there "
            "is nothing to cross with dose; leave by out"
        )
    order = design._factor_levels(by)
    if order is None:  # numbers, ascending
        ordered = [series_label(value) for value in distinct]
    else:
        # The design's labels of True and False are R's, TRUE and FALSE.
        levels = [str(level == "TRUE") if kind == "b" else level for level in order]
        present = set(labels)
        ordered = [label for label in levels if label in present]
    # Numbers that agree to 12 significant digits share a label.
    alike = sorted({label for label in ordered if ordered.count(label) > 1})
    if alike:
        raise ValueError(
            f"the by column {by!r} holds several values written {quoted(alike)}, "
            "which would be one series; make the values distinct"
        )
    bad = [label for label in ordered if not label.strip() or "`" in label]
    if bad:
        raise ValueError(
            f"the by column {by!r} holds {quoted(bad)}; a series needs a name that is "
            "not empty and holds no backtick"
        )
    return labels, tuple(ordered)


def series_label(value: Any) -> str:
    """A value of the by column as series are named: text as it is, ``"True"`` or
    ``"False"``, or a number with 12 significant digits."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool | np.bool_):
        return str(bool(value))
    return dose_label(float(value))


def shared_vehicle_label(
    value: Any, labels: Sequence[str], by: str, untreated: Sequence[str]
) -> str:
    """The label of the value of ``by`` that marks the vehicle samples every series
    shares, by its label or by its value, which must be one of ``labels``;
    ``untreated`` are the values whose samples all have dose 0, which the message of
    a value not found suggests.

    Raises:
        TypeError: If ``value`` is not text, True or False, or a number.
        ValueError: If no sample has that value.
    """
    if not isinstance(value, str | numbers.Real | np.bool_):
        reject_masked(value, "shared_vehicle")
        raise TypeError(
            f"shared_vehicle must be the value of {by!r} that marks the vehicle "
            f"samples, as text or as the value, got {type(value).__name__}"
        )
    label = series_label(value)
    if label not in labels:
        suggestion = (
            f"; the samples of {by} {untreated[0]!r} all have dose 0, so "
            f"shared_vehicle={untreated[0]!r} may be meant"
            if untreated
            else ""
        )
        raise ValueError(
            f"shared_vehicle is {label!r}, and no sample has that value of {by!r}; "
            f"shared_vehicle takes the value of {by!r} that marks the vehicle "
            f"samples, one of {quoted(list(labels))}"
            f"{close_matches(label, list(labels))}{suggestion}"
        )
    return label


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


def refuse_series(settings: Mapping[str, Any], what: str, instead: str) -> None:
    """Refuse the result of a run with ``by``, from its settings, in a step that
    reads the result of one dose series; ``instead`` says what a run on one series'
    samples gives in its place.

    Raises:
        ValueError: If the run had a column of series.
    """
    by = settings.get("by")
    if by is not None:
        vehicle = settings.get("shared_vehicle")
        screen = "" if vehicle is None else "; " + compound_run(by, vehicle)
        raise ValueError(
            f"{what} reads the result of one dose series, and this result tests a "
            f"series per value of {by!r}; {instead}{screen}"
        )


def compound_run(by: str, vehicle: Any) -> str:
    """How to run one compound of a screen on its own: its samples and the shared
    vehicle's, with the design's terms, which curves keep under weighted
    variance."""
    return (
        "a compound of a screen runs on its samples and the shared vehicle's, such "
        f"as Design(samples.filter((samples[{by!r}] == series) | (samples[{by!r}] == "
        f"{vehicle!r})), '~ plate'), with variance='weighted' for curves, since the "
        "default constant variance leaves the plates out"
    )
