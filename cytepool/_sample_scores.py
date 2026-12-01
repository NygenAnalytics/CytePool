"""Values of samples, as limma, check_dose_design and dose_response read and fit them.

Pathway scores (:class:`~cytepool.PathwayScores`) and activities of samples
(:class:`~cytepool.Activities`) give one value per sample and gene set or source, and
:func:`~cytepool.composition_dose_response` one per sample and cell type, from the
cells of each. Their values are read with the sample of each row, the names of the
values and the group they are tested as, and fitted to a design by limma's ``lmFit``,
``contrasts.fit`` and ``eBayes`` (Smyth 2004), the steps GSVA's guide takes to test
scores (Haenzelmann, Castelo and Guinney 2013). The columns of the design's samples
that arguments name, such as the cells loaded into each sample, are read here too.

References:
    Smyth GK (2004). Linear models and empirical Bayes methods for assessing
    differential expression in microarray experiments. Statistical Applications in
    Genetics and Molecular Biology 3, article 3. doi:10.2202/1544-6115.1027

    Haenzelmann S, Castelo R, Guinney J (2013). GSVA: gene set variation analysis for
    microarray and RNA-seq data. BMC Bioinformatics 14, 7.
    doi:10.1186/1471-2105-14-7
"""

from collections import Counter
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ._analysis_records import design_sample_ids
from ._columns import text_column
from ._masked_arrays import reject_masked
from ._messages import close_matches, listing, quoted
from .activity import Activities
from .cube.pool import BULK_GROUP
from .design import Contrasts, Design
from .pathway_scores import PathwayScores
from .stats.empirical_bayes import ModeratedFit, moderated_statistics
from .stats.linear_models import contrasts_fit, fit_linear_model
from .stats.multiple_testing import adjust_p_values
from .table import Table

FloatArray = npt.NDArray[np.float64]

NO_SAMPLE_IDS = (
    "the design's sample table has no 'sample_id' column, so its rows cannot be "
    "matched to the samples of the scores; build the Design from the cube's samples"
)
"""The message for a design whose samples cannot be matched to those of scores."""


class ValueKind(NamedTuple):
    """How results name and describe one kind of values of samples."""

    id_column: str  # the column of the tables that names each value
    noun: str  # what one row of the tables is
    one: str  # one value, as in "no score varies"
    description: str  # the values, in messages and records
    change_label: str  # the axis label of a change from the vehicle
    missing: str  # why a design sample whose values are all missing is left out
    # Whether the rows are the cell types of each sample's cells, tested as one group
    # that is no cell type; scores are of one cell type's samples.
    rows_are_cell_types: bool


COMPOSITION, RECOVERY = "composition", "recovery"
"""The kinds of values of cell numbers, and the group each result tests them as: each
cell type's cells per other cell, and its cells recovered per cell loaded."""

VALUE_KINDS: dict[str, ValueKind] = {
    "PathwayScores": ValueKind(
        "gene_set",
        "gene set",
        "score",
        "gene-set scores",
        "Change in score from the vehicle",
        "every score of this sample is missing",
        False,
    ),
    "Activities": ValueKind(
        "source",
        "source",
        "score",
        "activities of a network's sources",
        "Change in score from the vehicle",
        "every score of this sample is missing",
        False,
    ),
    COMPOSITION: ValueKind(
        "cell_type",
        "cell type",
        "cell type",
        "the composition of cell types",
        "Change in log2 ratio to the other cells",
        "no cells in any cell type",
        True,
    ),
    RECOVERY: ValueKind(
        "cell_type",
        "cell type",
        "cell type",
        "the cells of each cell type recovered per cell loaded",
        "Change in log2 cells recovered per cell loaded",
        "no cells in any cell type",
        True,
    ),
}
"""Each kind of values of samples, by the type its record names."""


def value_kind(scores: Mapping[str, Any] | None) -> ValueKind | None:
    """The kind of a result's values of samples, from their record (a result's
    ``provenance["scores"]``); None for a cube's genes, which have no such record."""
    return None if scores is None else VALUE_KINDS[scores["type"]]


def tests_cell_types(scores: Mapping[str, Any] | None) -> bool:
    """Whether a result's rows are the cell types of a composition or of their
    recovery, from the record of its values of samples."""
    kind = value_kind(scores)
    return kind is not None and kind.rows_are_cell_types


class SampleScores(NamedTuple):
    """The values of samples, with the samples, the values' names, the group they are
    tested as and the record of what they are."""

    values: FloatArray  # samples x values, NaN where missing
    sample_ids: list[str]  # the sample of each row
    ids: np.ndarray  # the values' names, as a text column
    group: str  # the group of the tests: the cell type that scores were computed in
    # What the values are, as a result's provenance["scores"] gives it: their type, a
    # key of VALUE_KINDS, the method that computed them, its settings and the names.
    record: dict[str, Any]
    cube: dict[str, Any] | None  # the record of the cube they come from

    @property
    def kind(self) -> ValueKind:
        return VALUE_KINDS[self.record["type"]]

    @property
    def id_column(self) -> str:
        return self.kind.id_column


def sample_scores(data: PathwayScores | Activities, caller: str) -> SampleScores:
    """The values of pathway scores, or of activities of samples, for ``caller``.

    Raises:
        ValueError: If the activities are of the statistics of contrasts, whose
            profiles name no sample, the profiles name a sample twice, or a score is
            infinite.
    """
    if isinstance(data, PathwayScores):
        names = list(data.gene_sets)
    else:
        if "sample_id" not in data.profiles:
            raise ValueError(
                f"{caller} tests scores of samples, and these activities are of the "
                "statistics of contrasts (their profiles are groups and contrasts, "
                "with no sample_id), which are tested already; score the samples of a "
                "cube's group, as ulm(cube, network, group=...) does"
            )
        names = list(data.sources)
    samples = data.profiles["sample_id"].tolist()
    repeated = sorted(sample for sample, n in Counter(samples).items() if n > 1)
    if repeated:
        raise ValueError(
            f"the profiles of the scores name the sample(s) {quoted(repeated)} more "
            "than once; each profile must be one sample, as gsva and ulm give them"
        )
    values = np.asarray(data.scores, dtype=np.float64)
    infinite = np.argwhere(np.isinf(values))
    if infinite.size:
        row, column = infinite[0]
        raise ValueError(
            f"the scores hold {len(infinite)} infinite value(s), such as the score of "
            f"{names[column]!r} in sample {samples[row]!r}; mark a missing score with "
            "NaN"
        )
    group = data.settings.get("group")
    found = data.provenance
    return SampleScores(
        values,
        samples,
        text_column(names),
        BULK_GROUP if group is None else str(group),
        {
            "type": type(data).__name__,
            "method": data.method,
            "settings": dict(data.settings),
            "names": names,
        },
        None if found is None else found["cube"],
    )


def design_rows(scores: SampleScores, design: Design) -> tuple[list[str], np.ndarray]:
    """The design's samples, in its order, and the row of the scores that holds each,
    -1 for a sample the scores do not hold.

    Raises:
        TypeError, ValueError: If the design's sample ids are missing, not text or
            repeated, or none is among the scores' samples.
    """
    sample_ids = design_sample_ids(
        design, no_ids=NO_SAMPLE_IDS, text_ids="the scores' profiles do"
    )
    row_of = {sample: row for row, sample in enumerate(scores.sample_ids)}
    rows = np.array([row_of.get(sample, -1) for sample in sample_ids], dtype=np.intp)
    if not np.any(rows >= 0):
        raise ValueError(
            "none of the design's samples is among the samples of the scores: the "
            f"scores' samples are such as {quoted(scores.sample_ids[:3])}, the "
            f"design's such as {quoted(sample_ids[:3])}"
        )
    return sample_ids, rows


def checked_sample_column(samples: Table, column: Any, argument: str) -> np.ndarray:
    """The column of a design's samples that an argument names, such as the ``batch``
    of check_dose_design or the ``cells_loaded`` of composition_dose_response.

    Raises:
        TypeError: If ``column`` is not a string, or is a numpy masked array.
        ValueError: If ``column`` is not a column of ``samples``; the message lists
            the columns.
    """
    if not isinstance(column, str):
        reject_masked(column, argument)
        raise TypeError(
            f"{argument} must name a column of the design's samples (str), got "
            f"{type(column).__name__}"
        )
    if column not in samples:
        raise ValueError(
            f"{argument} names {column!r}, which is not a column of the design's "
            f"samples{close_matches(column, samples.columns)}; columns are: "
            f"{listing([repr(name) for name in samples.columns])}"
        )
    found: np.ndarray = samples[column]
    return found


def fit_scores(
    values: FloatArray,
    x: FloatArray,
    contrasts: Contrasts,
    *,
    weights: Any = None,
    trend: Any = False,
    robust: bool = False,
) -> ModeratedFit:
    """limma's fit of scores: ``lmFit`` of the scores, samples x scores, on a design
    matrix of full rank, whose columns ``contrasts`` names; ``contrasts.fit`` with
    exact standard errors; and ``eBayes`` with ``trend`` and ``robust``.

    A score with missing values is fitted on the samples it has, as ``lmFit`` fits
    it, and its contrasts' standard errors come from its own covariance."""
    fit = fit_linear_model(
        np.ascontiguousarray(values),
        np.ascontiguousarray(x),
        weights=weights,
        coefficient_names=contrasts.columns,
    )
    tested = contrasts_fit(fit, contrasts, method="exact")
    return moderated_statistics(tested, trend=trend, robust=robust)


def contrast_table(
    id_column: str, ids: np.ndarray, moderated: ModeratedFit, column: int
) -> Table:
    """limma's table of one contrast of a fit of scores, as ``topTable`` gives it:
    the contrast, its moderated standard error, the scores' mean, t, the p-values
    and the B-statistic."""
    fit = moderated.fit
    p_value = moderated.p_value[:, column]
    return Table(
        {
            id_column: ids,
            "estimate": fit.coefficients[:, column],
            "standard_error": fit.stdev_unscaled[:, column]
            * np.sqrt(moderated.posterior_variance),
            "average": fit.mean_expression,
            "t": moderated.t[:, column],
            "p_value": p_value,
            "adjusted_p_value": adjust_p_values(p_value, "bh"),
            "log_odds": moderated.log_odds[:, column],
        }
    )
