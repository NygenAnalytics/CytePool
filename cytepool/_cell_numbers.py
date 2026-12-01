"""The number of cells of every sample in every cell type, as propeller and
composition_dose_response read them.

The cells come from a cube that records them (``Cube.n_cells``), or from a table with
one row per sample, a text column ``sample_id`` and one column of whole numbers per
cell type, which becomes a cube without features so that it has a fingerprint. The
design's samples are matched to the data's by ``sample_id``, and the samples and cell
types without cells are left out, as speckle never sees them. A cell type's cells per
other cell of its sample, with half a cell added to every count, are the odds of
speckle's logit transform (Phipson et al. 2022).

References:
    Phipson B, Sim CB, Porrello ER, Hewitt AW, Powell J, Oshlack A (2022). propeller:
    testing for differences in cell type proportions in single cell data. Bioinformatics
    38, 4720-4726. doi:10.1093/bioinformatics/btac582
"""

from collections import Counter
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from ._analysis_records import matched_samples
from ._columns import is_data_frame, text_column
from ._masked_arrays import reject_masked, unmasked_array
from ._messages import quoted
from .cube import Cube
from .design import Design
from .table import Table

SAMPLE_ID = "sample_id"
OFFSET = 0.5
"""The cells added to every count before a ratio or a logit is taken, as speckle adds
them."""
# Cell numbers are summed in float64, which is exact up to 2**53.
_EXACT_TOTAL = 2.0**53
_INT64_MAX = 2**63 - 1  # the most cells a cube holds in an entry


def cell_number_cube(data: Any, reads: str) -> tuple[Cube, str]:
    """The cube that holds the cell numbers of ``data``, and what ``data`` was:
    ``"cube"`` or ``"table"``.

    A table of cell numbers becomes a cube without features, which checks its ids
    and gives it a fingerprint. ``reads`` says what the caller reads, for the message
    of a cube without cell numbers, such as "propeller tests the proportions of each
    sample's cells in each group".

    Raises:
        TypeError, ValueError: If ``data`` is not a cube with cell numbers or a table
            of them, as ``propeller`` documents.
    """
    if isinstance(data, Cube):
        if data.n_cells is None:
            raise ValueError(
                "the cube records no cell numbers (its n_cells is None, as for bulk "
                f"data), and {reads}; build the cube from cells with from_cells, or "
                "pass a table of cell numbers"
            )
        return data, "cube"
    reject_masked(data, "data")
    sample_ids, group_ids, columns = _read_table(data)
    n_cells = np.empty((len(sample_ids), len(group_ids)), dtype=np.int64)
    for g, (group, values) in enumerate(zip(group_ids, columns, strict=True)):
        n_cells[:, g] = _cell_numbers(values, group, sample_ids)
    cube = Cube(
        {"counts": np.zeros((len(group_ids), len(sample_ids), 0), dtype=np.uint32)},
        samples={SAMPLE_ID: text_column(sample_ids)},
        groups={"group_id": text_column(group_ids)},
        features={"feature_id": text_column([])},
        n_cells=n_cells,
    )
    return cube, "table"


def design_cells(
    cube: Cube, given: str, design: Design
) -> tuple[npt.NDArray[np.int64], np.ndarray, np.ndarray]:
    """The cells of the design's samples, in the data's order, x cell types, with the
    rows of those samples in the cube and in the design. ``given`` is what the data
    were, as :func:`cell_number_cube` returns it.

    Raises:
        TypeError, ValueError: If the design's sample ids are missing, not text or
            repeated, or name samples the data do not have.
    """
    named = "the cube" if given == "cube" else "the table of cell numbers"
    cube_rows, design_rows = matched_samples(
        cube,
        design,
        no_ids="the design's sample table has no 'sample_id' column, so its rows cannot "
        f"be matched to the samples of {named}; build the Design from a table whose "
        f"'sample_id' column holds the sample ids of {named}",
        text_ids=f"the sample ids of {named} are",
        data=named,
        data_ids=f"sample ids of {named}",
    )
    assert cube.n_cells is not None  # cell_number_cube refuses a cube without them
    return np.asarray(cube.n_cells[cube_rows], dtype=np.int64), cube_rows, design_rows


def with_cells(
    cells: npt.NDArray[np.int64], totals: npt.NDArray[np.float64], noun: str, needs: str
) -> tuple[np.ndarray, np.ndarray]:
    """The samples with cells, and the cell types with cells in those samples, each as
    a boolean mask; at least two cell types.

    speckle keeps an unused level of a factor of labels: it tests an unused cell type,
    whose half cells change the logits of the others, and gives an unused sample the
    logit of 1 / (number of cell types) in every cell type, or NaN with the arcsine,
    which limma leaves out (found by probing). Both are left out here, as speckle never
    sees them when it reads one label per cell.

    Raises:
        ValueError: If fewer than two cell types have cells; ``noun`` names a cell
            type, and ``needs`` ends the message, such as "a test of composition
            compares the proportions of at least two groups".
    """
    used = totals > 0.0
    tested = cells[used].sum(axis=0) > 0
    n_tested = int(np.count_nonzero(tested))
    if n_tested < 2:
        raise ValueError(
            f"{n_tested} {noun}{'' if n_tested == 1 else 's'} of the data "
            f"{'has' if n_tested == 1 else 'have'} cells in the samples of the "
            f"design, and {needs}"
        )
    return used, tested


def exact_totals(cells: npt.NDArray[np.int64], needs: str) -> npt.NDArray[np.float64]:
    """Each sample's cells summed over its cell types, as float64, exact.

    Raises:
        ValueError: If a sample has 2**53 cells or more; ``needs`` ends the message,
            such as "propeller needs exact proportions".
    """
    totals = cells.sum(axis=1, dtype=np.float64)
    if np.any(totals >= _EXACT_TOTAL):
        raise ValueError(
            f"a sample has 2**53 cells or more, more than float64 counts exactly; {needs}"
        )
    return totals


def ratio_to_others(
    cells: npt.NDArray[np.int64], totals: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Each cell type's cells per other cell of its sample, half a cell added to every
    count: (x + 1/2) / (n - x + (I - 1)/2) for x cells of n in a sample of I cell
    types, which is q / (1 - q) for q = (x + 1/2) / (n + I/2), speckle's proportion
    before its logit, computed without forming 1 - q.

    ``cells`` is samples x cell types, ``totals`` each sample's cells.
    """
    x = cells.astype(np.float64)
    others = (totals[:, np.newaxis] - x) + OFFSET * (cells.shape[1] - 1)
    return np.asarray((x + OFFSET) / others, dtype=np.float64)


def _read_table(data: Any) -> tuple[list[Any], list[Any], list[Any]]:
    """The sample ids, group ids and cell-number columns of a table."""
    if is_data_frame(data):
        if SAMPLE_ID in data.columns:
            ids = data[SAMPLE_ID].tolist()
            names = [name for name in data.columns if name != SAMPLE_ID]
            where = "its column 'sample_id'"
        else:
            ids, names, where = list(data.index), list(data.columns), "its index"
        columns = [data[name].to_numpy() for name in names]
    elif isinstance(data, Table | Mapping):
        table = data if isinstance(data, Table) else Table(data)
        if SAMPLE_ID not in table:
            raise ValueError(
                "the table of cell numbers has no 'sample_id' column; give one row "
                "per sample, with the sample ids in a column 'sample_id' and the "
                "cell numbers of each group in a column named by its group id"
            )
        ids = table[SAMPLE_ID].tolist()
        names = [name for name in table.columns if name != SAMPLE_ID]
        columns = [table[name] for name in names]
        where = "its column 'sample_id'"
    else:
        raise TypeError(
            "data must be a Cube with cell numbers, or a table of cell numbers (a "
            "Table, a mapping of columns or a pandas DataFrame) with a 'sample_id' "
            "column and one column of cell numbers per group, got "
            f"{type(data).__name__}"
        )
    if not ids:
        raise ValueError(
            "the table of cell numbers has no rows; give one row per sample"
        )
    for kind, values, place in (
        ("sample", ids, where),
        ("group", names, "its column names"),
    ):
        _check_ids(kind, values, place)
    if not names:
        raise ValueError(
            "the table of cell numbers has no group columns; give one column of cell "
            "numbers per group, named by its group id"
        )
    return ids, names, columns


def _check_ids(kind: str, values: list[Any], place: str) -> None:
    """Refuse ids of data that are missing, not text, empty or repeated."""
    for row, value in enumerate(values):
        if value is None or (isinstance(value, float) and value != value):
            raise ValueError(
                f"data has no {kind} id in position {row} of {place}; every {kind} "
                "needs an id"
            )
        if not isinstance(value, str):
            raise TypeError(
                f"the {kind} ids of data, in {place}, must be text, got {value!r} "
                f"({type(value).__name__})"
            )
        if not value:
            raise ValueError(
                f"data has an empty {kind} id in position {row} of {place}"
            )
    repeated = sorted(value for value, count in Counter(values).items() if count > 1)
    if repeated:
        raise ValueError(
            f"data has the {kind} id(s) {quoted(repeated)} more than once, in "
            f"{place}; each {kind} must appear once"
        )


def _cell_numbers(values: Any, group: str, sample_ids: list[str]) -> np.ndarray:
    """One column of cell numbers, as int64."""
    where = f"data[{group!r}]"
    array = unmasked_array(values, where)
    items = array.tolist()
    if array.dtype == object:  # a pandas column of nullable integers, for example
        if not all(
            isinstance(item, int | np.integer) and not isinstance(item, bool)
            for item in items
        ):
            raise TypeError(
                f"{where} must hold whole numbers of cells, as integers, and holds a "
                "missing or non-integer value"
            )
    elif array.dtype.kind not in "iu":
        raise TypeError(
            f"{where} must hold whole numbers of cells, as integers, got dtype "
            f"{array.dtype}"
        )
    for row, value in enumerate(items):
        if not 0 <= int(value) <= _INT64_MAX:
            raise ValueError(
                f"{where} has {value} cells for sample {sample_ids[row]!r}; cell "
                "numbers must be from 0 to 2**63 - 1"
            )
    return np.array(items, dtype=np.int64)
