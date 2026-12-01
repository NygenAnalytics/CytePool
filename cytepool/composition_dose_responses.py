"""How each cell type's abundance responds to a dose, and the gene benchmark doses that
lie where a cell type is lost.

A dose changes which cells a tissue holds, as well as what each cell expresses: after
TCDD, hepatocytes fell from 69% of mouse liver nuclei in the controls to 14% at 30
ug/kg, while macrophages rose from 10% to 39% (Nault et al. 2023).
:func:`~cytepool.composition_dose_response` tests each cell type's cells per other cell
of its sample along dose, speckle's logit of its proportion (Phipson et al. 2022) in
log2 units, or with ``cells_loaded`` its cells recovered per cell loaded, the viability
readout of hashed screens (Srivatsan et al. 2020), with the tests, gate, curves and
benchmark doses of :func:`~cytepool.dose_response`
(https://docs.nygen.io/CytePool/statistics/composition#composition-along-dose).
:func:`~cytepool.cell_loss_flags` marks the gene benchmark doses of a cell type that
lie at or above the lower bound of the dose at which its abundance falls: in vitro,
chemicals that killed cells in two viability assays activated a median of 12% of
815 assay endpoints against 1.3% for the others (Judson et al. 2016), so a response
there can be the cells' dying
(https://docs.nygen.io/CytePool/statistics/potency#cell-loss-flags).

The values are fitted by limma's linear model without observation weights, as
dose_response fits scores, with empirical Bayes moderation across the cell types,
robust as speckle's ``propeller`` moderates them (Smyth 2004; Phipson et al. 2016).
Cell recovery falls both when cells die and when they divide less during an assay
(Hafner et al. 2016), and NTP caps an in vitro study's top concentration at a 20% loss
of viability (NTP 2018).

References:
    Nault R, Saha S, Bhattacharya S, Sinha S, Maiti T, Zacharewski T (2023).
    Single-cell transcriptomics shows dose-dependent disruption of hepatic zonation by
    TCDD in mice. Toxicological Sciences 191, 135-148. doi:10.1093/toxsci/kfac109

    Phipson B, Sim CB, Porrello ER, Hewitt AW, Powell J, Oshlack A (2022). propeller:
    testing for differences in cell type proportions in single cell data. Bioinformatics
    38, 4720-4726. doi:10.1093/bioinformatics/btac582

    Srivatsan SR, McFaline-Figueroa JL, Ramani V, et al. (2020). Massively multiplex
    chemical transcriptomics at single-cell resolution. Science 367, 45-51.
    doi:10.1126/science.aax6234

    Judson R, Houck K, Martin M, et al. (2016). Analysis of the effects of cell stress
    and cytotoxicity on in vitro assay activity across a diverse chemical and assay
    space. Toxicological Sciences 152, 323-339. doi:10.1093/toxsci/kfw092

    Smyth GK (2004). Linear models and empirical Bayes methods for assessing
    differential expression in microarray experiments. Statistical Applications in
    Genetics and Molecular Biology 3, article 3. doi:10.2202/1544-6115.1027

    Phipson B, Lee S, Majewski IJ, Alexander WS, Smyth GK (2016). Robust hyperparameter
    estimation protects against hypervariable genes and improves power to detect
    differential expression. Annals of Applied Statistics 10, 946-963.
    doi:10.1214/16-AOAS920

    Hafner M, Niepel M, Chung M, Sorger PK (2016). Growth rate inhibition metrics
    correct for confounders in measuring sensitivity to cancer drugs. Nature Methods
    13, 521-527. doi:10.1038/nmeth.3853

    NTP (2018). NTP research report on National Toxicology Program approach to
    genomic dose-response modeling. NTP Research Report 5. National Institute of
    Environmental Health Sciences. doi:10.22427/ntp-rr-5
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from ._analysis_records import cube_record
from ._cell_numbers import (
    OFFSET,
    SAMPLE_ID,
    cell_number_cube,
    design_cells,
    exact_totals,
    ratio_to_others,
    with_cells,
)
from ._columns import text_column
from ._messages import close_matches, quoted
from ._options import checked_flag
from ._sample_scores import (
    COMPOSITION,
    RECOVERY,
    SampleScores,
    checked_sample_column,
    tests_cell_types,
    value_kind,
)
from .benchmark_responses import BenchmarkResponse
from .candidate_shapes import CandidateShapes
from .cube import Cube
from .design import Design
from .design._design_matrices import refuse_random_effects
from .dose_axes import DoseAxis
from .dose_responses import (
    BENCHMARK_DOSES,
    DOWN,
    GATE,
    DoseResponseResult,
    dose_response,
)
from .stats.dose_curves import CONSTANT
from .table import Table

__all__ = ["cell_loss_flags", "composition_dose_response"]

FloatArray = npt.NDArray[np.float64]

_CALLER = "composition_dose_response"


def composition_dose_response(
    data: Cube | Any,
    design: Design,
    *,
    dose: DoseAxis,
    cells_loaded: str | None = None,
    tests: str | Sequence[str] | None = None,
    direction: str | None = None,
    spline_df: int | None = None,
    candidates: CandidateShapes | None = None,
    gate: Mapping[str, Any] | None = None,
    models: str | None = None,
    variance: str = CONSTANT,
    bmr: BenchmarkResponse | Sequence[BenchmarkResponse] | None = None,
    averaging: str | None = None,
    n_resamples: int | None = None,
    robust: bool = True,
    trend: bool = False,
    batch: str | None = None,
    rng: Any = None,
    n_threads: int | None = None,
) -> DoseResponseResult:
    """Test how each cell type's abundance responds to a dose, and from which dose it
    changes.

    Each cell type's cells per other cell of its sample, speckle's logit of its
    proportion in log2 units, are tested along dose as :func:`~cytepool.dose_response`
    tests a cell type's pathway scores: for sample j with x_j cells of the cell type,
    n_j cells in all and I cell types,

        v_j = log2((x_j + 1/2) / (n_j - x_j + (I - 1)/2)),

    the log2 of q_j / (1 - q_j) for speckle's proportion q_j = (x_j + 1/2) / (n_j +
    I/2). The tests are those of speckle's ``propeller`` on its logit, as t, F and
    p-values do not depend on the base of the logarithm; estimates and benchmark
    responses are in log2 units, as for genes. With ``cells_loaded``, each cell
    type's cells recovered per cell loaded into the sample, L_j, are tested instead:
    cell recovery, v_j = log2((x_j + 1/2) / L_j), the viability readout of hashed
    screens (Srivatsan et al. 2020), which falls when cells die and when they divide
    less (Hafner et al. 2016).
    https://docs.nygen.io/CytePool/statistics/composition#composition-along-dose
    explains both.

    The values are fitted by dose_response's model of the dose groups, limma's linear
    model without observation weights, with empirical Bayes moderation across the
    cell types, robust by default as in ``propeller`` (Phipson et al. 2016), where
    dose_response's own default for scores is not robust. With fewer than 10 cell
    types the robust prior equals the ordinary one, and two cell types are not
    moderated. The tests, the gate, the curves of ``models``, their benchmark doses
    at ``bmr`` and the result's methods are dose_response's. With a handful of cell
    types and 2 to 4 replicates per dose, the gate calls cell types that do not change
    more often than its FDR allows, most often a cell type of a few cells per sample:
    on simulated series of 6 cell types, none changing, it called one or more in
    14.6%, 10.7% and 6.4% of series at 2, 3 and 4 replicates, against the 5% it
    targets, and in 11.6%, 8.9% and 7.3% once the rarest, of 2 cells per sample, was
    left out.

    The benchmark dose of a cell type's abundance: ``bmr=BenchmarkResponse.absolute(
    numpy.log2(1.25))`` reads the dose at which the cell type's cells per other cell,
    or per cell loaded, change 1.25-fold: a 20% fall or a 25% rise, with the
    direction beside each BMD. It is a descriptive potency: the ratio falls when the
    cell type's cells are lost and also when the other cell types expand, and it
    depends on which cell types the data hold, since every other cell type counts
    towards the denominator. NTP caps an in vitro study's top concentration at a 20%
    loss of viability (NTP 2018), a cap and not a benchmark response for abundance.
    The dose of a 50% loss of recovery is the BMD of
    ``BenchmarkResponse.absolute(1.0)``, a halving; the EC50 of the table
    ``"ec50s"`` lies midway between the Hill curve's plateaus in log2 units, which is
    not that dose. The bounds hold the true BMD less often than they claim: on
    simulated series where a dominant cell type's ratio falls along a Hill curve, the
    best model's BMDL of a 20% fall held it in 83% to 87% of series at 2 to 4
    replicates when the replicates varied as little as the hepatocytes of TCDD-dosed
    mouse livers, and in 22% to 69% when they varied three times as much, where
    curves averaged over the models (``averaging="akaike"``) held it in 47% to 77%;
    read a composition BMD as an order of magnitude.

    Exponential models need every dose-group mean above 0, so they are declined for a
    cell type whose mean log2 ratio is at or below 0 at any dose, which includes a
    dominant cell type that falls below half of the cells, and for recovery wherever a
    dose group recovers fewer cells than were loaded; the column ``not_fitted_reason``
    of the table ``"curves"`` gives the reason. Their fits change with a shift of the
    values, so they depend on the unit of ``cells_loaded``, which counts cells. The
    tests, and the curves of the linear, polynomial 2, power and Hill models, do not
    depend on the cells loaded when every sample is loaded alike: the cells loaded
    then move only the curves' level.

    Samples and cell types: the design's samples are matched to those of the data by
    ``sample_id`` and must all be among them. For composition, a sample without cells
    has no composition and is left out, and a cell type without cells in the samples
    used is left out; at least two cell types must remain. For recovery, a sample
    without cells is kept, a complete loss being data, at log2(1/2 / L_j), where the
    benchmark dose depends on the half cell added; a cell type without cells in any
    sample is left out. To test the composition of some cell types, such as one
    lineage, select them first (``Cube.select(groups=...)``), which changes every
    other cell type's values.

    dose_response's ``rules``, ``flags`` and ``selection`` are not taken: they apply
    guidance written for the curves of genes, and a composition BMD is a descriptive
    potency. Nor are ``analysis``, which reads counts, or ``groups``, ``min_cells``
    and ``min_counts``, which choose a cube's cell types: select those first with
    ``Cube.select(groups=...)``.

    Args:
        data: The number of cells of every sample in every cell type, as whole
            numbers: a :class:`~cytepool.Cube` that records them (``n_cells``), such
            as :func:`~cytepool.from_cells` builds, or a table with one row per
            sample, a text column ``sample_id`` and one column of cell numbers per
            cell type, as :func:`~cytepool.propeller` takes it.
        design: A :class:`~cytepool.Design` of the terms other than dose, such as
            ``Design(cube.samples, "~ 1")`` or ``"~ sex"``, whose sample table has a
            ``sample_id`` column with sample ids of the data and the dose column.
            Random effects are refused: the fit has fixed effects only, as in
            ``propeller``. With other terms, curves need ``variance="weighted"`` or
            ``"moderated"``, which fit the dose-group means adjusted for them.
        dose: The :class:`~cytepool.DoseAxis` of the series.
        cells_loaded: None (default) to test composition; or the name of a numeric
            column of the design's samples holding the number of cells loaded into
            each sample, in cells, such as the cells seeded into its well or loaded
            onto its channel, finite and above 0, to test recovery. A sample may
            recover more cells than were loaded, when they divide during the assay.
        tests: The tests, as in :func:`~cytepool.dose_response`; None (default) for
            the spline, nonlinearity, linear trend and dose-group tests the design
            supports.
        direction: ``"up"`` or ``"down"`` for one-sided tests of the tests with a
            sign, as in dose_response; None (default) for two-sided tests.
        spline_df: The spline's columns, as in dose_response; None (default) for 2
            with 4 doses or more on the axis, 1 otherwise.
        candidates: The candidate shapes of ``"mcp"``, as in dose_response; None
            (default) spreads the default shapes over the design's doses.
        gate: The gate's ``"test"`` and ``"fdr"``, as in dose_response; None
            (default) for the spline test at 5% FDR across the cell types. A fold
            change is refused: read the size of a change from benchmark doses.
        models: A set of dose-response models, as in dose_response, such as
            ``"epa"``; None (default) for no curves.
        variance: ``"constant"`` (default), ``"weighted"`` or ``"moderated"``, as in
            dose_response.
        bmr: The benchmark response, a :class:`~cytepool.BenchmarkResponse` or a
            list of them, as in dose_response; None (default) for none. Needs
            ``models``.
        averaging: None (default), or ``"akaike"`` for curves averaged over the
            set's models, as in dose_response.
        n_resamples: The resamples of the bootstrap of curves, as in dose_response;
            None (default) for 1,000.
        robust: Whether the moderation's prior is estimated robustly, True by
            default, as ``propeller`` and limma's ``eBayes(robust = TRUE)`` do.
        trend: Whether the prior variance follows the mean value of the cell types,
            as limma's ``eBayes(trend = TRUE)``; False by default, as in
            ``propeller``.
        batch: A column of the design's samples naming each sample's processing
            batch, which the design check reads, as in dose_response.
        rng: A numpy random generator, an integer seed, or None, for the multiple
            contrast tests and the bootstrap of curves, as in dose_response.
        n_threads: The most threads for the multiple contrast tests and the curves;
            None for numba's default.

    Returns:
        A :class:`~cytepool.DoseResponseResult` of one group, ``"composition"``, or
        ``"recovery"`` with ``cells_loaded``, whose tables have one row per cell type
        tested, named in the column ``cell_type``, with the columns dose_response
        gives scores: ``estimate``, the change from the vehicle in log2 units, and
        ``average``, the mean value over the samples fitted. The cell types are rows
        of that group, so pass them as ``genes`` to
        :meth:`~cytepool.DoseResponseResult.curve` and
        :func:`~cytepool.plotting.plot_dose_response`; the summary's
        ``n_genes_passing_gate`` counts the cell types that pass the gate, and the
        table of :meth:`~cytepool.DoseResponseResult.target_doses` names them in
        ``feature_id``. Benjamini-Hochberg adjusts each test over the cell types, so
        the tables have no ``adjusted_p_value_across_groups``.
        ``provenance["scores"]`` records the values: ``type`` (``"composition"`` or
        ``"recovery"``), ``method`` (``"composition_dose_response"``), ``settings``
        (``cells_added``, the half cell added to every count; ``cells_loaded``; and
        ``input``, ``"cube"`` or ``"table"``), ``names``, the cell types tested, and
        ``left_out``, those without cells, with the reason, which the printout lists
        too; ``provenance["cube"]`` identifies the cube, or the table as the cube
        without features that holds it.

    Raises:
        TypeError: If ``data`` is not a cube with cell numbers or a table of them, a
            column of cell numbers does not hold integers, ``design`` is not a
            Design, ``cells_loaded`` is not a column name or names a column that
            does not hold numbers, ``robust`` or ``trend`` is not True or False, or as
            dose_response raises for its options.
        ValueError: If the cube records no cell numbers, the table is not one of
            cell numbers, the design has random effects or names samples the data do
            not have, ``cells_loaded`` names no column of the design's samples or a
            value that is not finite and above 0, fewer than two cell types have
            cells for composition or none for recovery, a sample has 2**53 cells or
            more, the gate has a fold change, or as dose_response raises.
    """
    checked_flag(robust, "robust")
    checked_flag(trend, "trend")
    if isinstance(gate, Mapping) and gate.get("fold_change") is not None:
        raise ValueError(
            "a gate with a fold change runs TREAT on the fit of a cube's cell type, "
            "which dose_response computes for genes, not for the cell types of a "
            "composition; gate on a test without a fold change, and read the size of "
            "each cell type's change from its benchmark doses, with models and bmr"
        )
    scores = _cell_type_values(data, design, cells_loaded)
    return dose_response(
        # dose_response takes these values through its path for scores, whose type is
        # private and so left out of its public annotation.
        scores,  # type: ignore[arg-type]
        design,
        dose=dose,
        tests=tests,
        direction=direction,
        spline_df=spline_df,
        candidates=candidates,
        gate=gate,
        models=models,
        variance=variance,
        bmr=bmr,
        averaging=averaging,
        n_resamples=n_resamples,
        batch=batch,
        rng=rng,
        robust=robust,
        trend=trend,
        n_threads=n_threads,
    )


def _cell_type_values(data: Any, design: Any, cells_loaded: Any) -> SampleScores:
    """The values that composition_dose_response tests: each cell type's log2 cells
    per other cell of each design sample, or with ``cells_loaded`` per cell loaded,
    samples in the data's order x cell types tested, with their record.

    Raises:
        TypeError, ValueError: As composition_dose_response documents for ``data``,
            ``design`` and ``cells_loaded``.
    """
    cube, given = cell_number_cube(
        data, f"{_CALLER} tests each sample's cells in each cell type"
    )
    if not isinstance(design, Design):
        raise TypeError(
            "design must be a Design of the terms other than dose, such as "
            f"Design(cube.samples, '~ 1'), got {type(design).__name__}"
        )
    refuse_random_effects(design, _CALLER)
    cells, cube_rows, design_rows = design_cells(cube, given, design)
    totals = exact_totals(cells, f"{_CALLER} needs exact cell numbers")
    if cells_loaded is None:
        kind, reason = COMPOSITION, "no cells in the samples used"
        used, tested = with_cells(
            cells,
            totals,
            "cell type",
            "composition compares a cell type's cells with those of the others; test "
            "the cells recovered per cell loaded with cells_loaded=",
        )
        # A sample without cells has no composition: NaN, which the fit leaves out.
        values = np.full((cells.shape[0], int(np.count_nonzero(tested))), np.nan)
        values[used] = np.log2(
            ratio_to_others(cells[np.ix_(used, tested)], totals[used])
        )
    else:
        kind, reason = RECOVERY, "no cells in any sample"
        loaded = _cells_loaded(design, cells_loaded, design_rows)
        tested = cells.sum(axis=0) > 0
        if not tested.any():
            raise ValueError(
                "no cell type of the data has cells in the samples of the design, so "
                "no recovery can be tested"
            )
        values = np.log2((cells[:, tested] + OFFSET) / loaded[:, np.newaxis])
    cell_types = cube.groups["group_id"].tolist()
    names = [name for name, kept in zip(cell_types, tested, strict=True) if kept]
    record = {
        "type": kind,
        "method": _CALLER,
        "settings": {
            "cells_added": OFFSET,
            "cells_loaded": cells_loaded,
            "input": given,
        },
        "names": names,
        "left_out": {
            name: reason
            for name, kept in zip(cell_types, tested, strict=True)
            if not kept
        },
    }
    return SampleScores(
        values,
        cube.samples[SAMPLE_ID][cube_rows].tolist(),
        text_column(names),
        kind,
        record,
        cube_record(cube),
    )


def _cells_loaded(design: Design, column: Any, rows: np.ndarray) -> FloatArray:
    """The cells loaded into each of the design's samples at ``rows``, checked."""
    values = checked_sample_column(design.samples, column, "cells_loaded")
    if values.dtype.kind not in "iuf":
        raise TypeError(
            f"cells_loaded names {column!r}, which must hold numbers of cells, and "
            f"holds values of dtype {values.dtype}"
        )
    loaded: FloatArray = np.asarray(values, dtype=np.float64)[rows]
    bad = np.flatnonzero(~(np.isfinite(loaded) & (loaded > 0.0)))
    if bad.size:
        sample = design.samples[SAMPLE_ID][rows[bad[0]]]
        raise ValueError(
            f"cells_loaded ({column!r}) is {loaded[bad[0]]:g} for sample {sample!r}; "
            "the cells loaded into a sample must be finite and above 0"
        )
    return loaded


def cell_loss_flags(
    result: DoseResponseResult,
    group: str | None = None,
    *,
    abundance: DoseResponseResult,
) -> Table:
    """Flag the benchmark doses of a cell type's genes that lie where the cell type
    is lost.

    A curve at high doses describes the cells that survived, so a gene's benchmark
    dose (BMD) in a range where the cell type's abundance falls can measure the cells'
    dying rather than a response of the cells: in vitro, chemicals positive in two
    viability assays activated a median of 12% of 815 assay endpoints against 1.3%
    for the others (Judson et al. 2016). The loss range of a cell type starts at the
    BMDL, the lower bound, of its abundance's BMD in a
    :func:`~cytepool.composition_dose_response` result, of its composition or, with
    ``cells_loaded``, of its recovery, where the cell type passes that result's gate
    and its BMD is a fall; a gene's BMD at or above it lies in the loss range, a dose
    at which the data cannot rule out that the cell type has lost cells. The gate
    keeps out the falls that the tests do not find: curves are fitted to every cell
    type, and on simulated series where no cell type changed, the best model's curve
    fell with a BMDL for 13 of 30 cell types, none of which passed the gate. That BMDL
    holds the true BMD less often than it claims, so a range can start late: read it
    from curves averaged over the models (``averaging="akaike"``), whose bounds hold
    it more often where replicates vary much.
    https://docs.nygen.io/CytePool/statistics/potency#cell-loss-flags explains how to
    read the flags.

    Args:
        result: A :class:`~cytepool.DoseResponseResult` with benchmark doses, of a
            cube's genes or of a cell type's pathway scores or activities.
        group: A cell type of ``result``; it may be left out when the result checked
            one.
        abundance: The :func:`~cytepool.composition_dose_response` result of the same
            samples, of the composition or, with ``cells_loaded``, of the recovery,
            with benchmark doses at one BMR, such as
            ``BenchmarkResponse.absolute(numpy.log2(1.25))``, and their bounds, on a
            dose axis of the same unit and metric, among whose cell types is
            ``group``.

    Returns:
        The table ``"benchmark_doses"`` of ``group`` in ``result``, with two columns
        more: ``loss_bmdl``, the BMDL of the cell type's abundance at the BMR of
        ``abundance`` where the cell type passes the gate of ``abundance`` and its BMD
        is a fall (direction ``"down"``), NaN where it does not pass that gate, rises,
        does not reach the BMR or has no bound; and ``in_loss_range``, whether the
        row's BMD is at or above ``loss_bmdl``, False where either is NaN.

    Raises:
        TypeError: If ``result`` or ``abundance`` is not a DoseResponseResult, or
            ``group`` is not a string.
        ValueError: If ``result`` tests the composition or recovery of cell types,
            ``abundance`` does not or has no benchmark doses, more than one BMR or
            no bounds, the two dose axes differ in unit or metric, a sample of
            ``group`` in ``result`` is not a sample of ``abundance`` at the same
            dose, or ``group`` is left out and ``result`` checked several cell
            types.
        KeyError: If ``group`` was not checked in ``result`` or has no benchmark
            doses there, the gate did not run in ``abundance``, or ``group`` is not
            among the cell types ``abundance`` tested; the message lists them.
    """
    for name, value in (("result", result), ("abundance", abundance)):
        if not isinstance(value, DoseResponseResult):
            raise TypeError(
                f"{name} must be a DoseResponseResult, got {type(value).__name__}"
            )
    kind = value_kind(result.provenance["scores"])
    if kind is not None and kind.rows_are_cell_types:
        raise ValueError(
            f"result tests {kind.description}; pass the result of a cube's genes, or "
            "of a cell type's scores, whose benchmark doses to flag, as result, and "
            "the composition or recovery as abundance"
        )
    if not tests_cell_types(abundance.provenance["scores"]):
        raise ValueError(
            "abundance must be a result of composition_dose_response, whose "
            "benchmark doses mark where each cell type's abundance falls"
        )
    found = abundance.settings["bmr"]
    if found is None:
        raise ValueError(
            "abundance has no benchmark doses: run composition_dose_response with "
            "models and bmr, such as models='epa', "
            "bmr=BenchmarkResponse.absolute(numpy.log2(1.25))"
        )
    labels = [BenchmarkResponse(**item).label for item in found]
    if len(labels) > 1:
        raise ValueError(
            f"abundance has benchmark doses at {len(labels)} BMRs, {quoted(labels)}, "
            "and the loss range reads one; run composition_dose_response with the "
            "BMR that defines the loss"
        )
    if not abundance.benchmark_doses().bounds:
        raise ValueError(
            "abundance's benchmark doses have no bounds, since its design supports "
            "only description, and the loss range starts at a BMDL; give each dose "
            "group replicates"
        )
    for part in ("unit", "metric"):
        mine, theirs = getattr(result.dose, part), getattr(abundance.dose, part)
        if mine != theirs:
            raise ValueError(
                f"the dose axes differ in {part}: {mine!r} in result and {theirs!r} "
                "in abundance; benchmark doses compare on the same axis"
            )
    table = result.table(group, BENCHMARK_DOSES)
    name = result.groups[0] if group is None else group
    _check_same_samples(result, name, abundance)
    # The gate's call of every cell type tested, those fitted as missing included.
    gate = abundance.table(name=GATE)
    passes = dict(
        zip(
            gate["cell_type"].tolist(),
            np.asarray(gate["passes_gate"], dtype=bool).tolist(),
            strict=True,
        )
    )
    if name not in passes:
        raise KeyError(
            f"{name!r} is not among the cell types of abundance, "
            f"{quoted(list(passes))}{close_matches(name, list(passes))}"
        )
    loss_bmdl = np.nan
    if passes[name]:
        rows = abundance.table(name=BENCHMARK_DOSES)
        row = rows.filter((rows["cell_type"] == name) & (rows["bmr"] == labels[0]))
        bmdl = float(row["bmdl"][0])
        if row["direction"][0] == DOWN and np.isfinite(bmdl):
            loss_bmdl = bmdl
    bmd = np.asarray(table["bmd"], dtype=np.float64)
    return table.with_columns(
        {
            "loss_bmdl": np.full(len(table), loss_bmdl),
            "in_loss_range": bmd >= loss_bmdl,
        }
    )


def _check_same_samples(
    result: DoseResponseResult, group: str, abundance: DoseResponseResult
) -> None:
    """Refuse an abundance of other samples than those of the cell type's genes, or
    of the same samples at other doses."""
    samples = result.design_report.samples.filter(group_id=group)
    used = np.asarray(samples["used"], dtype=bool)
    theirs = abundance.design_report.samples
    dose_of = dict(
        zip(theirs["sample_id"].tolist(), theirs["dose"].tolist(), strict=True)
    )
    for sample, dose in zip(
        samples["sample_id"][used].tolist(),
        samples["dose"][used].tolist(),
        strict=True,
    ):
        if sample not in dose_of:
            raise ValueError(
                f"sample {sample!r} of {group!r} in result is not a sample of "
                "abundance; flag a cell type's genes with the composition of the "
                "same samples"
            )
        if dose_of[sample] != dose:
            raise ValueError(
                f"sample {sample!r} has dose {dose:g} in result and "
                f"{dose_of[sample]:g} in abundance; flag a cell type's genes with "
                "the composition of the same samples and doses"
            )
