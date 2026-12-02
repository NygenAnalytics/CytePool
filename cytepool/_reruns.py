"""Analyses run again from what their results record, as permutation tests run them.

A result of :func:`~cytepool.limma_voom`, :func:`~cytepool.limma_trend` or
:func:`~cytepool.dream_voom` records the settings its analysis checked. A permutation
test runs the analysis again on permuted labels with the options read back from that
record, so that each run is the analysis of the result. A result of
:func:`~cytepool.dose_response` runs again on other doses or samples the same way.
"""

import inspect
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

import numpy as np

from .benchmark_responses import BenchmarkResponse
from .design import Design
from .dose_responses import (
    ANALYSES,
    DOSE_GROUPS,
    EACH_DOSE,
    MCP,
    SET_BY_DOSE_RESPONSE,
    SPLINE,
    DoseResponseResult,
    dose_response,
)
from .table import Table


def recorded_options(
    analysis: Callable[..., Any],
    settings: Mapping[str, Any],
    *,
    set_by_caller: Collection[str] = (),
) -> dict[str, Any]:
    """The keyword-only options of an analysis, read back from the settings that its
    result records, as the analysis takes them.

    An expression filter turned off is recorded as None and given back as False. The
    options in ``set_by_caller``, such as the groups or the contrasts of the run, are
    left out, for the caller to give.
    """
    parameters = inspect.signature(analysis).parameters
    options = {
        name: settings[name]
        for name, parameter in parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
        and name not in set_by_caller
        and name in settings
    }
    if options.get("expression_filter", True) is None:
        options["expression_filter"] = False  # recorded as None when it was off
    return options


def recorded_arguments(result: DoseResponseResult) -> dict[str, Any]:
    """Every keyword argument that runs :func:`~cytepool.dose_response` again as the
    result ran it, as JSON values, the same cube and design given: the dose axis, the
    candidate shapes and the BMRs as their ``to_dict()`` give them, the analysis by
    name, the recorded seed as ``rng`` and the analysis's options as it recorded them.
    The candidate shapes are those the MCP step used, given or spread, and the gate is
    the one chosen, so that both come back the same.
    """
    settings = result.settings
    arguments = {name: settings[name] for name in _SETTINGS}
    arguments["rng"] = settings["seed"]
    return arguments | _analysis_options(result)


def dose_response_arguments(
    result: DoseResponseResult, *, potency: bool
) -> dict[str, Any]:
    """The keyword arguments that run :func:`~cytepool.dose_response` again as the
    result ran it, but for the cube, design, dose axis, groups, batch and seed: the
    gate's test alone, the gate and the analysis's options; with ``potency``, also
    the curves, benchmark responses, averaging and resamples, or the rule set. A run
    of averaged curves bootstraps the genes its gate passes again.

    A fold change reads each dose's fit, which the dose-group test holds, so a gate of
    each dose runs that test.
    """
    settings, gate = result.settings, result.gate
    test = gate["test"]
    arguments: dict[str, Any] = {
        "tests": [DOSE_GROUPS if test == EACH_DOSE else test],
        "direction": settings["direction"],
        "spline_df": settings["spline_df"],
        "candidates": result.candidates if test == MCP else None,
        "gate": gate,
        "analysis": ANALYSES[result.method],
        "min_cells": settings["min_cells"],
        "min_counts": settings["min_counts"],
        **_analysis_options(result),
    }
    if potency and settings["rules"] is not None:
        arguments["rules"] = settings["rules"]
    elif potency:
        arguments |= {
            "models": settings["models"],
            "variance": settings["variance"],
            "bmr": [BenchmarkResponse(**bmr) for bmr in settings["bmr"]],
            "flags": settings["flags"],
            "selection": settings["selection"],
            "averaging": settings["averaging"],
            "n_resamples": settings["n_resamples"],
        }
    return arguments


def _analysis_options(result: DoseResponseResult) -> dict[str, Any]:
    """The analysis's options as the result recorded them; none for scores, whose
    fit takes no analysis."""
    analysis = ANALYSES.get(result.method)
    if analysis is None:
        return {}
    return recorded_options(
        analysis,
        result.provenance["analysis_settings"] or {},
        set_by_caller=SET_BY_DOSE_RESPONSE,
    )


# The arguments of dose_response that its settings record, apart from the options of
# the analysis.
_SETTINGS = (
    "dose",
    "by",
    "shared_vehicle",
    "tests",
    "direction",
    "spline_df",
    "candidates",
    "gate",
    "models",
    "variance",
    "bmr",
    "flags",
    "selection",
    "averaging",
    "n_resamples",
    "rules",
    "analysis",
    "batch",
    "groups",
    "min_cells",
    "min_counts",
)


def design_of(design: Design, samples: Table) -> Design:
    """A design of other samples, or of other values of its samples, with the
    design's formula, random effects and levels."""
    return Design(
        samples,
        design.formula,
        random=[str(effect) for effect in design.random] or None,
        levels={name: list(values) for name, values in design.levels.items()},
    )


def run_on_samples(
    result: DoseResponseResult, rows: Sequence[int], groups: Sequence[str]
) -> DoseResponseResult:
    """:func:`~cytepool.dose_response` on some rows of the result's design, in the
    cell types given, with every setting of the result: its axis, seed and batch, its
    gate, and its curves and benchmark responses or its rule set."""
    # A result keeps both or neither, and points_of_departure refuses neither.
    design, cube = result.design, result.cube
    assert design is not None and cube is not None
    return dose_response(
        cube,
        design_of(design, design.samples.take(np.asarray(rows, dtype=np.int64))),
        dose=result.dose,
        groups=list(groups),
        rng=result.settings["seed"],
        batch=result.settings["batch"],
        **dose_response_arguments(result, potency=True),
    )


def dose_shortfall(result: DoseResponseResult, rows: Sequence[int]) -> str:
    """Which setting of the result the doses of some rows of its design cannot hold,
    as a clause for the caller to place, or '': a recorded ``spline_df``, which needs
    one dose on the axis more than its columns; the gate's spline test, which needs
    two doses on the axis; and the MCP step as the gate's test, which needs two
    treated doses. dose_response refuses a design short of them."""
    assert result.design is not None
    values = np.asarray(result.design.samples[result.dose.column], dtype=np.float64)
    kept = values[np.asarray(rows, dtype=np.int64)]
    # The doses on the axis, without the vehicle when it is a group of its own.
    positions = result.dose.positions(kept)
    on_axis = int(np.unique(positions[~np.isnan(positions)]).size)
    treated = int(np.unique(kept[kept > 0.0]).size)
    spline_df = result.settings["spline_df"]
    test = result.gate["test"]
    needs: list[tuple[str, int, str, int]] = []
    if spline_df is not None:
        setting = f"the analysis's spline_df of {spline_df}"
        needs.append((setting, spline_df + 1, "doses on the axis", on_axis))
    if test == SPLINE:
        needs.append(("the gate's test 'spline'", 2, "doses on the axis", on_axis))
    if test == MCP:
        needs.append(("the gate's test 'mcp'", 2, "treated doses", treated))
    for setting, needed, kind, left in needs:
        if left < needed:
            return (
                f"{setting} needs {needed} {kind}, and {left} "
                f"remain{'s' if left == 1 else ''}"
            )
    return ""
