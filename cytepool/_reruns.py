"""Analyses run again from what their results record, as permutation tests run them.

A result of :func:`~cytepool.limma_voom`, :func:`~cytepool.limma_trend` or
:func:`~cytepool.dream_voom` records the settings its analysis checked. A permutation
test runs the analysis again on permuted labels with the options read back from that
record, so that each run is the analysis of the result. A result of
:func:`~cytepool.dose_response` runs again on other doses or samples the same way.
"""

import inspect
from collections.abc import Callable, Collection, Mapping
from typing import Any

from .benchmark_responses import BenchmarkResponse
from .design import Design
from .dose_responses import (
    ANALYSES,
    DOSE_GROUPS,
    EACH_DOSE,
    MCP,
    SET_BY_DOSE_RESPONSE,
    DoseResponseResult,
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
    analysis = ANALYSES.get(result.method)
    if analysis is not None:
        arguments |= recorded_options(
            analysis,
            result.provenance["analysis_settings"] or {},
            set_by_caller=SET_BY_DOSE_RESPONSE,
        )
    return arguments


def dose_response_arguments(
    result: DoseResponseResult, *, potency: bool
) -> dict[str, Any]:
    """The keyword arguments that run :func:`~cytepool.dose_response` again as the
    result ran it, but for the cube, design, dose axis, groups, batch and seed: the
    gate's test alone, the gate and the analysis's options; with ``potency``, also
    the curves and benchmark responses, or the rule set.

    A fold change reads each dose's fit, which the dose-group test holds, so a gate of
    each dose runs that test.
    """
    recorded = recorded_arguments(result)
    test = recorded["gate"]["test"]
    shared = ("direction", "spline_df", "gate", "min_cells", "min_counts")
    options = {
        name: value
        for name, value in recorded.items()
        if name not in (*_SETTINGS, "rng")
    }
    arguments: dict[str, Any] = {
        "tests": [DOSE_GROUPS if test == EACH_DOSE else test],
        "candidates": result.candidates if test == MCP else None,
        "analysis": ANALYSES[result.method],
        **{name: recorded[name] for name in shared},
        **options,
    }
    if potency and recorded["rules"] is not None:
        arguments["rules"] = recorded["rules"]
    elif potency:
        arguments |= {
            "models": recorded["models"],
            "variance": recorded["variance"],
            "bmr": [BenchmarkResponse(**bmr) for bmr in recorded["bmr"]],
            "flags": recorded["flags"],
            "selection": recorded["selection"],
        }
    return arguments


# The arguments of dose_response that its settings record, apart from the options of
# the analysis.
_SETTINGS = (
    "dose",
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
