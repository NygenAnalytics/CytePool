"""Dose response per cell type on published livers of TCDD-dosed mice, from a fixture.

``tests/data/tcdd_liver_dose_response/`` holds pseudobulk counts of GEO series
GSE184506 (Nault et al. 2022, 2023): the liver nuclei of 24 male mice gavaged with
sesame oil or TCDD at 0.01 to 30 ug/kg, 2 or 3 per dose, in the authors' 11 cell
types. ``profiles.npz`` has the counts and detecting nuclei of the six AhR targets the
paper names and of 300 genes that the central hepatocytes tested in the full analysis,
in every mouse and cell type, with the nuclei behind each profile; ``limma.json`` the
results of limma 3.62.1 and edgeR 4.4.0 on exactly these counts (R's knots, voom and
each gene's lm.wfit with voom's weights); ``speckle.json`` speckle 1.6.0's slopes of
the cell types' shares on log10(dose + offset). ``validation/tcdd_liver_dose_response.py``
writes them.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from cytepool import Cube, Design, DoseAxis, check_dose_design, dose_response, propeller

DATA = Path(__file__).parent / "data" / "tcdd_liver_dose_response"
AXIS = DoseAxis("dose", unit="ug/kg", metric="administered")
EXACT, CLOSE = 1e-10, 1e-6
HEPATOCYTES = ["Portal Hepatocytes", "Central Hepatocytes"]


def fixture_cube() -> Cube:
    with np.load(DATA / "profiles.npz") as data:
        arrays = {key: data[key] for key in data.files}
    tables = {
        axis: {
            key.removeprefix(f"{axis} "): values
            for key, values in arrays.items()
            if key.startswith(f"{axis} ")
        }
        for axis in ("sample", "group", "feature")
    }
    return Cube(
        {"counts": arrays["counts"], "detected": arrays["detected"]},
        samples=tables["sample"],
        groups=tables["group"],
        features=tables["feature"],
        n_cells=arrays["n_cells"],
    )


def reference(name: str) -> dict:
    return json.loads((DATA / name).read_text())


def scaled(ours: object, theirs: object) -> float:
    a, b = (
        np.atleast_1d(np.asarray(ours, float)),
        np.atleast_1d(np.asarray(theirs, float)),
    )
    assert a.shape == b.shape
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1.0)))


def p_scaled(ours: object, theirs: object) -> float:
    a, b = (
        np.atleast_1d(np.asarray(ours, float)),
        np.atleast_1d(np.asarray(theirs, float)),
    )
    assert a.shape == b.shape
    scale = np.maximum(b, 1e-300) * np.maximum(
        1.0, np.abs(np.log(np.maximum(b, 1e-300)))
    )
    return float(np.max(np.abs(a - b) / scale))


@pytest.fixture(scope="module")
def cube() -> Cube:
    return fixture_cube()


@pytest.fixture(scope="module")
def result(cube: Cube):
    return dose_response(cube, Design(cube.samples, "~ 1"), dose=AXIS)


def test_dose_tests_match_limma_on_tcdd_livers(cube: Cube, result) -> None:
    theirs = reference("limma.json")
    basis = result.settings["spline_basis"]
    knots = [basis["boundary_knots"][0], *basis["knots"], basis["boundary_knots"][1]]
    # R places the knots of the number of columns the script gives it; the default is
    # 2 columns, so 3 knots, on an axis of 4 doses or more (this one holds 8).
    assert len(theirs["knots"]) == 3
    assert scaled(knots, theirs["knots"]) <= EXACT
    sample_ids = cube.samples["sample_id"].tolist()
    features = cube.features["feature_id"]
    assert list(result.groups) == list(theirs["cell_types"])
    for k, group in enumerate(result.groups):
        expected = theirs["cell_types"][group]
        entry = result.provenance["groups"][k]
        row = result.summary["group_id"].tolist().index(group)
        used = np.atleast_1d(expected["samples"]).astype(int) - 1
        assert entry["fit"]["samples"] == [sample_ids[i] for i in used]
        assert entry["doses"] == np.atleast_1d(expected["doses"]).tolist()
        assert entry["samples"] == np.atleast_1d(expected["n"]).tolist()
        genes = features[np.atleast_1d(expected["genes"]).astype(int) - 1].tolist()
        assert result.table(group, "spline")["feature_id"].tolist() == genes
        assert result.summary["df_residual"][row] == expected["df_residual"]
        assert scaled(result.summary["df_prior"][row], expected["df_prior"]) <= EXACT
        for test, values in expected["tests"].items():
            table = result.table(group, test)
            if test == "linear_trend":
                assert scaled(table["log2_fold_change"], values["estimate"]) <= EXACT
                assert scaled(table["standard_error"], values["se"]) <= EXACT
                assert scaled(table["t"], values["t"]) <= EXACT
            else:
                assert entry["f_test_df1"][test] == values["df1"]
                assert scaled(table["f_statistic"], values["F"]) <= EXACT
                assert scaled(table["df"], values["df2"]) <= EXACT
            assert p_scaled(table["p_value"], values["p"]) <= EXACT
            assert p_scaled(table["adjusted_p_value"], values["adj"]) <= EXACT
            across = table["adjusted_p_value_across_groups"]
            assert p_scaled(across, values["p_across"]) <= EXACT


def test_the_fixture_holds_the_known_ahr_targets_with_their_response(
    cube: Cube, result
) -> None:
    # Cyp1a1, Cyp1a2 and Tiparp changed in every cell type (Nault et al. 2023); in the
    # hepatocytes of both zones they pass the gate and rise at the top dose.
    symbol_of = dict(zip(cube.features["feature_id"], cube.features["symbol"]))
    for group in HEPATOCYTES:
        gate = result.table(group, "gate")
        passing = {symbol_of[f] for f in gate.filter(gate["passes_gate"])["feature_id"]}
        each = result.table(group, "each_dose")
        top = each.filter(np.asarray(each["dose"]) == 30)
        change = {
            symbol_of[f]: x for f, x in zip(top["feature_id"], top["log2_fold_change"])
        }
        for symbol in ("Cyp1a1", "Cyp1a2", "Tiparp"):
            assert symbol in passing
            assert change[symbol] > 1


def log10_doses(cube: Cube, offset: float) -> np.ndarray:
    axis = DoseAxis(
        "dose", unit="ug/kg", metric="administered", vehicle="on_axis", offset=offset
    )
    return axis.positions(np.asarray(cube.samples["dose"], dtype=float))


def test_composition_trends_match_speckle_on_tcdd_livers(cube: Cube) -> None:
    theirs = reference("speckle.json")["fits"]
    merged = cube.regroup({"Hepatocytes": HEPATOCYTES})
    for offset in ("0.003", "0.001", "0.01"):
        samples = cube.samples.with_columns(log10_dose=log10_doses(cube, float(offset)))
        design = Design(samples, "~ log10_dose", contrasts={"slope": "log10_dose"})
        table = propeller(merged, design).table("slope")
        fit = theirs[offset]
        order = [fit["groups"].index(g) for g in table["group_id"].tolist()]
        assert scaled(table["t"], np.asarray(fit["t"])[order]) <= CLOSE
        assert p_scaled(table["p_value"], np.asarray(fit["p"])[order]) <= CLOSE
        assert (
            p_scaled(table["adjusted_p_value"], np.asarray(fit["fdr"])[order]) <= CLOSE
        )
        if offset == "0.003":
            # Nault et al. 2023: macrophages rise and hepatocytes fall with dose.
            found = dict(
                zip(
                    table["group_id"].tolist(),
                    zip(table["t"], table["adjusted_p_value"]),
                )
            )
            assert found["Macrophage"][0] > 0 and found["Macrophage"][1] < 0.05
            assert found["Hepatocytes"][0] < 0 and found["Hepatocytes"][1] < 0.05


def shortfalls(observed: str) -> dict[float, int]:
    """The doses a minimum's observed text lists as short, "1 at 0.01 ug/kg, ...", with
    their counts; none when it reads "at least 2 at each dose"."""
    if observed.startswith("at least"):
        return {}
    found = {}
    for item in observed.split(", "):
        count, rest = item.split(" at ")
        found[float(rest.split()[0])] = int(count)
    return found


def passing_mice(cube: Cube) -> dict[str, dict[float, int]]:
    """The mice of 10 nuclei or more at each dose, per cell type, counted here."""
    doses = np.asarray(cube.samples["dose"], dtype=float)
    return {
        group: {
            float(d): int(np.sum((doses == d) & (cube.n_cells[:, k] >= 10)))
            for d in np.unique(doses)
        }
        for k, group in enumerate(cube.groups["group_id"].tolist())
    }


def test_etap_minimums_of_the_tcdd_design(cube: Cube) -> None:
    report = check_dose_design(
        cube, Design(cube.samples, "~ 1"), dose=AXIS, rules="etap_2024", sex="sex"
    )
    table = report.minimums
    rows = list(
        zip(table["group_id"], table["minimum"], table["met"], table["observed"])
    )
    # GEO's doses: 8 of them, half a log10 apart, the lowest 0.48 log10 below the next
    # where ETAP asks for a full log10; one sex; 2 or 3 mice per dose where ETAP asks
    # for 4 of each sex.
    study = {minimum: met for group, minimum, met, _ in rows if group is None}
    assert study == {
        "dose_levels": True,
        "dose_spacing": False,
        "sexes": False,
        "animals_per_sex_and_dose": False,
    }
    mice = passing_mice(cube)
    for group, counts in mice.items():
        short = {d: n for d, n in counts.items() if d > 0 and n < 2}
        found = {m: (met, observed) for g, m, met, observed in rows if g == group}
        met, observed = found["passing_samples_per_dose"]
        assert met == (not short)
        # Every short dose, and no other, with its count.
        assert shortfalls(observed) == short
        assert found["passing_vehicle_samples"][0] == (counts[0.0] >= 3)
    # Neutrophils keep one mouse at 0.01 ug/kg and portal fibroblasts one at 1 ug/kg.
    assert mice["Neutrophils"][0.01] == 1 and mice["Portal Fibroblasts"][1.0] == 1


def test_etap_record_states_the_tcdd_departures(cube: Cube) -> None:
    stated = {"species": "mouse", "sex": "male", "exposure": "every 4 days for 28 days"}
    etap = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        rules="etap_2024",
        groups=["Central Hepatocytes", "Neutrophils"],
        rng=1,
    )
    for group, own in (
        ("Central Hepatocytes", set()),
        ("Neutrophils", {"passing_samples_per_dose"}),
    ):
        section = etap.record(group, study_conditions=stated)["rule_set"]
        named = {d.split(" (Sec.")[0] for d in section["departures"] if " (Sec." in d}
        # One data set of one sex, so the sexes are not a departure of the record.
        assert named == {"dose_spacing", "animals_per_sex_and_dose"} | own
        conditions = {c["condition"]: c for c in section["study_conditions"]}
        assert conditions["species"]["stated"] == "mouse"
        assert conditions["species"]["etap"] == "rat"
        assert conditions["sex"]["stated"] == "male"
        assert "male and female" in conditions["sex"]["etap"]
        assert conditions["exposure"]["stated"] == stated["exposure"]
        assert "five days" in conditions["exposure"]["etap"]
        assert conditions["age"]["stated"] == "not stated"
