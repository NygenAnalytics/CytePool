"""The dose-response records of a run, their files and the methods paragraph.

The record's items are checked against the numbers and titles of OECD's module 4.3,
extracted from the framework's PDF (``tests/data/dose_response_records``); R-ODAF's
rules against values worked by hand and against R's coding of Verheijen et al. (2022)
saved by ``validation/dose_response_records.py``; the values against the simulated
series that fixes them; the files against hashlib, the csv module and the result's
own tables; reruns against the run they repeat.
"""

import csv
import hashlib
import json
import math
import pickle
import re
from pathlib import Path

import numpy as np
import pytest

import cytepool
from cytepool import (
    BenchmarkResponse,
    Cube,
    Design,
    DoseAxis,
    GeneSets,
    dose_response,
    permutation_check,
    points_of_departure,
    simulate_dose_series,
    write_dose_response_records,
)
from cytepool import _dose_response_records as filters
from cytepool._dose_response_records import (
    NOT_FOR_DOWNLOAD,
    OECD_ITEMS,
    STUDY_CONDITIONS,
    library_link,
)
from cytepool.io._writes import portable_names
from cytepool.stats._dose_curve_models import SETS, DoseScale, bound_texts, bounds

DATA = Path(__file__).parent / "data" / "dose_response_records"
BIBLIOGRAPHY = Path(__file__).parents[1] / "docs" / "source" / "references.bib"
DOSES = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
AXIS = DoseAxis("dose", unit="ug/kg", metric="administered")
CURVE_ITEMS = [n for n in OECD_ITEMS if n.startswith("4.3.5.")]
SET_ITEMS = [n for n in OECD_ITEMS if n.startswith("4.3.6.")]


def _series(seed: int = 11, **options: object) -> Cube:
    """The vehicle and 8 doses in 3 replicates; cell types of 300, 60 and 6 cells
    per profile; 60 genes, 40% of them responsive."""
    settings: dict = {"responsive": 0.4, "max_log2_changes": (1.0, 2.0, 3.0)} | options
    cube, _ = simulate_dose_series(
        DOSES,
        replicates=3,
        cell_types=["hep", "endo", "rare"],
        cells=[300.0, 60.0, 6.0],
        n_genes=60,
        rng=seed,
        **settings,
    )
    return cube


@pytest.fixture(scope="module")
def cube() -> Cube:
    return _series()


@pytest.fixture(scope="module")
def runs(cube: Cube) -> dict:
    """One run of each kind, shared by the tests of this module."""
    design = Design(cube.samples, "~ 1")
    ids = cube.features["feature_id"].tolist()
    sets = GeneSets({f"set_{i}": ids[i * 3 : i * 3 + 9] for i in range(18)})
    plain = dose_response(cube, design, dose=AXIS)
    curves = dose_response(
        cube,
        design,
        dose=AXIS,
        tests=["spline", "williams"],
        models="epa",
        bmr=BenchmarkResponse.sd(1.349),
        flags=["etap_2024"],
        rng=1,
    )
    etap = dose_response(cube, design, dose=AXIS, rules="etap_2024", rng=2)
    ntp = dose_response(cube, design, dose=AXIS, rules="ntp_2018", rng=3)
    found = {
        "plain": plain,
        "curves": curves,
        "etap": etap,
        "ntp": ntp,
        "etap_points": points_of_departure(
            etap, gene_sets=sets, n_random_collections=20, study_rule="lowest", rng=4
        ),
        "curves_check": permutation_check(
            curves, n_permutations=4, groups="hep", rng=5
        ),
    }
    found["etap_points_check"] = permutation_check(
        found["etap_points"], n_permutations=2, groups="hep", rng=6
    )
    return found


def _items(record: dict) -> dict:
    return record["oecd_2023"]["items"]


def _not_applicable(record: dict) -> set[str]:
    return {n for n, item in _items(record).items() if item["report"] == "NA"}


# The items of OECD's module 4.3.


def test_the_items_are_those_of_module_4_3() -> None:
    extracted = json.loads((DATA / "oecd_2023_items.json").read_text("utf-8"))
    assert {item["number"]: item["title"] for item in extracted["items"]} == OECD_ITEMS
    assert len([n for n in OECD_ITEMS if n.startswith("4.3.")]) == 31


def test_the_record_has_every_item_of_module_4_3(runs: dict) -> None:
    for name in ("plain", "curves", "etap", "ntp"):
        for group in runs[name].groups:
            items = _items(runs[name].record(group))
            assert list(items) == list(OECD_ITEMS)
            assert all(items[n]["item"] == title for n, title in OECD_ITEMS.items())


def test_na_only_where_a_step_did_not_run(runs: dict) -> None:
    no_tests = {"4.3.4.1", "4.3.4.2", "4.3.4.3", "4.3.4.4"}
    averaging = {"4.3.5.4"}
    assert _not_applicable(runs["plain"].record("hep")) == {*CURVE_ITEMS, *SET_ITEMS}
    assert _not_applicable(runs["curves"].record("hep")) == {*averaging, *SET_ITEMS}
    pods = runs["etap_points"]
    etap = runs["etap"].record("hep", points_of_departure=pods)
    assert _not_applicable(etap) == averaging
    # rare is refused: no test, no curve; its gene-set items follow the extras.
    refused = runs["etap"].record("rare", points_of_departure=pods)
    assert _not_applicable(refused) == {*no_tests, *CURVE_ITEMS}
    assert runs["plain"].summary["status"].tolist()[2] == "refused"
    # Each NA says why.
    for record in (etap, refused):
        for item in _items(record).values():
            if item["report"] == "NA":
                assert item["reason"]


# R-ODAF's rules on arrays, by hand.


def _one_gene(values: list[list[float]]) -> tuple[np.ndarray, np.ndarray, int]:
    column = np.array([v for group in values for v in group], dtype=float)[:, None]
    groups = np.repeat(np.arange(len(values)), [len(group) for group in values])
    return column, groups.astype(np.intp), len(values)


@pytest.mark.parametrize(
    ("cpm", "expected"),
    [
        ([1.0, 1.0, 0.99], False),  # 2 of 3 is below 75%
        ([1.0, 1.0, 1.0], True),  # exactly 1 CPM counts
        ([5.0, 5.0, 5.0, 0.0], True),  # 3 of 4 is 75%
        ([5.0, 5.0, 0.0, 0.0], False),  # 2 of 4 is 50%
        ([1.0, 0.0], False),
        ([1.0, 1.0], True),
    ],
)
def test_relevance_by_hand(cpm: list[float], expected: bool) -> None:
    column, groups, n = _one_gene([cpm])
    assert filters.relevant(column, groups, n).tolist() == [[expected]]


def test_relevance_is_read_per_group() -> None:
    column, groups, n = _one_gene([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [0.0, 3.0, 3.0]])
    assert filters.relevant(column, groups, n)[:, 0].tolist() == [False, True, False]


def test_spike_thresholds_by_hand() -> None:
    # 1.4 n^-0.66 worked by hand: 0.8860 at 2, 0.6780 at 3, 0.5607 at 4.
    for n, by_hand in ((2, 0.8860), (3, 0.6780), (4, 0.5607), (20, 0.1938)):
        assert abs(filters.spike_threshold(n) - by_hand) < 5e-5
    assert filters.spike_threshold(1) > 1


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([70.0, 20.0, 10.0], True),  # 0.70 of the total, above 0.678
        ([66.0, 24.0, 10.0], False),  # 0.66, below
        ([89.0, 11.0], True),  # 0.89, above 0.886
        ([88.0, 12.0], False),
        ([100.0], False),  # one replicate never spikes
        ([0.0, 0.0, 0.0], False),
        ([0.0, 0.0, 5.0, 0.0, 0.0], True),
    ],
)
def test_spikes_by_hand(values: list[float], expected: bool) -> None:
    column, groups, n = _one_gene([values])
    assert filters.spiked(column, groups, n).tolist() == [[expected]]


def test_a_share_equal_to_the_threshold_is_not_a_spike() -> None:
    t = filters.spike_threshold(3)
    values = np.array([t, (1 - t) / 2, (1 - t) / 2])
    assert values.max() / values.sum() == t  # the case is exact in floating point
    column, groups, n = _one_gene([values.tolist()])
    assert filters.spiked(column, groups, n).tolist() == [[False]]
    column, groups, n = _one_gene([np.nextafter(values, [2, 0, 0]).tolist()])
    assert filters.spiked(column, groups, n).tolist() == [[True]]


def test_the_spike_reads_each_group_with_its_own_replicates() -> None:
    column, groups, n = _one_gene([[70.0, 30.0], [70.0, 20.0, 10.0]])
    assert filters.spiked(column, groups, n)[:, 0].tolist() == [False, True]


@pytest.mark.parametrize(
    ("vehicle", "dose", "expected"),
    [
        # The vehicle's median is 2.5 and third quartile 3.25 (R's type 7 by hand).
        ([1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0], True),
        ([1.0, 2.0, 3.0, 4.0], [3.0, 3.25, 9.0], False),  # 3.25 is not above 3.25
        ([1.0, 2.0, 3.0, 4.0], [0.0, 0.5, 1.0], True),  # 2.5 > the dose's 0.75
        ([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 3.1], False),  # above Q1 only
        ([1.0, 2.0, 3.0, 4.0], [0.0, 3.3, 3.3], True),  # median 3.3, mean 2.2
        ([1.0, 2.0, 3.0, 4.0], [3.0, 3.5, 3.6, 4.0], True),  # 3.55; type 6 gives 3.75
        ([2.0], [3.0], True),
        ([2.0], [2.0], False),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], False),
    ],
)
def test_quartile_rule_by_hand(
    vehicle: list[float], dose: list[float], expected: bool
) -> None:
    column, groups, n = _one_gene([vehicle, dose])
    assert filters.separated(column, groups, n).tolist() == [[expected]]


def _rule(relevance: list, spikes: list, separation: list) -> int:
    code = filters.first_failed_rule(
        np.array(relevance)[:, None],
        np.array(spikes)[:, None],
        np.array(separation)[:, None],
    )
    return int(code[0])


def test_r_odaf_reads_each_dose_against_the_vehicle() -> None:
    # Spiked at dose 1, clean and apart at dose 2: meets at dose 2.
    assert _rule([True, True, True], [False, True, False], [True, True]) == 0
    # A spike in the vehicle fails every comparison.
    assert _rule([True, True, True], [True, False, False], [True, True]) == 2
    # Relevant only at dose 2, and clean and apart there.
    assert _rule([False, False, True], [False, False, False], [False, True]) == 0
    # The only dose with relevance spikes.
    assert _rule([False, True, False], [False, True, False], [True, True]) == 2


def test_the_first_failed_rule_follows_r_odafs_order() -> None:
    assert _rule([False, False], [True, True], [False]) == 1
    assert _rule([True, False], [False, True], [False]) == 2
    assert _rule([True, False], [False, False], [False]) == 3
    assert _rule([True, False], [False, False], [True]) == 0


def test_r_odaf_against_r() -> None:
    # R's coding of Verheijen et al. (2022) on a cell type of a simulated series,
    # and Health Canada's relevance function, saved by the validation script.
    found = json.loads((DATA / "r_odaf.json").read_text())
    counts = np.array(found["counts"], dtype=float)
    groups = np.array(found["groups"], dtype=np.intp)
    n = int(groups.max()) + 1
    cpm = cytepool.normalization.cpm(counts)
    relevance = filters.relevant(cpm, groups, n)
    assert relevance.tolist() == found["relevant"]
    assert (relevance[0] | relevance[1:]).tolist() == found["health_canada"]
    factors = cytepool.normalization.median_ratio_size_factors(counts)
    np.testing.assert_allclose(factors, found["size_factors"], rtol=1e-10)
    normalized = counts / factors[:, None]
    spikes = filters.spiked(normalized, groups, n)
    separation = filters.separated(normalized, groups, n)
    assert spikes.tolist() == found["spiked"]
    assert separation.tolist() == found["separated"]
    selected = np.array(found["selected"], dtype=np.intp)
    codes = filters.first_failed_rule(
        relevance[:, selected], spikes[:, selected], separation[:, selected]
    )
    assert codes.tolist() == found["first_failed_rule"]
    assert set(found["first_failed_rule"]) == {0, 1, 2, 3}  # every rule is met


def _r_odaf(record: dict) -> dict:
    return {row["rule"]: row for row in record["r_odaf"]["rules"]}


def test_r_odaf_rows(cube: Cube, runs: dict) -> None:
    rows = _r_odaf(runs["plain"].record("hep"))
    for rule in ("read depth", "base quality", "alignment", "outlier samples"):
        assert rows[rule]["status"] == "not assessed"
    assert rows["differential expression"]["status"] == "differs"
    assert rows["false discovery rate"]["status"] == "not met"  # 5% FDR
    strict = dose_response(
        cube, Design(cube.samples, "~ 1"), dose=AXIS, gate={"fdr": 0.01}, groups="hep"
    )
    assert _r_odaf(strict.record())["false discovery rate"]["status"] == "met"
    etap = _r_odaf(runs["etap"].record("hep"))
    assert etap["false discovery rate"]["status"] == "not met"
    # The computed rows list the selected genes that fail, counted from the gate.
    selected = runs["plain"].table("hep", "gate").filter(passes_gate=True)
    failing = [
        gene
        for rule in ("relevance", "spurious spike", "third quartile")
        for gene in rows[rule]["selected_failing"]
    ]
    assert set(failing) <= set(selected["feature_id"].tolist())
    assert len(failing) == len(set(failing))  # each gene at its first failed rule
    statement = runs["plain"].record("hep")["r_odaf"]["selection"]
    assert statement["n_genes_selected"] == len(selected)
    # A refused cell type has no selection to check.
    refused = _r_odaf(runs["plain"].record("rare"))
    assert {refused[r]["status"] for r in ("relevance", "third quartile")} == {
        "not assessed"
    }


def test_no_selected_gene_is_not_assessed() -> None:
    # No gene of a series without responses passes a gate at an FDR of 1e-6.
    null = _series(seed=16, responsive=0.0)
    result = dose_response(
        null, Design(null.samples, "~ 1"), dose=AXIS, gate={"fdr": 1e-6}, groups="hep"
    )
    assert result.summary["n_genes_passing_gate"].tolist() == [0.0]
    rows = _r_odaf(result.record())
    for rule in ("relevance", "spurious spike", "third quartile"):
        assert rows[rule] == rows[rule] | {
            "status": "not assessed",
            "reason": "no gene was selected",
        }


def test_undefined_size_factors_leave_spikes_and_quartiles_not_assessed() -> None:
    # A zero in every feature, one sample per feature: DESeq2's ratio size factors
    # are undefined; the genes still respond, so the gate selects some.
    strong = _series(seed=12, biological_sd=0.05)
    counts = np.array(strong.layer("counts"), dtype=np.int64)
    n_samples, n_features = counts.shape[1:]
    counts[0, np.arange(n_features) % n_samples, np.arange(n_features)] = 0
    zeros = Cube(
        {"counts": counts},
        samples=strong.samples,
        groups=strong.groups,
        features=strong.features,
        n_cells=strong.n_cells,
    )
    result = dose_response(zeros, Design(zeros.samples, "~ 1"), dose=AXIS, groups="hep")
    assert result.summary["n_genes_passing_gate"].tolist()[0] > 0
    rows = _r_odaf(result.record())
    for rule in ("spurious spike", "third quartile"):
        assert rows[rule]["status"] == "not assessed"
        assert "size factors are undefined" in rows[rule]["reason"]
    assert rows["relevance"]["status"] in ("met", "not met")


# Values against what the simulated series fixes.


def test_values_match_the_series(cube: Cube, runs: dict) -> None:
    record = runs["curves"].record("hep")
    levels = _items(record)["4.3.3.1"]["report"]["levels"]
    # Three replicates at each dose, each kept in hep (300 cells per profile).
    assert [(level["dose"], level["n"]) for level in levels] == [(d, 3) for d in DOSES]
    assert all(level["analysed"] for level in levels)
    cells = np.asarray(cube.n_cells)[:, 0]
    by_dose = record["pseudobulk"]["dose_groups"]
    for entry, dose in zip(by_dose, DOSES, strict=True):
        mine = cells[np.asarray(cube.samples["dose"]) == dose]
        assert entry["n_cells"] == {
            "min": mine.min(),
            "median": float(np.median(mine)),
            "max": mine.max(),
        }
    # The benchmark-dose statuses, counted from the rows of the table.
    table = runs["curves"].table("hep", "benchmark_doses")
    counted: dict = {}
    for bmr, status in zip(
        table["bmr"].tolist(), table["bmd_status"].tolist(), strict=True
    ):
        counted.setdefault(bmr, {}).setdefault(status, 0)
        counted[bmr][status] += 1
    assert record["results"]["bmd_statuses"] == counted


def test_dose_levels_that_a_rule_set_leaves_out() -> None:
    # endo keeps one sample at 0.1 and 0.3: ETAP leaves those levels out.
    cube = _series(seed=13)
    n_cells = np.array(cube.n_cells)
    doses = np.asarray(cube.samples["dose"])
    # Fewer cells than min_cells (10): the sample is not used.
    n_cells[np.isin(doses, [0.1, 0.3]) & (np.arange(len(doses)) % 3 > 0), 1] = 5
    sparse = Cube(
        {"counts": cube.layer("counts")},
        samples=cube.samples,
        groups=cube.groups,
        features=cube.features,
        n_cells=n_cells,
    )
    result = dose_response(
        sparse,
        Design(sparse.samples, "~ 1"),
        dose=AXIS,
        rules="etap_2024",
        groups="endo",
    )
    record = result.record()
    levels = {
        level["dose"]: level for level in _items(record)["4.3.3.1"]["report"]["levels"]
    }
    for dose in (0.1, 0.3):
        assert levels[dose]["n"] == 1 and not levels[dose]["analysed"]
        assert "ETAP" in levels[dose]["reason"]
    assert record["r_odaf"]["selection"]["n_genes_tested"] == len(
        result.table("endo", "rule_set")
    )


# The files.


def _write(result: object, path: Path, **extras: object) -> dict:
    write_dose_response_records(result, path, **extras)
    return json.loads((path / "manifest.json").read_text("utf-8"))


def _read_tsv(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle, delimiter="\t"))


def test_manifest_lists_every_file(runs: dict, tmp_path: Path) -> None:
    target = tmp_path / "records"
    returned = write_dose_response_records(
        runs["etap"], target, points_of_departure=runs["etap_points"]
    )
    manifest = json.loads((target / "manifest.json").read_text("utf-8"))
    on_disk = sorted(
        str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()
    )
    listed = [entry["file"] for entry in manifest["files"]]
    assert sorted([*listed, "manifest.json"]) == on_disk
    assert returned["file"].tolist() == listed
    for entry in manifest["files"]:
        data = (target / entry["file"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
        if entry["file"].endswith(".tsv"):
            rows = _read_tsv(target / entry["file"])
            assert len(rows) - 1 == entry["n_rows"]
            assert rows[0] == [column["name"] for column in entry["columns"]]
            assert all(column["description"] for column in entry["columns"])
            assert entry["rows"]
    assert manifest["format"] == "cytepool.dose_response_records"


def test_every_written_column_is_described(runs: dict, tmp_path: Path) -> None:
    for name, extras in (
        ("plain", {}),
        ("curves", {"permutation_check": runs["curves_check"]}),
        ("etap", {"points_of_departure": runs["etap_points"]}),
        ("ntp", {}),
    ):
        manifest = _write(runs[name], tmp_path / name, **extras)
        for entry in manifest["files"]:
            for column in entry.get("columns", []):
                assert column["type"] in ("text", "number", "integer", "logical")
                assert len(column["description"]) > 5, (entry["file"], column)


def test_written_tables_read_back(runs: dict, tmp_path: Path) -> None:
    result = runs["curves"]
    target = tmp_path / "records"
    write_dose_response_records(result, target)
    rows = _read_tsv(target / "benchmark_doses.tsv")
    header, body = rows[0], rows[1:]
    stacked = [
        (group, result.table(group, "benchmark_doses"))
        for group in result.groups
        if result.summary["status"].tolist()[result.groups.index(group)] != "refused"
    ]
    position = 0
    for group, table in stacked:
        for i in range(len(table)):
            row = dict(zip(header, body[position], strict=True))
            position += 1
            assert row["group_id"] == group
            for name in table.columns:
                value = table[name][i]
                text = row[name]
                if isinstance(value, float | np.floating):
                    if math.isnan(value):
                        assert text == "NA"
                    elif math.isinf(value):
                        assert text == ("Inf" if value > 0 else "-Inf")
                    else:
                        assert float(text) == value  # the float itself, no rounding
                elif isinstance(value, bool | np.bool_):
                    assert text == ("TRUE" if value else "FALSE")
                else:
                    assert text == ("NA" if value is None else str(value))
            # A cell type whose table lacks a column, such as passes_gate of a
            # descriptive one, writes NA there.
            for name in set(header) - {"group_id", *table.columns}:
                assert row[name] == "NA"
    assert position == len(body)


def test_text_that_needs_quotes_reads_back(tmp_path: Path) -> None:
    cube = _series(seed=14)
    odd = ['B "naive"\tcells', "NA", "TRUE"]
    renamed = Cube(
        {"counts": cube.layer("counts")},
        samples=cube.samples,
        groups={"group_id": odd},
        features=cube.features,
        n_cells=cube.n_cells,
    )
    result = dose_response(renamed, Design(renamed.samples, "~ 1"), dose=AXIS)
    write_dose_response_records(result, tmp_path / "records")
    rows = _read_tsv(tmp_path / "records" / "samples.tsv")
    assert {row[0] for row in rows[1:]} == set(odd)
    text = (tmp_path / "records" / "samples.tsv").read_text("utf-8")
    assert '"B ""naive""\tcells"' in text


def test_json_round_trip(runs: dict, tmp_path: Path) -> None:
    pods = runs["etap_points"]
    target = tmp_path / "records"
    write_dose_response_records(runs["etap"], target, points_of_departure=pods)
    for group, name in zip(runs["etap"].groups, ("hep", "endo", "rare"), strict=True):
        text = (target / "cell_types" / f"{name}.json").read_text("utf-8")
        assert json.loads(text) == runs["etap"].record(group, points_of_departure=pods)
        json.dumps(json.loads(text), allow_nan=False)


def test_writing_twice_gives_the_same_bytes(runs: dict, tmp_path: Path) -> None:
    for target in (tmp_path / "a", tmp_path / "b"):
        write_dose_response_records(runs["curves"], target)
    for path in (tmp_path / "a").rglob("*"):
        if path.is_file():
            twin = tmp_path / "b" / path.relative_to(tmp_path / "a")
            assert path.read_bytes() == twin.read_bytes()


def test_file_names(tmp_path: Path) -> None:
    assert portable_names(
        ["hep", "B/T", "Endo", "endo", "cell_type_2", "con", "é", "ok.name"],
        "cell_type_",
        1,
    ) == [
        "hep",
        "cell_type_2",
        "cell_type_3",
        "cell_type_4",
        "cell_type_5",
        "cell_type_6",
        "cell_type_7",
        "ok.name",
    ]
    cube = _series(seed=15)
    renamed = Cube(
        {"counts": cube.layer("counts")},
        samples=cube.samples,
        groups={"group_id": ["Hep", "HEP", "T/NK"]},
        features=cube.features,
        n_cells=cube.n_cells,
    )
    result = dose_response(renamed, Design(renamed.samples, "~ 1"), dose=AXIS)
    manifest = _write(result, tmp_path / "records")
    files = [
        e["file"] for e in manifest["files"] if e["file"].startswith("cell_types/")
    ]
    assert files == [f"cell_types/cell_type_{i}.json" for i in (1, 2, 3)]
    assert [e["group_id"] for e in manifest["files"] if e["file"] in files] == [
        "Hep",
        "HEP",
        "T/NK",
    ]


def test_writes_atomically_and_refuses(
    runs: dict, cube: Cube, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = runs["plain"]
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        write_dose_response_records(result, tmp_path / "taken")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        write_dose_response_records(result, tmp_path / "no" / "records")
    with pytest.raises(ValueError, match="URL"):
        write_dose_response_records(result, "s3://bucket/records")
    with pytest.raises(TypeError, match="DoseResponseResult"):
        write_dose_response_records(result.summary, tmp_path / "x")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PointsOfDeparture"):
        write_dose_response_records(result, tmp_path / "x", points_of_departure=result)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="another run"):
        write_dose_response_records(
            result, tmp_path / "x", points_of_departure=runs["etap_points"]
        )
    with pytest.raises(ValueError, match="another run"):
        write_dose_response_records(
            runs["etap"], tmp_path / "x", permutation_check=runs["curves_check"]
        )
    with pytest.raises(ValueError, match=r"unknown key 'specie'.*'species'"):
        result.record("hep", study_conditions={"specie": "rat"})
    with pytest.raises(TypeError, match="must be text"):
        result.record("hep", study_conditions={"age": 8})
    with pytest.raises(TypeError, match="mapping"):
        result.record("hep", study_conditions=["rat"])  # type: ignore[arg-type]
    assert sorted(STUDY_CONDITIONS) == sorted(
        ["species", "strain", "sex", "age", "route", "exposure", "tissue"]
    )
    # A failure while writing leaves neither the directory nor its staging copy.
    import cytepool.io.dose_response_record_files as files

    calls = []

    def failing(*args: object, **kwargs: object) -> dict:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("stopped")
        return {}

    monkeypatch.setattr(files, "dose_response_record", failing)
    with pytest.raises(RuntimeError, match="stopped"):
        write_dose_response_records(result, tmp_path / "partial")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["taken"]
    monkeypatch.undo()
    # A failure once the files are staged removes the staging directory.

    def no_rename(*args: object) -> None:
        raise OSError("the disk is full")

    monkeypatch.setattr(files, "rename_into_place", no_rename)
    with pytest.raises(OSError, match="the disk is full"):
        write_dose_response_records(result, tmp_path / "staged")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["taken"]
    with pytest.raises(TypeError, match="permutation_check must be a PermutationCheck"):
        result.record("hep", permutation_check=result)  # type: ignore[arg-type]


def test_points_of_departure_pair_with_their_exact_run(cube: Cube) -> None:
    design = Design(cube.samples, "~ 1")
    one = dose_response(cube, design, dose=AXIS, rules="ntp_2018", rng=6, groups="hep")
    two = dose_response(
        cube, design, dose=AXIS, rules="ntp_2018", rng=6, groups="hep", robust=True
    )
    pods = points_of_departure(one, n_random_collections=0)
    one.record(points_of_departure=pods)
    with pytest.raises(ValueError, match="another run"):
        two.record(points_of_departure=pods)
    # A pickled pair still pairs.
    again, pods_again = pickle.loads(pickle.dumps((one, pods)))
    again.record(points_of_departure=pods_again)


# Run time, environment, rule sets and links.


def test_run_time_and_environment(runs: dict) -> None:
    expected = {
        "plain": {"linear_model"},
        "curves": {
            "linear_model",
            "multiple_contrast_tests",
            "curves",
            "benchmark_doses",
        },
        "etap": {"linear_model", "rule_set"},
    }
    for name, stages in expected.items():
        provenance = runs[name].provenance
        whole = provenance["run_time"]
        assert set(whole) == {"started_at", "design_check", "total"}
        assert re.fullmatch(
            r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", whole["started_at"]
        )
        spent = whole["design_check"]
        for entry in provenance["groups"]:
            if entry["tested"]:
                assert set(entry["run_time"]) == stages
            else:
                assert set(entry["run_time"]) <= {"curves", "rule_set"}
            assert all(value >= 0 for value in entry["run_time"].values())
            spent += sum(entry["run_time"].values())
        assert spent <= whole["total"]
        # Seconds are kept unrounded, so that the stages never sum above the total
        # by rounding: a measured time is a multiple of a millisecond by chance only.
        times = [
            value
            for entry in provenance["groups"]
            for value in entry["run_time"].values()
        ]
        assert times and any(value != round(value, 3) for value in times)
        environment = provenance["environment"]
        assert set(environment) == {
            "operating_system",
            "machine",
            "python_implementation",
            "llvmlite",
            "blas",
            "cpu_features",
            "numba_threads",
        }
    again = pickle.loads(pickle.dumps(runs["curves"]))
    assert again.provenance["run_time"] == runs["curves"].provenance["run_time"]
    record = runs["etap"].record("hep", points_of_departure=runs["etap_points"])
    assert (
        record["run_time"]["points_of_departure"]["cell_type"]["points_of_departure"]
        >= 0
    )


def test_rule_set_section(runs: dict) -> None:
    pods = runs["etap_points"]
    record = runs["etap"].record(
        "hep", points_of_departure=pods, study_conditions={"species": "mouse"}
    )
    section = record["rule_set"]
    # The series has 3 animals per dose, where ETAP asks for 4, and steps of about
    # 0.48 and 0.52 log10, where it asks for 0.5 and a lowest step of 1 log10.
    departures = " ".join(section["departures"])
    assert "animals_per_sex_and_dose" in departures and "dose_spacing" in departures
    assert "passing_vehicle_samples" not in departures  # hep keeps 3 vehicle samples
    for step in cytepool._rule_sets.ETAP.not_applied:
        assert any(d.startswith(step.setting) for d in section["departures"])
    conditions = {row["condition"]: row for row in section["study_conditions"]}
    assert conditions["species"]["stated"] == "mouse"
    assert conditions["species"]["etap"] == "rat"
    assert conditions["strain"]["stated"] == "not stated"
    assert "Sec. 3.8" in section["review"]
    assert record["study_conditions"] == {"species": "mouse"}
    ntp = runs["ntp"].record("hep")["rule_set"]
    assert ntp["minimums"].startswith("none stated")
    assert "review" not in ntp and "study_conditions" not in ntp
    assert runs["plain"].record("hep")["rule_set"] is None


def test_library_links() -> None:
    assert (
        library_link("cytepool", "0.2.0") == "https://pypi.org/project/cytepool/0.2.0/"
    )
    assert library_link("numpy", "2.5.4") == "https://pypi.org/project/numpy/2.5.4/"
    assert (
        library_link("cytepool", "0.1.1.dev14+g39ecca5a9")
        == "https://github.com/NygenAnalytics/CytePool/tree/39ecca5a9"
    )
    assert library_link("cytepool", "0.1.1.dev14+g39ecca5a9.d20261123").endswith(
        "(built from a working tree with changes after that commit)"
    )
    assert library_link("cytepool", "0.1.1.dev14") == NOT_FOR_DOWNLOAD
    assert library_link("cytepool", "1.0+local") == NOT_FOR_DOWNLOAD
    assert (
        library_link("python", "3.13.12")
        == "https://www.python.org/downloads/release/python-31312/"
    )
    assert library_link("python", "3.14.0rc1") == NOT_FOR_DOWNLOAD


def test_bound_texts_name_the_bounded_parameters() -> None:
    scale = DoseScale.of(np.array(DOSES))
    for model_set, models in SETS.items():
        for model in models:
            lower, upper = bounds(model.kind, scale, model_set)
            bounded = {
                name
                for name, low, high in zip(model.parameters, lower, upper, strict=True)
                if np.isfinite(low) or np.isfinite(high)
            }
            named = {text.split()[0] for text in bound_texts(model_set, model.name)}
            # The restricted quadratic's sign is a constraint, not a bound; DRomics'
            # exponential is bounded on 1/e.
            named = {"e" if n == "1/e" else n for n in named} - {"b1"}
            assert named == bounded, (model_set, model.name)
    assert "k from 0 to 5 times the top dose" in bound_texts("epa", "hill")
    assert "k from 0 to 1000 times the top dose" in bound_texts("bmdexpress", "hill")


# The methods paragraph.


def _citations(text: str) -> tuple[list[str], list[str]]:
    paragraph, references = text.split("\n\nReferences\n")
    cited = [
        part.strip()
        for group in re.findall(r"\(([^()]*\d{4}[^()]*)\)", paragraph)
        for part in group.split(";")
        if re.search(r"\d{4}$", part.strip())
    ]
    return cited, references.splitlines()


def test_methods_text(runs: dict) -> None:
    bibliography = BIBLIOGRAPHY.read_text("utf-8")
    texts = {
        "plain": runs["plain"].methods_text(),
        "curves": runs["curves"].methods_text(permutation_check=runs["curves_check"]),
        "etap": runs["etap"].methods_text(points_of_departure=runs["etap_points"]),
        "ntp": runs["ntp"].methods_text(),
    }
    for name, text in texts.items():
        assert "\u2014" not in text and "None" not in text and "nan" not in text
        cited, references = _citations(text)
        assert references == sorted(references)
        # Each cited work has its reference, and each reference is cited.
        years = {re.search(r"\((\d{4})\)", ref).group(1) for ref in references}
        assert {c[-4:] for c in cited} == years, name
        assert len(references) == len(set(cited)), name
        for reference in references:
            doi = re.search(r"doi:(\S+)$", reference)
            assert doi is not None and doi.group(1) in bibliography, reference
    assert "5% FDR" in texts["plain"] and "CytePool" in texts["plain"]
    assert "Williams-type test" in texts["curves"] and "1.349 SD" in texts["curves"]
    assert "lowest AICc" in texts["curves"] and "permutations" in texts["curves"]
    assert "ETAP's workflow" in texts["etap"] and "points of departure" in texts["etap"]
    assert "NTP's workflow" in texts["ntp"]
    assert "rare was refused" in texts["plain"]


def test_records_of_dream_and_scores(cube: Cube) -> None:
    donors = cube.with_columns(
        samples={"donor": [f"donor_{i % 3}" for i in range(cube.n_samples)]}
    )
    design = Design(donors.samples, "~ 1", random=["(1 | donor)"])
    result = dose_response(
        donors, design, dose=AXIS, analysis=cytepool.dream_voom, groups="hep"
    )
    record = result.record()
    assert _items(record)["4.1.5.3"]["report"]["random_effects"] == ["(1 | donor)"]
    assert "random intercept" in _items(record)["4.1.4.2"]["report"]["model"]
    assert (
        record["rerun"]["design"]["samples"]["donor"]
        == donors.samples["donor"].tolist()
    )
    scores = cytepool.gsva(
        cube,
        GeneSets({"first": cube.features["feature_id"].tolist()[:10]}),
        group="hep",
    )
    scored = dose_response(scores, Design(cube.samples, "~ 1"), dose=AXIS)
    record = scored.record()
    assert _items(record)["4.3.1.1"]["report"]["scores"]["type"] == "PathwayScores"
    assert _r_odaf(record)["relevance"]["reason"] == "the run tests scores, not counts"
    assert record["rerun"]["design"] is None
    text = scored.methods_text()
    assert (
        "The PathwayScores of one cell type's samples (gsva) were tested in place of "
        "genes." in text
    )
    assert (
        "Each cell type's scores were fitted with limma (Smyth 2004; Ritchie et al. "
        "2015)" in text
    )
    text = result.methods_text()
    assert "fitted with dream (Hoffman and Roussos 2021)" in text
    assert ", with random intercepts (1 | donor)" in text


# Reruns from the record alone.


def _page_code(call: str) -> str:
    """The reference page's code block that makes ``call``."""
    page = (
        Path(__file__).parents[1]
        / "docs"
        / "source"
        / "reference"
        / "dose_response_records.md"
    )
    blocks = re.findall(r"```python\n(.*?)```", page.read_text("utf-8"), re.S)
    (block,) = [block for block in blocks if call in block]
    return block


def _rerun(record: dict, cube: Cube) -> object:
    """The reference page's code that runs dose_response again from a record."""
    namespace = {"cp": cytepool, "record": record, "cube": cube}
    exec(_page_code("cp.dose_response("), namespace)  # noqa: S102
    return namespace["again"]


@pytest.mark.parametrize(
    "options",
    [
        {
            "tests": ["dunnett", "mcp"],
            "direction": "up",
            "gate": {"test": "mcp"},
            "quality_weights": True,
            "expression_filter": {"sample_groups": "dose_label", "min_count": 5},
            "robust": True,
        },
        {"prior_weights": "n_cells", "spline_df": 1},
        {"gate": {"fold_change": 1.5, "test": "each_dose"}},
        {"rules": "ntp_2018"},
    ],
)
def test_a_rerun_from_the_record_gives_the_same_tables(
    cube: Cube, options: dict
) -> None:
    labelled = cube.with_columns(
        samples={"dose_label": [f"{d:g}" for d in cube.samples["dose"].tolist()]}
    )
    result = dose_response(
        labelled,
        Design(labelled.samples, "~ 1"),
        dose=AXIS,
        groups="hep",
        rng=7,
        **options,
    )
    record = json.loads(json.dumps(result.record()))
    again = _rerun(record, labelled)
    for key, table in result.tables.items():
        assert again.tables[key].equals(table), key
    assert again.settings == result.settings


# Benchmark responses, normalization and the rule sets' curves.


def test_benchmark_responses_are_named_by_their_labels(cube: Cube) -> None:
    """An absolute BMR and a 1 SD given: the items name each BMR as the tables do,
    give the distribution its bounds read, and add no 1 SD comparison beside the one
    given."""
    change = BenchmarkResponse.absolute(float(np.log2(1.5)))
    result = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        groups="hep",
        models="epa",
        variance="moderated",
        bmr=[change, BenchmarkResponse.sd(1.0)],
    )
    items = _items(result.record())
    types = items["4.3.5.5"]["report"]
    assert [row["bmr"] for row in types] == ["change of 0.584963", "1 SD"]
    # Under moderated variance, an absolute BMR's bounds read F(1, df) and an SD's
    # chi-square(1) (Benchmark doses, the bounds of each BMR).
    assert types[0]["bounds"].startswith("F(1, df) at 0.90")
    assert types[1]["bounds"] == "chi-square(1) at 0.90"
    assert items["4.3.5.6"]["report"] == {
        "bmr": ["change of 0.584963", "1 SD"],
        "beside": [],
    }
    assert set(result.table("hep", "benchmark_doses")["bmr"].tolist()) == {
        row["bmr"] for row in types
    }
    text = result.methods_text()
    assert "at a change of 0.584963 and 1 SD came with" in text
    assert "1 SD beside" not in text
    # A BMR without 1 SD gets the comparison beside it.
    plain = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        groups="hep",
        models="epa",
        bmr=BenchmarkResponse.sd(1.349),
    )
    assert _items(plain.record())["4.3.5.6"]["report"] == {
        "bmr": ["1.349 SD"],
        "beside": ["1 SD, the comparison BMDS reports"],
    }
    assert "1.349 SD came with" in plain.methods_text()


def test_a_run_without_normalization_factors_says_so(cube: Cube) -> None:
    result = dose_response(
        cube, Design(cube.samples, "~ 1"), dose=AXIS, groups="hep", normalization=None
    )
    values = _items(result.record())["4.3.3.2"]["report"]["values"]
    assert values.endswith("with no normalization factors")
    text = result.methods_text()
    assert "on counts without normalization factors" in text
    assert "Robinson and Oshlack 2010" not in text
    default = dose_response(cube, Design(cube.samples, "~ 1"), dose=AXIS, groups="hep")
    assert _items(default.record())["4.3.3.2"]["report"]["values"].endswith(
        "with TMM normalization factors"
    )
    assert "on TMM-normalized counts (Robinson and Oshlack 2010)" in (
        default.methods_text()
    )


def test_the_curve_items_of_a_rule_set_say_why_there_are_none(runs: dict) -> None:
    refused = _items(runs["etap"].record("rare"))
    for number in CURVE_ITEMS:
        assert refused[number]["reason"].startswith(
            "the rule set modelled no gene in the cell type: not analysed: the cell "
            "type was refused"
        )
    # Ten genes 1.25-fold up at the top three doses of precise counts: the ANOVA
    # pre-modelling test passes, and no gene reaches the 1.5-fold change.
    doses = np.repeat(DOSES, 3)
    means = np.full((doses.size, 40), 2000.0)
    means[doses >= 3.0, :10] *= 1.25
    flat = cytepool.from_bulk(
        np.random.default_rng(3).poisson(means),
        samples={"sample_id": [f"s{i}" for i in range(doses.size)], "dose": doses},
    )
    result = dose_response(
        flat, Design(flat.samples, "~ 1"), dose=AXIS, rules="ntp_2018", rng=1
    )
    assert result.summary["n_genes_passing_prefilter"].tolist() == [0.0]
    items = _items(result.record())
    assert {items[n]["reason"] for n in CURVE_ITEMS} == {
        "no gene passes the rule set's prefilter"
    }
    # The rule set's curves of an analysed cell type: its models and those it could
    # not fit, as the curves record them.
    hep = _items(runs["etap"].record("hep"))
    fits = runs["etap"].curve_fits("hep")
    assert list(hep["4.3.5.3"]["report"]["models"]) == list(fits.models)
    assert hep["4.3.5.6"]["report"]["bmr"] == ["1.349 SD"]
    assert hep["4.3.5.6"]["report"]["rule_set"].startswith("1.349 SD")


def test_points_of_departure_run_again_from_the_record(runs: dict, cube: Cube) -> None:
    pods = runs["etap_points"]
    record = json.loads(
        json.dumps(runs["etap"].record("hep", points_of_departure=pods))
    )
    namespace = {"cp": cytepool, "record": record, "cube": cube}
    exec(_page_code("cp.dose_response("), namespace)  # noqa: S102
    namespace["gene_sets"] = pods.gene_sets
    exec(_page_code("cp.points_of_departure("), namespace)  # noqa: S102
    points = namespace["points"]
    assert points.summary.equals(pods.summary)
    assert points.study.equals(pods.study)
    for group in ("hep", "endo"):
        for name in ("genes", "gene_sets"):
            assert points.table(group, name).equals(pods.table(group, name))


def test_a_check_of_points_of_departure_is_recorded(runs: dict, tmp_path: Path) -> None:
    pods, check = runs["etap_points"], runs["etap_points_check"]
    extras = {"points_of_departure": pods, "permutation_check": check}
    section = runs["etap"].record("hep", **extras)["permutation_check"]
    table = check.points_of_departure.filter(group_id="hep")
    rows = section["points_of_departure"]
    assert [row["rule"] for row in rows] == table["rule"].tolist()
    assert [row["n_runs"] for row in rows] == [2] * len(table)
    p_values = [row["p_value"] for row in rows]
    assert p_values == [_number_or_none(v) for v in table["p_value"].tolist()]
    # A cell type the check did not ask for says so.
    other = runs["etap"].record("endo", **extras)["permutation_check"]
    assert other["checked"] is False and "did not ask" in other["reason"]
    text = runs["etap"].methods_text(**extras)
    assert "the genes it passes and of the cell type's points of departure" in text
    manifest = _write(runs["etap"], tmp_path / "records", **extras)
    entry = next(
        e
        for e in manifest["files"]
        if e["file"] == "permutation_check_points_of_departure.tsv"
    )
    assert entry["n_rows"] == len(check.points_of_departure)
    assert all(column["description"] for column in entry["columns"])


def _number_or_none(value: float) -> float | None:
    return None if math.isnan(value) else value


def test_a_bulk_series_of_poisson_counts_writes_its_infinite_prior(
    tmp_path: Path,
) -> None:
    """Poisson counts of equal means leave no variance between genes beyond the
    trend, so the prior's degrees of freedom are infinite; bulk profiles record no
    cells."""
    doses = np.repeat(DOSES, 3)
    counts = np.random.default_rng(5).poisson(np.full((doses.size, 40), 500.0))
    bulk = cytepool.from_bulk(
        counts,
        samples={"sample_id": [f"s{i}" for i in range(doses.size)], "dose": doses},
        source={"assay": "simulated Poisson counts"},
    )
    result = dose_response(bulk, Design(bulk.samples, "~ 1"), dose=AXIS)
    assert math.isinf(result.summary["df_prior"][0])
    record = result.record()
    moderation = _items(record)["4.3.4.4"]["report"]["moderation"]
    assert moderation["df_prior"] == "Inf" and moderation["prior_share"] == 1.0
    assert record["pseudobulk"]["cells"] == "the cube records no cell numbers"
    assert _items(record)["4.3.3.3"]["report"] == {"assay": "simulated Poisson counts"}
    first = record["pseudobulk"]["dose_groups"][0]
    assert "n_cells" not in first and first["n_samples"] == 3
    totals = counts[:3].sum(axis=1)
    assert first["total_counts"] == {
        "min": float(totals.min()),
        "median": float(np.median(totals)),
        "max": float(totals.max()),
    }
    _write(result, tmp_path / "records")
    text = (tmp_path / "records" / "cell_types" / "bulk.json").read_text("utf-8")
    assert '"df_prior": "Inf"' in text and "Infinity" not in text


# Sections whose keys copy a table's columns, a result's settings or dose_response's
# arguments; the reference page names their source instead of each key.
_COPIED = {
    "results.summary",
    "results.bmd_statuses",
    "results.points_of_departure",
    "permutation_check.settings",
    "permutation_check.points_of_departure",
    "rerun.arguments",
    "rerun.points_of_departure.arguments",
    "rerun.permutation_check.arguments",
    "rerun.points_of_departure.gene_sets",
    "rerun.design.samples",
    "rerun.design.levels",
    "rule_set.settings",
    "oecd_2023.items",
    "study_conditions",
}


def _record_keys(value: object, path: str, found: set[str]) -> None:
    """The keys of a record's own sections, without those of copied sections."""
    if isinstance(value, list):
        for item in value:
            _record_keys(item, path, found)
    elif isinstance(value, dict) and path not in _COPIED:
        for key, item in value.items():
            found.add(key)
            _record_keys(item, f"{path}.{key}".lstrip("."), found)


def test_the_reference_page_names_every_key_of_a_record(
    runs: dict, tmp_path: Path
) -> None:
    page = (
        Path(__file__).parents[1] / "docs/source/reference/dose_response_records.md"
    ).read_text("utf-8")
    code = re.findall(r"```\w*\n(.*?)```|`([^`]+)`", page, re.S)
    named = {
        word
        for block, span in code
        for word in re.findall(r"[A-Za-z_]\w*", block or span)
    }
    found: set[str] = set()
    for name, extras in (
        ("plain", {}),
        ("curves", {"permutation_check": runs["curves_check"]}),
        (
            "etap",
            {
                "points_of_departure": runs["etap_points"],
                "permutation_check": runs["etap_points_check"],
                "study_conditions": {"species": "mouse"},
            },
        ),
        ("ntp", {}),
    ):
        for group in runs[name].groups:
            _record_keys(runs[name].record(group, **extras), "", found)
    # The summary row of a permutation check copies its columns.
    copied = set(runs["curves_check"].summary.columns)
    manifest = _write(runs["etap"], tmp_path / "records")
    found |= set(manifest) | {key for entry in manifest["files"] for key in entry}
    found |= {key for column in manifest["files"][-1]["columns"] for key in column}
    assert sorted(found - copied - named) == []


# Options of a run that the record and the methods paragraph name.


def test_the_methods_paragraph_names_each_option_the_run_took(cube: Cube) -> None:
    samples = {
        "sex": ["f", "m", "f"] * 9,
        "plate": [f"plate_{i % 3}" for i in range(27)],
    }
    labelled = cube.with_columns(
        samples=samples,
        features={"symbol": [f"Gene{i}" for i in range(cube.n_features)]},
    )
    design = Design(labelled.samples, "~ sex")
    weighted = dose_response(
        labelled,
        design,
        dose=AXIS,
        groups="hep",
        batch="plate",
        quality_weights=True,
        expression_filter=False,
        gate={"fold_change": 1.5},
    )
    text = weighted.methods_text()
    assert ", beside the terms of ~ sex" in text
    assert "with sample quality weights (Ritchie et al. 2006; Liu et al. 2015)" in text
    assert "expression filter" not in text
    assert (
        "Genes were called responsive when their change from the vehicle exceeded "
        "1.5-fold at one dose or more, by TREAT (McCarthy and Smyth 2009), Bonferroni "
        "over the doses and Benjamini-Hochberg within each cell type (Benjamini and "
        "Hochberg 1995), at 5% FDR."
    ) in text
    record = weighted.record()
    covariance = _items(record)["4.1.4.2"]["report"]
    assert covariance["batch"]["column"] == "plate"
    assert record["rerun"]["design"]["samples"]["plate"] == samples["plate"]
    assert record["rerun"]["design"]["samples"]["sex"] == samples["sex"]
    assert _items(record)["4.3.3.2"]["report"]["feature_ids"] == [
        "feature_id",
        "symbol",
    ]
    # limma-trend with robust moderation, and profiles weighted by their cells.
    trend = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        groups="hep",
        analysis=cytepool.limma_trend,
        robust=True,
    )
    text = trend.methods_text()
    assert (
        "fitted with limma-trend (Law et al. 2014; Ritchie et al. 2015) on log2-CPM "
        "of TMM-normalized counts (Robinson and Oshlack 2010)"
    ) in text
    assert ", robust to outlying genes (Phipson et al. 2016)" in text
    moderation = _items(trend.record())["4.3.4.4"]["report"]["moderation"]
    assert moderation["trend"] is True and moderation["robust"] is True
    assert "medians over the genes" in moderation["note"]
    cells = dose_response(
        cube,
        Design(cube.samples, "~ 1"),
        dose=AXIS,
        groups="hep",
        prior_weights="n_cells",
    )
    assert "each profile weighted by its cells (Hoffman et al. 2026)" in (
        cells.methods_text()
    )
    # Curves without a BMR leave the items of benchmark doses not applicable.
    curves = dose_response(
        cube, Design(cube.samples, "~ 1"), dose=AXIS, groups="hep", models="epa"
    )
    items = _items(curves.record())
    for number in ("4.3.5.5", "4.3.5.6", "4.3.5.8", "4.3.5.12"):
        assert items[number] == {
            "item": OECD_ITEMS[number],
            "report": "NA",
            "reason": "dose_response ran without bmr",
        }
    assert items["4.3.5.1"]["report"].startswith("parametric")
    # A run that tested no cell type describes the check and stops there.
    refused = dose_response(cube, Design(cube.samples, "~ 1"), dose=AXIS, groups="rare")
    text = refused.methods_text()
    assert (
        "A check of the design found 0 of 1 cell type fit for tests; rare was refused."
        in text
    )
    assert "empirical Bayes" not in text


def test_written_files_follow_the_steps_a_run_took(runs: dict, tmp_path: Path) -> None:
    # A rule set whose only cell type was refused has no table of it.
    refused = dose_response(
        runs["etap"].cube,
        runs["etap"].design,
        dose=AXIS,
        rules="ntp_2018",
        groups="rare",
    )
    manifest = _write(refused, tmp_path / "refused")
    assert [entry["file"] for entry in manifest["files"]] == [
        "methods.txt",
        "cell_types/rare.json",
        "samples.tsv",
    ]
    # Points of departure without gene sets or a study rule, with a run without the
    # top dose.
    pods = points_of_departure(
        runs["etap"], n_random_collections=0, without_top_dose=True
    )
    files = [
        entry["file"]
        for entry in _write(runs["etap"], tmp_path / "top", points_of_departure=pods)[
            "files"
        ]
    ]
    assert "points_of_departure_without_top_dose.tsv" in files
    assert "gene_sets.tsv" not in files and "study_point_of_departure.tsv" not in files
    text = runs["etap"].methods_text(points_of_departure=pods)
    assert "random collections" not in text and "the study's value" not in text


def test_the_writers_refuse_what_they_cannot_describe() -> None:
    import cytepool.io.dose_response_record_files as files

    with pytest.raises(KeyError, match="no description of the column 'unknown'"):
        files._describe("gate.tsv", "unknown")
    with pytest.raises(TypeError, match="complex128 has no tab-separated form"):
        files._fields(np.array([1 + 2j]))
    # numpy's scalars become the JSON values of their Python types.
    from cytepool._dose_response_records import _json_value

    assert _json_value(np.float64("nan")) is None
    assert _json_value(np.float64("-inf")) == "-Inf"
    assert _json_value(np.int64(3)) == 3 and type(_json_value(np.int64(3))) is int
    assert _json_value(np.bool_(True)) is True


def test_a_staging_directory_never_reuses_a_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cytepool.io._writes as writes

    tokens = iter(["aaaa", "aaaa", "bbbb"])
    monkeypatch.setattr(writes.secrets, "token_hex", lambda n: next(tokens))
    first = writes.staging_directory(tmp_path / "records")
    second = writes.staging_directory(tmp_path / "records")
    assert (first.name, second.name) == (
        ".records.partial-aaaa",
        ".records.partial-bbbb",
    )
    # A rename that fails for another reason than a new target is raised as it is.

    def refused(*args: object) -> None:
        raise PermissionError("not allowed")

    monkeypatch.setattr(writes.os, "rename", refused)
    with pytest.raises(PermissionError, match="not allowed"):
        writes.rename_into_place(first, tmp_path / "records", "the records")
