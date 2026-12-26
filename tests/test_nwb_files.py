"""wl-xsavefile's frozen NWB files, read by `preproc.open_nwb` and analyzed by `wlxgo run`.

The files are wl-xsavefile's `docs/fixtures/nwb/v<layout>/<case>/`, one `.nwb` with the
`expected.json` its own reader gave when it was frozen, and never edited. Every layout its reader
accepts has a folder, and every file in every one is read here, so a layout this package cannot
read fails here. Five cases are grafted from wl-xcon sessions and hold the rig's record beside the
file: the two paths, the file and the record, are held to one answer on them.

CI requires the checkout (`WLXGO_REQUIRE_XSAVEFILE`), so none of this is skipped there."""

from __future__ import annotations

import collections
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
from _blocks import declare

from wl_xgameover import behavior_summary as summary, cli, preproc, reaction_times, session
from wl_xgameover.figures import polish_problems
from wl_xgameover.past import Past
from wl_xgameover.session_stats import SessionStats

#: Every frozen case, by layout. A new one is added here when the pin moves to it.
CASES = {
    1: ("demo", "eye", "fuzz-blfo8er8", "fuzz-dmpt52j8", "fuzz-mqar0dl2", "reference", "reference-replaced",
        "two-montages-m1", "two-montages-m2"),
    2: ("kiosk-day",), 3: ("xeyes",), 4: ("xeyes-relabelled",), 5: ("rewards",), 6: ("eye-maps",), 7: ("tokens",)}
ALL = [(layout, case) for layout, cases in CASES.items() for case in cases]
#: The cases grafted from a wl-xcon session, whose record is beside the file.
GRAFTED = ((1, "fuzz-blfo8er8"), (1, "fuzz-dmpt52j8"), (1, "fuzz-mqar0dl2"), (1, "reference"), (7, "tokens"))


@pytest.fixture(scope="module")
def frozen(preproc_root) -> Path:
    return preproc_root / "docs" / "fixtures" / "nwb"


def _file(frozen: Path, layout: int, case: str) -> Path:
    (found,) = (frozen / f"v{layout}" / case).glob("*.nwb")
    return found


def _expected(frozen: Path, layout: int, case: str) -> dict:
    return json.loads((frozen / f"v{layout}" / case / "expected.json").read_text(encoding="utf-8"))


def test_every_layout_the_reader_accepts_has_its_files_here(frozen):
    held = {(int(path.parent.parent.name[1:]), path.parent.name) for path in frozen.glob("v*/*/expected.json")}
    assert held == set(ALL)
    # The layouts its reader has a branch for: each has its published declaration.
    accepted = set(preproc._reader("nwb.read")._BRANCHES)
    assert accepted == set(CASES) == {int(path.stem.removeprefix("layout-")) for path in frozen.glob("layout-*.json")}


@pytest.mark.parametrize("layout, case", ALL)
def test_every_frozen_file_reads_as_its_own_reader_says(frozen, layout, case):
    path, expected = _file(frozen, layout, case), _expected(frozen, layout, case)
    view = preproc.open_nwb(path)
    said, rows = expected["identity"], expected["rows"]
    assert view.identity.source == "nwb" and view.identity.synthetic == ()
    for name in ("identifier", "subject", "session_id", "rig", "montage_id", "activation_id",
                 "supersedes_activation_id"):
        assert getattr(view.identity, name) == said[name], name
    assert view.identity.demo is (said["demo"] is not None)
    assert view.identity.session_datetime.isoformat() == said["session_datetime"]
    # The date alone, as `rerun` reads it, is the same instant.
    assert preproc.nwb_datetime(path) == view.identity.session_datetime

    assert (len(view.runs), len(view.trials), len(view.blocks)) == (rows["runs"], rows["trials"], rows["blocks"])
    assert len(view.conditions) == rows["conditions"]
    for held, name in ((view.controls, "controls"), (view.parameter_changes, "parameter_changes")):
        assert len(held) == rows.get(name, 0), name  # every file holds the rig's trial record: none made, not unknown
    assert view.trials.columns[:len(preproc.TRIAL_COLUMNS)] == preproc.TRIAL_COLUMNS
    assert view.runs.columns == preproc.RUN_COLUMNS and view.blocks.columns == preproc.BLOCK_COLUMNS
    # Every trial has its instants, its run, an outcome and its block's type; every task is named.
    assert np.isfinite(view.trials["start_s"]).all() and (view.trials["stop_s"] > view.trials["start_s"]).all()
    assert set(view.trials["run_number"].tolist()) <= set(view.runs["run_number"].tolist())
    assert all(isinstance(word, str) and word for word in view.trials["outcome"])
    assert all(isinstance(word, str) and word for word in view.trials["block_type"])
    assert view.tasks() and view.task_notes() == ()
    # Every trial's own markers are inside it.
    contract = preproc._reader("contracts.events")
    starts = view.events["trial_id"][view.events["code"] == contract.Marker.TRIAL_START]
    assert sorted(starts.tolist()) == sorted(view.trials["trial_id"].tolist())
    assert not set(view.events["code"].tolist()) & {int(code) for code in contract.Escape}

    detections = {name.removeprefix("detections/") for name in rows if name.startswith("detections/")}
    if view.eye is None:
        assert not detections and not expected["series"]
        return
    assert {f"{detector}/{trace}" for detector, trace in view.eye.detections} == detections
    for (detector, trace), table in view.eye.detections.items():
        assert table.columns == preproc.DETECTION_COLUMNS
        assert len(table) == rows[f"detections/{detector}/{trace}"]
    assert {f"pupil_{eye}": len(times) for eye, (times, _) in view.eye.pupil.items()} == expected["series"]
    for times, values in view.eye.pupil.values():
        assert times.shape == values.shape and (np.diff(times) > 0).all()
        assert (values[np.isfinite(values)] > 0).all() and np.isfinite(values).any()


def test_the_pupil_is_the_lab_trackers_mm_or_the_longer_axis_in_pixels(frozen):
    reader = preproc._reader("nwb.read")
    for layout, case, columns, unit in ((1, "eye", ["PupilWidth", "PupilHeight"], "pixels, relative and unchecked"),
                                        (4, "xeyes-relabelled", ["pupil_mm"], "mm")):
        path = _file(frozen, layout, case)
        view = preproc.open_nwb(path)
        assert (view.eye.pupil_unit, view.eye.pupil_relative) == (unit, unit != "mm")
        for eye in ("left", "right"):
            series = reader.read_series(path, f"pupil_{eye}")
            rows = np.asarray(series.values, dtype=float).reshape(len(series.times), -1).tolist()
            own = [[row[series.columns.index(name)] for name in columns] for row in rows]
            times, values = view.eye.pupil[eye]
            assert (times == series.times).all()
            np.testing.assert_array_equal(values, [max(axes) if min(axes) > 0 else math.nan for axes in own])


def _with_axes(monkeypatch, width, height):
    """The reader, giving every pupil series these two axes, a value a sample, over its first samples."""
    reader = preproc._reader("nwb.read")
    real = reader.read_series

    def given(path, name):
        series = real(path, name)
        values = np.array(series.values)
        for column, axis in (("PupilWidth", width), ("PupilHeight", height)):
            values[:len(axis), series.columns.index(column)] = axis
        return dataclasses.replace(series, values=values)

    monkeypatch.setattr(reader, "read_series", given)


def test_the_longer_axis_is_chosen_in_each_row_and_a_row_missing_either_is_missing(frozen, monkeypatch):
    nan = math.nan
    _with_axes(monkeypatch, [30.0, 20.0, 0.0, 30.0, nan, 30.0, -1.0], [20.0, 31.0, 30.0, 0.0, 30.0, nan, 30.0])
    for _, values in preproc.open_nwb(_file(frozen, 1, "eye")).eye.pupil.values():
        np.testing.assert_array_equal(values[:7], [30.0, 31.0, nan, nan, nan, nan, nan])


def _close(own: list, other: list, name: str) -> None:
    assert len(own) == len(other)
    for a, b in zip(own, other, strict=True):
        assert a == b or a == pytest.approx(b, abs=1e-6), name


@pytest.mark.parametrize("layout, case", GRAFTED)
def test_the_file_and_the_rig_s_record_give_one_view(frozen, layout, case):
    """Everything but the instants, which the file has from the recording's clock and the record from
    the rig's, and what each alone knows (wl.works' run ids; the rig's own row numbers)."""
    file = preproc.open_nwb(_file(frozen, layout, case))
    record = preproc.read_rig_session(frozen / f"v{layout}" / case / "inputs", file.identity.subject, identifier="record")
    assert file.trials.columns == record.trials.columns
    for name in file.trials.columns:
        if name not in ("start_s", "stop_s"):
            _close([row[name] for row in file.trials.rows()], [row[name] for row in record.trials.rows()], name)
    assert file.conditions == record.conditions
    for table, but in (("runs", {"start_s", "stop_s", "works_run_id"}), ("blocks", {"start_s", "stop_s"}),
                       ("controls", {"time_s", "run_index", "event_code"}),
                       ("parameter_changes", {"time_s", "run_index", "event_code"})):
        own, other = getattr(file, table), getattr(record, table)
        assert set(other.columns) - set(own.columns) <= but, table
        for name in set(own.columns) - but:
            assert [row[name] for row in own.rows()] == [row[name] for row in other.rows()], (table, name)
    # A task's events: the same codes, trial by trial, in the same order.
    (task,) = file.tasks()
    for own, other in ((file.for_task(task), record.for_task(task)),):
        for name in ("code", "trial_id"):
            assert own.events[name].tolist() == other.events[name].tolist(), name
        # Every setting of every trial, varying or not, one that a draw held at one value too.
        names = {name for constants in record.conditions.values() for name in constants} | {
            name.removeprefix(session.SETTING_PREFIX) for name in record.trials.columns
            if name.startswith(session.SETTING_PREFIX)}
        assert names
        for name in names:
            assert _plain(own.setting(name)) == _plain(other.setting(name)), name


def test_layout_7_says_the_rig_s_own_reaction_time_and_each_run_s_program(frozen):
    """`tokens`: 23 trials in three runs. Held to the record's own lines, read here as JSON."""
    view = preproc.open_nwb(_file(frozen, 7, "tokens"))
    record = frozen / "v7" / "tokens" / "inputs" / "xcon"
    lines = {row["trial_number"]: row.get("rig_rt_s") for row in map(
        json.loads, (record / "trials.jsonl").read_text(encoding="utf-8").splitlines())}
    assert len(lines) == 23 and 0 < sum(value is not None for value in lines.values()) < 23
    assert {row["trial_id"]: row["rig_rt_s"] for row in view.trials.rows()} == lines
    started = [row["software"] for row in map(json.loads, (record / "runs.jsonl").read_text(encoding="utf-8").splitlines())
               if "software" in row]
    assert len(started) == 3 and [json.loads(text) for text in view.runs["software"]] == started


@pytest.mark.parametrize("layout, case", [(layout, case) for layout, case in ALL if layout < 7])
def test_a_file_from_before_layout_7_does_not_know_either(frozen, layout, case):
    view = preproc.open_nwb(_file(frozen, layout, case))
    assert {row["rig_rt_s"] for row in view.trials.rows()} == {None}
    assert {row["software"] for row in view.runs.rows()} == {None}


def test_a_program_the_file_calls_unknown_is_missing(frozen, monkeypatch):
    path = _file(frozen, 7, "tokens")
    runs = dict(preproc._reader("nwb.read").read_session(path).runs)
    runs["software"] = np.array(["", "null", '{"name": "wl-xcon", "clean": null}'])
    assert _read_as(monkeypatch, path, runs=runs).runs["software"].tolist() == [
        None, None, '{"clean": null, "name": "wl-xcon"}']


def test_a_newer_layout_than_the_reader_knows_is_refused(frozen, tmp_path, capsys):
    """The newest file with the next number written in it: refused by name, and nothing written."""
    import shutil

    import h5py

    path = tmp_path / "newer.nwb"
    shutil.copy(_file(frozen, max(CASES), CASES[max(CASES)][0]), path)
    with h5py.File(path, "r+") as handle:
        layout = handle["/processing/wl_xsavefile/file_identity/layout"]
        layout[...] = max(CASES) + 1
    with pytest.raises(preproc.ReadRefused, match=f"layout {max(CASES) + 1}"):
        preproc.open_nwb(path)
    assert cli.main(["run", "--nwb", str(path), "--xtasks", str(tmp_path), "--reports", str(tmp_path / "reports")]) == 5
    assert "the reader refused" in capsys.readouterr().err and not (tmp_path / "reports").exists()


def _plain(values: np.ndarray) -> list:
    return [None if isinstance(value, float) and math.isnan(value) else value for value in values.tolist()]


def test_an_interlude_s_trials_are_in_no_condition_s_count(frozen, tmp_path):
    """Layout 6's `eye-maps`: 21 trials in one run of `rf_map`, 9 of them the eye-calibration dots
    shown again partway. The file's own conditions count the other 12."""
    path = _file(frozen, 6, "eye-maps")
    view = preproc.open_nwb(path)
    interludes = [value for value in view.trials[session.INTERLUDE] if value is not None]
    assert interludes == ["eye_calibration"] * 9 and len(view.trials) == 21
    task = view.for_task("rf_map")
    assert (len(task.trials), len(task.interludes)) == (12, 9)
    conditions = preproc._reader("nwb.read").read_session(path).conditions
    of_file = dict(zip(conditions["condition"].tolist(), conditions["n_trials"].tolist(), strict=True))
    assert collections.Counter(task.trials["condition"].tolist()) == of_file
    assert sum(of_file.values()) == 12
    assert not set(task.events["trial_id"].tolist()) & set(task.interludes["trial_id"].tolist())
    # And so in the report: each block's own counts, and the row says what was left out.
    declare(tmp_path / "xtasks", "rf_map", "behavior_summary", "session_stats")
    folder = _analyze(path, tmp_path)
    (row,) = json.loads((folder / "manifest.json").read_text())["tasks"]
    assert row["status"] == "analyzed"
    assert any("9 trial(s) of eye-calibration dots shown again partway" in note for note in row["notes"])
    stats = json.loads((folder / "rf_map" / "session_stats" / "numbers.json").read_text())
    assert stats["metrics"]["total_trials"] == 12
    summary = json.loads((folder / "rf_map" / "behavior_summary" / "numbers.json").read_text())
    assert summary["metrics"]["n_trials"] == 12


def _read_as(monkeypatch, path: Path, **changed):
    """`path` as `open_nwb` reads it when its reader gives `changed` of it instead."""
    reader = preproc._reader("nwb.read")
    held = dataclasses.replace(reader.read_session(path), **changed)
    monkeypatch.setattr(reader, "read_session", lambda _: held)
    return preproc.open_nwb(path)


def test_a_file_without_the_rig_s_record_says_so_and_knows_no_controls(frozen, monkeypatch):
    path = _file(frozen, 1, "fuzz-mqar0dl2")
    trials = dict(preproc._reader("nwb.read").read_session(path).trials)
    strobed = trials["outcome"].tolist()
    for name in ("rig_outcome", "fluid_ml", "stepped", "eased", "trial_kind", "shaping"):
        del trials[name]
    view = _read_as(monkeypatch, path, trials=trials, controls=None, parameter_changes=None, conditions=None,
                    blocks=None, stimuli=None, stimulus_objects=None, series={})
    assert view.trials["outcome"].tolist() == [f"strobed_{word}" for word in strobed]
    assert view.notes == ("9 of 9 trials have no outcome in the rig's record, so none of them is scored; each keeps "
                          "the outcome strobed, as strobed_<outcome>",)
    assert (view.controls, view.parameter_changes, view.eye, view.conditions) == (None, None, None, {})
    row = view.trials.rows()[0]
    assert (row["fluid_ml"], row["stepped"], row["eased"], row["trial_kind"], row["block_type"], row["set_size"]) == (
        None, -1, 0, None, None, None)
    assert len(view.blocks) == 0


def _trials_without(path: Path, *unlined: int, **more) -> dict:
    """The file's trials with no line of the rig's for the rows `unlined`: their strobes alone, as a
    trial cut by a crash leaves them."""
    trials = {name: np.array(values, dtype=object if values.dtype.kind == "U" else values.dtype)
              for name, values in preproc._reader("nwb.read").read_session(path).trials.items()}
    for name, missing in {"rig_outcome": "", "fluid_ml": math.nan, "stepped": -1, "shaping": "", **more}.items():
        if name in trials:
            trials[name][list(unlined)] = missing
    return {name: values.astype(str) if values.dtype.kind == "O" else values for name, values in trials.items()}


#: Every block that scores answers, with a bound on percent correct and on the staircase's rate.
SCORES = """
[[blocks]]
name = "outcome_grid"
[blocks.settings]
by = ["condition"]
[[blocks]]
name = "staircase"
[blocks.settings]
stages = ["b0", "b1", "b2"]
[[blocks]]
name = "reaction_times"
[blocks.settings]
go_code = 32
[[expectations]]
id = "correct"
metric = "behavior_summary.percent_correct"
at_least = 0.1
basis = "engineering: any value shows it"
[[expectations]]
id = "stepped"
metric = "staircase.percent_correct_stepped"
at_least = 0.1
basis = "engineering: any value shows it"
"""


def test_a_trial_without_the_rig_s_outcome_is_scored_neither_way(frozen, tmp_path, monkeypatch):
    """Three of 78 trials lose their line, one strobed correct, one an abort and one no response: the
    scores are those of the other 75, and each of the three stays, as strobed."""
    path = _file(frozen, 1, "fuzz-blfo8er8")
    held = preproc._reader("nwb.read").read_session(path).trials
    strobed, rig = held["outcome"].tolist(), held["rig_outcome"].tolist()
    gone = [strobed.index("correct"), rig.index("no_fixation"), strobed.index("no_response")]
    whole = preproc.open_nwb(path)
    (name,) = whole.tasks()
    left = [word for row, word in enumerate(rig) if row not in gone]
    answered = [word for word in left if word in summary.ANSWERED]
    correct = [word for word in answered if word in summary.CORRECT]
    declare(tmp_path / "xtasks", name, "behavior_summary", "session_stats", extra=SCORES)
    _read_as(monkeypatch, path, trials=_trials_without(path, *gone))
    folder = _analyze(path, tmp_path)

    (row,) = json.loads((folder / "manifest.json").read_text())["tasks"]
    said = "3 of 78 trial(s) have no outcome in the rig's record, so they are not scored, whatever they strobed"
    assert any(said in note for note in row["notes"])
    numbers = {block: json.loads((folder / name / block / "numbers.json").read_text())
               for block in ("behavior_summary", "outcome_grid", "session_stats", "staircase")}
    for block in ("behavior_summary", "outcome_grid", "staircase"):
        assert any(said in note for note in numbers[block]["notes"]), block
    metrics = numbers["behavior_summary"]["metrics"]
    assert (metrics["n_trials"], metrics["n_scored"], metrics["n_answered"]) == (78, 75, len(answered))
    assert metrics["percent_correct"] == len(correct) / len(answered)
    # A share is of the trials scored, so the three do not push it down either.
    assert metrics["share_no_fixation"] == left.count("no_fixation") / 75
    ended = {row["outcome"]: (row["n"], row["share"]) for row in numbers["behavior_summary"]["tables"]["by_outcome"]}
    assert {word: ended[word] for word in ended if word.startswith("strobed_")} == {
        "strobed_abort": (1, None), "strobed_correct": (1, None), "strobed_no_response": (1, None)}
    assert ended["correct"] == (left.count("correct"), left.count("correct") / 75)
    cells = numbers["outcome_grid"]["tables"]["cells"]
    assert sum(cell["n"] for cell in cells) == 78 and sum(cell["n_answered"] for cell in cells) == len(answered)
    assert sum(cell["n_strobed_correct"] for cell in cells) == 1
    assert numbers["session_stats"]["metrics"]["total_trials"] == 78


def test_a_reaction_time_is_of_a_trial_the_rig_scored(frozen, monkeypatch):
    path = _file(frozen, 1, "eye")
    settings = reaction_times.ReactionTimes.Settings(go_code=32)

    def considered(view):
        (name,) = view.tasks()
        result = reaction_times.ReactionTimes().run(view.for_task(name), settings, Past.empty())
        return result.metrics["n_considered"]

    assert considered(preproc.open_nwb(path)) == 5
    assert considered(_read_as(monkeypatch, path, trials=_trials_without(path, 0, 3))) == 3


def test_a_file_without_the_rig_s_outcomes_has_no_score_and_says_why(frozen, tmp_path, monkeypatch):
    path = _file(frozen, 1, "fuzz-blfo8er8")
    (name,) = preproc.open_nwb(path).tasks()
    declare(tmp_path / "xtasks", name, "behavior_summary", "session_stats", extra=SCORES)
    _read_as(monkeypatch, path, trials=_trials_without(path, *range(78)))
    folder = _analyze(path, tmp_path)
    report = json.loads((folder / name / "report.json").read_text())
    why = "no trial of this task has an outcome in the rig's record, so none is scored"
    status = {entry["name"]: (entry["status"], entry["reason"]) for entry in report["blocks"]}
    assert status.pop("session_stats") == ("ran", "")
    assert set(status) == {"behavior_summary", "outcome_grid", "staircase", "reaction_times"}
    assert {state for state, _ in status.values()} == {"skipped"}
    assert all(reason.startswith(why) for _, reason in status.values())  # this file has no eye data either
    assert [(item["result"], item["value"]) for item in report["expectations"]] == [("not_evaluable", None)] * 2
    assert all(why in item["reason"] for item in report["expectations"])
    # The trials are counted all the same.
    stats = json.loads((folder / name / "session_stats" / "numbers.json").read_text())
    assert stats["metrics"]["total_trials"] == 78


def test_a_trial_that_strobed_no_outcome_is_named_so(frozen, monkeypatch):
    path = _file(frozen, 1, "demo")
    view = _read_as(monkeypatch, path, trials=_trials_without(path, 3, outcome=""))
    assert view.trials["outcome"].tolist() == ["correct"] * 3 + ["strobed_nothing"]
    assert view.trials["rig_outcome"].tolist() == ["correct"] * 3 + [None]


def test_the_events_are_in_the_stream_s_order_whatever_the_table_s(frozen, monkeypatch):
    path = _file(frozen, 1, "fuzz-mqar0dl2")
    right = preproc.open_nwb(path).events
    table = preproc._reader("nwb.read").read_session(path).task_events
    shuffled = np.random.default_rng(0).permutation(len(table["code"]))
    got = _read_as(monkeypatch, path, task_events={name: values[shuffled] for name, values in table.items()}).events
    assert len(right) > 50 and got.rows() == right.rows()


def test_the_rig_s_own_word_is_the_outcome(frozen):
    """The kiosk day's second trial: the stream's word is `abort`, the rig's says why."""
    view = preproc.open_nwb(_file(frozen, 2, "kiosk-day"))
    assert view.trials["outcome"].tolist() == ["correct", "animal_changed", "correct"]


def test_a_trial_ended_by_another_animal_is_in_no_count(frozen, tmp_path):
    """The kiosk day: three trials, the second ended because another animal came to the screen. It is
    in no condition of the file's own, in no block's numbers, and in the row's notes."""
    path = _file(frozen, 2, "kiosk-day")
    view = preproc.open_nwb(path)
    (name,), (first, changed, last) = view.tasks(), view.trials["trial_id"].tolist()
    task = view.for_task(name)
    assert (task.trials["trial_id"].tolist(), task.uncounted["trial_id"].tolist()) == (
        [first, last], [changed])
    conditions = preproc._reader("nwb.read").read_session(path).conditions
    of_file = {name: n for name, n in zip(conditions["condition"].tolist(), conditions["n_trials"].tolist(),
                                          strict=True) if n}
    assert collections.Counter(task.trials["condition"].tolist()) == of_file
    declare(tmp_path / "xtasks", name, "behavior_summary", "session_stats", "outcome_grid")
    folder = _analyze(path, tmp_path)
    (row,) = json.loads((folder / "manifest.json").read_text())["tasks"]
    assert any(note.startswith("its runs also hold 1 trial(s) ended because another animal came to the screen")
               for note in row["notes"])
    numbers = {block: json.loads((folder / name / block / "numbers.json").read_text())
               for block in ("behavior_summary", "session_stats", "outcome_grid")}
    assert [numbers["behavior_summary"]["metrics"][key] for key in ("n_trials", "percent_correct")] == [2, 1.0]
    assert numbers["session_stats"]["metrics"]["total_trials"] == 2
    assert sum(cell["n"] for cell in numbers["outcome_grid"]["tables"]["cells"]) == 2
    assert "animal_changed" not in json.dumps([block["tables"] for block in numbers.values()])


def test_a_condition_s_settings_are_not_read_from_a_trial_ended_by_another_animal(frozen, monkeypatch):
    """A setting one value on each counted trial of the condition is its constant, whatever the
    uncounted trial, given the same condition here, had."""
    path = _file(frozen, 2, "kiosk-day")
    trials = dict(preproc._reader("nwb.read").read_session(path).trials)
    first = trials["condition"][0]
    trials |= {"condition": np.array([first] * 3, dtype=object), "setting_ring": np.array([8.0, 99.0, 8.0])}
    view = _read_as(monkeypatch, path, trials=trials)
    assert view.trials["outcome"].tolist()[1] == "animal_changed"
    assert view.conditions[first]["ring"] == 8.0


def test_a_pupil_in_pixels_is_labeled_and_compared_with_nothing(frozen, tmp_path):
    """Through a whole run: watched, held to a bound and drawn in the history, with nothing made of it."""
    path = _file(frozen, 1, "eye")
    (name,) = preproc.open_nwb(path).tasks()
    code = int(preproc.open_nwb(path).for_task(name).events["code"][0])
    watched = "eye_dynamics.pupil_baseline"
    declare(tmp_path / "xtasks", name, extra=f"""
[[blocks]]
name = "eye_dynamics"
[blocks.settings]
epochs = {{ early = {{ align_code = {code}, start_s = 0.0, stop_s = 0.1 }}, late = {{ align_code = {code}, start_s = 0.1, stop_s = 0.2 }} }}
pupil_baseline = "early"

[[blocks]]
name = "history"
[blocks.settings]
series = ["{watched}"]

[[expectations]]
id = "a_size"
metric = "{watched}"
at_least = 1.0
basis = "engineering: a test"
""")
    declaration = tmp_path / "xtasks" / "tasks" / name / "analysis.toml"
    declaration.write_text(declaration.read_text().replace("blocks = []\n", f"[flags]\nwatch = ['{watched}']\n"))
    folder = _analyze(path, tmp_path) / name
    report = json.loads((folder / "report.json").read_text())
    numbers = json.loads((folder / "eye_dynamics" / "numbers.json").read_text())
    pixels = "pixels, relative and unchecked"
    assert numbers["metrics"]["pupil_baseline"] > 0
    assert {numbers["units"][key] for key in ("pupil_baseline", "pupil_change")} == {pixels}
    assert numbers["session_only"] == ["pupil_baseline", "pupil_change"]
    assert {row["unit"] for row in numbers["tables"]["pupil_by_group"]} == {pixels}
    (course,) = [figure for block in report["blocks"] for figure in block["figures"]
                 if figure["name"] == "pupil_time_course"]
    assert pixels in course["alt"]
    nothing = f"its unit here is {pixels}, so it means something within this session alone and is compared with nothing"
    assert (report["flags"], report["flag_notes"]) == ([], [f"{watched}: {nothing}"])
    (held,) = report["expectations"]
    assert (held["result"], held["reason"], held["value"]) == ("not_evaluable", nothing, None)
    history = json.loads((folder / "history" / "numbers.json").read_text())
    assert [row[watched] for row in history["tables"]["series"]] == [None]


def _analyze(path: Path, tmp_path: Path) -> Path:
    assert cli.main(["run", "--nwb", str(path), "--xtasks", str(tmp_path / "xtasks"),
                     "--reports", str(tmp_path / "reports")]) == 0
    (folder,) = (tmp_path / "reports").glob("*/*/")
    return folder


def test_tokens_paid_out_are_in_the_fluid_commanded(frozen, tmp_path):
    """Layout 5's `rewards`: 0.2, 0.3 and 0.4 mL on three trials' lines, the last holding an
    exchange's 0.2, and 0.2 mL a person paid out of the tokens held, on no line."""
    declare(tmp_path / "xtasks", "rf_map", "session_stats")
    folder = _analyze(_file(frozen, 5, "rewards"), tmp_path)
    metrics = json.loads((folder / "rf_map" / "session_stats" / "numbers.json").read_text())["metrics"]
    assert metrics["fluid_trials_ml"] == pytest.approx(0.9) and metrics["fluid_manual_ml"] == 0
    assert metrics["fluid_other_ml"] == pytest.approx(0.2)
    assert metrics["fluid_commanded_ml"] == pytest.approx(1.1)


def test_an_exchange_on_a_trial_with_no_line_is_in_the_fluid_commanded(frozen, monkeypatch):
    """The same file with its third trial cut before its line was written: the trial is still in the
    file, by its strobes, but no line holds the 0.2 mL exchanged on it."""
    path = _file(frozen, 5, "rewards")
    view = _read_as(monkeypatch, path, trials=_trials_without(path, 2))
    assert len(view.trials) == 5 and view.trials["rig_outcome"].tolist()[2] is None
    (name,) = view.tasks()
    metrics = SessionStats().run(view.for_task(name), SessionStats.Settings(), Past.empty()).metrics
    assert metrics["fluid_trials_ml"] == pytest.approx(0.5)
    assert metrics["fluid_other_ml"] == pytest.approx(0.4)
    assert metrics["fluid_commanded_ml"] == pytest.approx(0.9)


def test_a_partial_total_is_shown_and_compared_with_nothing(frozen, tmp_path, monkeypatch):
    """Through a whole run: watched, and drawn in the history."""
    path = _file(frozen, 5, "rewards")
    watched = "session_stats.fluid_commanded_ml"
    declare(tmp_path / "xtasks", "rf_map", "session_stats",
            extra=f'[[blocks]]\nname = "history"\n[blocks.settings]\nseries = ["{watched}"]\n'
                  f"[flags]\nwatch = ['{watched}']\n")
    _read_as(monkeypatch, path, trials=_trials_without(path, 2))
    folder = _analyze(path, tmp_path) / "rf_map"
    numbers = json.loads((folder / "session_stats" / "numbers.json").read_text())
    assert numbers["metrics"]["fluid_commanded_ml"] == pytest.approx(0.9)
    assert (numbers["metrics"]["n_fluid_known"], numbers["metrics"]["total_trials"]) == (4, 5)
    assert numbers["lower_bounds"] == ["fluid_commanded_ml", "fluid_trials_ml", "n_rewarded"]
    report = json.loads((folder / "report.json").read_text())
    assert (report["flags"], report["flag_notes"]) == ([], [
        f"{watched}: only the least it can be is known (at least {numbers['metrics']['fluid_commanded_ml']!r}), since "
        "some of what it counts is not known"])
    history = json.loads((folder / "history" / "numbers.json").read_text())
    assert [row[watched] for row in history["tables"]["series"]] == [None]


def test_fluid_the_record_does_not_hold_is_missing_not_none_given(frozen):
    """The kiosk's day writes no fluid on any line: how much it gave is not known, and not 0."""
    view = preproc.open_nwb(_file(frozen, 2, "kiosk-day"))
    (name,) = view.tasks()
    result = SessionStats().run(view.for_task(name), SessionStats.Settings(), Past.empty())
    assert {key: result.metrics[key] for key in ("n_rewarded", "fluid_trials_ml", "fluid_other_ml",
                                                 "fluid_commanded_ml")} == dict.fromkeys(
        ("n_rewarded", "fluid_trials_ml", "fluid_other_ml", "fluid_commanded_ml"))
    assert result.metrics["fluid_manual_ml"] == 0.0  # its controls are known: none was a reward
    assert any("no trial has its fluid recorded, so the fluid commanded on trials, the fluid commanded and the "
               "rewarded trials are not given" in note for note in result.notes)
    over_time = result.tables["over_time"].rows()
    assert sum(row["trials"] for row in over_time) == 2
    assert {row["rewards"] for row in over_time} == {None}
    (figure,) = result.figures
    assert "rewarded trials are not known" in figure.alt and "0 rewarded" not in figure.alt
    assert figure.title == "Trials over time"
    (axes,) = figure.figure.axes
    assert axes.get_legend_handles_labels()[1] == ["Trials"] and polish_problems(figure.figure) == []


EVERY = """
[[blocks]]
name = "behavior_summary"
[[blocks]]
name = "session_stats"
[[blocks]]
name = "outcome_grid"
[blocks.settings]
by = ["condition", "block_type"]
[[blocks]]
name = "reaction_times"
[blocks.settings]
go_code = 32
[[blocks]]
name = "eye_dynamics"
[blocks.settings]
epochs = { early = { align_code = 32, start_s = 0.0, stop_s = 0.5 }, late = { align_code = 32, start_s = 0.5, stop_s = 1.0 } }
pupil_baseline = "early"
"""


@pytest.mark.parametrize("layout, case", ALL)
def test_wlxgo_run_reports_on_every_frozen_file(frozen, tmp_path, layout, case):
    """The whole path on real files, on every layout: blocks reading the trials, the events, the
    detections, the pupil and the records. Each trial's start stands in for its go, since the
    synthetic files strobe none."""
    path = _file(frozen, layout, case)
    view = preproc.open_nwb(path)
    for task in view.tasks():
        declare(tmp_path / "xtasks", task).write_text(
            f'format = 1\ntask = "{task}"\ntitle = "A test"\ndesigned_by = ["a builder"]\n' + EVERY, encoding="utf-8")
    folder = _analyze(path, tmp_path)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert (manifest["identifier"], manifest["source"]) == (view.identity.identifier, "nwb")
    assert manifest["demo"] is view.identity.demo
    assert [row["task"] for row in manifest["tasks"]] == view.tasks()
    assert {row["status"] for row in manifest["tasks"]} == {"analyzed"}
    for row in manifest["tasks"]:
        entries = json.loads((folder / row["report"]).read_text())["blocks"]
        assert [entry for entry in entries if entry["status"] == "failed"] == []
        assert [entry["name"] for entry in entries if entry["status"] == "ran"] == [
            "behavior_summary", "session_stats", "outcome_grid"] + (
            ["reaction_times", "eye_dynamics"] if view.eye is not None and view.eye.detections else [])
