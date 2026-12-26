"""The single import point: the one module that imports wl-xsavefile (wl-xpreproc until 2026-12-24).

`PREPROC` is the one place wl-xsavefile's import name is written, so each of its two
renames changed one line here; its old import names are aliases it keeps for now, and are written
nowhere in this package. Its readers are imported when a function here needs them,
never when this module is imported: wl-xsavefile is a checkout, not an installed dependency, and
`open_nwb` must raise its own error, not an `ImportError`. `tests/test_preproc.py` holds every
other module to this, with the parser.

**`open_nwb` is the production entry**, through wl-xsavefile's published reader (`nwb/read.py`,
its `nwb-reader` artifact), which reads every layout it has a branch for (1 to 7 at the pin) and
refuses any other file. Its refusal comes out as `ReadRefused` here, with its own message, so no
caller names wl-xsavefile's; `nwb_datetime` reads a file's date alone. What the mapping settles:

- **The trial's outcome is the rig's word** (`rig_outcome`) where the file has it; else the word the
  stream strobed, as `strobed_<outcome>`, with a note: such a trial is not scored (`session`).
- **A session with the rig's trial record and no controls table made no controls** (the table is
  absent then, by the layout), so the view's is empty; one without the record knows nothing of
  them, and the view's is None. So for the parameter changes.
- **A text column's `''` is a missing value**, and a setting's is read from its JSON text.
- **The events are the stream's plain codes**: a row whose code introduces a payload (an `Escape`:
  a trial's number, a block's, a run's) is no event of a task, as in `read_rig_session`.
- **What only a newer layout says is missing in an older file** (layout 7's: a trial's `rig_rt_s`, a
  run's `software`), and in a newer one whose record does not say it. Both are passed through as
  they stand, and no block reads either (`reaction_times` says why not the first).
- **The pupil is wl-xeyes' `pupil_mm`, or the longer axis in each row of the older tracker's files**,
  in camera pixels, relative and unchecked (`PUPIL_AXES`); an axis missing or 0 is no pupil.

**`read_rig_session` reads a wl-xcon session folder through wl-xsavefile's own DB-free readers**,
for tests and sample reports: `events.rigruns.read_rig_runs`, `events.rigtrials.read_rig_trials`
and `events.rigsession.read_rig_session` for the record, and the strobed words decoded by
`contracts.events.decode_stream` and assembled by `events.assemble.assemble`, as wl-xcon's
`tools/fuzz_sessions.py` does (its imports at lines 128-134, used at 1078-1090 on its `paradigms`
branch at `f9be72dd`); its training records are timed by `events.rigtiming`, as there.

- **Times are session seconds on the rig's clock**: each word's `at` in `xcon/words.jsonl` (the
  rig's anchored wall clock), less the first word's. `identity.session_datetime` is that first
  word's instant, in UTC. wl-xsavefile has no reader of `words.jsonl`: its rows are
  `{"at", "n", "process", "word"}`, read here in the file's order.
- **An event's trial is the trial open where it sits in the stream**, from its `TRIAL_START` to its
  `TRIAL_END`, its number from the `TRIAL_NUMBER` payload, as `assemble` numbers trials: by the
  stream, never by time (a fuzzed session stamps many words with one instant). -1 outside every
  trial. A trial's block, and a block's run, are found the same way.
- **The trial's outcome is the rig's word** (`trials.jsonl`), and `rig_outcome` equals it.
- **A trial of an eye-calibration interlude** (`interlude`, "eye_calibration") is no trial of the task
  it interrupted, and one ended `animal_changed` counts for no animal, so no setting or condition is
  read from either, as in the file.
- `identity.source` is `"rig_record"`, and every report built from one says so (the plan's Global
  Constraints: only canonical NWB files are analyzed in production).
"""

from __future__ import annotations

import datetime as dt
import importlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import numpy as np

from wl_xgameover import session
from wl_xgameover.session import EyeView, Identity, SessionView, split_settings
from wl_xgameover.table import Table

#: wl-xsavefile's import name, written here and nowhere else.
PREPROC = "wl_xsavefile"

#: Where wl-xcon keeps a session's record, and its strobed words there.
XCON = "xcon"
WORDS = "words.jsonl"

#: `software` is the rig program that ran the run, as JSON text (its name, version, commit, and whether
#: it ran exactly that commit's files); missing where the record does not say.
RUN_COLUMNS = ("run_number", "start_s", "stop_s", "task", "task_hash", "task_file", "plan", "config",
               "config_version", "stop_kind", "marked_bad", "works_run_id", "software")
BLOCK_COLUMNS = ("block_id", "run_number", "block_type", "start_s", "stop_s", "n_trials")
#: `eased` is 1 where the trial's line names a setting a person's live change eased (wl-xcon's C3;
#: the rig leaves such a trial out of its bar to move up), else 0, a line that does not say too.
#: `rig_rt_s` is the rig's own online estimate of the reaction time, by its count of frames; missing
#: where the trial had none or the record does not say.
TRIAL_COLUMNS = ("trial_id", "run_number", "block_id", "block_type", "start_s", "stop_s", "outcome", "rig_outcome",
                 "trial_kind", "stepped", "condition", "fluid_ml", "shaping", "eased", "rig_rt_s",
                 session.INTERLUDE, *session.ARRAY_COLUMNS)
#: The training records' columns. `run_number` is the session's run the row names (wl-xcon's run
#: index, read as each trial's is), -1 for none; a change's `kind` and `change` (the act it belongs
#: to, None where not recorded) are read from its stored line by wl-xsavefile's `change_fields`, under
#: the names its NWB file gives them (`nwb/rig_record.py` at `aa743b5`).
CONTROL_COLUMNS = ("time_s", "timed_by", "kind", "run_index", "run_number", "trial_index", "event_code", "detail",
                   "by_kind")
CHANGE_COLUMNS = ("time_s", "sequence", "name", "was", "now", "run_index", "run_number", "event_code", "by_kind",
                  "kind", "change")


EVENT_COLUMNS = ("time_s", "code", "trial_id")
DETECTION_COLUMNS = ("start_s", "stop_s", "label", "amplitude_deg", "peak_velocity_deg_s", "direction_deg",
                     "end_x_deg", "end_y_deg", "end_eccentricity_deg", "end_polar_deg", "flagged")
VALIDITY_COLUMNS = ("start_s", "stop_s", "label")
#: The file's names for the view's, where they differ.
_FILE_NAMES = {"start_s": "start_time", "stop_s": "stop_time", "time_s": "session_time", "timed_by": "time_source",
               "name": "setting"}
#: The pupil of the lab's own tracker's files: one column, in mm.
PUPIL_MM = "pupil_mm"
#: The pupil of the older tracker's files (OpenIris's): the two axes, in camera pixels, of the
#: ellipse fitted to it (wl-xsavefile's answer of 2026-12-25; its layout's description will say so at
#: its next change). **The longer of the two in each row is read**, never a fixed one: the measure
#: `pupil_mm` is, since an eye turned away shortens the other axis alone. **It is relative and
#: unchecked**: in the one real recording there is, the two axes are too unequal for either to be a
#: believable size. So it is compared within its session only (`EyeView.pupil_relative`).
PUPIL_AXES = ("PupilWidth", "PupilHeight")
PIXELS = "pixels, relative and unchecked"


class ReadRefused(RuntimeError):
    """wl-xsavefile's reader refused the file; the message is its own."""


def _reader(module: str) -> ModuleType:
    """One of wl-xsavefile's modules, by its name under the package."""
    return importlib.import_module(PREPROC + "." + module)


def _refusing(call: str, path: Path, *args: object):
    """The reader's `call` on `path`, its refusal raised as this module's."""
    reader = _reader("nwb.read")
    try:
        return getattr(reader, call)(Path(path), *args)
    except reader.ReadRefused as refused:
        raise ReadRefused(str(refused)) from refused


def nwb_datetime(path: Path) -> dt.datetime:
    """The session's start the canonical NWB file at `path` names, in UTC, and nothing else read."""
    return _refusing("read_identity", path).session_datetime


def _texts(values) -> list[str | None]:
    """A text column's values, `''` as None."""
    return [str(value) or None for value in values]


def _json(values) -> list[object]:
    """A JSON column's values, `''` as None."""
    return [json.loads(str(value)) if str(value) else None for value in values]


def _optional(table: Mapping[str, np.ndarray], name: str, n: int) -> list[object]:
    """A column the layout lets a file lack: its values, a text column's `''` as None; None for
    every row without it."""
    if name not in table:
        return [None] * n
    values = table[name]
    return _texts(values) if values.dtype.kind in "US" else values.tolist()


def _named(table: Mapping[str, np.ndarray], columns: tuple[str, ...]) -> Table:
    """`columns` of a file's table, under the view's names, a text column's `''` as None."""
    n = len(next(iter(table.values())))
    return Table({name: _optional(table, _FILE_NAMES.get(name, name), n) for name in columns})


def _nwb_runs(runs: Mapping[str, np.ndarray]) -> Table:
    held = _named(runs, RUN_COLUMNS)
    if "software" not in runs:
        return held
    # Read and written again, so a file's text and a record's object are one text, and `null` is missing.
    return Table({**{name: held[name] for name in held.columns},
                  "software": [session.as_held(value) for value in _json(runs["software"])]})


def _nwb_trials(held) -> tuple[Table, list[str]]:
    """The trials table, and the notes on it."""
    trials, blocks = held.trials, held.blocks
    n = len(trials["trial_id"])
    types = {} if blocks is None else dict(zip(blocks["block_number"].tolist(), _texts(blocks["block_type"]),
                                               strict=True))
    own, rig = _texts(trials["outcome"]), _optional(trials, "rig_outcome", n)
    notes = []
    if (unsaid := sum(word is None for word in rig)):
        notes.append(f"{unsaid} of {n} trials have no outcome in the rig's record, so none of them is scored; each "
                     f"keeps the outcome strobed, as {session.STROBED}<outcome>")
    fluid = _optional(trials, "fluid_ml", n)
    columns = {
        "trial_id": trials["trial_id"], "run_number": trials["run_number"], "block_id": trials["block_id"],
        "block_type": [types.get(block) for block in trials["block_id"].tolist()],
        "start_s": trials["start_time"], "stop_s": trials["stop_time"],
        "outcome": [session.strobed(word) if said is None else said for said, word in zip(rig, own, strict=True)],
        "rig_outcome": rig, "trial_kind": _optional(trials, "trial_kind", n),
        "stepped": trials["stepped"] if "stepped" in trials else np.full(n, -1),
        "condition": trials["condition"].astype(object), "fluid_ml": fluid,
        "shaping": _optional(trials, "shaping", n),
        "eased": np.array([value is not None for value in _optional(trials, "eased", n)], dtype=np.int64),
        "rig_rt_s": _optional(trials, "rig_rt_s", n),
        session.INTERLUDE: _optional(trials, session.INTERLUDE, n), "trial_number": trials["trial_id"],
    }
    arrays = nwb_array_columns(trials["trial_id"], _rows(held.stimuli), _rows(held.stimulus_objects))
    columns |= {name: [row[name] for row in arrays] for name in session.ARRAY_COLUMNS[1:]}
    columns |= {session.SETTING_PREFIX + name: [session.as_held(value) for value in values]
                for name, values in _settings_columns(trials).items()}
    return Table(columns), notes


def _rows(table: Mapping[str, np.ndarray] | None) -> list[dict[str, object]]:
    if table is None:
        return []
    return [dict(zip(table, row, strict=True)) for row in zip(*(table[name].tolist() for name in table), strict=True)]


def _nwb_blocks(blocks: Mapping[str, np.ndarray] | None) -> Table:
    if blocks is None:
        return Table.from_rows([], columns=BLOCK_COLUMNS)
    return _named({"block_id": blocks["block_number"], **blocks}, BLOCK_COLUMNS)


def _nwb_events(events: Mapping[str, np.ndarray]) -> Table:
    """The plain codes, in the stream's order, each with the trial it sits in."""
    escapes = [int(code) for code in _reader("contracts.events").Escape]
    order = np.argsort(events["stream_index"], kind="stable")
    order = order[~np.isin(events["code"][order], escapes)]
    return Table({"time_s": events["start_time"][order], "code": events["code"][order],
                  "trial_id": events["in_trial"][order]})


def _nwb_records(held) -> tuple[Table | None, Table | None]:
    """The controls and the parameter changes: without the table, none made when the file has the
    rig's trial record, and None, not known, when it has not."""
    recorded = "rig_outcome" in held.trials
    #: The file names no run index of the rig's own and no code a row strobed.
    own = ("run_index", "event_code")
    controls = tuple(name for name in CONTROL_COLUMNS if name not in own)
    changes = tuple(name for name in CHANGE_COLUMNS if name not in own)
    out = []
    for table, columns in ((held.controls, controls), (held.parameter_changes, changes)):
        if table is None:
            out.append(Table.from_rows([], columns=columns) if recorded else None)
            continue
        if "sequence" in table:  # -1 for a change that strobed nothing, which has none
            table = {**table, "sequence": np.where(table["sequence"] == -1, np.nan, table["sequence"])}
        out.append(_named(table, columns))
    return tuple(out)


def _settings_columns(trials: Mapping[str, np.ndarray]) -> dict[str, list[object]]:
    """Each setting that varied across the file's trials: its value on each, None where it has none."""
    found = {}
    for name in sorted(name for name in trials if name.startswith(session.SETTING_PREFIX)):
        values = trials[name]
        found[name.removeprefix(session.SETTING_PREFIX)] = (
            [_missing(value) for value in values.tolist()] if values.dtype.kind == "f" else _json(values))
    return found


def _nwb_conditions(held) -> dict[str, dict[str, object]]:
    """Each condition's settings that are one value on every one of its trials, as `split_settings`
    makes them. The file's own `settings` are over the trials where the value was the condition's,
    so a setting that varied is read from the trials' columns instead; one that never varied but was
    drawn or held by a person on some trials is read from the file's summary of those (`drawn`,
    `live`), whose one value it is."""
    table, trials = held.conditions, held.trials
    if table is None:
        return {}
    varied = _settings_columns(trials)
    aside = _optional(trials, session.INTERLUDE, len(trials["trial_id"]))
    rows: dict[str, list[int]] = {}
    ended = _optional(trials, "rig_outcome", len(trials["trial_id"]))
    for row, (condition, interlude, outcome) in enumerate(zip(trials["condition"].tolist(), aside, ended, strict=True)):
        if session.is_counted(interlude, outcome):
            rows.setdefault(condition, []).append(row)
    out = {}
    for entry in _rows(table):
        settings = {}
        for summary in ("live", "drawn"):
            for name, said in (json.loads(entry.get(summary) or "null") or {}).items():
                one = said["values"][:1] if "values" in said else [said[key] for key in ("min", "from") if key in said]
                settings |= {name: value for value in one}
        settings |= json.loads(entry["settings"] or "null") or {}
        settings = {name: value for name, value in settings.items() if name not in varied}
        for name, values in varied.items():
            own = [values[row] for row in rows.get(entry["condition"], [])]
            if own and None not in own and all(value == own[0] for value in own):
                settings[name] = own[0]
        out[entry["condition"]] = settings
    return out


def _nwb_pupil(path: Path, held) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], str]:
    """Each eye's pupil, one number a sample, and its unit ("" with no series). A sample with an axis
    missing or not above 0 has no pupil."""
    pupil, unit = {}, ""
    for eye in ("left", "right"):
        info = held.series.get(f"pupil_{eye}")
        if info is None:
            continue
        columns, unit = ((PUPIL_MM,), "mm") if PUPIL_MM in info.columns else (PUPIL_AXES, PIXELS)
        series = _refusing("read_series", path, info.name)
        values = np.asarray(series.values, dtype=np.float64).reshape(len(series.times), -1)
        axes = values[:, [series.columns.index(name) for name in columns]]
        pupil[eye] = (np.asarray(series.times, dtype=np.float64),
                      np.where((axes > 0).all(axis=1), axes.max(axis=1), np.nan))
    return pupil, unit


def _nwb_eye(path: Path, held) -> EyeView | None:
    """The file's eye data, None when it has none of any kind."""
    if not (held.detections or held.validity or held.series):
        return None
    pupil, unit = _nwb_pupil(path, held)
    return EyeView(detections={key: _named(table, DETECTION_COLUMNS) for key, table in held.detections.items()},
                   pupil=pupil, pupil_unit=unit, pupil_relative=unit == PIXELS,
                   validity={eye: _named(table, VALIDITY_COLUMNS) for eye, table in held.validity.items()})


def open_nwb(path: Path) -> SessionView:
    """The canonical NWB file at `path`, through wl-xsavefile's published reader; `ReadRefused`
    when the reader refuses it."""
    held = _refusing("read_session", path)
    said = held.identity
    trials, notes = _nwb_trials(held)
    controls, changes = _nwb_records(held)
    identity = Identity(
        identifier=said.identifier, subject=said.subject, session_id=said.session_id,
        session_datetime=said.session_datetime, rig=said.rig, montage_id=said.montage_id,
        activation_id=said.activation_id, supersedes_activation_id=said.supersedes_activation_id,
        demo=said.demo is not None, source="nwb")
    return SessionView(identity=identity, runs=_nwb_runs(held.runs), blocks=_nwb_blocks(held.blocks), trials=trials,
                       conditions=_nwb_conditions(held), events=_nwb_events(held.task_events), controls=controls,
                       parameter_changes=changes, eye=_nwb_eye(path, held), notes=tuple(notes))


def _words(path: Path) -> tuple[list[tuple[float, int]], list[str]]:
    """`(at, word)` for each row of `words.jsonl` in the file's order, and the rows left out."""
    if not path.is_file():
        return [], []
    words, problems = [], []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = None
        at, word = (row.get("at"), row.get("word")) if isinstance(row, dict) else (None, None)
        if (isinstance(at, bool) or not isinstance(at, (int, float)) or not math.isfinite(at)
                or isinstance(word, bool) or not isinstance(word, int)):
            problems.append(f"{WORDS} line {number}: not a word with its instant, so it is left out")
            continue
        words.append((float(at), word))
    return words, problems


def _walk(decoded: list, contract: ModuleType) -> tuple[list[dict], dict[int, int], dict[int, int]]:
    """The stream's simple events with the trial each sits in (-1 for none), each trial's block,
    and each block's run, by position in the stream."""
    events: list[dict] = []
    trial_block: dict[int, int] = {}
    block_run: dict[int, int] = {}
    opened: int | None = None  # where in `events` the open trial began
    trial, block, run = -1, -1, -1
    for event in decoded:
        if isinstance(event, contract.PayloadEvent):
            if event.escape is contract.Escape.TRIAL_NUMBER:
                trial = (event.words[0] << 16) | event.words[1]
                trial_block.setdefault(trial, block)
                for earlier in events[opened if opened is not None else len(events):]:
                    earlier["trial_id"] = trial
            elif event.escape is contract.Escape.BLOCK_START:
                block = event.words[0]
                block_run.setdefault(block, run)
            elif event.escape is contract.Escape.RUN_START:
                run = event.words[0]
            continue
        if not isinstance(event, contract.SimpleEvent):
            continue
        if event.code == contract.Marker.TRIAL_START:
            opened, trial = len(events), -1
        events.append({"time_s": event.time_s, "code": event.code, "trial_id": trial})
        if event.code == contract.Marker.TRIAL_END:
            opened, trial = None, -1
    return events, trial_block, block_run


def _code(code: int | None) -> int:
    """A record's strobed code, -1 where it strobed none or does not say."""
    return -1 if code is None else code


def _stop(end_s: float | None, last_s: float) -> float:
    """Where a measured span stopped: its end code, or its last event when it sent none."""
    return last_s if end_s is None else end_s


def _rig_array(stimuli, says_drawn: bool) -> dict[str, object]:
    """A trial's array columns from its line's `stimuli` (wl-xsavefile's `Stimulus` entries): the one
    `show` entry with objects of its own, read by `session.array_columns`."""
    arrays = [stimulus for stimulus in stimuli or () if stimulus.kind == "show" and stimulus.objects]
    if len(arrays) != 1:
        return session.array_columns(None, (), says_drawn)
    (array,) = arrays
    drawn = [array.objects_as_drawn[index].drawn if index < len(array.objects_as_drawn) else None
             for index in range(len(array.objects))]
    return session.array_columns(array.target, [(place.polar, place.eccentricity, shown)
                                                for place, shown in zip(array.objects, drawn, strict=True)],
                                 says_drawn)


def _missing(value: object) -> object:
    """A number from an NWB table, None where the table writes its missing value (NaN, or -1)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value


def nwb_array_columns(trial_ids, stimuli, objects) -> list[dict[str, object]]:
    """Each trial's array columns, in the order of `trial_ids`, from the canonical NWB's `stimuli`
    and `stimulus_objects` rows as wl-xsavefile writes them (`nwb/stimuli.py` and the tables'
    columns in `nwb/rig_record.py` at `aa743b5`): the one `show` entry of a trial with objects
    drawn once (`eye` ""), its `target` (-1 for none), each object's `polar_deg` and
    `eccentricity_deg` (NaN for none) and, where the session writes it, `drawn` (1, 0, -1 for not
    known). The NWB half of `read_rig_session`'s columns; a test holds the two halves to one answer."""
    rows = [dict(row) for row in objects]
    says_drawn = any("drawn" in row for row in rows)
    placed: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        if row.get("eye", "") == "":
            placed.setdefault((int(row["trial_id"]), int(row["entry"])), []).append(row)
    arrays: dict[int, list[tuple[dict, list[dict]]]] = {}
    for entry in stimuli:
        key = (int(entry["trial_id"]), int(entry["entry"]))
        if entry.get("kind") == "show" and key in placed:
            arrays.setdefault(key[0], []).append((entry, sorted(placed[key], key=lambda row: int(row["object"]))))
    out = []
    for trial_id in trial_ids:
        found = arrays.get(int(trial_id), [])
        if len(found) != 1:
            out.append(session.array_columns(None, (), says_drawn))
            continue
        ((entry, places),) = found
        out.append(session.array_columns(
            int(entry["target"]),  # -1, none, is a place no array holds
            [(_missing(row.get("polar_deg")), _missing(row.get("eccentricity_deg")),
              {1: True, 0: False}.get(row.get("drawn", -1))) for row in places], says_drawn))
    return out


def read_rig_session(session_dir: Path, subject: str, *, identifier: str) -> SessionView:
    """The wl-xcon session at `session_dir` (the folder holding `xcon/`), for animal `subject`,
    as a `SessionView` keyed by `identifier`."""
    session_dir = Path(session_dir)
    contract = _reader("contracts.events")
    rig_runs = _reader("events.rigruns").read_rig_runs(session_dir, subject)
    if rig_runs is None:
        raise FileNotFoundError(f"{session_dir} holds no {XCON}/runs.jsonl, so it is no wl-xcon session record")
    record = _reader("events.rigtrials").read_rig_trials(session_dir, subject)
    rig_trials = () if record is None else record.trials
    described = _reader("events.rigsession").read_rig_session(session_dir, subject)
    words, problems = _words(session_dir / XCON / WORDS)
    zero = words[0][0] if words else 0.0
    decoded = contract.decode_stream([(at - zero, word) for at, word in words])
    assembly = _reader("events.assemble").assemble(decoded)
    events, trial_block, block_run = _walk(decoded, contract)

    runs_measured = {}
    for run in assembly.runs:
        runs_measured.setdefault(run.run_number, (run.start_s, run.end_s, _stop(run.end_s, run.last_s)))
    runs = Table.from_rows(
        [{"run_number": run.number, "start_s": runs_measured.get(run.number, (None,) * 3)[0],
          "stop_s": runs_measured.get(run.number, (None,) * 3)[2], "task": run.task, "task_hash": run.task_hash,
          "task_file": run.task_file, "plan": run.plan, "config": run.config, "config_version": run.config_version,
          "stop_kind": run.stop_kind, "marked_bad": False, "works_run_id": None,
          "software": session.as_held(run.software)} for run in rig_runs.runs],
        columns=RUN_COLUMNS)

    timed = {trial.trial_id: trial for trial in reversed(assembly.trials)}
    says_drawn = any("object_drawn" in stimulus.carries for trial in rig_trials for stimulus in trial.stimuli or ())
    rows, conditions, params = [], [], []
    for trial in rig_trials:
        span = timed.get(trial.number)
        block_id = trial_block.get(trial.number, -1)
        rows.append({"trial_id": trial.number,
                     "run_number": -1 if trial.run is None else rig_runs.run_numbers.get(trial.run, trial.run + 1),
                     "block_id": block_id, "block_type": trial.block,
                     "start_s": None if span is None else span.start_s, "stop_s": None if span is None else span.end_s,
                     "outcome": trial.outcome, "rig_outcome": trial.outcome, "trial_kind": trial.trial_kind,
                     "stepped": -1 if trial.stepped is None else int(trial.stepped), "condition": trial.condition,
                     "fluid_ml": trial.fluid_ml, "shaping": trial.shaping, "eased": int(bool(trial.eased)),
                     "rig_rt_s": trial.rig_rt_s,
                     session.INTERLUDE: trial.interlude,
                     "trial_number": trial.number,
                     **_rig_array(trial.stimuli, says_drawn)})
        if session.is_counted(trial.interlude, trial.outcome):
            conditions.append(trial.condition)
            params.append(trial.params)
    settings, constants = split_settings(conditions, params)
    own = [row for row in rows if session.is_counted(row[session.INTERLUDE], row["outcome"])]
    for position, row in enumerate(own):
        row.update({name: values[position] for name, values in settings.items()})
    trials = Table.from_rows(rows, columns=[*TRIAL_COLUMNS, *settings])

    blocks = Table.from_rows(
        [{"block_id": block.block_id, "run_number": block_run.get(block.block_id, -1),
          "block_type": next((row["block_type"] for row in rows if row["block_id"] == block.block_id), None),
          "start_s": block.start_s, "stop_s": _stop(block.end_s, block.last_s),
          "n_trials": sum(row["block_id"] == block.block_id for row in rows)} for block in assembly.blocks],
        columns=BLOCK_COLUMNS)

    rigtiming = _reader("events.rigtiming")
    rigrecords = _reader("events.rigrecords")
    records = rigrecords.read_rig_records(session_dir)
    timing = rigtiming.time_records(records, rigtiming.code_times(decoded), rigtiming.run_instants(
        rig_runs.runs, {number: (start, end) for number, (start, end, _) in runs_measured.items()}))
    # wl-xcon appends each file at its first row (`wl_xcon/record.py`), so a file not written is
    # none made, and wl-xsavefile's reader reads it as none: an empty table, never None.
    controls = Table.from_rows(
        [{"time_s": time_s, "timed_by": timed_by, "kind": row.kind, "run_index": row.run_index,
          "run_number": rig_runs.run_numbers.get(row.run_index, -1), "trial_index": row.trial_index,
          "event_code": _code(row.event_code), "detail": row.detail, "by_kind": row.by_kind}
         for row, (time_s, timed_by) in zip(records.controls, timing.controls, strict=True)], columns=CONTROL_COLUMNS)
    fields, field_problems = rigrecords.change_fields([row.row for row in records.changes])
    changes = Table.from_rows(
        [{"time_s": time_s, "sequence": row.sequence, "name": row.name, "was": row.was, "now": row.now,
          "run_index": row.run_index, "run_number": rig_runs.run_numbers.get(row.run_index, -1),
          "event_code": _code(row.event_code),
          "by_kind": row.by_kind, "kind": field.kind, "change": field.change}
         for row, time_s, field in zip(records.changes, timing.changes, fields, strict=True)], columns=CHANGE_COLUMNS)

    identity = Identity(
        identifier=identifier, subject=subject, session_id=session_dir.name,
        session_datetime=dt.datetime.fromtimestamp(zero, dt.timezone.utc) if words else None, rig=None,
        montage_id=None, activation_id=None, supersedes_activation_id=None,
        demo=described is not None and described.demo is not None, source="rig_record")
    notes = (*rig_runs.problems, *(() if record is None else record.problems),
             *(() if described is None else described.problems), *problems,
             *(f"decode: {error.reason} at {error.time_s:.6f} s" for error in assembly.errors), *timing.problems,
             *field_problems)
    return SessionView(identity=identity, runs=runs, blocks=blocks, trials=trials, conditions=constants,
                       events=Table.from_rows(events, columns=("time_s", "code", "trial_id")), controls=controls,
                       parameter_changes=changes, notes=tuple(notes))
