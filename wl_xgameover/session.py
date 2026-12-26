"""The session model: one file's data, whatever its source, and one task's slice of it.

`SessionView` is wl-xgameover's own plain-data model of a file (the plan's "The session model"). The
column names are wl-xsavefile's own, from `nwb/intervals.py`, `nwb/trial_record.py`,
`nwb/run_record.py` and `nwb/eye_events.py` at `aa743b5`; `preproc.py` maps its readers' names
onto them. Plain frozen dataclasses over `Table`s, not pydantic models: the model holds numpy
arrays, and nothing here is exported as a schema (the report's models are, in `report.py`).

**A task is known by its declared name.** wl-xcon's paradigm build records a run's `task` as the
task's declared name, under its one name rule (`wl_xcon/task.py::NAME_RULE`, the paradigms design
section 3.1). A start row written before it held the task file's path. Such a run's task is read as
the stem of its `task_file` or path, as wl-xcon's own session counts do (`wl_xcon/levels.py::
task_name`), and `task_notes()` says so, for the report to carry.

**A slice leaves runs out, and names each one** (the plan's Review Focus 2). A run marked bad is
left out unless asked for, and so is a run not among those selected. Each is an `Exclusion`.

**A slice's trials are its task's own.** Eye-calibration dots shown again partway through a run
(wl-xcon's interlude) are trials of that run in the record, and no trial of its task: they are in
none of its conditions, so in no block's counts, and are held apart as `TaskSlice.interludes`, for
what they are still part of (the fluid the run commanded).

**A trial ended because another animal came to the screen counts for neither animal** (`outcome`
`animal_changed`, a kiosk's; the PI's kiosk design, wl-xcon's
`2026-12-06-kiosk-several-animals-design.md` section 5.3), as the rig counts none (`wl_xcon/kiosk.py`)
and wl-xsavefile's condition counts hold none. It is held apart too, as `TaskSlice.uncounted`. **One
ended `left`, the animal walking away, is that animal's own trial**: it stays, counted among the
trials, and is neither right nor wrong (the same section, and wl-xcon's `task.staircase_verdict`).

**A trial without the rig's own outcome is not scored at all.**
- *Decided:* 2026-12-25, an engineering default, not the PI's: a trial the rig's record has no
  outcome for (`rig_outcome` missing: a line never written, as when a crash cut the trial) counts
  neither right nor wrong, whatever it strobed. The strobed vocabulary is shorter: its `abort`
  covers trials the rig scores wrong and trials it does not score, so taking it for the rig's word
  moves the score, and leaving out only the unclear ones would push the score up.
- *Where:* such a trial keeps its strobed outcome under a word of its own, `strobed_<outcome>`
  (`strobed`), which is in no block's `correct`, `answered` or `outcomes`. It stays among the trials
  and in every count of them. A block that scores answers `needs` `rig_outcomes` (`has_rig_outcomes`):
  its numbers and its task's row say how many trials were not scored and why, and with no rig
  outcome at all it is skipped, so nothing resting on it is evaluable.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import PurePosixPath

import numpy as np

from wl_xgameover.table import Table, plain

#: wl-xcon's one name rule for paradigms, tasks and configs (`wl_xcon/task.py::NAME_RULE`,
#: `NAME_MIN`, `NAME_MAX` on its `paradigms` branch at `f9be72dd`), read with `fullmatch`.
NAME_RULE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")
NAME_MIN = 2
NAME_MAX = 48


def is_name(text: object) -> bool:
    """Whether `text` is a name under `NAME_RULE`, `NAME_MIN` to `NAME_MAX` characters."""
    return isinstance(text, str) and NAME_MIN <= len(text) <= NAME_MAX and NAME_RULE.fullmatch(text) is not None

#: Where a view came from: a canonical NWB file (production), a rig record read through
#: wl-xsavefile's readers (tests and sample reports), `sim.py`, or wl-xlivefeed's live stream of the
#: rig's trial lines (its ask XE4). A live view cannot know `session_datetime` (when its lines
#: carry no date), `rig`, `montage_id`, `activation_id` or `supersedes_activation_id`; each is
#: None there, and `report.ReportManifest` accepts None for each.
SOURCES = ("nwb", "rig_record", "sim", "live_stream")


@dataclasses.dataclass(frozen=True)
class Identity:
    """Which file this is. `synthetic` names each part of the view that `sim.py` made up
    (`"session"`, `"eye"`), so a report built on it can say so."""

    identifier: str
    subject: str
    session_id: str
    session_datetime: dt.datetime | None
    rig: str | None
    montage_id: str | None
    activation_id: int | None
    supersedes_activation_id: int | None
    demo: bool
    source: str
    synthetic: tuple[str, ...] = ()


#: The trial's array, as columns of the trials table (wl-xlivefeed's ask XE2), after the record's own
#: columns on every path (the rig record, the NWB, `sim.py`, the live stream):
#: - `trial_number`: the line's own, counted from 1 across the session (the trial's `trial_id`), so a
#:   live row and an offline row join on it;
#: - `target_place`: the index, among the array's places, of the one the trial declares the target;
#: - `target_direction_deg` and `target_eccentricity_deg`: that place's true polar angle and
#:   eccentricity, as the record writes them (wl-xcon's `direction`, wl-xsavefile's `polar`);
#: - `set_size`: the objects the array drew. **A place left empty (`drawn` false, a `Blank`) is not
#:   counted**; a task whose set size is a setting also has `setting_set_size`, which may count both.
#: A trial with no array, or more than one (which names no one target), has all four null; a catch
#: (an array found by none, `target` null) has the three target columns null and its `set_size`;
#: an array whose places could not be resolved (`objects` null) has all four null; and a place
#: whose `drawn` is not known, in a session whose record says it, makes `set_size` null. A per-eye
#: array has no places of its own (each eye's are its own), so its four are null.
ARRAY_COLUMNS = ("trial_number", "target_place", "target_direction_deg", "target_eccentricity_deg", "set_size")

#: The trial column naming the interlude a trial belongs to (`"eye_calibration"`), missing for a
#: trial of the task. A view whose source knows no interludes has no such column.
INTERLUDE = "interlude"

#: The outcome of a trial that counts for no animal (the module's docstring).
ANIMAL_CHANGED = "animal_changed"


def is_counted(interlude: object, outcome: object) -> bool:
    """Whether a trial is one of its task's and its animal's: no interlude's, and not ended
    `ANIMAL_CHANGED`."""
    return not plain(interlude) and plain(outcome) != ANIMAL_CHANGED


#: Before the outcome a trial strobed, where the rig's record has none of its own (the module's docstring).
STROBED = "strobed_"


def strobed(outcome: str | None) -> str:
    """The outcome of a trial the rig's record has none for: what it strobed, said as such."""
    return STROBED + (outcome or "nothing")


def rig_scored(trials: Table) -> np.ndarray:
    """Which trials the rig's record has an outcome for. All of them where the trials have no column
    `rig_outcome`: a source whose only outcomes are the rig's."""
    if not trials.has("rig_outcome"):
        return np.ones(len(trials), dtype=bool)
    return np.array([plain(word) not in (None, "") for word in trials["rig_outcome"]], dtype=bool)


#: A trial column holding a setting whose value varied across the session's trials: `setting_<name>`.
SETTING_PREFIX = "setting_"


def array_columns(target: int | None, places, says_drawn: bool) -> dict[str, object]:
    """The four array columns after `trial_number`, from the array's `target` (None for none) and
    each of its `places` as `(direction_deg, eccentricity_deg, drawn)` (None where the record says
    none), when there is one array (`places` empty for none). `says_drawn` is whether the session's
    record writes `drawn` on an array's objects: without it, every place was drawn (the record was
    written before a place could be left empty)."""
    places = list(places)
    if not places:
        return dict.fromkeys(ARRAY_COLUMNS[1:])
    drawn = [shown for _, _, shown in places]
    if not says_drawn:
        set_size = len(places)
    elif any(shown is None for shown in drawn):
        set_size = None
    else:
        set_size = sum(1 for shown in drawn if shown)
    if target is None or not 0 <= target < len(places):
        return {"target_place": None, "target_direction_deg": None, "target_eccentricity_deg": None,
                "set_size": set_size}
    direction, eccentricity, _ = places[target]
    return {"target_place": target, "target_direction_deg": direction, "target_eccentricity_deg": eccentricity,
            "set_size": set_size}


@dataclasses.dataclass(frozen=True)
class Exclusion:
    """A run of the task left out of its slice, and why: `"marked_bad"` or `"not_selected"`."""

    run_number: int
    reason: str


@dataclasses.dataclass(frozen=True, eq=False)
class EyeView:
    """The file's eye data. `detections[(detector, trace)]` is a detector's events on one trace
    (`start_s, stop_s, label, amplitude_deg, peak_velocity_deg_s, direction_deg, end_x_deg,
    end_y_deg, end_eccentricity_deg, end_polar_deg, flagged`); `pupil[eye]` is `(times_s, values)`
    in `pupil_unit`; `validity[eye]` is `(start_s, stop_s, label)`. `pupil_relative` says the pupil
    means something within this session alone: no size, and never compared with another session's."""

    detections: Mapping[tuple[str, str], Table]
    pupil: Mapping[str, tuple[np.ndarray, np.ndarray]]
    pupil_unit: str
    validity: Mapping[str, Table]
    pupil_relative: bool = False


def task_name(task: object, task_file: object) -> tuple[str | None, bool]:
    """A run's task as its declared name, and whether it had to be read from a path: a `task`
    that keeps the name rule is itself; any other is the stem of its `task_file`, or of the
    `task` itself, as an older record's path is. None where the run names neither."""
    if is_name(task):
        return task, False
    where = next((text for text in (task_file, task) if isinstance(text, str) and text), None)
    if where is None:
        return None, False
    return PurePosixPath(where).stem, True


def _encoded(value: object) -> str:
    """A setting's value as text that compares equal exactly when the values do."""
    return json.dumps(value, sort_keys=True, default=str)


def as_held(value: object) -> object:
    """A setting's value as a trial column holds it: an object or a list as its JSON text."""
    return _encoded(value) if isinstance(value, (dict, list)) else value


def key_column(trials: Table, name: str, conditions: Mapping[str, Mapping[str, object]]
               ) -> tuple[str, np.ndarray] | None:
    """A grouping key's column, as `(column name, values)`. **A key may be a task setting's own
    name** (the coordinator's ruling, 2026-12-06), so a declaration uses the task's names
    (`odd_color`): the key is the trials' own column `name` if they have one (so `set_size` is the
    array's drawn count); else the setting's column `setting_<name>`; else, for a setting the
    session holds only as its conditions' constants (it never varied), each trial's condition's
    constant, under the column name `setting_<name>` it would have had. A name written with the
    prefix is read as its setting's. None when neither the trials nor their conditions hold it."""
    if trials.has(name):
        return name, trials[name]
    setting = name.removeprefix(SETTING_PREFIX)
    column = SETTING_PREFIX + setting
    if trials.has(column):
        return column, trials[column]
    held = [conditions.get(plain(condition), {}) for condition in trials["condition"]] if trials.has("condition") \
        else []
    if not any(setting in constants for constants in held):
        return None
    return column, Table({column: [as_held(constants[setting]) if setting in constants else None
                                   for constants in held]})[column]


def split_settings(conditions: Sequence[str], params: Sequence[Mapping[str, object]]
                   ) -> tuple[dict[str, list], dict[str, dict[str, object]]]:
    """Each trial's settings, split as the session model holds them: a `setting_<name>` column
    for each name whose value varies across the trials (an object or a list written as JSON text,
    a trial without it None), and, for each condition, the names whose value is the same on every
    one of its trials."""
    names = sorted({name for trial in params for name in trial})
    columns: dict[str, list] = {}
    for name in names:
        if len({_encoded(trial[name]) if name in trial else None for trial in params}) > 1:
            columns[SETTING_PREFIX + name] = [as_held(trial[name]) if name in trial else None for trial in params]
    by_condition: dict[str, list[Mapping[str, object]]] = {}
    for condition, trial in zip(conditions, params, strict=True):
        by_condition.setdefault(condition, []).append(trial)
    constants: dict[str, dict[str, object]] = {}
    for condition, trials in by_condition.items():
        constants[condition] = {name: trials[0][name] for name in names
                                if all(name in trial for trial in trials)
                                and len({_encoded(trial[name]) for trial in trials}) == 1}
    return columns, constants


@dataclasses.dataclass(frozen=True, eq=False)
class SessionView:
    """One file's data (the plan's table "The session model"). `notes` holds what the readers
    said of the record as they read it."""

    identity: Identity
    runs: Table
    blocks: Table
    trials: Table
    conditions: Mapping[str, Mapping[str, object]]
    events: Table
    controls: Table | None = None
    parameter_changes: Table | None = None
    eye: EyeView | None = None
    notes: tuple[str, ...] = ()

    def _run_tasks(self) -> list[tuple[int, str | None, bool, object]]:
        """Each run: its number, its task's declared name, whether that came from a path, and the
        task as recorded."""
        return [(int(number), *task_name(plain(task), plain(task_file)), plain(task))
                for number, task, task_file in zip(self.runs["run_number"], self.runs["task"],
                                                   self.runs["task_file"], strict=True)]

    def tasks(self) -> list[str]:
        """Each task's declared name, once, in the order its first run ran."""
        return list(dict.fromkeys(name for _, name, _, _ in self._run_tasks() if name is not None))

    def task_notes(self) -> tuple[str, ...]:
        """One note for each run whose task was recorded as a path, not a declared name."""
        return tuple(f"run {number}: its task was recorded as {recorded!r}, not a declared name, so it is read "
                     f"as {name!r}, its file's stem" for number, name, from_path, recorded in self._run_tasks()
                     if from_path)

    def for_task(self, task: str, runs: Iterable[int] | None = None,
                 include_marked_bad: bool = False) -> TaskSlice:
        """The task's runs, less those marked bad (unless `include_marked_bad`) and those not in
        `runs` (when given), each left-out run named as an `Exclusion`; with their trials, an
        interlude's and those counted for no animal held apart, and the events inside those trials."""
        selected = None if runs is None else {int(number) for number in runs}
        kept: list[int] = []
        excluded: list[Exclusion] = []
        for (number, name, _, _), bad in zip(self._run_tasks(), self.runs["marked_bad"], strict=True):
            if name != task:
                continue
            if bool(bad) and not include_marked_bad:
                excluded.append(Exclusion(number, "marked_bad"))
            elif selected is not None and number not in selected:
                excluded.append(Exclusion(number, "not_selected"))
            else:
                kept.append(number)
        trials = self.trials.where(np.isin(self.trials["run_number"], kept))
        aside = np.array([bool(plain(value)) for value in trials[INTERLUDE]], dtype=bool) if trials.has(INTERLUDE) \
            else np.zeros(len(trials), dtype=bool)
        changed = ~aside & np.array([not is_counted(None, value) for value in trials["outcome"]], dtype=bool) \
            if trials.has("outcome") else np.zeros(len(trials), dtype=bool)
        trials, interludes, uncounted = trials.where(~aside & ~changed), trials.where(aside), trials.where(changed)
        events = self.events.where(np.isin(self.events["trial_id"], trials["trial_id"]))
        return TaskSlice(session=self, task=task, run_numbers=tuple(kept), excluded=tuple(excluded),
                         trials=trials, events=events, interludes=interludes, uncounted=uncounted)


@dataclasses.dataclass(frozen=True, eq=False)
class TaskSlice:
    """One task's part of a session: its runs, those left out, and their trials and events; and,
    apart, the trials of the eye-calibration interludes shown in those runs, and the trials that
    count for no animal (each None when the slice was made without asking)."""

    session: SessionView
    task: str
    run_numbers: tuple[int, ...]
    excluded: tuple[Exclusion, ...]
    trials: Table
    events: Table
    interludes: Table | None = None
    uncounted: Table | None = None

    def setting(self, name: str) -> np.ndarray:
        """Each trial's value of setting `name`: its own `setting_<name>`, else its condition's
        constant, else missing. Numbers come back as floats with NaN for missing; anything else as
        an object array with `""` for missing."""
        column = SETTING_PREFIX + name
        own = self.trials[column] if self.trials.has(column) else None
        values = []
        for row, condition in enumerate(self.trials["condition"]):
            value = None if own is None else plain(own[row])
            if value is None:
                value = plain(self.session.conditions.get(plain(condition), {}).get(name))
            values.append(value)
        if all(isinstance(value, (int, float)) and not isinstance(value, bool)
               for value in values if value is not None):
            return np.array([np.nan if value is None else value for value in values], dtype=np.float64)
        out = np.empty(len(values), dtype=object)
        for row, value in enumerate(values):
            out[row] = "" if value is None else value
        return out

    def event_time(self, code: int) -> np.ndarray:
        """Each trial's first time of event `code` inside it, NaN where it has none."""
        coded = self.events.where(self.events["code"] == code)
        first: dict[int, float] = {}
        for trial_id, time_s in zip(coded["trial_id"], coded["time_s"], strict=True):
            first[int(trial_id)] = min(float(time_s), first.get(int(trial_id), np.inf))
        return np.array([first.get(int(trial_id), np.nan) for trial_id in self.trials["trial_id"]],
                        dtype=np.float64)
