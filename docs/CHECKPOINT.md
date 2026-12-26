# CHECKPOINT — wl-xgameover

Rewritten in place at the end of every session; what moved is in `git log`.

## Where the build is (2026-12-25)

**Build 1 is done and merged (2026-12-25): T0 to T14 of the plan, with wl-xlivefeed's XE1 to XE6.** The
package was wl-xeval until 2026-12-25: `wl_xgameover`, `wlxgo` and `WLXGO_` are the names now, the
dated plan, spec and asks keep the old ones, and the backlog's IDs stay XE.

- **The design** (the PI's, 2026-12-06): `docs/superpowers/specs/2026-12-06-base-analyses-design.md`.
  **The plan**: `docs/superpowers/plans/2026-12-06-wl-xeval.md`; each task's section says what it
  built, and the modules' docstrings say how. Phase 2 (the neural blocks) is gated: do not start it.
- **What runs**: `wlxgo run | rerun | check | schemas export | blocks` (`wl_xgameover/cli.py`). A
  task's declaration (`tasks/<task>/analysis.toml` in wl-xtasks) picks blocks from `blocks.BLOCKS`:
  `behavior_summary`, `outcome_grid`, `reaction_times`, `staircase`, `session_stats`,
  `eye_dynamics` and `history`. The runner judges the expectations, flags the watched metrics
  against the animal's past, and writes `<subject>/<identifier>/` (`wl_xgameover/report.py`; the
  schemas in `docs/schemas/`).
- **What it reads**: wl-xsavefile's canonical NWB files, layouts 1 to 7, through that package's own
  reader (`preproc.open_nwb`), tested on each of its frozen files (`tests/test_nwb_files.py`). A file
  the reader refuses is exit 5 and one line on stderr, which wl-xsavefile matches word for word. Rig
  records (`preproc.read_rig_session`) are for tests and samples. Interlude trials are held apart
  from a task's own, and their fluid is counted in the session's total. A kiosk's trial ended
  `animal_changed` counts for neither animal; one ended `left` is its animal's, and no answer.
- **A trial the rig's record has no outcome for is not scored**, whatever it strobed (an engineering
  default; `wl_xgameover/session.py` states it). It stays a trial, its outcome `strobed_<outcome>`; the
  row and each scoring block's notes count them; with none of the rig's outcomes, the scoring blocks
  are skipped and what rests on them is not evaluable, with that reason.
- **What a record does not hold is missing, never 0**: the fluid, the stepped trials, the training
  switch, the microsaccades of an epoch no trial was measured in. **A total short of some trials' fluid
  is the least it can be** (`lower_bounds` in `numbers.json`, `n_fluid_known` beside it): shown as "at
  least", in no flag or history, and judged by an expectation only where the rest could not matter.
- **A pupil in the older tracker's pixels** is the longer axis of the fitted ellipse, relative and
  unchecked: its metrics are `session_only` in `numbers.json`, and no flag, expectation or history
  compares them with anything.
- **The pop-out's declaration** is on wl-xtasks' `main`; answers are scored as the rig's bar scores
  them on every outcome, which a test holds to wl-xcon's own code.
- **The sample trees for wl.works**: `docs/fixtures/reports/`, written by `tools/sample_reports.py`
  and held to it by `tests/test_samples.py`. Published in `wl.yaml` as `analysis-report-samples`.
- **What layout 7 added is passed through and read by no block**: a trial's `rig_rt_s` and a run's `software`
  (`preproc.py`). `reaction_times` compares the offline time with the recording's strobed instants (its docstring).
- **CI's mutation check sweeps from the last commit whose own check passed** (`tools/judged_base.py`,
  `docs/pitfalls.md` P11), and every module where there is none, so the first push after 2026-12-25 sweeps all.
- **The rules a session needs** are in `CLAUDE.md` and `docs/pitfalls.md`: run the suite against a
  checkout of wl-xsavefile's pin; every figure is held to `figures.polish_problems`; the fixtures
  and the samples carry no home folder and no name.

## What is next

1. The branch `layout-7`: its review and CI, then the merge; wl-xlivefeed pins it.
2. wl-orchestrator's registry follows the new slug and remote, and `active` (XE-015).
3. wl.works builds its readers against the sample trees (its 18a-2).

## Open with other repositories

- **wl-xsavefile**: its behaviour job runs `wlxgo` from wl-xgameover since its merge `88af14a9`.
  P1, P2, P3 and P5 are answered; P4 (phase 2) waits on it (`docs/pending-wl-xsavefile-amendments.md`).
  To tell it: `wlxgo run --past-from DIR` exists; a side report says `side` in its manifest, marks its
  history partial and raises no flags (the PI, 2026-12-07).
- **wl.works**: W1 to W6 accepted (`docs/pending-wl-works-amendments.md`). To tell it with the merge:
  the schema names and the manifest's field are `wl-xgameover/…` and `wl_xgameover`; a count is an
  integer in `numbers.json` and in an expectation's `value` and `n`; `session_stats` is version 3,
  with `fluid_other_ml`; `n_rewarded` and the fluids are null where no trial's fluid is recorded,
  and named in `lower_bounds`, to be shown as "at least", where some trials' is not (`n_fluid_known`);
  `behavior_summary` has `n_scored`, which each `share_` is over; an outcome may be `strobed_<outcome>`,
  whose `share` is null; `blocks.json` has a need `rig_outcomes`; a metric's unit is read from `numbers.json`, not from `blocks.json`, since a
  file may decide it, and one named in `session_only` is never drawn across sessions; the manifest has `side`, and `history`'s `series` table `partial`.
- **wl-xlivefeed**: a block's `needs` may hold `rig_outcomes`, which a live line carries
  (`declaration.LIVE_NEEDS`); `run_block` adds the note on unscored trials itself.
- **wl-xtasks**: X1 and X2 (`docs/pending-wl-xtasks-amendments.md`). Its pop-out declaration's
  comments still say that the rig ignores a break on a catch trial.
- Every deferred finding is a line in `docs/backlog.md`.

## Open with the PI

Nothing.
