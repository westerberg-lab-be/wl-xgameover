# wl-xgameover

Each wl-xtasks task's base analyses, run on a session once wl-xsavefile has written its canonical
NWB file. Shared analysis blocks, which a task picks and declares beside its own code with the
expectations its results should meet, write a report folder of numbers, figures, expectations met
or not, and flags against the animal's recent sessions, for wl.works to show. Behavior first; the
neural blocks follow once wl-xsavefile reads ephys.

**Status: active.** Build 1, the behavior blocks, is done: `wlxgo run --nwb FILE` writes a session's
report folder (`wlxgo run --help` says what else it needs). Where the build is lives in
`docs/CHECKPOINT.md`; the design is `docs/superpowers/specs/2026-12-06-base-analyses-design.md`
and the plan `docs/superpowers/plans/2026-12-06-wl-xeval.md`. The package's stage is what
wl-orchestrator's registry says.

## Working on it

```sh
python3.13 -m venv .venv
.venv/bin/pip install -e ".[dev,test]"
.venv/bin/python -m pytest -q
```

The tests read three neighboring checkouts: `wl-xsavefile`, `wl-xtasks` and `wl-xcon`, beside this
repository or inside it, or wherever `WLXGO_XSAVEFILE`, `WLXGO_XTASKS` and `WLXGO_XCON` point. A missing
one skips the tests that need it, unless `WLXGO_REQUIRE_XSAVEFILE`, `WLXGO_REQUIRE_XTASKS` or
`WLXGO_REQUIRE_XCON` is `1`, as CI sets them.

Conventions for working here, human or AI, are in `CLAUDE.md`.

## License

Apache-2.0 (`LICENSE`), the same text as wl-xcon's.
