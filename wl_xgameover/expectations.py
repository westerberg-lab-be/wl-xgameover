"""Expectations: each a bound a session's metric is held to, judged `met`, `not_met` or `not_evaluable`.

The plan's "Expectations and flags". `evaluate` judges a task's expectations from the numbers its
blocks gave in this run. The spec names two verdicts; the third, `not_evaluable`, is the plan's, so
that a session with nothing to judge never reads as met or not met with no basis (the anti-goal "a
verdict nobody can see the basis of"). An expectation is `not_evaluable`, with the reason, when:

- its block did not run (`skipped` or `failed`, with the block's own reason), or is not among the
  task's blocks, or ran with its numbers not kept;
- it sets `min_n` and its metric's count (the block's `Metric.count`) is below it ("49 trials,
  needs 50"), has no value, or the metric names no count;
- its metric has no value this session;
- its metric means something within this session alone (`BlockNumbers.session_only`, a pupil in
  uncalibrated pixels), so no bound set for every session applies; its value is then left out;
- its value is only the least it can be (`BlockNumbers.lower_bounds`, a total with some of its fluid
  not known), and what is not known could change the verdict: at or above `at_least` with no `at_most`
  it is `met`, and above `at_most` `not_met`, whatever the rest is.

Otherwise it is `met` when the value is at least `at_least` and at most `at_most`, both inclusive,
and `not_met` naming the bound it broke. The count is checked before the value: a session of 0
trials says so, rather than that its percentage is missing (the plan's Review Focus 4). Each result
carries its expectation's basis whole (`parse_basis`), so a reader sees what the bound rests on.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from wl_xgameover.blocks import Metric
from wl_xgameover.declaration import Expectation, parse_basis
from wl_xgameover.report import BasisModel, BlockEntry, BlockNumbers, ExpectationResult

__all__ = ["LOWER_BOUND_NOTE", "SESSION_ONLY_NOTE", "evaluate", "shown"]

#: Why a metric that means something within its session alone (`BlockNumbers.session_only`) is
#: neither held to a bound nor compared with the past.
SESSION_ONLY_NOTE = "its unit here is {unit}, so it means something within this session alone and is compared with nothing"

#: Why a metric that is only the least it can be (`BlockNumbers.lower_bounds`) is not judged or compared.
LOWER_BOUND_NOTE = "only the least it can be is known (at least {value}), since some of what it counts is not known"


def shown(value: float) -> str:
    """`value` as a reason writes it: a whole number without a point, any other in full."""
    value = float(value)
    return str(int(value)) if value.is_integer() else repr(value)


def _judge(expectation: Expectation, numbers: Mapping[str, BlockNumbers], entries: Mapping[str, BlockEntry],
           catalogue: Mapping[str, Metric]) -> tuple[str, str, float | None, float | None]:
    """The result, its reason, the value and the count."""
    block, _, name = expectation.metric.partition(".")
    entry = entries.get(block)
    if entry is None:
        return "not_evaluable", f"{block} is not among this task's blocks", None, None
    if entry.status != "ran":
        return "not_evaluable", f"{block} {entry.status}" + (f": {entry.reason}" if entry.reason else ""), None, None
    if block not in numbers:
        return "not_evaluable", f"{block} ran, but its numbers were not kept", None, None
    if name in numbers[block].session_only:
        return "not_evaluable", SESSION_ONLY_NOTE.format(unit=numbers[block].units[name]), None, None
    kept = numbers[block].metrics  # `BlockNumbers` holds no NaN or infinity: it writes them null
    value = kept.get(name)
    metric = catalogue.get(expectation.metric)
    count_name = None if metric is None else metric.count
    count = None if count_name is None else kept.get(count_name)
    if expectation.min_n is not None:
        if count_name is None:
            return ("not_evaluable", f"min_n is {expectation.min_n}, but {expectation.metric} names no count to hold "
                    "to it", value, None)
        if count is None:
            return ("not_evaluable", f"{block}.{count_name}, the count min_n holds to, has no value this session",
                    value, None)
        if count < expectation.min_n:
            unit = getattr(catalogue.get(f"{block}.{count_name}"), "unit", count_name)
            return "not_evaluable", f"{shown(count)} {unit}, needs {expectation.min_n}", value, count
    if value is None:
        return "not_evaluable", f"{expectation.metric} has no value this session", None, count
    if name in numbers[block].lower_bounds:
        # Past a most, more only breaks it further; at a least with no most, more only meets it further.
        broken = expectation.at_most is not None and value > expectation.at_most
        met = expectation.at_most is None and value >= expectation.at_least
        if not (broken or met):
            return "not_evaluable", LOWER_BOUND_NOTE.format(value=shown(value)), value, count
        if broken:
            return ("not_met", f"at least {shown(value)}, which is above at_most {shown(expectation.at_most)}", value,
                    count)
    if expectation.at_least is not None and value < expectation.at_least:
        return "not_met", f"{shown(value)} is below at_least {shown(expectation.at_least)}", value, count
    if expectation.at_most is not None and value > expectation.at_most:
        return "not_met", f"{shown(value)} is above at_most {shown(expectation.at_most)}", value, count
    return "met", "", value, count


def evaluate(expectations: Sequence[Expectation], numbers: Mapping[str, BlockNumbers],
             entries: Mapping[str, BlockEntry], metrics_catalogue: Mapping[str, Metric]) -> list[ExpectationResult]:
    """Each of `expectations`, in order, judged from this run's `numbers` and `entries` (each keyed
    by block name). `metrics_catalogue` holds each metric by `<block>.<metric>`, for its count."""
    results = []
    for expectation in expectations:
        result, reason, value, count = _judge(expectation, numbers, entries, metrics_catalogue)
        basis = parse_basis(expectation.basis)
        results.append(ExpectationResult(
            id=expectation.id, metric=expectation.metric, value=value, n=count, at_least=expectation.at_least,
            at_most=expectation.at_most, result=result, reason=reason,
            basis=BasisModel(kind=basis.kind, keys=list(basis.keys), date=basis.date, text=basis.text),
            note=expectation.note))
    return results
