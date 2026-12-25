"""The fixtures carry no one's home folder and no one's name, because wl-xgameover is public.

The session fixtures were written on lab machines by wl-xcon, which records the paths it loaded
and the name a person typed in the page's box. They were scrubbed when copied (T3; their
`PROVENANCE.md` says what was replaced): home folders became `/placeholder-root/`, and the box
actor's typed name became a role. This holds every file under `tests/fixtures` to that, so a
fixture copied in later is scrubbed before it is committed.

Three checks, each on every file:
- no `/Users/` or `/home/`, the heads of a macOS and a Linux home folder, and no host's private
  temporary folder (`/private/`, `/var/folders/`, a session's `/tmp/claude-` scratchpad): a path
  only one machine has, which says whose machine wrote it (the final review's Minor 2);
- every actor, a record's `{"kind": ..., "name": ...}` (`by`, `acknowledged_by`), and every
  `stopped by <name> (` line names a role, not a person;
- no part of the name of the person this repository's `LICENSE` names as its copyright holder,
  nor the short form of it the records carried, in any case.

**And no computer is named in any file of the repository** (`machines`, 2026-12-25: a session's
folder was once called after the computer that wrote it). The lab's list of computers is private, so
the names cannot be written here; the check is on what a name looks like: a computer's ID (two
letters, then a word and a number, or a word for a kind of computer with or without one:
`MACHINES`), an account at a host, a name on a local network, or a numeric address; and, in a
provenance note, a `host:` that is not one of `HOSTS`, the words such a note may use.

**What it cannot see**: a computer's code name, or any name that is a plain word; an ID that does not
start with two letters, or starts with one of `WORDS_OF_TWO`; an ID with no number whose word
is not one of `KINDS`; a public host's name; and what a picture shows. A pass
says that no name of these shapes is here, not that no computer is named: a person copying a
record in still reads it.

The first check also runs over every other file of the repository that is not a test, where a plan
once named a home folder (the final review's Minor 1). People's names are not checked there: the
lab's organization and copyright line carry them by design.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"

#: The heads of a home folder on macOS and on Linux.
HOME_HEADS = ("/Users/", "/home/")
#: The heads of a host's private temporary folders: macOS's `/private/` (behind its `/tmp` and
#: `/var`), its per-user `/var/folders/`, and a session's scratchpad under `/tmp/claude-`. A plain
#: `/tmp/` path written as an example (`--root /tmp/dry-run`) names no machine, and passes.
TEMP_HEADS = ("/private/", "/var/folders/", "/tmp/claude-")
#: What an actor may be named: the role the scrub wrote, and the fuzzer's own name.
ROLES = frozenset({"experimenter", "fuzz"})

#: The short form of the copyright holder's name that the records carried as the box actor. It
#: is public already (the plan's example declaration); the LICENSE does not spell it.
SHORT_NAMES = ("jake",)

#: What a provenance note may call the computer a record was written on.
HOSTS = ("a Mac of the lab", "a Linux workstation of the lab")
#: Two letters that begin an English compound or a name in code ("re-run2", "is_server"), so no ID.
WORDS_OF_TWO = ("ad", "am", "an", "as", "at", "be", "by", "co", "de", "do", "en", "ex", "go", "he", "if", "in",
                "is", "it", "me", "my", "no", "of", "on", "or", "re", "so", "to", "un", "up", "us", "vs", "we")
#: Common words for a kind of computer, which make an ID of two letters and a word without a number.
KINDS = ("box", "camera", "cluster", "computer", "desktop", "gpu", "host", "kiosk", "laptop", "linux", "mac", "nas",
         "node", "pc", "rig", "server", "station", "storage", "windows", "workstation")
_TWO = rf"(?<![^\W_])(?!(?:{'|'.join(WORDS_OF_TWO)})[-_])[a-z]{{2}}"
#: What names a computer, by its shape. An ID's number has at most two digits.
MACHINES = {
    "a computer's ID": re.compile(rf"{_TWO}[-_](?:[a-z]{{2,12}}\d{{1,2}}|{'|'.join(KINDS)})(?![^\W_])",
                                  re.IGNORECASE),
    "an account at a host": re.compile(r"\bssh\b[^\n]*?[\w.-]+@[\w.-]+|\b[\w.-]+@[\w-]+:[~/]"),
    "a name on a private network": re.compile(r"\b[\w-]+\.(?:local|lan|internal|ts\.net)\b(?!\()"),
    "a numeric address": re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])"),
}
NOTED_HOST = re.compile(r"\bhost: (.+)")

STOPPED_BY = re.compile(r"stopped by (\S+) \(")
COPYRIGHT = re.compile(r"^\s*Copyright \d{4}(?:-\d{4})? (?P<holder>.+?)\s*$", re.MULTILINE)


def fixture_files() -> list[Path]:
    return sorted(p for p in FIXTURES.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def names() -> tuple[str, ...]:
    """Each part of the LICENSE's copyright holder's name long enough to be one (an initial is
    not), lowercased, then the short forms above."""
    holder = COPYRIGHT.search((ROOT / "LICENSE").read_text(encoding="utf-8"))
    assert holder, "the LICENSE names its copyright holder"
    return (*(part.lower() for part in re.findall(r"[A-Za-z]{3,}", holder["holder"])), *SHORT_NAMES)


def actors(value: object):
    """Every `{"kind", "name"}` object anywhere in a parsed record."""
    if isinstance(value, dict):
        if set(value) == {"kind", "name"}:
            yield value
        for item in value.values():
            yield from actors(item)
    elif isinstance(value, list):
        for item in value:
            yield from actors(item)


def records(path: Path) -> list[object]:
    """The parsed records of a `.json` or `.jsonl` file; none for any other file."""
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.suffix == ".json":
        return [json.loads(path.read_text(encoding="utf-8"))]
    return []


def folders(text: str) -> list[str]:
    """One line per head of a home folder or a host's temporary folder in `text`."""
    return ([f"a home folder ({head})" for head in HOME_HEADS if head in text]
            + [f"a host's temporary folder ({head})" for head in TEMP_HEADS if head in text])


def machines(text: str) -> list[str]:
    """One line per computer's name or address in `text`."""
    found = [f"{what} ({name!r})" for what, shape in MACHINES.items()
             for name in dict.fromkeys(match.group(0) for match in shape.finditer(text))]
    return found + [f"a host that is not one of HOSTS ({said[:40]!r})" for said in NOTED_HOST.findall(text)
                    if not said.startswith(HOSTS)]


def tree_files() -> list[Path]:
    """Every file of the repository, as git lists it: those committed and those about to be, and neither
    what it ignores nor a neighbor's checkout inside this one, as CI makes them."""
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                            check=True, capture_output=True).stdout.decode("utf-8")
    return sorted(path for name in listed.split("\0") if name and (path := ROOT / name).is_file())


def published_files() -> list[Path]:
    """Every file of the repository that is not a test: the tests write the paths they look for."""
    return [path for path in tree_files() if ROOT / "tests" not in path.parents]


def leaks(path: Path, people: tuple[str, ...]) -> list[str]:
    """One line per home folder, person's name, or actor that is not a role, in `path`."""
    text = path.read_bytes().decode("utf-8", errors="replace")
    found = folders(text)
    found += [f"a person's name ({name!r})" for name in people if name in text.lower()]
    found += [f"stopped by {name!r}, not a role" for name in STOPPED_BY.findall(text) if name not in ROLES]
    found += [f"an actor named {actor['name']!r}, not a role"
              for record in records(path) for actor in actors(record) if actor["name"] not in ROLES]
    return found


def test_the_check_reads_the_fixtures_and_the_license():
    """A check over no files, or with no names, passes on anything."""
    paths = fixture_files()
    assert len(paths) > 50 and sum(path.suffix in (".json", ".jsonl") for path in paths) > 40
    assert len(names()) >= 3 and "jake" in names()


def test_the_fixtures_carry_no_home_folder_and_no_name():
    people = names()
    found = [f"{path.relative_to(ROOT)}: {line}" for path in fixture_files() for line in leaks(path, people)]
    assert not found, "\n".join(found)


def test_what_the_repository_publishes_names_no_home_or_temporary_folder():
    paths = published_files()
    assert len(paths) > 50 and ROOT / "docs" / "superpowers" / "plans" / "2026-12-06-wl-xeval.md" in paths
    found = [f"{path.relative_to(ROOT)}: {line}" for path in paths
             for line in folders(path.read_bytes().decode("utf-8", errors="replace"))]
    assert not found, "\n".join(found)


def test_no_file_of_the_repository_names_a_computer():
    """Its tests and fixtures too, paths as well as text; this file alone holds made-up ones."""
    paths = [path for path in tree_files() if path != Path(__file__).resolve()]
    assert len(paths) > 200
    assert set(paths) >= {ROOT / name for name in (".github/workflows/ci.yml", ".gitignore", "LICENSE", "wl.yaml",
                                                   "tests/conftest.py")}
    found = [f"{path.relative_to(ROOT)}: {line}" for path in paths for line in
             machines(str(path.relative_to(ROOT)) + ("" if path.suffix == ".png" else "\n" + path.read_text("utf-8")))]
    assert not found, "\n".join(found)


@pytest.mark.parametrize("text, why", [
    ("tests/fixtures/sessions/reference/zz-box7/x.jsonl", "a computer's ID ('zz-box7')"),
    ("reference-zz-box7/x.jsonl", "a computer's ID ('zz-box7')"),
    ("copied from ZZ-Camera12.", "a computer's ID ('ZZ-Camera12')"),
    ("zz-box7-front", "a computer's ID ('zz-box7')"),
    ("session_zz_box7_01", "a computer's ID ('zz_box7')"),
    ("sessions/zz_thing3/x", "a computer's ID ('zz_thing3')"),
    ("sessions/zz_rig/x", "a computer's ID ('zz_rig')"),
    ("written on zz-server.", "a computer's ID ('zz-server')"),
    ("ssh -p 22 someone@somewhere", "an account at a host"),
    ("rsync a someone@somewhere:~/x", "an account at a host"),
    ("at somewhere.local", "a name on a private network ('somewhere.local')"),
    ("at 192.0.2.7 today", "a numeric address ('192.0.2.7')"),
    ("  commit f9be72dd, host: somewhere (Linux)", "a host that is not one of HOSTS"),
])
def test_each_way_to_name_a_computer_is_found(text, why):
    found = machines(text)
    assert len(found) == 1 and why in found[0], found


def test_the_words_for_a_computer_and_what_only_looks_like_one_pass():
    text = "\n".join([*(f"commit f9be72dd, host: {said} (chronyd)" for said in HOSTS),
                      "luminance_cd_m2 two-montages-m1 fuzz-blfo8er8 build-1 python-313 numpy 2.5.5",
                      "re-run2, a re-host, co-host, on-rig and in_box; is_server, on_rig2, no-linux",
                      "wl-xgameover wl_xcon wl-xcon2027 for_t6 zz-boxes zz-serverless"])
    assert machines(text) == []


@pytest.mark.parametrize("line, why", [
    ('{"task_file": "/Users/someone/x.py"}', "a home folder (/Users/)"),
    ('{"bounds": "/home/someone/b.py"}', "a home folder (/home/)"),
    ('{"task": "/private/tmp/x/scratchpad/t.py"}', "a host's temporary folder (/private/)"),
    ('{"task": "/var/folders/ab/T/t.py"}', "a host's temporary folder (/var/folders/)"),
    ('{"task": "/tmp/claude-1/s/t.py"}', "a host's temporary folder (/tmp/claude-)"),
    ('{"by": {"kind": "box", "name": "ann"}}', "an actor named 'ann'"),
    ('{"preflight": [{"acknowledged_by": {"kind": "box", "name": "ann"}}]}', "an actor named 'ann'"),
    ('{"stopped_because": "stopped by ann (box, unverified)"}', "stopped by 'ann'"),
    ('{"note": "Jake was here"}', "a person's name ('jake')"),
])
def test_each_leak_is_found(tmp_path, line, why):
    """Not vacuous: each kind of leak, planted alone in a record, is named once."""
    path = tmp_path / "x.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    found = leaks(path, names())
    assert len(found) == 1 and why in found[0], found


def test_a_role_and_the_fuzzer_pass(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"by": {"kind": "box", "name": "experimenter"}, '
                    '"stopped_because": "stopped by experimenter (box, unverified)"}\n'
                    '{"by": {"kind": "box", "name": "fuzz"}}\n', encoding="utf-8")
    assert leaks(path, names()) == []
