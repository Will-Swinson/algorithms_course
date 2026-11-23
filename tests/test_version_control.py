"""Test suite for the tiny Git-like repository built on persistent
Merkle trees: commits, branches, diffs, merges and storage sharing."""

import random

import pytest

from src.advds.applications import MergeConflict, Repository
from src.advds.applications.version_control import blob_id


@pytest.fixture
def repo():
    r = Repository(capacity=4)
    r.write("README.md", "hello\n")
    r.write("main.py", "print(1)\n")
    r.commit("init")
    return r


def test_commit_read_and_history(repo):
    first = repo.head_commit
    repo.write("main.py", "print(2)\n")
    second = repo.commit("bump")
    assert repo.read("main.py") == "print(2)\n"
    assert repo.read("main.py", first) == "print(1)\n"
    assert repo.read("main.py", first[:8]) == "print(1)\n"            # id prefix
    assert [c.message for c in repo.log()] == ["bump", "init"]
    assert repo.commits[second].parents == (first,)
    assert repo.files(first) == {"README.md": "hello\n", "main.py": "print(1)\n"}


def test_nothing_to_commit(repo):
    with pytest.raises(ValueError):
        repo.commit("no changes")
    repo.write("main.py", "print(1)\n")                                # same content
    with pytest.raises(ValueError):
        repo.commit("still nothing")
    assert repo.commit("empty", allow_empty=True)


def test_delete_and_diff(repo):
    base = repo.head_commit
    repo.delete("README.md")
    repo.write("main.py", "print(1)\nprint(2)\n")
    repo.write("new.txt", "x")
    head = repo.commit("changes")
    changes = {c.path: c for c in repo.diff(base, head)}
    assert {p: c.kind for p, c in changes.items()} == \
        {"README.md": "deleted", "main.py": "modified", "new.txt": "added"}
    assert "+print(2)" in changes["main.py"].patch
    assert repo.read("README.md") is None
    with pytest.raises(FileNotFoundError):
        repo.delete("README.md")


def test_growth_beyond_capacity_keeps_old_commits(repo):
    first = repo.head_commit
    for i in range(20):                                                # capacity 4 → 32
        repo.write(f"f{i}.txt", str(i))
    repo.commit("many files")
    assert repo.store.capacity >= 22
    assert repo.files(first) == {"README.md": "hello\n", "main.py": "print(1)\n"}
    assert len(repo.diff(first)) == 0 or all(c.kind == "added" for c in repo.diff(first))
    assert len(repo.files()) == 22


def test_branch_and_fast_forward(repo):
    repo.branch("feature")
    repo.checkout("feature")
    repo.write("feat.py", "x = 1")
    tip = repo.commit("feature")
    repo.checkout("main")
    assert repo.read("feat.py") is None
    assert repo.merge("feature") == tip                                # fast-forward
    assert repo.read("feat.py") == "x = 1"
    assert repo.merge("feature") == tip                                # already up to date


def test_three_way_merge(repo):
    base = repo.head_commit
    repo.branch("feature")
    repo.checkout("feature")
    repo.write("feat.py", "x = 1")
    theirs = repo.commit("feature")
    repo.checkout("main")
    repo.write("README.md", "hello world\n")
    ours = repo.commit("docs")
    assert repo.merge_base("main", "feature") == base
    merged = repo.merge("feature")
    assert repo.commits[merged].parents == (ours, theirs)
    assert repo.files(merged) == {"README.md": "hello world\n", "main.py": "print(1)\n",
                                  "feat.py": "x = 1"}
    graph_commits, edges = repo.history_graph()
    assert (theirs, merged) in edges and (ours, merged) in edges
    assert len(graph_commits) == 4


def test_merge_conflict(repo):
    repo.branch("other")
    repo.checkout("other")
    repo.write("main.py", "print('theirs')\n")
    repo.commit("theirs")
    repo.checkout("main")
    repo.write("main.py", "print('ours')\n")
    repo.commit("ours")
    with pytest.raises(MergeConflict) as err:
        repo.merge("other")
    assert err.value.paths == ["main.py"]


def test_same_change_on_both_sides_is_not_a_conflict(repo):
    repo.branch("other")
    for branch in ("other", "main"):
        repo.checkout(branch)
        repo.write("main.py", "print(3)\n")
        repo.commit(f"same on {branch}")
    merged = repo.merge("other")
    assert repo.read("main.py", merged) == "print(3)\n"


def test_storage_sharing_and_fast_diff():
    rng = random.Random(0)
    repo = Repository()
    for i in range(256):
        repo.write(f"f{i:03d}", f"{i}")
    first = repo.commit("import")
    for c in range(30):
        for i in rng.sample(range(256), 3):
            repo.write(f"f{i:03d}", f"{i}-{c}")
        repo.commit(f"c{c}")
    s = repo.storage_stats()
    assert s["commits"] == 31 and s["sharing_ratio"] > 10
    repo.write("f000", "changed")
    one = repo.commit("one file")
    prev = repo.log()[1].id
    assert [c.path for c in repo.diff(prev, one, patches=False)] == ["f000"]
    assert repo.last_diff_visits <= 2 * 8 + 1                         # one root-to-leaf path
    assert len(repo.diff(first, one, patches=False)) > 3


def test_blob_dedup_and_refs(repo):
    repo.write("copy.md", "hello\n")
    repo.commit("copy")
    assert len(repo.blobs) == 2 and blob_id("hello\n") in repo.blobs
    with pytest.raises(KeyError):
        repo.resolve("nope")
    with pytest.raises(KeyError):
        repo.checkout("nope")
    with pytest.raises(ValueError):
        repo.branch("main")
