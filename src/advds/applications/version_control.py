"""
A tiny Git-like version-control system on persistent Merkle trees.

Objects, as in Git:
    blob     file contents, stored once under the hash of their bytes
    tree     a snapshot: a PersistentArray (Merkle tree) mapping file
             slots → blob ids. Committing changes k files creates only
             O(k log F) new tree nodes for F tracked paths; everything
             else is shared with the parent's tree
    commit   tree root + parent commit(s) + message; its id is a hash of
             all three, so history cannot be rewritten silently

Operations:
    write / delete       stage changes in the working copy
    commit(message)      snapshot → new commit on the current branch
    branch, checkout     movable names for commits
    log, diff            history; changed paths between any two commits
                         found by comparing Merkle hashes — subtrees with
                         equal hashes are skipped, so the work is
                         O(changes · log F), not O(F)
    merge(branch)        three-way merge against the common ancestor;
                         paths changed differently on both sides are
                         reported as conflicts
    storage_stats        nodes actually stored vs full copies per commit
    history_graph        commit DAG as edges (plotted by the benchmark)
"""
import difflib
import hashlib
import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.advds.trees.persistent_tree import MerkleNode, PersistentArray


def blob_id(content: str) -> str:
    return hashlib.sha1(b"blob\0" + content.encode()).hexdigest()


@dataclass
class Commit:
    id: str
    tree: MerkleNode
    height: int                      # tree height when the commit was made
    parents: Tuple[str, ...]
    message: str
    seq: int                         # creation order (stands in for a timestamp)


@dataclass
class FileChange:
    path: str
    kind: str                        # "added", "deleted", "modified"
    old: Optional[str] = None
    new: Optional[str] = None
    patch: List[str] = field(default_factory=list)


class MergeConflict(Exception):
    def __init__(self, paths: List[str]):
        super().__init__(f"merge conflict in {', '.join(paths)}")
        self.paths = paths


class Repository:

    def __init__(self, capacity: int = 16):
        self.store = PersistentArray(capacity)
        self.blobs: Dict[str, str] = {}
        self.slots: Dict[str, int] = {}                 # path → slot (stable)
        self.paths: List[str] = []                      # slot → path
        self.commits: Dict[str, Commit] = {}
        self.branches: Dict[str, Optional[str]] = {"main": None}
        self.head = "main"
        self._seq = itertools.count()
        self.working: MerkleNode = self.store.empty_root()
        self._working_height = self.store.height

    # ------------------------------------------------------------------
    # working copy
    # ------------------------------------------------------------------
    def _slot(self, path: str) -> int:
        if path not in self.slots:
            if len(self.paths) == self.store.capacity:
                self.working = self.store.grow(self._current_working())
                self._working_height = self.store.height
            self.slots[path] = len(self.paths)
            self.paths.append(path)
        return self.slots[path]

    def _current_working(self) -> MerkleNode:
        if self._working_height != self.store.height:
            self.working = self.store.lift(self.working, self._working_height)
            self._working_height = self.store.height
        return self.working

    def _tree(self, commit: Commit) -> MerkleNode:
        return self.store.lift(commit.tree, commit.height)

    def write(self, path: str, content: str) -> None:
        bid = blob_id(content)
        self.blobs.setdefault(bid, content)
        slot = self._slot(path)
        self.working = self.store.set(self._current_working(), slot, bid)

    def delete(self, path: str) -> None:
        if path not in self.slots or self.read(path) is None:
            raise FileNotFoundError(path)
        self.working = self.store.set(self._current_working(), self.slots[path], None)

    def read(self, path: str, commit: Optional[str] = None) -> Optional[str]:
        if path not in self.slots:
            return None
        root = self._current_working() if commit is None else self._tree(self.resolve(commit))
        bid = self.store.get(root, self.slots[path])
        return None if bid is None else self.blobs[bid]

    def files(self, commit: Optional[str] = None) -> Dict[str, str]:
        root = self._current_working() if commit is None else self._tree(self.resolve(commit))
        return {self.paths[i]: self.blobs[b] for i, b in self.store.items(root)}

    # ------------------------------------------------------------------
    # commits and branches
    # ------------------------------------------------------------------
    @property
    def head_commit(self) -> Optional[str]:
        return self.branches[self.head]

    def resolve(self, ref: str) -> Commit:
        """Commit by branch name, full id or unique id prefix."""
        if ref in self.branches:
            cid = self.branches[ref]
            if cid is None:
                raise KeyError(f"branch {ref!r} has no commits")
            return self.commits[cid]
        if ref in self.commits:
            return self.commits[ref]
        matches = [c for c in self.commits if c.startswith(ref)]
        if len(matches) == 1:
            return self.commits[matches[0]]
        raise KeyError(f"unknown or ambiguous ref {ref!r}")

    def commit(self, message: str, parents: Optional[Tuple[str, ...]] = None,
               allow_empty: bool = False) -> str:
        root = self._current_working()
        parent_ids = parents if parents is not None else \
            ((self.head_commit,) if self.head_commit else ())
        if parent_ids and not allow_empty and len(parent_ids) == 1 and \
                self._tree(self.commits[parent_ids[0]]).hash == root.hash:
            raise ValueError("nothing to commit")
        seq = next(self._seq)
        cid = hashlib.sha1(root.hash + "".join(parent_ids).encode()
                           + message.encode() + str(seq).encode()).hexdigest()
        self.commits[cid] = Commit(cid, root, self.store.height, tuple(parent_ids),
                                   message, seq)
        self.branches[self.head] = cid
        return cid

    def branch(self, name: str, at: Optional[str] = None) -> None:
        if name in self.branches:
            raise ValueError(f"branch {name!r} exists")
        self.branches[name] = self.resolve(at).id if at else self.head_commit

    def checkout(self, ref: str) -> None:
        """Switch to a branch (working copy = its latest snapshot)."""
        if ref not in self.branches:
            raise KeyError(f"unknown branch {ref!r}")
        self.head = ref
        cid = self.branches[ref]
        self.working = self._tree(self.commits[cid]) if cid else self.store.empty_root()
        self._working_height = self.store.height

    def log(self, ref: Optional[str] = None) -> List[Commit]:
        """Commits reachable from ref (default HEAD), newest first."""
        start = self.resolve(ref) if ref else (self.commits[self.head_commit]
                                               if self.head_commit else None)
        if start is None:
            return []
        seen, out, stack = set(), [], [start.id]
        while stack:
            cid = stack.pop()
            if cid in seen:
                continue
            seen.add(cid)
            out.append(self.commits[cid])
            stack.extend(self.commits[cid].parents)
        return sorted(out, key=lambda c: -c.seq)

    # ------------------------------------------------------------------
    # diff and merge
    # ------------------------------------------------------------------
    def diff(self, old: str, new: Optional[str] = None,
             patches: bool = True) -> List[FileChange]:
        """Changes from commit `old` to commit `new` (default: working copy)."""
        a = self._tree(self.resolve(old))
        b = self._tree(self.resolve(new)) if new else self._current_working()
        changes, self.last_diff_visits = self.store.diff(a, b)
        out = []
        for slot, x, y in changes:
            path = self.paths[slot]
            old_text = self.blobs[x] if x else None
            new_text = self.blobs[y] if y else None
            kind = "added" if x is None else "deleted" if y is None else "modified"
            patch = []
            if patches:
                patch = list(difflib.unified_diff(
                    (old_text or "").splitlines(), (new_text or "").splitlines(),
                    f"a/{path}", f"b/{path}", lineterm=""))
            out.append(FileChange(path, kind, old_text, new_text, patch))
        return out

    def merge_base(self, a: str, b: str) -> Optional[str]:
        ancestors_a = {c.id for c in self.log(a)}
        for c in self.log(b):
            if c.id in ancestors_a:
                return c.id
        return None

    def merge(self, other: str, message: Optional[str] = None) -> str:
        """Three-way merge of branch `other` into the current branch."""
        ours, theirs = self.resolve(self.head), self.resolve(other)
        base_id = self.merge_base(ours.id, theirs.id)
        if base_id == theirs.id:
            return ours.id                              # already up to date
        if base_id == ours.id:                          # fast-forward
            self.branches[self.head] = theirs.id
            self.checkout(self.head)
            return theirs.id
        base = self._tree(self.commits[base_id]) if base_id else self.store.empty_root()
        mine = {s: (x, y) for s, x, y in self.store.diff(base, self._tree(ours))[0]}
        other_changes = {s: (x, y) for s, x, y in self.store.diff(base, self._tree(theirs))[0]}
        conflicts = [self.paths[s] for s in mine.keys() & other_changes.keys()
                     if mine[s][1] != other_changes[s][1]]
        if conflicts:
            raise MergeConflict(sorted(conflicts))
        self.working = self._tree(ours)
        self._working_height = self.store.height
        for slot, (_, new) in other_changes.items():
            self.working = self.store.set(self.working, slot, new)
        return self.commit(message or f"merge {other} into {self.head}",
                           parents=(ours.id, theirs.id), allow_empty=True)

    # ------------------------------------------------------------------
    # analysis
    # ------------------------------------------------------------------
    def storage_stats(self) -> Dict[str, float]:
        """Distinct tree nodes reachable from all commits vs storing a
        full tree per commit."""
        seen = set()
        for c in self.commits.values():
            stack = [self._tree(c)]
            while stack:
                node = stack.pop()
                if id(node) in seen:
                    continue
                seen.add(id(node))
                if node.left is not None:
                    stack.extend((node.left, node.right))
        full = len(self.commits) * (2 * self.store.capacity - 1)
        return {"commits": len(self.commits), "tracked_paths": len(self.paths),
                "distinct_tree_nodes": len(seen), "nodes_if_copied": full,
                "sharing_ratio": full / max(len(seen), 1),
                "blobs": len(self.blobs)}

    def history_graph(self) -> Tuple[List[Commit], List[Tuple[str, str]]]:
        commits = sorted(self.commits.values(), key=lambda c: c.seq)
        edges = [(p, c.id) for c in commits for p in c.parents]
        return commits, edges

    def branch_heads(self) -> Dict[str, Optional[str]]:
        return dict(self.branches)
