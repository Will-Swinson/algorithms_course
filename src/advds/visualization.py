"""
Drawings for the advanced structures (matplotlib, headless).

    plot_segment_tree    the lazy segment tree as nodes labelled with
                         their range and sum; nodes holding a pending lazy
                         tag are highlighted, so a range update visibly
                         stops high in the tree
    plot_history_graph   a Repository's commit DAG: one column per commit
                         in creation order, one row per branch, merge
                         commits joining rows
    plot_persistent_dag  node sharing between versions of a small
                         persistent segment tree (new nodes per version in
                         colour, shared nodes in grey)
"""
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt

from src.advds.trees.persistent_tree import PersistentSegmentTree
from src.advds.trees.segment_tree import LazySegmentTree


def _finish(fig, save_path):
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_segment_tree(tree: LazySegmentTree, title: str = "Segment tree",
                      ax=None, save_path: Optional[str] = None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(max(6, 0.9 * tree.n + 2), 4.5))
    pos = {}
    for node, depth, lo, hi in tree.nodes():
        pos[node] = ((lo + hi - 1) / 2, -depth)
    for node, depth, lo, hi in tree.nodes():
        if hi - lo > 1:
            for child in (2 * node, 2 * node + 1):
                if child in pos:
                    ax.plot(*zip(pos[node], pos[child]), color="#999999", lw=0.8, zorder=1)
    for node, depth, lo, hi in tree.nodes():
        pending = tree.add_tag[node] or tree.set_tag[node] is not None
        x, y = pos[node]
        label = f"[{lo},{hi})\n{tree.sum[node]:g}"
        if pending:
            tag = tree.set_tag[node] if tree.set_tag[node] is not None else tree.add_tag[node]
            label += f"\n+{tag:g} lazy" if tree.set_tag[node] is None else f"\n={tag:g} lazy"
        ax.text(x, y, label, ha="center", va="center", fontsize=7, zorder=2,
                bbox=dict(boxstyle="round,pad=0.25",
                          fc="#fdae6b" if pending else "#deebf7", ec="#555555", lw=0.6))
    ax.set_xlim(-0.8, tree.n - 0.2)
    ax.set_ylim(min(y for _, y in pos.values()) - 0.7, 0.7)
    ax.axis("off")
    ax.set_title(title)
    return _finish(ax.figure, save_path) if own else ax.figure


def plot_history_graph(repo, title: str = "Commit history", ax=None,
                       save_path: Optional[str] = None):
    commits, edges = repo.history_graph()
    # row = first branch (in creation order) whose first-parent chain
    # contains the commit, so merged side branches keep their own lane
    row: Dict[str, int] = {}
    names = list(repo.branches)
    for b_index, name in enumerate(names):
        cid = repo.branches[name]
        while cid is not None and cid not in row:
            row[cid] = b_index
            parents = repo.commits[cid].parents
            cid = parents[0] if parents else None
    for c in commits:                      # commits only reachable via merges
        row.setdefault(c.id, len(names) - 1)
    col = {c.id: i for i, c in enumerate(commits)}
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(commits) + 2), 1.2 + 0.9 * len(names)))
    cmap = plt.get_cmap("tab10")
    for parent, child in edges:
        ax.plot([col[parent], col[child]], [-row[parent], -row[child]], color="#888888",
                lw=1.2, zorder=1)
    for c in commits:
        x, y = col[c.id], -row[c.id]
        ax.scatter([x], [y], s=160 if len(c.parents) > 1 else 110, zorder=2,
                   color=cmap(row[c.id] % 10), edgecolors="black",
                   marker="D" if len(c.parents) > 1 else "o")
        ax.text(x, y - 0.28, f"{c.id[:6]}\n{c.message[:18]}", ha="center", va="top",
                fontsize=7)
    for name, cid in repo.branches.items():
        if cid:
            ax.text(col[cid] + 0.25, -row[cid] + 0.12, name, fontsize=8,
                    fontweight="bold", color=cmap(row[cid] % 10))
    ax.set_ylim(-len(names) + 0.2, 0.6)
    ax.set_xlim(-0.6, len(commits) + 0.4)
    ax.axis("off")
    ax.set_title(title)
    return _finish(ax.figure, save_path) if own else ax.figure


def plot_persistent_dag(tree: PersistentSegmentTree, versions=None,
                        title: str = "Persistent segment tree: shared nodes",
                        save_path: Optional[str] = None):
    """One panel per version; nodes first created in that version are
    coloured, nodes inherited from earlier versions are grey."""
    versions = list(range(tree.num_versions)) if versions is None else list(versions)
    fig, axes = plt.subplots(1, len(versions), figsize=(3.6 * len(versions), 3.6),
                             squeeze=False)
    owner: Dict[int, int] = {}
    for v in range(max(versions) + 1):
        stack = [tree.roots[v]]
        while stack:
            u = stack.pop()
            if u < 0 or u in owner:
                continue
            owner[u] = v
            stack.extend((tree.left[u], tree.right[u]))
    cmap = plt.get_cmap("tab10")
    for ax, v in zip(axes[0], versions):
        def draw(u, lo, hi, depth):
            x = (lo + hi - 1) / 2
            new = owner[u] == v
            ax.scatter([x], [-depth], s=140, zorder=2,
                       color=cmap(v % 10) if new else "#dddddd", edgecolors="#444444")
            ax.text(x, -depth, f"{tree.sum[u]:g}", ha="center", va="center", fontsize=7,
                    zorder=3)
            if hi - lo > 1:
                mid = (lo + hi) // 2
                for child, a, b in ((tree.left[u], lo, mid), (tree.right[u], mid, hi)):
                    ax.plot([x, (a + b - 1) / 2], [-depth, -depth - 1], color="#999999",
                            lw=0.8, zorder=1)
                    draw(child, a, b, depth + 1)
        draw(tree.roots[v], 0, tree.n, 0)
        new_nodes = sum(1 for o in owner.values() if o == v)
        ax.set_title(f"v{v}: {tree.labels[v]}\n{new_nodes} new node(s)", fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontweight="bold")
    return _finish(fig, save_path)
