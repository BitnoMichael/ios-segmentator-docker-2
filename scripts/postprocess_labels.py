#!/usr/bin/env python3
"""Clean up ToothGroupNetwork's per-vertex prediction before it is rendered.

The grouping/boundary stages over-segment: one tooth can come out as several
instances of the same FDI label, next to chips a couple of millimetres wide.
This pass

* merges instances that share an FDI label and touch (their vertices are closer
  than ``--join-distance`` mm), so one tooth is one instance again,
* drops pieces that are too small to be a tooth (fewer than ``--min-faces``
  faces or a bounding-box diagonal under ``--min-piece`` mm), turning their
  vertices back into gingiva (label 0, instance 0).

Everything works on the vertices/faces of the OBJ the inference ran on, in
millimetres, so the thresholds are physical sizes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def log(msg: str) -> None:
    print(f"[postprocess] {msg}", flush=True)


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices = []
    faces = []
    with path.open("r", encoding="ascii", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                _, x, y, z = line.split()[:4]
                vertices.append((float(x), float(y), float(z)))
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                if len(idx) == 3:
                    faces.append(idx)
    if not vertices or not faces:
        raise SystemExit(f"{path}: no triangles found")
    return (np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int64))


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, a: int) -> int:
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[rb] = ra
        return True


def touching_pairs(points: np.ndarray, ids: np.ndarray, radius: float) -> set[tuple[int, int]]:
    """Instance pairs with at least one vertex within ``radius`` of each other.

    A voxel hash keeps this linear in the number of vertices; meshes here have on
    the order of 1e5 vertices, so no KD-tree dependency is needed.
    """
    cell = max(radius, 1e-6)
    keys = np.floor(points / cell).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for index, key in enumerate(map(tuple, keys)):
        buckets.setdefault(key, []).append(index)

    pairs: set[tuple[int, int]] = set()
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    radius_sq = radius * radius
    for key, members in buckets.items():
        here = np.asarray(members)
        here_pts = points[here]
        here_ids = ids[here]
        for dx, dy, dz in offsets:
            other = buckets.get((key[0] + dx, key[1] + dy, key[2] + dz))
            if not other:
                continue
            there = np.asarray(other)
            there_ids = ids[there]
            # only pairs that belong to different instances
            diff = here_ids[:, None] != there_ids[None, :]
            if not diff.any():
                continue
            delta = here_pts[:, None, :] - points[there][None, :, :]
            close = (delta * delta).sum(axis=2) <= radius_sq
            for i, j in zip(*np.where(close & diff)):
                a, b = int(here_ids[i]), int(there_ids[j])
                if a != b:
                    pairs.add((min(a, b), max(a, b)))
    return pairs


def face_groups(faces: np.ndarray, vertex_group: np.ndarray) -> np.ndarray:
    """Group of each face: the value shared by at least two of its vertices."""
    g = vertex_group[faces]
    a, b, c = g[:, 0], g[:, 1], g[:, 2]
    return np.where(a == b, a, np.where(b == c, b, np.where(a == c, a, a)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True, help="OBJ the prediction was made on")
    parser.add_argument("--json", required=True, help="TGN prediction json")
    parser.add_argument("--out", required=True, help="where to write the cleaned json")
    parser.add_argument("--join-distance", type=float, default=1.5,
                        help="merge instances of one FDI closer than this (mm)")
    parser.add_argument("--min-faces", type=int, default=150,
                        help="drop pieces with fewer faces than this")
    parser.add_argument("--min-piece", type=float, default=3.0,
                        help="drop pieces whose bounding-box diagonal is under this (mm)")
    args = parser.parse_args()

    vertices, faces = read_obj(Path(args.mesh))
    with open(args.json, "r", encoding="utf-8") as fh:
        pred = json.load(fh)
    labels = np.asarray(pred["labels"], dtype=np.int64).reshape(-1)
    instances = np.asarray(pred["instances"], dtype=np.int64).reshape(-1)
    if labels.shape[0] != len(vertices) or instances.shape[0] != len(vertices):
        raise SystemExit(
            f"prediction has {labels.shape[0]} labels / {instances.shape[0]} instances "
            f"but the mesh has {len(vertices)} vertices"
        )

    tooth_vertices = np.where((labels > 0) & (instances > 0))[0]
    if tooth_vertices.size == 0:
        log("no tooth vertices in the prediction, nothing to clean")
        pred["labels"] = labels.tolist()
        pred["instances"] = instances.tolist()
        Path(args.out).write_text(json.dumps(pred), encoding="utf-8")
        return 0

    # --- merge touching instances that share an FDI label ---------------------
    uf = UnionFind()
    merged = 0
    for fdi in np.unique(labels[tooth_vertices]):
        mask = (labels == fdi) & (instances > 0)
        idx = np.where(mask)[0]
        inst_ids = instances[idx]
        if np.unique(inst_ids).size < 2:
            continue
        for a, b in touching_pairs(vertices[idx], inst_ids, args.join_distance):
            if uf.union(a, b):
                merged += 1

    group_of_instance = {int(v): uf.find(int(v)) for v in np.unique(instances[tooth_vertices])}

    # --- measure the merged pieces -------------------------------------------
    vertex_group = np.zeros(len(vertices), dtype=np.int64)
    for instance, group in group_of_instance.items():
        vertex_group[instances == instance] = group
    groups, face_counts = np.unique(face_groups(faces, vertex_group), return_counts=True)
    face_count_of = {int(g): int(n) for g, n in zip(groups, face_counts) if g > 0}

    kept: dict[int, int] = {}
    dropped: list[str] = []
    for group in sorted(face_count_of):
        coords = vertices[vertex_group == group]
        diagonal = float(np.linalg.norm(coords.max(axis=0) - coords.min(axis=0)))
        fdi = int(np.bincount(labels[vertex_group == group]).argmax())
        if face_count_of[group] < args.min_faces or diagonal < args.min_piece:
            dropped.append(f"{fdi:02d} (g{group}: {face_count_of[group]} faces, {diagonal:.1f} mm)")
            continue
        kept[group] = group

    # --- rewrite labels/instances --------------------------------------------
    new_labels = labels.copy()
    new_instances = np.zeros(len(vertices), dtype=np.int64)
    for group in kept:
        mask = vertex_group == group
        new_instances[mask] = group
    new_labels[new_instances == 0] = 0

    before_classes = sorted(int(v) for v in np.unique(labels) if v > 0)
    after_classes = sorted(int(v) for v in np.unique(new_labels) if v > 0)
    before_pieces = int(np.unique(instances[labels > 0]).size)
    after_pieces = len(kept)

    pred["labels"] = new_labels.tolist()
    pred["instances"] = new_instances.tolist()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(pred), encoding="utf-8")

    log(f"pieces: {before_pieces} -> {after_pieces} (merged {merged} pair(s), "
        f"dropped {len(dropped)} fragment(s))")
    log(f"classes: {len(before_classes)} -> {len(after_classes)} -> {after_classes}")
    for entry in dropped:
        log(f"  dropped {entry}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
