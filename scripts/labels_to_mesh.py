#!/usr/bin/env python3
"""Render a TGN prediction (per-vertex ``labels``/``instances`` JSON) as meshes.

Outputs:

* ``--out-ply``  the whole scan with per-vertex FDI colours (background grey),
* ``--split-dir`` one STL per predicted tooth, named ``<fdi>_<instance>.stl``
  plus a ``classes.txt`` summary.

With ``--meta`` (the sidecar written by ``prepare_input.py``) the meshes are
written back in the frame of the original scan instead of the oriented frame the
network works in, so the mask lines up with the scan in a viewer.

FDI labels follow the challenge convention: upper 11-18 / 21-28,
lower 31-38 / 41-48, 0 = gingiva.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh

# 16 distinct colours for the FDI slots 1..8 of both quadrants; index 0 is gingiva.
TOOTH_COLORS = np.array(
    [
        [240, 0, 0], [251, 255, 3], [44, 251, 255], [241, 47, 255],
        [125, 255, 155], [26, 125, 255], [255, 234, 157], [204, 126, 126],
        [206, 129, 212], [45, 135, 66], [185, 207, 45], [69, 147, 207],
        [207, 72, 104], [4, 207, 4], [35, 1, 207], [82, 204, 169],
    ],
    dtype=np.uint8,
)
BACKGROUND = np.array([125, 125, 125], dtype=np.uint8)


def log(msg: str) -> None:
    print(f"[labels_to_mesh] {msg}", flush=True)


def slot_color(label: int) -> np.ndarray:
    if label <= 0:
        return BACKGROUND
    slot = (label % 10) - 1
    quadrant = label // 10
    offset = 8 if quadrant in (2, 4) else 0
    idx = (slot + offset) % len(TOOTH_COLORS)
    return TOOTH_COLORS[idx]


def majority(values: np.ndarray) -> int:
    return Counter(values.tolist()).most_common(1)[0][0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True, help="OBJ the prediction was made on")
    parser.add_argument("--json", required=True, help="TGN output json")
    parser.add_argument("--out-ply", required=True)
    parser.add_argument("--split-dir", default=None)
    parser.add_argument("--meta", default=None,
                        help="prepare_input.py sidecar; move the result back into the "
                             "frame of the original scan")
    parser.add_argument("--min-faces", type=int, default=1,
                        help="skip tooth instances smaller than this many faces")
    args = parser.parse_args()

    mesh = trimesh.load(args.mesh, process=False, force="mesh")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    with open(args.json, "r", encoding="utf-8") as fh:
        pred = json.load(fh)
    labels = np.asarray(pred["labels"], dtype=np.int64).reshape(-1)
    instances = np.asarray(pred["instances"], dtype=np.int64).reshape(-1)
    if labels.shape[0] != len(vertices) or instances.shape[0] != len(vertices):
        raise SystemExit(
            f"prediction has {labels.shape[0]} labels / {instances.shape[0]} instances "
            f"but the mesh has {len(vertices)} vertices"
        )

    if args.meta:
        meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
        if int(meta["vertices"]) != len(vertices):
            log(f"WARNING: {args.meta} describes {meta['vertices']} vertices but the mesh "
                f"has {len(vertices)}; writing the oriented frame instead")
        else:
            matrix = np.asarray(meta["matrix"], dtype=np.float64)
            offset = np.asarray(meta["offset"], dtype=np.float64)
            vertices = (np.linalg.inv(matrix) @ (vertices + offset).T).T
            mesh.vertices = vertices
            log(f"restored the scan frame (matrix det {np.linalg.det(matrix):+.2f})")

    # Per-face majority label keeps the mesh watertight per tooth.
    face_labels = np.array([majority(labels[f]) for f in faces], dtype=np.int64)
    face_instances = np.array([majority(instances[f]) for f in faces], dtype=np.int64)

    colored = mesh.copy()
    vertex_rgba = np.zeros((len(vertices), 4), dtype=np.uint8)
    vertex_rgba[:, :3] = BACKGROUND
    vertex_rgba[:, 3] = 255
    for label in np.unique(labels):
        vertex_rgba[labels == label, :3] = slot_color(int(label))
    colored.visual.vertex_colors = vertex_rgba
    out_ply = Path(args.out_ply)
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    colored.export(out_ply)
    log(f"wrote {out_ply}")

    present = sorted(int(v) for v in np.unique(labels) if v > 0)
    log(f"teeth in prediction: {len(present)} -> {present}")

    if args.split_dir:
        split_dir = Path(args.split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        total = 0
        for instance in sorted(int(v) for v in np.unique(face_instances) if v > 0):
            mask = face_instances == instance
            n_faces = int(mask.sum())
            fdi = majority(face_labels[mask])
            if fdi <= 0 or n_faces < args.min_faces:
                continue
            tooth = trimesh.Trimesh(vertices=vertices, faces=faces[mask], process=False)
            name = f"{fdi:02d}_inst{instance:02d}.stl"
            tooth.export(split_dir / name)
            total += n_faces
            lines.append(f"{name}\tfaces={n_faces}\tfdi={fdi}\tinstance={instance}")
        (split_dir / "classes.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        log(f"wrote {len(lines)} tooth STL(s) ({total} faces) to {split_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
