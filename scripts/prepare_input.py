#!/usr/bin/env python3
"""Convert an intra-oral scan (STL / PLY / OBJ) into the input layout TGN wants.

ToothGroupNetwork expects ``<input>/<case>/<case>_upper.obj`` (or ``_lower``)
and infers the jaw from the file name. This helper

* loads the mesh with trimesh (vertex order preserved),
* optionally re-orients it so the arch runs along +Y (upstream normalises every
  coordinate by the Y extent, so Y has to be the arch direction),
* writes a plain ``v``/``f`` OBJ and a ``.meta.json`` with the transform it
  applied, so the prediction can be moved back into the frame of the original
  scan.

The OBJ path is printed on stdout (logs go to stderr) so the entrypoint can
capture it.
"""
from __future__ import annotations  # py3.8: keep PEP 585 / PEP 604 annotations unevaluated

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import trimesh

JAW_PATTERNS = {
    "upper": re.compile(r"(upper|maxill|верхн)", re.I),
    "lower": re.compile(r"(lower|mandib|нижн)", re.I),
}


def log(msg: str) -> None:
    print(f"[prepare_input] {msg}", file=sys.stderr, flush=True)


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), process=False, force="scene")
    if isinstance(loaded, trimesh.Scene):
        parts = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not parts:
            raise SystemExit(f"no triangle geometry in {path}")
        mesh = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise SystemExit(f"unsupported geometry in {path}: {type(loaded)!r}")
    if mesh.faces.shape[0] == 0:
        raise SystemExit(f"{path} has no faces")
    # Binary STL stores each triangle with its own vertices. Merging them keeps
    # the OBJ close to the real vertex count, which matters because the network
    # runs furthest-point-sampling over every vertex.
    before = len(mesh.vertices)
    mesh.merge_vertices()
    if len(mesh.vertices) != before:
        log(f"merged vertices: {before} -> {len(mesh.vertices)}")
    return mesh


def detect_jaw(path: Path) -> str | None:
    for jaw, pattern in JAW_PATTERNS.items():
        if pattern.search(path.stem):
            return jaw
    return None


def jaw_from_geometry(vertices: np.ndarray, cell: float = 2.0) -> tuple[str, float, int]:
    """Decide the jaw from the shape of the arch, not from the file name.

    An upper scan is closed by the palate, so the area enclosed by the dental
    arch is covered by surface; a mandible has nothing inside the horseshoe. The
    score is the fraction of the deep interior (inside the arch, away from the
    surface) that carries geometry: ~1 for an upper jaw, ~0 for a lower one.
    Returns ``(jaw, score, interior_cells)``, with ``jaw = "unknown"`` when too
    little of the arch is enclosed to tell.
    """
    flat = vertices[:, :2]
    origin = flat.min(axis=0)
    ix = ((flat[:, 0] - origin[0]) // cell).astype(np.int64)
    iy = ((flat[:, 1] - origin[1]) // cell).astype(np.int64)
    ny, nx = int(iy.max()) + 1, int(ix.max()) + 1
    occupied = np.zeros((ny, nx), dtype=bool)
    occupied[iy, ix] = True

    # everything between the outermost occupied cells of each row/column
    enclosed = np.zeros_like(occupied)
    for row in range(ny):
        cols = np.where(occupied[row])[0]
        if cols.size:
            enclosed[row, cols.min():cols.max() + 1] = True
    for col in range(nx):
        rows = np.where(occupied[:, col])[0]
        if rows.size:
            enclosed[rows.min():rows.max() + 1, col] = True

    def erode(mask: np.ndarray) -> np.ndarray:
        out = mask.copy()
        out[1:, :] &= mask[:-1, :]
        out[:-1, :] &= mask[1:, :]
        out[:, 1:] &= mask[:, :-1]
        out[:, :-1] &= mask[:, 1:]
        out[0, :] = out[-1, :] = False
        out[:, 0] = out[:, -1] = False
        return out

    interior = erode(enclosed)
    near = occupied.copy()
    for _ in range(2):  # keep the band along the arch itself out of the test
        grown = near.copy()
        grown[1:, :] |= near[:-1, :]
        grown[:-1, :] |= near[1:, :]
        grown[:, 1:] |= near[:, :-1]
        grown[:, :-1] |= near[:, 1:]
        near = grown
    interior &= ~near

    cells = int(interior.sum())
    if cells < 20:
        return "unknown", 0.0, cells
    score = float((occupied & interior).sum() / cells)
    return ("upper" if score >= 0.5 else "lower"), score, cells


def mirror_asymmetry(values: np.ndarray) -> float:
    """How lopsided a coordinate distribution is about the middle of its range.

    The axis across a dental arch is roughly mirror-symmetric (left/right), while
    the axis along the arch is not (narrow and dense at the front, wide at the
    back), so the larger score marks the arch direction.
    """
    centre = (float(values.min()) + float(values.max())) / 2.0
    hist, _ = np.histogram(values - centre, bins=61)
    return float(np.abs(hist - hist[::-1]).sum() / max(int(hist.sum()), 1))


def reorient(vertices: np.ndarray, mode: str, flip_y: bool,
              flip_arch: bool = False) -> tuple[np.ndarray, dict]:
    """Move the scan into the frame the challenge data uses: X = across the
    arch, Y = front-to-back (the arch direction), Z = occlusal height.

    ``auto`` infers that frame from the geometry: the height is the smallest
    extent, and of the two remaining axes the arch direction is the less
    symmetric one (an arch is symmetric only across the midline). Falling back to
    the largest extent only when the two are equally lopsided, because a wide
    scan can be deeper than it is wide and then the largest extent is the
    across-arch axis. The Y sign (front vs back) cannot be recovered from the
    geometry, hence ``--flip-y``.

    The challenge frame is right-handed. Reordering a right-handed frame's axes
    can be an odd permutation, which is a reflection: the network would then see
    a mirrored jaw, and because its input features are the vertex normals, every
    normal would point into the surface instead of out of it. When the
    permutation is odd the arch axis is negated instead, which is a proper
    rotation (its sign is unknown anyway). ``--flip-y`` likewise turns the model
    by 180 degrees about Z rather than mirroring it.

    Returns the new vertices and the transform (``matrix``, ``offset``) such
    that ``obj_vertices = matrix @ scan_vertices - offset``.
    """
    signs = [1.0, 1.0, 1.0]
    if mode == "none":
        perm = [0, 1, 2]
    elif mode == "auto":
        extents = vertices.max(axis=0) - vertices.min(axis=0)
        small, mid, large = (int(a) for a in np.argsort(extents))
        asym_mid = mirror_asymmetry(vertices[:, mid])
        asym_large = mirror_asymmetry(vertices[:, large])
        if abs(asym_mid - asym_large) < 0.05:
            arch, across = large, mid
        elif asym_mid > asym_large:
            arch, across = mid, large
        else:
            arch, across = large, mid
        log(f"auto axes: Y<-{arch} (asym {max(asym_mid, asym_large):.2f}), "
            f"X<-{across} (asym {min(asym_mid, asym_large):.2f}), Z<-{small}")
        perm = [across, arch, small]
    else:
        src = {"x": 0, "y": 1, "z": 2}[mode]
        if src == 1:
            perm = [0, 1, 2]
        else:
            others = [axis for axis in (0, 1, 2) if axis != src]
            perm = [others[0], src, others[1]]

    basis = np.zeros((3, 3))
    for row, column in enumerate(perm):
        basis[row, column] = 1.0
    if np.linalg.det(basis) < 0:
        signs[1] = -1.0
        log(f"axes {perm} flip handedness, negating Y (arch) so the scan is not mirrored")

    matrix = np.diag(signs) @ basis
    if flip_y:
        matrix = np.diag([-1.0, -1.0, 1.0]) @ matrix
        log("--flip-y: rotating 180 degrees about Z (front/back swapped)")

    if flip_arch:
        # Rotate 180 degrees about the arch axis (Y in the reoriented frame).
        # This flips the across-arch (X) and the occlusal height (Z) axes, i.e.
        # it turns an upper jaw into a lower-like orientation (teeth pointing
        # up). Some upper scans (braces / trimmed arches) only segment cleanly
        # in that orientation; see the warning printed for upper jaws.
        matrix = np.diag([-1.0, 1.0, -1.0]) @ matrix
        log("--flip-arch: rotating 180 degrees about the arch (Y) axis "
            "(upper -> lower-like orientation)")

    out = vertices @ matrix.T
    offset = out.mean(axis=0)
    out -= offset
    log(f"determinant {np.linalg.det(matrix):+.2f}")
    return out, {"matrix": matrix.tolist(), "offset": offset.tolist()}


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as fh:
        fh.write("# generated by prepare_input.py (ToothGroupNetwork inference image)\n")
        for x, y, z in vertices:
            fh.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        # faces are 0-based in trimesh, 1-based in OBJ
        for a, b, c in faces + 1:
            fh.write(f"f {a} {b} {c}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="scan file: .stl, .ply or .obj")
    parser.add_argument("--out", required=True, help="root of the TGN input tree")
    parser.add_argument("--jaw", default="auto", choices=["auto", "upper", "lower"],
                        help="jaw of the scan; 'auto' decides from the geometry "
                             "(the palate closes the arch), then from the file name, "
                             "then from --default-jaw")
    parser.add_argument("--default-jaw", default="upper", choices=["upper", "lower"],
                        help="jaw to assume when neither the file name nor the geometry "
                             "says it; a warning is logged in that case")
    parser.add_argument("--case-name", default=None, help="override the case directory name")
    parser.add_argument("--up-axis", default="auto", choices=["auto", "x", "y", "z", "none"],
                        help="which source axis should become Y (the arch direction)")
    parser.add_argument("--flip-y", action="store_true", help="mirror the arch direction")
    parser.add_argument("--flip-arch", action="store_true",
                        help="rotate 180 degrees about the arch (Y) axis, turning an "
                             "upper jaw into a lower-like orientation (teeth pointing "
                             "up). Needed for some upper scans with braces / trimmed "
                             "arches; try it if a plain upper segments poorly")
    args = parser.parse_args()

    src = Path(args.input)
    if not src.is_file():
        raise SystemExit(f"input not found: {src}")

    mesh = load_mesh(src)
    # The pipeline runs furthest-point-sampling down to 24k points and raises on
    # smaller meshes, so a coarse scan is subdivided until it is large enough.
    for _ in range(6):
        if len(mesh.vertices) > 24000:
            break
        mesh = mesh.subdivide()
        log(f"subdivided to {len(mesh.vertices)} vertices")

    mesh_source_vertices = len(mesh.vertices)
    vertices, transform = reorient(np.asarray(mesh.vertices, dtype=np.float64),
                                   args.up_axis, args.flip_y, args.flip_arch)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    name_jaw = detect_jaw(src)
    if args.jaw != "auto":
        jaw = args.jaw
        log(f"jaw={jaw} (forced on the command line, the file name says {name_jaw})")
    else:
        # The file name is the only reliable signal: an intra-oral scan of the
        # upper jaw is often trimmed to the arch, and then it has no palate and
        # looks exactly like a mandible to any geometric test (a trimmed arch
        # scores 0.0, the same as a lower jaw). The palate test is therefore a
        # fallback for unnamed files, not a correction for named ones.
        geom_jaw, score, cells = jaw_from_geometry(vertices)
        if name_jaw:
            jaw = name_jaw
            if geom_jaw != "unknown" and geom_jaw != name_jaw:
                log(f"jaw={jaw} from the file name; the palate test says {geom_jaw} "
                    f"(occupancy {score:.2f} over {cells} cells), which happens when the "
                    "arch is trimmed and the palate is missing -- pass --jaw to override")
            else:
                log(f"jaw={jaw} from the file name (palate occupancy {score:.2f})")
        elif geom_jaw != "unknown":
            jaw = geom_jaw
            log(f"jaw={jaw} from the palate test (occupancy {score:.2f} over {cells} "
                "cells; no jaw in the file name)")
        else:
            jaw = args.default_jaw
            # A wrong jaw silently shifts every label by 20 (11-28 vs 31-48), which
            # looks like a broken prediction, so make it impossible to miss.
            log(f"WARNING: jaw={jaw} is a guess -- neither the file name nor the palate "
                f"test ({cells} interior cells, occupancy {score:.2f}) says which jaw this "
                "is, and every label is now shifted by 20 for a lower jaw. Rename the "
                "file to *_upper/*_lower or pass --jaw upper|lower.")

    if jaw == "upper" and not args.flip_arch:
        log("NOTE: upper jaw. If the resulting mask is scattered (labels not in arch "
            "order), re-run with --flip-arch: some upper scans (braces / trimmed "
            "arches) only segment cleanly in a lower-like orientation.")

    case = args.case_name or src.stem
    # upstream does ``basename.split('.')[0].split('_')`` and unpacks exactly two
    # values, so the case name must not contain '_' or '.'.
    case = re.sub(r"[^A-Za-z0-9-]+", "-", case).strip("-") or "scan"
    for suffix in ("-upper", "-lower"):
        if case.lower().endswith(suffix):
            case = case[: -len(suffix)]
    obj_path = Path(args.out) / case / f"{case}_{jaw}.obj"
    write_obj(obj_path, vertices, faces)

    # The prediction is per OBJ vertex, in the oriented frame; the meta file lets
    # the renderer put it back where the scan actually was.
    meta_path = obj_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps({
        "source": str(src),
        "jaw": jaw,
        "vertices": int(len(vertices)),
        "source_vertices": int(mesh_source_vertices),
        "matrix": transform["matrix"],
        "offset": transform["offset"],
    }), encoding="utf-8")

    extent = vertices.max(axis=0) - vertices.min(axis=0)
    log(f"{src.name}: {len(vertices)} vertices, {len(faces)} faces, jaw={jaw}")
    log("bbox (x,y,z) mm: " + " x ".join(f"{v:.1f}" for v in extent))
    print(obj_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
