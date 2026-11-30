#!/usr/bin/env python3
"""Convert an intra-oral scan (STL / PLY / OBJ) into the input layout TGN wants.

ToothGroupNetwork expects ``<input>/<case>/<case>_upper.obj`` (or ``_lower``)
and infers the jaw from the file name. This helper

* loads the mesh with trimesh (vertex order preserved),
* optionally re-orients it so the arch runs along +Y (upstream normalises every
  coordinate by the Y extent, so Y has to be the arch direction),
* writes a plain ``v``/``f`` OBJ.

The OBJ path is printed on stdout (logs go to stderr) so the entrypoint can
capture it.
"""
from __future__ import annotations  # py3.8: keep PEP 585 / PEP 604 annotations unevaluated

import argparse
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


def reorient(vertices: np.ndarray, mode: str, flip_y: bool) -> np.ndarray:
    """Return vertices in the frame the challenge data uses: X = across the
    arch, Y = front-to-back (the arch direction), Z = occlusal height.

    ``auto`` infers that frame from the geometry: the height is the smallest
    extent, and of the two remaining axes the arch direction is the less
    symmetric one (an arch is symmetric only across the midline). Falling back to
    the largest extent only when the two are equally lopsided, because a wide
    scan can be deeper than it is wide and then the largest extent is the
    across-arch axis. The Y sign (front vs back) cannot be recovered from the
    geometry, hence ``--flip-y``.
    """
    if mode == "none":
        out = vertices.copy()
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
        out = vertices[:, [across, arch, small]].copy()
    else:
        src = {"x": 0, "y": 1, "z": 2}[mode]
        if src == 1:
            out = vertices.copy()
        else:
            others = [axis for axis in (0, 1, 2) if axis != src]
            out = vertices[:, [others[0], src, others[1]]].copy()
    if flip_y:
        out[:, 1] = -out[:, 1]
    out -= out.mean(axis=0, keepdims=True)
    return out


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
    parser.add_argument("--default-jaw", default="upper", choices=["upper", "lower"])
    parser.add_argument("--case-name", default=None, help="override the case directory name")
    parser.add_argument("--up-axis", default="auto", choices=["auto", "x", "y", "z", "none"],
                        help="which source axis should become Y (the arch direction)")
    parser.add_argument("--flip-y", action="store_true", help="mirror the arch direction")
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

    vertices = reorient(np.asarray(mesh.vertices, dtype=np.float64), args.up_axis, args.flip_y)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    name_jaw = detect_jaw(src)
    if args.jaw != "auto":
        jaw = args.jaw
        log(f"jaw={jaw} (forced on the command line, the file name says {name_jaw})")
    else:
        geom_jaw, score, cells = jaw_from_geometry(vertices)
        if geom_jaw == "unknown":
            jaw = name_jaw or args.default_jaw
            log(f"jaw={jaw} (too little of the arch is enclosed to test for a palate; "
                f"using the file name, which says {name_jaw})")
        else:
            jaw = geom_jaw
            note = ""
            if name_jaw not in (None, jaw):
                note = (f"; the file name says {name_jaw}, geometry wins "
                        "(--jaw upper|lower overrides)")
            log(f"jaw={jaw} (palate occupancy {score:.2f} over {cells} interior cells{note})")

    case = args.case_name or src.stem
    # upstream does ``basename.split('.')[0].split('_')`` and unpacks exactly two
    # values, so the case name must not contain '_' or '.'.
    case = re.sub(r"[^A-Za-z0-9-]+", "-", case).strip("-") or "scan"
    for suffix in ("-upper", "-lower"):
        if case.lower().endswith(suffix):
            case = case[: -len(suffix)]
    obj_path = Path(args.out) / case / f"{case}_{jaw}.obj"
    write_obj(obj_path, vertices, faces)

    extent = vertices.max(axis=0) - vertices.min(axis=0)
    log(f"{src.name}: {len(vertices)} vertices, {len(faces)} faces, jaw={jaw}")
    log("bbox (x,y,z) mm: " + " x ".join(f"{v:.1f}" for v in extent))
    print(obj_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
