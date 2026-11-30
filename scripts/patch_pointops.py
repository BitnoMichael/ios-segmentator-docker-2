#!/usr/bin/env python3
"""Make ToothGroupNetwork's bundled ``pointops`` build with PyTorch >= 1.11.

Two problems with the sources pinned in the TGN repository:

1. The ``.cpp`` files still ``#include <THC/THC.h>``. PyTorch 1.11 removed the
   legacy THC headers, so the include has to go (the code already uses
   ``ATen/cuda/CUDAContext.h`` where it needs the stream).
2. ``setup.py`` hardcodes ``-gencode arch=compute_61`` and ``compute_75``. That
   hides the ``TORCH_CUDA_ARCH_LIST`` used by the rest of the image, so the
   extension only runs on Pascal/Turing. Dropping the explicit ``-gencode``
   flags lets torch.utils.cpp_extension add the architectures we ask for.

Usage: python patch_pointops.py /path/to/repo
"""

import pathlib
import re
import sys

THC_PATTERNS = [
    re.compile(r"^\s*#include\s*<THC/THC\.h>\s*$", re.M),
    re.compile(r"^\s*extern\s+THCState\s*\*\s*state;\s*$", re.M),
]


def patch_sources(root: pathlib.Path) -> int:
    changed = 0
    for path in root.rglob("*"):
        if path.suffix not in {".cpp", ".cu", ".h", ".cuh"}:
            continue
        text = path.read_text(errors="replace")
        new = text
        for pattern in THC_PATTERNS:
            new = pattern.sub("", new)
        new = new.replace("THCudaCheck", "AT_CUDA_CHECK")
        new = new.replace(
            "THCState_getCurrentStream(state)",
            "at::cuda::getCurrentCUDAStream()",
        )
        if new != text:
            path.write_text(new)
            changed += 1
    return changed


def patch_setup(root: pathlib.Path) -> bool:
    setup_py = root / "setup.py"
    text = setup_py.read_text()
    new, count = re.subn(
        r"extra_compile_args=\{[^\n]*\}",
        "extra_compile_args={'cxx': ['-g'], 'nvcc': ['-O2']}",
        text,
    )
    if count == 0:
        return False
    setup_py.write_text(new)
    return True


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1])
    if not (root / "setup.py").is_file():
        print(f"[patch_pointops] no setup.py in {root}", file=sys.stderr)
        return 1
    changed = patch_sources(root)
    patched_setup = patch_setup(root)
    print(f"[patch_pointops] rewrote {changed} source file(s), setup.py patched: {patched_setup}")
    leftovers = []
    for path in root.rglob("*"):
        if path.suffix in {".cpp", ".cu", ".h", ".cuh"}:
            if "THC/THC.h" in path.read_text(errors="replace"):
                leftovers.append(str(path))
    if leftovers:
        print("[patch_pointops] THC includes left in: " + ", ".join(leftovers), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
