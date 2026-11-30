#!/usr/bin/env bash
# Verify the ToothGroupNetwork image: imports, CUDA, pointops kernel, checkpoints.
set -euo pipefail

TGN_DIR="${TGN_DIR:-/app/tgn}"
CKPT_DIR="${CKPT_DIR:-${TGN_DIR}/ckpts}"

echo "== python =="
python -V
python -c "import torch, sklearn, open3d, trimesh; print('torch', torch.__version__); print('cuda', torch.cuda.is_available())"

cd "$TGN_DIR"
echo "== pointops =="
python - <<'PY'
import torch
from external_libs.pointops.functions import pointops

xyz = torch.rand(1000, 3).cuda()
offset = torch.tensor([1000]).cuda().int()
n = torch.tensor([100]).cuda().int()
idx = pointops.furthestsampling(xyz, offset, n)
print("furthestsampling ->", tuple(idx.shape))
PY

echo "== checkpoints =="
python - <<'PY'
import pathlib, torch
ckpts = sorted(pathlib.Path("ckpts").glob("*.h5"))
assert ckpts, "no checkpoints"
for path in sorted(ckpts):
    state = torch.load(str(path), map_location="cpu")
    print(f"{path.name}: {len(state)} tensors")
PY

echo "selftest OK"
