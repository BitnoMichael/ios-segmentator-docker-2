# syntax=docker/dockerfile:1.7
#
# ToothGroupNetwork — inference-only image for Hugging Face Jobs.
#
#   stage 1 (builder): pins the challenge_branch sources, patches the bundled
#                      `pointops` CUDA extension, compiles it into a wheel and
#                      downloads the public challenge checkpoints.
#   stage 2 (runtime): python3.8 + torch 1.13.1+cu117 + pointops + TGN + weights.
#
# Build from the REPOSITORY ROOT:
#   docker build -t toothgroupnetwork:latest .
# Run:
#   docker run --gpus all toothgroupnetwork:latest --case /data/scan.stl --save_path /data/out

ARG CUDA_VERSION=11.7.1
ARG UBUNTU_VERSION=20.04

###############################################################################
# Stage 1 — builder
###############################################################################
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG TORCH_VERSION=1.13.1+cu117
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6"
ARG TGN_REPO=https://github.com/limhoyeon/ToothGroupNetwork.git
ARG TGN_REF=f184332d358af44dd5f96585020a6aa1d6aeb1ca
ARG TGN_CKPTS_URL=https://drive.google.com/uc?id=1R2sMFYbb5IvOJL-1x38mJMs0EGFzdQyJ

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
    MAX_JOBS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates build-essential ninja-build \
        python3.8 python3.8-dev python3.8-venv python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN python3.8 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv

RUN pip install --upgrade "pip==23.3.2" "setuptools==68.2.2" "wheel==0.41.3"

# torch is needed to build pointops (headers + cpp_extension).
RUN pip install "typing-extensions==4.12.2" \
    && pip install --extra-index-url https://download.pytorch.org/whl/cu117 \
        "torch==${TORCH_VERSION}"

# --- upstream sources (pinned) -------------------------------------------------
RUN git init /src/tgn \
    && cd /src/tgn \
    && git remote add origin "${TGN_REPO}" \
    && git fetch --depth 1 origin "${TGN_REF}" \
    && git checkout --detach FETCH_HEAD \
    && rm -rf .git \
    && test -f inference_mid.py \
    && test -f inference_final.py \
    && test -f external_libs/pointops/setup.py

COPY scripts/patch_pointops.py /tmp/patch_pointops.py
RUN python /tmp/patch_pointops.py /src/tgn/external_libs/pointops \
    && rm -f /tmp/patch_pointops.py

# Build the CUDA extension into a wheel (reuse the torch installed above).
RUN cd /src/tgn/external_libs/pointops \
    && pip wheel . --no-deps --no-build-isolation --wheel-dir /wheels \
    && ls -l /wheels

# --- public challenge checkpoints (~577 MB) ------------------------------------
COPY scripts/fetch_ckpts.py /tmp/fetch_ckpts.py
RUN pip install "gdown==5.2.0" \
    && python /tmp/fetch_ckpts.py --dest /src/tgn/ckpts --url "${TGN_CKPTS_URL}" \
    && rm -f /tmp/fetch_ckpts.py \
    && test -s /src/tgn/ckpts/0707_cosannealing_val.h5 \
    && test -s /src/tgn/ckpts/0711_bd_cbl_aug_test_val.h5

###############################################################################
# Stage 2 — runtime
###############################################################################
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ARG TORCH_VERSION=1.13.1+cu117

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv \
    MPLBACKEND=Agg \
    APP_DIR=/app \
    TGN_DIR=/app/tgn

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates python3.8 python3.8-venv python3-pip \
        libgl1 libglib2.0-0 libgomp1 libsm6 libice6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3.8 -m venv /opt/venv \
    && pip install --upgrade "pip==23.3.2" "setuptools==68.2.2" "wheel==0.41.3"

COPY requirements.txt /tmp/requirements.txt
RUN pip install "typing-extensions==4.12.2" \
    && pip install --extra-index-url https://download.pytorch.org/whl/cu117 \
        "torch==${TORCH_VERSION}" \
    && pip install -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

# --- compiled pointops extension ----------------------------------------------
COPY --from=builder /wheels /wheels
RUN pip install --no-deps /wheels/*.whl \
    && python -c "import torch, pointops_cuda; print('pointops_cuda ok')" \
    && rm -rf /wheels

# --- model code + weights + helpers -------------------------------------------
COPY --from=builder /src/tgn /app/tgn
COPY scripts /opt/tgn/scripts
COPY entrypoint.sh /usr/local/bin/toothgroup-entrypoint
COPY selftest.sh /usr/local/bin/toothgroup-selftest
RUN chmod +x /usr/local/bin/toothgroup-entrypoint /usr/local/bin/toothgroup-selftest \
    && cd /app/tgn \
    && python -c "import torch; from external_libs.pointops.functions import pointops; \
print('pointops python api ok:', pointops.furthestsampling.__module__)" \
    && find /app -name "__pycache__" -type d -prune -exec rm -rf {} + \
    && rm -rf /root/.cache

WORKDIR /app/tgn
VOLUME ["/data"]
ENTRYPOINT ["/usr/local/bin/toothgroup-entrypoint"]
CMD ["--help"]
