# syntax=docker/dockerfile:1
ARG PYTHON_IMAGE=python:3.11-slim-trixie@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
FROM --platform=$BUILDPLATFORM ${PYTHON_IMAGE} AS packaging
RUN python -m venv /tools \
 && /tools/bin/pip install --no-cache-dir poetry==2.1.3 poetry-plugin-export==1.9.0
WORKDIR /build
COPY pyproject.toml README.md ./
COPY quantmsrescore ./quantmsrescore
COPY containers ./containers
RUN /tools/bin/poetry build --format wheel \
 && /tools/bin/poetry -C containers check --lock \
 && /tools/bin/poetry -C containers/cpu check --lock \
 && /tools/bin/poetry -C containers export --output /tmp/gpu.lock \
 && /tools/bin/poetry -C containers/cpu export --output /tmp/cpu.lock \
 && python containers/runtime.py export /tmp/gpu.lock /tmp/cpu.lock

FROM ${PYTHON_IMAGE} AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0t64 \
    libgomp1 \
    procps \
 && rm -rf /var/lib/apt/lists/*
ENV HOME=/app \
    PEPTDEEP_HOME=/app \
    MPLCONFIGDIR=/app/.config/matplotlib \
    LANG=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

FROM runtime AS cpu
RUN --mount=type=bind,from=packaging,source=/tmp/cpu.lock,target=/tmp/runtime.lock \
    --mount=type=bind,from=packaging,source=/build/dist,target=/tmp/dist \
    --mount=type=bind,from=packaging,source=/build/containers/runtime.py,target=/tmp/runtime.py \
    --mount=type=cache,target=/root/.cache/pip,id=rescoring-pip \
    PIP_CACHE_DIR=/root/.cache/pip python -m pip install --no-deps --no-compile --only-binary=:all: --require-hashes -r /tmp/runtime.lock \
 && python -m pip install --no-cache-dir --no-deps --no-compile /tmp/dist/*.whl \
 && python /tmp/runtime.py cpu \
 && python -m pip check
RUN rescoring --help \
 && python -c "import tensorflow as tf, torch, pyopenms; assert not tf.test.is_built_with_cuda(); assert torch.version.cuda is None"

# Keep the CUDA image as the default target for existing build commands.
FROM runtime AS gpu
RUN --mount=type=bind,from=packaging,source=/tmp/gpu.lock,target=/tmp/runtime.lock \
    --mount=type=bind,from=packaging,source=/build/dist,target=/tmp/dist \
    python -m pip install --no-cache-dir --no-deps --no-compile --only-binary=:all: --require-hashes -r /tmp/runtime.lock \
 && python -m pip install --no-cache-dir --no-deps --no-compile /tmp/dist/*.whl \
 && python -m pip check
RUN rescoring --help \
 && python -c "import tensorflow as tf, torch, pyopenms; assert tf.test.is_built_with_cuda(); assert torch.version.cuda is not None"
