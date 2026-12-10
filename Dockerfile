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
 && mkdir /locks \
 && for profile in gpu cpu deeplc-ms2pip-cpu alphapeptdeep-gpu; do \
      case "$profile" in \
        gpu) project=containers ;; \
        cpu) project=containers/cpu ;; \
        deeplc-ms2pip-cpu) project=containers/deeplc-ms2pip ;; \
        alphapeptdeep-gpu) project=containers/alphapeptdeep ;; \
      esac; \
      /tools/bin/poetry -C "$project" check --lock \
      && /tools/bin/poetry -C "$project" export --output "/locks/$profile.lock" || exit 1; \
    done \
 && python containers/runtime.py export /locks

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
RUN --mount=type=bind,from=packaging,source=/locks/common.lock,target=/tmp/runtime.lock \
    python -m pip install --no-cache-dir --no-deps --no-compile --only-binary=:all: --require-hashes -r /tmp/runtime.lock \
 && chmod 0755 /app

FROM runtime AS deeplc-ms2pip-cpu
ENV RESCORING_DOWNLOAD_MODELS=ms2pip
RUN --mount=type=bind,from=packaging,source=/locks/deeplc-ms2pip-cpu.lock,target=/tmp/runtime.lock \
    --mount=type=bind,from=packaging,source=/build/dist,target=/tmp/dist \
    --mount=type=bind,from=packaging,source=/build/containers/runtime.py,target=/tmp/runtime.py \
    python -m pip install --no-cache-dir --no-deps --no-compile --only-binary=:all: --require-hashes -r /tmp/runtime.lock \
 && python -m pip install --no-cache-dir --no-deps --no-compile /tmp/dist/*.whl \
 && python /tmp/runtime.py deeplc-ms2pip-cpu \
 && python -m pip check
RUN rescoring --help \
 && python -c "import importlib.util as u; import tensorflow as tf, pyopenms; from quantmsrescore.annotator import FeatureAnnotator; FeatureAnnotator('deeplc,ms2pip'); assert not tf.test.is_built_with_cuda(); assert all(u.find_spec(x) is None for x in ('torch', 'peptdeep', 'nvidia', 'triton'))"

FROM runtime AS alphapeptdeep-gpu
ENV RESCORING_FEATURE_GENERATORS=alphapeptdeep \
    RESCORING_DOWNLOAD_MODELS=alphapeptdeep
RUN --mount=type=bind,from=packaging,source=/locks/alphapeptdeep-gpu.lock,target=/tmp/runtime.lock \
    --mount=type=bind,from=packaging,source=/build/dist,target=/tmp/dist \
    --mount=type=bind,from=packaging,source=/build/containers/runtime.py,target=/tmp/runtime.py \
    python -m pip install --no-cache-dir --no-deps --no-compile --only-binary=:all: --require-hashes -r /tmp/runtime.lock \
 && python -m pip install --no-cache-dir --no-deps --no-compile /tmp/dist/*.whl \
 && python /tmp/runtime.py alphapeptdeep-gpu \
 && python -m pip check
RUN rescoring --help \
 && python -c "import importlib.util as u; import torch, pyopenms; from quantmsrescore.alphapeptdeep import AlphaPeptDeepAnnotator; assert torch.version.cuda is not None; assert all(u.find_spec(x) is None for x in ('tensorflow', 'deeplc', 'ms2rescore'))"

FROM runtime AS cpu
RUN --mount=type=bind,from=packaging,source=/locks/cpu.lock,target=/tmp/runtime.lock \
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
RUN --mount=type=bind,from=packaging,source=/locks/gpu.lock,target=/tmp/runtime.lock \
    --mount=type=bind,from=packaging,source=/build/dist,target=/tmp/dist \
    python -m pip install --no-cache-dir --no-deps --no-compile --only-binary=:all: --require-hashes -r /tmp/runtime.lock \
 && python -m pip install --no-cache-dir --no-deps --no-compile /tmp/dist/*.whl \
 && python -m pip check
RUN rescoring --help \
 && python -c "import tensorflow as tf, torch, pyopenms; assert tf.test.is_built_with_cuda(); assert torch.version.cuda is not None"
