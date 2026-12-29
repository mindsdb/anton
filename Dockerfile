# minds-anton-scratchpad: the sandbox pod image (anton + scratchpad boot + cloud_turn entrypoint).
# Consumed by scratchpad-controller (SCRATCHPAD_CONTROLLER__SCRATCHPAD_IMAGE) and Minds.
# The controller execs `python -m anton.cloud_turn` or `/usr/local/bin/cloud-turn` (whole turn) or
# `/usr/local/bin/scratchpad-boot.sh` (single cell) inside a gVisor pod running as UID 1000.
FROM python:3.12-slim

# uv is required at RUNTIME: each pad's venv is created and installed into with it, through
# ANTON_UV_PATH=/usr/local/bin/uv, so uv must be present at exactly that path.
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

# The version, supplied by the caller because hatch-vcs cannot derive it here:
# .git is excluded from the build context (see .dockerignore) to keep the image
# lean, so there is no history to describe. The workflow resolves it from tags
# and passes it in (ENG-1796).
#
# This was the constant 2.0.0 until 2026-08-26, which meant every pod that ever
# ran reported the same version. It was not a fallback that fired occasionally —
# it was the only value cloud ever reported, and being a well-formed release
# number it read as a legitimate cohort in any breakdown rather than as a null.
# Whatever replaces it must stay derived; a constant here is undetectable
# downstream.
ARG ANTON_VERSION

# PYTHONNOUSERSITE: the runtime user's home is writable by cell code, so Python
# must not load startup files from its user site-packages.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONNOUSERSITE=1 \
    PYTHONUNBUFFERED=1 \
    SETUPTOOLS_SCM_PRETEND_VERSION=${ANTON_VERSION} \
    VIRTUAL_ENV=/opt/anton-venv \
    PATH=/opt/anton-venv/bin:/usr/local/bin:$PATH \
    UV_LINK_MODE=copy

# What a pad needs to run a headless Chromium through Playwright (the promo-video
# skill films websites with it; anton.core.video.site) and to draw text with real
# fonts. The browser itself is NOT baked in: a pad that needs one downloads
# Playwright's headless shell into its home on first use (~100 MB), so pods that
# never film pay nothing for it. These are exactly the shared libraries
# `ldd chrome-headless-shell` reports missing on python:3.12-slim, plus
# libatomic1 for Playwright's Node driver, fontconfig and DejaVu (the slim image
# has no fonts at all). libgbm1 is taken without its Mesa dependency: the
# library is only linked, never used, by a headless shell that renders with its
# bundled SwiftShader, and Mesa would pull in LLVM (~170 MB). About 28 MB in all.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
         libatomic1 libnss3 libnspr4 libatk1.0-0 libatk-bridge2.0-0 libatspi2.0-0 libdbus-1-3 libexpat1 \
         libglib2.0-0 libx11-6 libxcb1 libxcomposite1 libxdamage1 libxext6 libxfixes3 libxrandr2 \
         libxkbcommon0 libasound2 libdrm2 libwayland-server0 fontconfig fonts-dejavu-core \
    && cd /tmp && apt-get download libgbm1 && dpkg -x libgbm1_*.deb /tmp/gbm \
    && cp -a /tmp/gbm/usr/lib/*-linux-gnu/libgbm.so.1* "/usr/lib/$(uname -m)-linux-gnu/" && ldconfig \
    && rm -rf /tmp/gbm /tmp/libgbm1_*.deb /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

# Install anton into a root-owned venv. Cell code runs as UID 1000, the same user as the
# agent process, so a venv it could write would let a cell change the code the agent
# loads. Packages a pad installs go into that pad's own venv. `uv sync --locked` installs the exact versions
# from uv.lock; a bare `uv pip install .` re-resolves at build time, which is
# what silently pulled anthropic 1.x (httpx2) into pods while the lockfile
# still pinned 0.x. The scratchpad group includes the cloud SDK in the same
# reviewed lock. A stale lock fails instead of changing the selected packages.
# The empty-ARG guard runs first: with no pretend-version and no .git, hatch-vcs
# fails deep inside the sync with an error that does not mention the build arg.
# Fail here instead, naming the cause — and never fall back to a made-up version,
# which is the failure mode this whole change exists to remove.
# compileall: the base image strips every .pyc and PYTHONDONTWRITEBYTECODE stops
# rewriting them, so each turn recompiled stdlib, deps and anton from source.
RUN test -n "$SETUPTOOLS_SCM_PRETEND_VERSION" \
    || { echo "ERROR: --build-arg ANTON_VERSION is required (ENG-1796)." >&2; exit 1; } \
    && case "$SETUPTOOLS_SCM_PRETEND_VERSION" in 2.0.0*) \
         echo "ERROR: ANTON_VERSION=$SETUPTOOLS_SCM_PRETEND_VERSION is the hatch-vcs" >&2; \
         echo "       fallback, which means the resolver found no tags. Baking it would" >&2; \
         echo "       restore the exact constant this guard exists to remove (ENG-1796)." >&2; \
         exit 1 ;; \
       esac \
    && { test ! -e /app/.git \
         || { echo "ERROR: .git entered the build context (ENG-1796). This image is" >&2; \
              echo "       SINGLE-STAGE, so it would ship the repo's full history to every" >&2; \
              echo "       pod — and the pretend-version hides it: the version stays correct," >&2; \
              echo "       so nothing else would ever fail. Keep .git in .dockerignore." >&2; \
              exit 1; }; } \
    && uv venv "$VIRTUAL_ENV" \
    && UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV" uv sync --locked --no-dev --group scratchpad --no-cache \
    && python -m compileall -q -j 0 -x '/(test|tests|idle_test)/' \
         /usr/local/lib/python3.12 "$VIRTUAL_ENV" /app/anton

# scratchpad-boot.sh: the single-cell entrypoint the controller execs (reads code + delimiter on stdin).
RUN printf '#!/bin/sh\nexec python -m anton.core.backends.scratchpad_boot\n' \
      > /usr/local/bin/scratchpad-boot.sh \
    && chmod 0755 /usr/local/bin/scratchpad-boot.sh

# cloud-turn-resident: the pod's main process when the controller enables it; it
# preloads the turn and forks one process per turn. cloud-turn: what the
# controller then execs for a turn, handing it to the resident or running it
# directly when there is none. The launcher is standard library only, so it runs
# isolated and without site-packages, by the path of the installed module.
RUN printf '#!/bin/sh\nexec python -m anton.cloud_turn.resident\n' \
      > /usr/local/bin/cloud-turn-resident \
    && printf '#!/bin/sh\nexec %s -I -S %s "$@"\n' "$VIRTUAL_ENV/bin/python" \
      "$(python -c 'import anton.cloud_turn.launcher as m; print(m.__file__)')" \
      > /usr/local/bin/cloud-turn \
    && chmod 0755 /usr/local/bin/cloud-turn-resident /usr/local/bin/cloud-turn

# Non-root, matching the pod securityContext (drop ALL caps, no service-account token, fs_group 1000, gVisor).
RUN useradd -u 1000 -m -s /bin/sh scratchpad
USER 1000

# Run both entrypoints once, as the pod's uid, before this image can be pushed.
# The build is otherwise green for an image no pod can serve a turn with: every
# check up to here proves the image was ASSEMBLED, none proves it RUNS. See
# docker/image_smoke.py for what each check is guarding against.
RUN python /app/docker/image_smoke.py

# The controller always execs an explicit command; this default keeps the image runnable standalone.
CMD ["python", "-m", "anton.cloud_turn"]
