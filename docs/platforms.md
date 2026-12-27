# Platforms

Linux x64 with NVIDIA Blackwell (sm_120), and Linux Arm64 with an integrated Blackwell GPU (sm_121). The
supported build and test matrix is Linux x64 and Linux Arm64. Run the Arm64 CPU tests on an Arm64 host or CI
lane; Linux x64 CI alone does not cover them. The GPU tests and the quality suite need a card.

MoEngine targets NVIDIA Blackwell (`sm_120` discrete GPUs and `sm_121` integrated GPUs) exclusively. Windows is not
supported; the supported operating systems are native Linux x64 and Linux Arm64.

| | Linux x64 | Linux Arm64 |
| --- | --- | --- |
| OS | x86-64, AVX2 (AVX-512 used when present) | Armv8.2 with the dot product, an integrated sm_121 GPU |
| Compiler, build | GCC 13+, CMake 3.24+ | GCC 13+, CMake 3.24+ |
| CUDA | 13 | 13 |

## Release archives

The release packager can produce `moengine-vX.Y.Z-linux-x64.tar.gz` or `moengine-vX.Y.Z-linux-arm64.tar.gz`
(one per invocation) when invoked with a tag matching the version in `CMakeLists.txt`. The archives contain
`bin/` (`moengine`, `moengine-vision`), `web/`, `data/profiles/`, `data/draft-vocab/`, `data/bench/`, `docs/`,
`tools/migrations/config_v1_to_v2.py`, `LICENSE`, `THIRD_PARTY_LICENSES`, and `README.md`. They contain no
`serve/` tree, `requirements.txt`, Python virtual environment, or CUDA libraries. Needs:

- An NVIDIA driver of the R580 branch or newer. When building archives with CUDA 13.0.2, the Linux minimum is
  580.95.05. On Linux, 615 builds before 615.71.09 make every reply loop endlessly: if output loops or looks
  garbled, update the driver before anything else.
- The CUDA 13 runtime libraries (cudart, cuBLAS) on the library path.
- glibc 2.38 and a libstdc++ that provides `GLIBCXX_3.4.32` (GCC 13's), on the Linux archives. Both are built on
  Ubuntu 24.04, so they will not start on Ubuntu 22.04 (glibc 2.35) and fail with
  `version 'GLIBC_2.38' not found` and `version 'GLIBCXX_3.4.32' not found`. Build from source on such a host, or use a
  container image; there is no older-baseline archive. A source build on Ubuntu 22.04 needs GCC 13+ and CMake 3.24+,
  which that release does not ship (it has GCC 11.4 and CMake 3.22), so the toolchain has to be raised first.
- No Python runtime or virtual environment is needed. After extracting the archive, run the native server directly:

```sh
cd moengine-vX.Y.Z-linux-x64                   # tar xzf the archive first
bin/moengine serve --config moengine_config.json
```

Then follow the README's quick start from the model download on. The archive includes benchmark fixtures for offline
use; CTest parity programs are built from the source tree.

## Container image

`Dockerfile` builds the engine, the native C++ HTTP/SSE server, and WebUI assets into one image on a CUDA 13 base.
It does not create a Python environment. Building it needs no GPU.

```sh
docker build -t moengine .
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
    -v "$PWD/appdata/moengine:/data" -v "$PWD/models:/models" -p 8080:8080 moengine \
    --config /data/moengine_config.json --api-key KEY
```

`/data` holds `moengine_config.json` (v2; `tools/migrations/config_v1_to_v2.py` converts an older file) and optional
engine logs. A checkpoint is read where it lies, so checkpoints go on `/models` and the config names them by their mount path
(`/models/<checkpoint>`); paths in the config are relative to the config file. Native Hub downloads require an explicit
`download-dir`; MoEngine does not auto-provision a cache under `~/.cache`. The entrypoint is
`moengine serve --host 0.0.0.0`; pass `--config /data/moengine_config.json` and, for a non-loopback bind, an API key
after the image name. The served port is `server.port` (8080) and the mapped host port has to match it; `--gpu` names the cards the container sees.

Benchmark and quality numbers describe native runs, not the container.

## Platform code

OS code lives only behind the platform layer: [platform code](architecture/platform-code.md).

## FFmpeg for video

Video input loads FFmpeg's shared libraries at run time (libavformat, libavcodec, libavutil and libswscale of release 6, 7, 8 or 9; nothing
is linked or shipped). Linux: the distribution's runtime packages (`libavformat62` and its siblings on Ubuntu 26.04, `libavformat60`
on 24.04), found by the system loader. Without them video is off and the server says why.
GPU decoding needs an FFmpeg build with NVDEC (the distribution packages have it); without it frames decode on the CPU.

## Building on Linux

```sh
cmake -S . -B build-dev -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DMOENGINE_MODELS=all
cmake --build build-dev -j
ctest --test-dir build-dev -L cpu -j 8 --output-on-failure
```

The executables land in `bin/` whatever the generator is, beside `data/`.

Set `MOENGINE_MODELS=all` or the ids of the models you want ([building](building.md#building-only-some-models)).
