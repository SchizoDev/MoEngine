# Platform code

MoEngine supports native Linux x64 and Linux Arm64 only. OS code lives only in `src/platform/` and
`include/moengine/platform/`; other code has no raw OS calls (mmap, madvise, pread, pthread/affinity, fork/exec/pipe,
dlopen, or /proc and /sys reads). `tools/check_platform_boundary.sh` enforces the boundary. Each seam has a POSIX body
and a test in `tests/platform/`. Paths are UTF-8 and go through the platform file calls.
