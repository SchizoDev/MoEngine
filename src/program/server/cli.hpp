// src/program/server/cli.hpp - native `moengine serve` CLI entrypoint (Issue #202 Stage 1).
#pragma once

namespace moengine::program::serve_cpp {

/// Native C++ HTTP frontend over a resident `moengine --serve` child process.
int serve_cpp_subcommand(int argc, char** argv);

}  // namespace moengine::program::serve_cpp
