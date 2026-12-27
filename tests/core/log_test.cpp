// include/moengine/log.hpp: the line each level renders. The writes themselves are one call each to stderr.
#include "moengine/log.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void is(const std::string& got, const std::string& want, const char* what) {
    const bool ok = got == want;
    std::printf("log %-52s %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) {
        std::printf("   got  %s\n   want %s\n", got.c_str(), want.c_str());
        ++failures;
    }
}

}  // namespace

int main() {
    using moengine::log::Level;
    using moengine::log::render;
    is(render(Level::info, "moengine generate", "session is up (engine %s)", "1.2"),
       "moengine generate: session is up (engine 1.2)\n", "info keeps the tag and has no marker");
    is(render(Level::warning, "moengine serve", "RAM %d MiB low", 512), "moengine serve: warning: RAM 512 MiB low\n",
       "warning marker after the tag");
    is(render(Level::error, "moengine generate", "cannot open %s", "x.pack"),
       "moengine generate: error: cannot open x.pack\n", "error marker after the tag");
    is(render(Level::error, "moengine", "kernel: %s", "bad"), "moengine: error: kernel: bad\n", "a line of no area");
    is(render(Level::warning, "moengine-bench", "NVML is unavailable"), "moengine-bench: warning: NVML is unavailable\n",
       "a tool's own tag");
    is(render(Level::info, "moengine load", "plan %s%s %llu", "copy ", "cuda1", 4096ull),
       "moengine load: plan copy cuda1 4096\n", "a parsed progress line is unchanged");
    is(render(Level::info, "moengine serve", "%.0f%% of %lld", 12.0, 7ll), "moengine serve: 12% of 7\n", "percent signs");
    is(render(Level::info, "moengine", "%s", ""), "moengine: \n", "an empty message");
    const std::string longer(1500, 'x');
    is(render(Level::error, "moengine generate", "%s", longer.c_str()), "moengine generate: error: " + longer + "\n",
       "a message longer than the first buffer");
    is(render(Level::info, "moengine serve", "two\nlines"), "moengine serve: two\nlines\n", "an inner newline is kept");
    is(moengine::log::line(Level::warning, "moengine mtp", "text"), "moengine mtp: warning: text", "line() has no newline");

    // parse() reads back what render() wrote, and the older forms
    const auto parsed = [](const std::string& l) {
        moengine::log::Parsed p;
        if (!moengine::log::parse(l, p)) return std::string("not a log line");
        return std::string(p.level == Level::error ? "error" : p.level == Level::warning ? "warning" : "info") + "|" +
               p.tag + "|" + p.text;
    };
    is(parsed("moengine generate: error: no GPU"), "error|moengine generate|no GPU", "parse: error");
    is(parsed("moengine serve: warning: low RAM"), "warning|moengine serve|low RAM", "parse: warning");
    is(parsed("moengine load: cuda0 1 2"), "info|moengine load|cuda0 1 2", "parse: info");
    is(parsed("moengine: error: kernel: bad"), "error|moengine|kernel: bad", "parse: no area");
    is(parsed("moengine-bench: warning: NVML"), "warning|moengine-bench|NVML", "parse: a tool's tag");
    is(parsed("basalt generate: error: no GPU"), "not a log line", "parse: basalt tag is no longer an engine log");
    is(parsed("basalt serve: warning: low RAM"), "not a log line", "parse: basalt warning is no longer an engine log");
    is(parsed("basalt load: cuda0 1 2"), "not a log line", "parse: basalt info is no longer an engine log");
    is(parsed("basalt error: old form"), "not a log line", "parse: basalt older error form is no longer an engine log");
    is(parsed("basalt warning: old form"), "not a log line", "parse: basalt older warning form is no longer an engine log");
    is(parsed("moengine error: old form"), "error|moengine|old form", "parse: older error form");
    is(parsed("moengine warning: old form"), "warning|moengine|old form", "parse: older warning form");
    is(parsed("moengine serve: no error here"), "info|moengine serve|no error here", "parse: the word error is no marker");
    is(parsed("CUDA error: out of memory"), "not a log line", "parse: a line of another writer");
    is(parsed("moengine (ms/window): x"), "not a log line", "parse: odd characters in the tag");
    return failures == 0 ? 0 : 1;
}
