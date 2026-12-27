// tests/plugins/test_bad_abi_plugin_lib.cpp - Runtime .so fixture with mismatched ABI version.
#include "moengine/plugins/format_plugin.hpp"

namespace {

int noop_probe(const char*) { return 0; }
int noop_open(const char*, const char*, PluginRepoHandle*, char*, size_t) { return 1; }
void noop_close(PluginRepoHandle) {}
size_t noop_workspace(PluginRepoHandle, int32_t) { return 0; }
int noop_warmup(PluginRepoHandle, cudaStream_t) { return 0; }
uint64_t noop_epoch(PluginRepoHandle) { return 1; }
int noop_desc(PluginRepoHandle, const char*, WeightSlabDesc*) { return 1; }
int noop_read(PluginRepoHandle, const char*, void*, size_t, char*, size_t) { return 1; }

const FormatPluginVTable kBadAbiVTable = {
    .name = "bad_abi_fmt",
    .abi_version = 999u,
    .probe = noop_probe,
    .open = noop_open,
    .close = noop_close,
    .workspace_bytes = noop_workspace,
    .warmup = noop_warmup,
    .state_epoch = noop_epoch,
    .describe_tensor = noop_desc,
    .describe_expert = nullptr,
    .read_tensor = noop_read,
    .read_expert = nullptr,
    .linear_group = nullptr,
    .moe_gpu = nullptr,
    .cpu_act_stride = nullptr,
    .cpu_quant_act = nullptr,
    .moe_cpu = nullptr,
    .describe_container = nullptr,
    .bind_tensor = nullptr,
    .read_metadata = nullptr,
};

}  // namespace

extern "C" const FormatPluginVTable* moengine_format_plugin_entry(void) {
    return &kBadAbiVTable;
}
