#include "../common/suite_main.hpp"

int run_conversation_cache_test();
int run_resident_pack_room_test();
int run_ram_expert_guard_test();

int main(int argc, char** argv) {
    return moengine::test::run_suite("core_header", {
        {"conversation_cache", run_conversation_cache_test},
        {"resident_pack_room", run_resident_pack_room_test},
        {"ram_expert_guard", run_ram_expert_guard_test},
    }, argc, argv);
}
