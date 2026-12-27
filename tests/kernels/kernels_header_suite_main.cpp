#include "../common/suite_main.hpp"

int run_bf16_bits_test();

int main(int argc, char** argv) {
    return moengine::test::run_suite("kernels_header", {
        {"bf16_bits", run_bf16_bits_test},
    }, argc, argv);
}
