// clang++ -std=c++20 -Isrc tests/test_mg_id_range.cpp -o /tmp/test_mg_id_range
#define WARPGRID_MG_SERVER_PARITY 1
#include "models/muse_glimmer/width_trace.hpp"
#include <cassert>

int main() {
    using ink::mg_invalid_output_ids;
    assert(mg_invalid_output_ids({}, 202048) == 0);
    assert(mg_invalid_output_ids({0, 1, 201818, 202047}, 202048) == 0);
    assert(mg_invalid_output_ids({-1, 0, 202047, 202048, INT32_MAX, INT32_MIN}, 202048) == 4);
    assert(mg_invalid_output_ids({-1, 0, 1}, 0) == 3);
    assert(mg_invalid_output_ids({1, 1, 1, 2}, 2) == 1);
}
