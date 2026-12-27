#pragma once

// The room a batch window makes before choosing and capturing a row count's graphs, host-only so its order has a
// CPU test.  Making room can evict experts, which changes the graph choice (zero-doorbell to doorbell); the caller
// runs this twice so the second call refreshes that choice and rooms the other graph in turn.
#include <string>

namespace moengine::core::verify_detail {

template <typename Refresh, typename GraphsPresent, typename MakeRoom, typename Evict>
inline bool ensure_batch_graph_room(bool room_available, Refresh&& refresh, GraphsPresent&& graphs_present,
                                    MakeRoom&& make_room, Evict&& evict, std::string& err) {
    refresh();
    if (!room_available || graphs_present()) return true;
    if (make_room(err)) return true;
    err.clear();   // the cache cannot give more: a row count that has not run lately gives up its graphs instead
    return evict();
}

}  // namespace moengine::core::verify_detail
