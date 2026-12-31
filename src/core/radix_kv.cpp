// src/core/radix_kv.cpp - the shared prefix tree: compressed runs of cached token blocks, pinned by the slots that read
// them, reclaimed leaf by leaf from the least recently used.  See moengine/core/radix_kv.hpp.
#include "moengine/core/radix_kv.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <utility>

namespace moengine::core {
namespace {

constexpr int32_t kMaxBlocksPerQuery = 1 << 20;   // a sanity bound on one prompt's blocks

uint64_t mix64(uint64_t v) {
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdull;
    v ^= v >> 33;
    v *= 0xc4ceb9fe1a85ec53ull;
    v ^= v >> 33;
    return v;
}

uint64_t key_hash(const RadixKey& k) {
    uint64_t h = 14695981039346656037ull;
    h = mix64(h ^ k.hash);
    h = mix64(h ^ (uint64_t) (uint32_t) k.mod.lora_id);
    h = mix64(h ^ (uint64_t) (uint32_t) k.mod.steer_id);
    h = mix64(h ^ (uint64_t) (uint32_t) k.mod.alpha_milli);
    h = mix64(h ^ (uint64_t) k.mod.steer_mode);
    h = mix64(h ^ (uint64_t) (uint32_t) k.mod.lora_milli);
    h = mix64(h ^ k.mod.transform_hash);
    return h;
}

/// One cached token block.  Its pages are written once, when the block is inserted, and never again: a suffix that
/// diverges from a shared chain takes new blocks, so the pages a fork reads stay read-only.
struct Block {
    TokenBlockHash hash = 0;
    CacheModifierKey mod{};
    bool checkpoint = false;   ///< a DeltaNet/GDN recurrent state is stored at the end of this block
    int32_t refs = 0;          ///< live forks that still read it
    uint64_t last_use = 0;
    RadixPages pages;
};

/// A compressed run of blocks, reached through the first block's (hash, modifier) from its parent.
struct Node {
    std::vector<Block> run;
    std::vector<std::unique_ptr<Node>> kids;
};

struct PinRecord {
    std::vector<TokenBlockHash> hashes;
    CacheModifierKey mod{};
};

/// The child of `parent` whose run starts with `(hash, mod)`, or null.
Node* find_child(Node* parent, TokenBlockHash hash, const CacheModifierKey& mod) {
    for (std::unique_ptr<Node>& kid : parent->kids) {
        if (kid->run.empty()) continue;
        const Block& b = kid->run.front();
        if (b.hash == hash && b.mod == mod) return kid.get();
    }
    return nullptr;
}

}  // namespace

RadixGeometry RadixGeometry::normalized() const {
    RadixGeometry g;
    g.block_tokens = block_tokens > 0 ? block_tokens : 1;
    const int64_t period = recurrent_period > 0 ? recurrent_period : g.block_tokens;
    const int64_t snapped = (period + g.block_tokens - 1) / g.block_tokens * g.block_tokens;
    g.recurrent_period = snapped > INT32_MAX ? INT32_MAX / g.block_tokens * g.block_tokens : (int32_t) snapped;
    if (g.recurrent_period < g.block_tokens) g.recurrent_period = g.block_tokens;
    return g;
}

uint64_t radix_block_hash(const int32_t* tokens, int32_t n, uint64_t seed) {
    static constexpr uint64_t kOffset = 14695981039346656037ull;
    static constexpr uint64_t kPrime = 1099511628211ull;
    uint64_t h = kOffset;
    for (int i = 0; i < 8; ++i) {
        h ^= (seed >> (8 * i)) & 0xFFu;
        h *= kPrime;
    }
    if (tokens == nullptr) return h;
    const uint32_t count = (uint32_t) n;
    for (int i = 0; i < 4; ++i) {
        h ^= (count >> (8 * i)) & 0xFFu;
        h *= kPrime;
    }
    for (int32_t i = 0; i < n; ++i) {
        const uint32_t v = (uint32_t) tokens[i];
        for (int b = 0; b < 4; ++b) {
            h ^= (v >> (8 * b)) & 0xFFu;
            h *= kPrime;
        }
    }
    return h;
}

uint64_t radix_key_hash(const RadixKey& key) { return key_hash(key); }

std::vector<TokenBlockHash> radix_hash_blocks(const int32_t* tokens, int64_t n_tokens,
                                              const RadixImageSpan* imgs, size_t n_imgs,
                                              int32_t block_tokens, uint64_t layout_hash,
                                              uint64_t token_seed) {
    std::vector<TokenBlockHash> out;
    if (tokens == nullptr || n_tokens <= 0 || block_tokens <= 0) return out;
    const int64_t n_blocks = n_tokens / block_tokens;
    if (n_blocks <= 0 || n_blocks > kMaxBlocksPerQuery) return out;
    const uint64_t seed = token_seed ^ mix64(layout_hash);
    out.resize((size_t) n_blocks);
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t lo = b * block_tokens;
        const int64_t hi = lo + block_tokens;
        uint64_t h = radix_block_hash(tokens + lo, block_tokens, seed);
        if (imgs != nullptr && n_imgs > 0) {
            for (size_t i = 0; i < n_imgs; ++i) {
                const int64_t start = imgs[i].start;
                const int64_t len = imgs[i].len;
                const bool starts_in = start >= lo && start < hi;
                const bool continues_in = len > 0 && start < lo && (len > lo - start);
                if (starts_in) {
                    const uint64_t span_mix = mix64((uint64_t) (start - lo) ^
                                                    (imgs[i].hash * 0x9e3779b97f4a7c15ull) ^
                                                    mix64((uint64_t) len));
                    h = mix64(h ^ span_mix);
                } else if (continues_in) {
                    const uint64_t cont_mix = mix64(0xbf58476d1ce4e5b9ull ^
                                                    (imgs[i].hash * 0x94d049bb133111ebull) ^
                                                    mix64((uint64_t) (lo - start)) ^
                                                    mix64((uint64_t) len));
                    h = mix64(h ^ cont_mix);
                }
            }
        }
        out[(size_t) b] = h;
    }
    return out;
}

struct RadixKvTree::Impl {
    RadixGeometry geometry;
    Node root;
    std::map<RadixPin, PinRecord> pins;
    RadixPin next_pin = 1;
    uint64_t tick = 0;
    int32_t blocks = 0;
    int32_t pinned_blocks = 0;
    uint64_t kv_bytes = 0, expert_bytes = 0, boundary_bytes = 0;
    uint64_t boundary_budget_bytes = 0;  // 0 = unlimited

    explicit Impl(RadixGeometry g) : geometry(g.normalized()) {}

    void account(const Block& b, int sign) {
        blocks += sign;
        kv_bytes = (uint64_t) ((int64_t) kv_bytes + (int64_t) sign * (int64_t) b.pages.kv_bytes);
        expert_bytes = (uint64_t) ((int64_t) expert_bytes + (int64_t) sign * (int64_t) b.pages.expert_bytes);
        boundary_bytes = (uint64_t) ((int64_t) boundary_bytes + (int64_t) sign * (int64_t) b.pages.boundary.bytes);
    }

    /// Strips least-recently-used unpinned boundaries until boundary_bytes <= boundary_budget_bytes (keeping KV pages).
    void enforce_boundary_budget() {
        if (boundary_budget_bytes == 0 || boundary_bytes <= boundary_budget_bytes) return;
        while (boundary_bytes > boundary_budget_bytes) {
            Block* oldest = nullptr;
            std::vector<Node*> stack{&root};
            while (!stack.empty()) {
                Node* node = stack.back();
                stack.pop_back();
                for (Block& b : node->run) {
                    if (b.refs == 0 && b.pages.boundary.valid() && b.pages.boundary.bytes > 0 &&
                        (oldest == nullptr || b.last_use < oldest->last_use)) {
                        oldest = &b;
                    }
                }
                for (std::unique_ptr<Node>& kid : node->kids) stack.push_back(kid.get());
            }
            if (oldest == nullptr) break;
            if (boundary_bytes >= oldest->pages.boundary.bytes) boundary_bytes -= oldest->pages.boundary.bytes;
            else boundary_bytes = 0;
            oldest->pages.boundary = {};
            oldest->checkpoint = false;
        }
    }

    bool checkpoint_at(int32_t block_index, const bool* checkpoint) const {
        if (checkpoint != nullptr) return checkpoint[block_index];
        const int32_t per = geometry.recurrent_period / geometry.block_tokens;
        return per > 0 && (block_index + 1) % per == 0;
    }

    /// The longest cached prefix of `hashes[0..n)` under `mod`, with the deepest recurrent checkpoint in it.
    RadixMatch match(const TokenBlockHash* hashes, int32_t n, const CacheModifierKey& mod) const {
        RadixMatch m;
        int32_t at = 0;
        const Node* node = &root;
        while (at < n) {
            const Node* kid = find_child(const_cast<Node*>(node), hashes[at], mod);
            if (kid == nullptr) break;
            const std::vector<Block>& run = kid->run;
            size_t k = 0;
            for (; k < run.size() && at < n; ++k, ++at) {
                if (run[k].hash != hashes[at]) {
                    m.blocks = at;
                    m.tokens = (int64_t) at * geometry.block_tokens;
                    return m;
                }
                if (run[k].checkpoint) {
                    m.resumable_blocks = at + 1;
                    m.resumable_tokens = (int64_t) (at + 1) * geometry.block_tokens;
                }
            }
            node = kid;
        }
        m.blocks = at;
        m.tokens = (int64_t) at * geometry.block_tokens;
        return m;
    }

    /// Splits `node`'s run after `take` blocks, the rest of the run becoming (with the node's kids) a sole child.  The
    /// blocks keep their identity and accounting; only the path compression changes.
    static void split_after(Node* node, size_t take) {
        if (take >= node->run.size()) return;
        std::unique_ptr<Node> tail = std::make_unique<Node>();
        tail->run.assign(node->run.begin() + (std::ptrdiff_t) take, node->run.end());
        tail->kids = std::move(node->kids);
        node->run.resize(take);
        node->kids.clear();
        node->kids.push_back(std::move(tail));
    }

    /// Replays a pinned path, calling `f` with every block of it.  False when the path is gone (never for a live pin:
    /// a referenced block is never reclaimed).
    template <class F>
    bool replay(const PinRecord& p, F&& f) {
        const int32_t n = (int32_t) p.hashes.size();
        int32_t at = 0;
        Node* node = &root;
        while (at < n) {
            Node* kid = find_child(node, p.hashes[(size_t) at], p.mod);
            if (kid == nullptr) return false;
            for (size_t k = 0; k < kid->run.size() && at < n; ++k, ++at) {
                if (kid->run[k].hash != p.hashes[(size_t) at]) return false;
                f(kid->run[k]);
            }
            node = kid;
        }
        return true;
    }
};

RadixKvTree::RadixKvTree(RadixGeometry geometry) : impl_(std::make_unique<Impl>(geometry)) {}
RadixKvTree::~RadixKvTree() = default;
RadixKvTree::RadixKvTree(RadixKvTree&&) noexcept = default;
RadixKvTree& RadixKvTree::operator=(RadixKvTree&&) noexcept = default;

const RadixGeometry& RadixKvTree::geometry() const { return impl_->geometry; }

RadixMatch RadixKvTree::longest_prefix(const TokenBlockHash* hashes, int32_t n, const CacheModifierKey& mod) const {
    if (hashes == nullptr || n <= 0 || n > kMaxBlocksPerQuery) return {};
    return impl_->match(hashes, n, mod);
}

RadixInsert RadixKvTree::insert(const TokenBlockHash* hashes, int32_t n, const CacheModifierKey& mod,
                                const RadixPages* pages, const bool* checkpoint) {
    RadixInsert out;
    if (hashes == nullptr || n <= 0 || n > kMaxBlocksPerQuery) return out;
    const RadixMatch m = impl_->match(hashes, n, mod);
    out.reused = m.blocks;
    if (m.blocks == n) return out;   // the whole chain is held: the caller's pages for it are not adopted

    // Walk to the node holding the last matched block, splitting a run that diverged in its middle.  Its children are
    // the branches already taken from there; the new suffix becomes one more, so the shared blocks keep their pages.
    Node* parent = &impl_->root;
    int32_t at = 0;
    while (at < m.blocks) {
        Node* kid = find_child(parent, hashes[at], mod);
        if (kid == nullptr) return out;   // unreachable: match() walked the same tree
        const size_t run = kid->run.size();
        const size_t take = std::min<size_t>(run, (size_t) (m.blocks - at));
        if (take < run) Impl::split_after(kid, take);
        parent = kid;
        at += (int32_t) take;
    }
    // No child of `parent` starts with block m.blocks (the match stopped there), so the suffix is a fresh run.
    Node* kid = nullptr;
    for (int32_t i = m.blocks; i < n; ++i) {
        Block b;
        b.hash = hashes[i];
        b.mod = mod;
        b.checkpoint = impl_->checkpoint_at(i, checkpoint);
        b.last_use = ++impl_->tick;
        if (pages != nullptr) b.pages = pages[i];
        if (kid == nullptr) {
            parent->kids.push_back(std::make_unique<Node>());
            kid = parent->kids.back().get();
        }
        impl_->account(b, +1);
        kid->run.push_back(std::move(b));
        ++out.added;
    }
    impl_->enforce_boundary_budget();
    return out;
}

RadixPin RadixKvTree::pin(const TokenBlockHash* hashes, int32_t n, const CacheModifierKey& mod) {
    if (hashes == nullptr || n <= 0) return kNoPin;
    const RadixMatch m = impl_->match(hashes, n, mod);
    if (!m.hit()) return kNoPin;
    PinRecord rec;
    rec.mod = mod;
    rec.hashes.assign(hashes, hashes + m.blocks);
    if (!impl_->replay(rec, [&](Block& b) {
            if (b.refs++ == 0) ++impl_->pinned_blocks;
            b.last_use = ++impl_->tick;
        }))
        return kNoPin;
    const RadixPin handle = impl_->next_pin++;
    impl_->pins.emplace(handle, std::move(rec));
    return handle;
}

bool RadixKvTree::unpin(RadixPin handle) {
    const auto it = impl_->pins.find(handle);
    if (it == impl_->pins.end()) return false;
    const bool ok = impl_->replay(it->second, [&](Block& b) {
        if (b.refs > 0 && --b.refs == 0) --impl_->pinned_blocks;
    });
    impl_->pins.erase(it);
    return ok;
}

RadixFork RadixKvTree::fork_prefix(const TokenBlockHash* hashes, int32_t n, const CacheModifierKey& mod) {
    RadixFork f;
    f.shared = longest_prefix(hashes, n, mod);
    if (f.shared.hit()) f.pin = pin(hashes, n, mod);
    return f;
}

RadixReclaim RadixKvTree::evict(uint64_t need_bytes) {
    RadixReclaim out;
    while (out.bytes() < need_bytes) {
        // The least recently used unpinned leaf block: a leaf's last block is the only one no branch reads, and a
        // referenced one is a live slot's shared page.  One pass per block reclaimed.
        Node* best_parent = nullptr;
        Node* best = nullptr;
        std::vector<std::pair<Node*, Node*>> stack{{nullptr, &impl_->root}};
        while (!stack.empty()) {
            const auto [parent, node] = stack.back();
            stack.pop_back();
            if (node != &impl_->root && node->kids.empty() && !node->run.empty() && node->run.back().refs == 0 &&
                (best == nullptr || node->run.back().last_use < best->run.back().last_use)) {
                best = node;
                best_parent = parent;
            }
            for (std::unique_ptr<Node>& kid : node->kids) stack.push_back({node, kid.get()});
        }
        if (best == nullptr) break;
        Block& b = best->run.back();
        out.blocks += 1;
        out.kv_bytes += b.pages.kv_bytes;
        out.expert_bytes += b.pages.expert_bytes;
        out.boundary_bytes += b.pages.boundary.bytes;
        out.kv_pages.insert(out.kv_pages.end(), b.pages.kv.begin(), b.pages.kv.end());
        out.expert_pages.insert(out.expert_pages.end(), b.pages.experts.begin(), b.pages.experts.end());
        impl_->account(b, -1);
        best->run.pop_back();
        if (best->run.empty()) {
            if (best_parent == nullptr) break;   // the root holds no blocks
            std::vector<std::unique_ptr<Node>>& kids = best_parent->kids;
            kids.erase(std::remove_if(kids.begin(), kids.end(),
                                      [&](const std::unique_ptr<Node>& n) { return n.get() == best; }),
                       kids.end());
        }
    }
    return out;
}

void RadixKvTree::set_boundary_budget(uint64_t max_bytes) {
    impl_->boundary_budget_bytes = max_bytes;
    impl_->enforce_boundary_budget();
}

bool RadixKvTree::collect_pages(const TokenBlockHash* hashes, int32_t n, const CacheModifierKey& mod,
                                std::vector<int32_t>& out_kv_pages, RadixBoundary* out_boundary,
                                int32_t* out_boundary_block) const {
    out_kv_pages.clear();
    if (out_boundary) *out_boundary = {};
    if (out_boundary_block) *out_boundary_block = -1;
    if (hashes == nullptr || n <= 0 || n > kMaxBlocksPerQuery) return false;
    out_kv_pages.reserve((size_t) n);

    int32_t at = 0;
    const Node* node = &impl_->root;
    while (at < n) {
        const Node* kid = find_child(const_cast<Node*>(node), hashes[at], mod);
        if (kid == nullptr) {
            out_kv_pages.clear();
            return false;
        }
        const std::vector<Block>& run = kid->run;
        for (size_t k = 0; k < run.size() && at < n; ++k, ++at) {
            const Block& b = run[k];
            if (b.hash != hashes[at] || b.pages.kv.empty()) {
                out_kv_pages.clear();
                return false;
            }
            out_kv_pages.push_back(b.pages.kv[0]);
            if (b.pages.boundary.valid()) {
                if (out_boundary) *out_boundary = b.pages.boundary;
                if (out_boundary_block) *out_boundary_block = at;
            }
        }
        node = kid;
    }
    return (int32_t) out_kv_pages.size() == n;
}

RadixInventory RadixKvTree::inventory() const {
    RadixInventory inv;
    inv.blocks = impl_->blocks;
    inv.pinned_blocks = impl_->pinned_blocks;
    inv.tokens = (int64_t) impl_->blocks * impl_->geometry.block_tokens;
    inv.kv_bytes = impl_->kv_bytes;
    inv.expert_bytes = impl_->expert_bytes;
    inv.boundary_bytes = impl_->boundary_bytes;
    return inv;
}

}  // namespace moengine::core
