// include/moengine/core/radix_kv.hpp - the cross-conversation prefix tree the served sessions share KV pages through.
//
// A cached prompt is a chain of fixed-size token blocks; a block's cells are read-only once written, so a session that
// shares a head with another reads the same pages and only the blocks past the fork are its own.  A node of the tree
// holds one compressed run of blocks, keyed by the first block's (token_block_hash, CacheModifierKey), so a prompt with
// another modifier never branches into another modifier's pages.  A lookup returns the longest matched prefix and the
// longest part of it a DeltaNet/GDN session may resume from: the deepest recurrent checkpoint the chain holds.
//
// Pins are the refcounts that keep a live slot's shared pages: fork() pins the matched chain, unpin() drops it, and only
// a leaf block nothing pins is reclaimed, least recently used first.  Reclaiming returns the block's page IDs so the
// caller gives the bytes back to KvPool (KV) and to the model's expert tier (the expert pages a block aliases).
#pragma once

#include "moengine/core/kv_pool.hpp"
#include "moengine/core/slot_modifiers.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace moengine::core {

/// The block grid the tree caches on.  A recurrent checkpoint has to land on a block boundary, so the checkpoint period
/// is a whole number of blocks; a geometry that is not is snapped by normalized().
struct RadixGeometry {
    int32_t block_tokens = 256;       ///< tokens one cached block covers
    int32_t recurrent_period = 1024;  ///< tokens between DeltaNet/GDN recurrent checkpoints

    bool valid() const {
        return block_tokens > 0 && recurrent_period > 0 && recurrent_period % block_tokens == 0;
    }
    /// A usable grid: both at least one token, the period rounded up to a whole number of blocks.
    RadixGeometry normalized() const;
};

/// Optional non-block-interpolable boundary state attached to a checkpoint block (e.g. recurrent GDP state on hybrid
/// models or a coarse SWA ring snapshot on dense SWA models).  Stored as a type-erased shared pointer so RadixKvTree
/// tracks exact RAM byte usage and enforces `boundary_budget_bytes` without coupling to model-specific state structs.
struct RadixBoundary {
    std::shared_ptr<const void> data;
    uint64_t bytes = 0;
    int64_t positions = 0;

    bool valid() const { return data != nullptr; }
};

/// The device/host pages one cached block owns.  KV pages come from the model's KV pool or RamKvPagePool; `experts`
/// are the page IDs of an expert tier slab the block aliases (empty for a block that caches only KV).
struct RadixPages {
    std::vector<int32_t> kv;
    std::vector<int32_t> experts;
    uint64_t kv_bytes = 0;
    uint64_t expert_bytes = 0;
    RadixBoundary boundary{};

    bool empty() const {
        return kv.empty() && experts.empty() && kv_bytes == 0 && expert_bytes == 0 && !boundary.valid();
    }
};

using TokenBlockHash = uint64_t;

/// What one block of tokens is cached under: the hash of its tokens and the modifiers it was computed with.  Two
/// requests share a block only when both agree, the rule ConversationStateKey already applies to parked conversations.
struct RadixKey {
    TokenBlockHash hash = 0;
    CacheModifierKey mod{};

    bool operator==(const RadixKey&) const = default;
};

/// Minimal image-position span for mixing multimodal identity into block hashes without pulling image headers.
struct RadixImageSpan {
    int64_t start = 0;
    uint64_t hash = 0;
    int64_t len = 0;
};

/// The 64-bit hash of one block's tokens (FNV-1a over their bytes, seeded so a tree and the conversation store can hash
/// the same block differently).  A zero hash is still a hash: the tree never uses it as "empty".
uint64_t radix_block_hash(const int32_t* tokens, int32_t n, uint64_t seed = 0);
/// Hashes all full `block_tokens` blocks of `tokens[0..n_tokens)`, mixing `layout_hash` (model arch + KV format) and
/// any overlapping `imgs` spans into each block's hash so differing layouts or images never collide in RadixKvTree.
std::vector<TokenBlockHash> radix_hash_blocks(const int32_t* tokens, int64_t n_tokens,
                                              const RadixImageSpan* imgs, size_t n_imgs,
                                              int32_t block_tokens, uint64_t layout_hash = 0,
                                              uint64_t token_seed = 0x9e3779b97f4a7c15ull);
/// The hash of a (block hash, modifier) key, for a caller that keeps its own index of the tree.
uint64_t radix_key_hash(const RadixKey& key);

/// What a longest-prefix lookup found.
struct RadixMatch {
    int64_t tokens = 0;            ///< matched tokens: whole blocks of the cached chain
    int64_t resumable_tokens = 0;  ///< matched tokens up to the deepest recurrent checkpoint; 0 when the chain holds none
    int32_t blocks = 0;
    int32_t resumable_blocks = 0;

    bool hit() const { return tokens > 0; }
    bool resumable() const { return resumable_tokens > 0; }
};

/// A pin on a shared chain.  kNoPin is the null handle; unpin(kNoPin) is a no-op.
using RadixPin = uint64_t;

/// Bytes and page IDs an eviction hands back to the caller.
struct RadixReclaim {
    int32_t blocks = 0;
    uint64_t kv_bytes = 0;
    uint64_t expert_bytes = 0;
    uint64_t boundary_bytes = 0;
    std::vector<int32_t> kv_pages;
    std::vector<int32_t> expert_pages;

    uint64_t bytes() const { return kv_bytes + expert_bytes + boundary_bytes; }
    bool empty() const { return blocks == 0 && kv_pages.empty() && expert_pages.empty() && boundary_bytes == 0; }
    /// The KV bytes back to the pool the sessions map from (the expert pages go to the tier that owns them).
    void give_back(KvPool& pool) const { pool.give(kv_bytes); }
};

/// An insertion's effect: blocks the tree added (the caller's pages for them are now the tree's) and blocks it already
/// held (the caller's pages for those are not adopted and may go straight back).
struct RadixInsert {
    int32_t added = 0;
    int32_t reused = 0;
};

/// A diverging suffix's starting point: the shared head is pinned until unpin(), and blocks from `resumable_blocks` on
/// are the caller's to write (the head's pages stay read-only and shared).
struct RadixFork {
    RadixMatch shared;
    RadixPin pin = 0;
};

/// What the tree holds now.
struct RadixInventory {
    int32_t blocks = 0;
    int32_t pinned_blocks = 0;
    int64_t tokens = 0;
    uint64_t kv_bytes = 0;
    uint64_t expert_bytes = 0;
    uint64_t boundary_bytes = 0;

    uint64_t bytes() const { return kv_bytes + expert_bytes + boundary_bytes; }
};

/// Refcounted read-only prefix tree keyed by (token_block_hash, CacheModifierKey).  Not thread-safe: the serving thread
/// walks it between requests and the batch windows that share it.
class RadixKvTree {
public:
    static constexpr RadixPin kNoPin = 0;

    explicit RadixKvTree(RadixGeometry geometry = {});
    ~RadixKvTree();
    RadixKvTree(RadixKvTree&&) noexcept;
    RadixKvTree& operator=(RadixKvTree&&) noexcept;
    RadixKvTree(const RadixKvTree&) = delete;
    RadixKvTree& operator=(const RadixKvTree&) = delete;

    const RadixGeometry& geometry() const;
    int64_t tokens_per_block() const { return geometry().block_tokens; }

    /// The longest cached prefix of `hashes[0..n)` for `mod`, with the deepest recurrent checkpoint in it.
    RadixMatch longest_prefix(const TokenBlockHash* hashes, int32_t n, const CacheModifierKey& mod) const;

    /// Caches `hashes[0..n)` under `mod`, adopting `pages[i]` only for blocks the tree did not already hold (a run that
    /// diverges from a shared chain keeps the shared blocks' pages untouched: the new suffix is written on its own
    /// blocks).  `checkpoint[i]` says block i ends at a stored recurrent state; null means every checkpoint boundary the
    /// geometry defines holds one.  A chain that does not extend the tree's deepest match for its own prefix is refused
    /// (added = reused = 0): inserts are append-only after a lookup or a fork.
    RadixInsert insert(const TokenBlockHash* hashes, int32_t n, const CacheModifierKey& mod, const RadixPages* pages,
                       const bool* checkpoint = nullptr);

    /// The longest shared head for `hashes[0..n)`, pinned: the caller's session owns those pages until unpin().  The
    /// blocks past shared.resumable_blocks are its own to write (copy on write at block granularity).
    RadixFork fork_prefix(const TokenBlockHash* hashes, int32_t n, const CacheModifierKey& mod);
    /// Pins the chain `hashes[0..n)` matches (all of it, or nothing with kNoPin when the head is not cached).
    RadixPin pin(const TokenBlockHash* hashes, int32_t n, const CacheModifierKey& mod);
    /// Drops a pin; false when the handle is unknown (a double unpin is a caller bug, not a tree error).
    bool unpin(RadixPin pin);

    /// Reclaims unreferenced leaves, least recently used first, until `need_bytes` of pages are returned or no
    /// un-pinned leaf is left.  A live pin never loses its pages; a leaf's pages are only returned once no fork holds it.
    RadixReclaim evict(uint64_t need_bytes);
    /// Every un-pinned leaf the tree can give back now (evict() with no bound).
    RadixReclaim evict_all() { return evict(UINT64_MAX); }

    /// Caps total bytes held by attached `RadixBoundary` snapshots (0 = unlimited).  When inserting a boundary exceeds
    /// the budget, the least-recently-used unpinned interior boundaries are stripped while keeping their KV pages.
    void set_boundary_budget(uint64_t max_bytes);

    /// Walks `hashes[0..n)` under `mod`, verifying every block carries a non-empty `pages.kv`, appends `pages.kv[0]`
    /// to `out_kv_pages`, and optionally returns the deepest attached `RadixBoundary` along the matched prefix.
    /// Returns false if the prefix is incomplete or any block lacks a backing KV page (rejects page-less ghost blocks).
    bool collect_pages(const TokenBlockHash* hashes, int32_t n, const CacheModifierKey& mod,
                       std::vector<int32_t>& out_kv_pages, RadixBoundary* out_boundary = nullptr,
                       int32_t* out_boundary_block = nullptr) const;

    RadixInventory inventory() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moengine::core
