# Continuous batching

> **Current scope:** The built-in models are `qwen4exp`, `nemochonk`, and `muse_glimmer`.

How a model's requests share the card without fixed slots, for engine contributors: requests are admitted as the KV pool
has room, prompts read beside running requests' windows, and a short pool preempts the newest request instead of ending
one. It builds on [batched decoding](batching.md): the rounds, the driver and the row-tagged window are those.

## What changes for a model

- **Slots are state slots.** A model whose sessions back their cells from a pool (`ModelSession::kv_back`) has slots that
  cost their recurrent state and small buffers alone. Such an engine says `continuous=1` and runs every request in a slot,
  a lone one too (its window is the solo window), so no request moves between the solo session and a slot.
- **A slot costs nothing idle.** A session's own device buffers (recurrent state, window rings and logits) are a fixed
  region of the pool (`core::PooledKv::add_fixed`), mapped with its first position and given back
  with its last; its window graphs go with them and are counted in the pool's budget meanwhile (`PooledKv::set_unmapped`).
  Rows that live only until a window's commit (the dense stack's GDN rows) sit in the model-wide window scratch.
- **Cells in one range.** The dense stack lays a session's per-position caches out side by side in one range
  (`PooledKv::add_cells`): every KV kernel takes the cell stride (`kernels::KvInt8::cs`, `kv_cells.cuh`), and the range maps
  one allocation granule for every granule's worth of positions, not one granule of every cache. A running slot costs its
  region and one granule.
- **No slot count.** A model whose slots come from its pool returns its most slots from `ModelAdapter::pool_slots` and takes
  no slot count. The engine makes up to that many slots, `--max-num-seqs` capping
  them (vLLM's `max_num_seqs`), on one card or several alike, while the pool still holds one conversation of the whole context:
  single-stream context never shrinks for slots. Requests past the slots, or past the pool, queue. A slot's own memory comes
  from the pool when it first holds a position, never at start, so a start's placement (the expert tiers, the RAM floor) is the
  one-slot placement. Several slots of a model that reads beside windows load every kernel at start (a lazy load on the
  read's thread can wait on a window kernel); a model that reads between windows or alone says so (`ModelAdapter::reads_beside`)
  and keeps lazy loading.
- **Admission by pages.** A request is admitted when the pool backs its whole prompt and first window (`admit_room`, vLLM's
  full-prompt check); otherwise it waits (`BWAIT`), as does one whose prompt read finds no room beside the running slots (a
  refused chunk: its prompt workspaces). The server's lines are first come, first served (vLLM's FCFS): once a
  request waits for room only the oldest asks again, and no request passes an older one for a slot. Idle conversations
  leave VRAM for it first when RAM or an existing explicitly configured disk copy can hold them; otherwise they are
  dropped or remain in VRAM, and admission may still wait.
- **Swap preemption.** When the pool cannot back a running slot's next window, the newest running slot is preempted: its
  cells (`save_cells`) and its running state (`running_state`) go to RAM and its pages back. A request longer than every
  running conversation that the pool cannot back preempts the newest running slots; a shorter one waits for a slot's end.
  Preempted slots resume oldest first once the pool backs them (`restore_cells`, the state written back and
  `running_restored`), and no admission runs while one waits. A swapped slot's tokens are the ones it gives unpreempted:
  the cells and the state come back as they were, and nothing is read again.
- **Counts.** After each round the engine says `INFO running=N preempted=N preemptions=N preempted_slots=...`; the server
  shows running, queued and preempted in `/v1/status` and marks a preempted slot in `/slots`.

## Where it differs from vLLM

The scheduler follows vLLM's v1 scheduler (FCFS, whole-prompt admission, a 2048-token step with running requests first,
newest-first preemption with preempted requests resuming before new ones) with three exceptions:

- **Bitwise batch invariance.** A request's tokens are the same alone, batched, drafted or not: row classes (below), the
  canonical prompt grid and row-invariant kernels. vLLM's batch-shape-dependent kernels give no such guarantee.
- **Single-stream full context.** The pool always holds one conversation of `--max-model-len`; slots are only made beside it,
  and their memory gives way to a request the pool cannot otherwise hold (preemption), never the reverse.
- **Skip-ahead.** A long prompt read gives way at its next chunk boundary to a much shorter waiting request (`BYIELD`), so a
  client's next short turn does not wait for another client's whole read; vLLM's running partial prefill takes the whole
  leftover budget. The server and the shared engine do it for every model alike.

Swap preemption stands in for vLLM's recompute: the tokens are the same and nothing is read again.

## What a model keeps behind the hooks

The scheduler is one for every model; a model states only what its kernels and memory allow, through the hooks below.

`--diag-batch-check`'s mixed-step check (a read beside a round) runs only for a model that reads beside windows. A lone slot
takes the solo loop's lookup rules (a long match taking the window, no drafter pass behind a reliable match) for every model:
`batch_round.cpp`'s `lone_round`.

## Row classes

A step holds two classes of rows, and each class keeps one arithmetic whatever the rows beside it:

- **Prompt rows** run a prompt chunk's path (the model's prefill kernels), in chunks of the **canonical grid**: a chunk ends
  at the next multiple of the model's chunk (`prefill_window_rows`) of the absolute position, or at the read's end. A
  prompt's chunks are the same alone, beside other requests, after a yield or a resumed read.
- **Decode rows** run the window path (`decode_window`, `decode_batch`): row-invariant products, per-segment attention and
  recurrences.

A kernel never picks its arithmetic by row count when that would change a row's bits.

## Reading beside decode windows

A batch admission reads its prompt one grid chunk at a time on a worker thread while the serving thread runs the other
slots' rounds. The model's `prefill_chunk` makes its card current itself (`PrefillRequest::beside` says windows run beside
it) and shares no scratch, stream or session with decode windows. The step policy is vLLM's chunked prefill: after each
round of `rows` rows the chunk may read `model::step_tokens(rows)` = 2048 less those rows of prompt tokens' worth of its
layers (`model/beside.hpp`), then the next round runs. A read gives way at a chunk boundary to a much shorter waiting
request when the server asks (`BYIELD`): its slot keeps the part read, and the same request goes on from there. The chunk runs at the greatest stream priority and the windows at the lowest; the chunk holds its next layers
while a round's drafts run (`beside_yield`), so short launches never queue behind its long blocks. The rounds go on whatever
waits in the engine's queue behind the read (the next request's command is taken once the read is done either way). A model
spends the budget between slices of its layers with `model::beside_take`. A model that cannot read
beside windows returns 0 from `prefill_window_rows`, and its reads stay exclusive. A chunk shorter than the model's
`prefill_beside_rows` (one it reads as decode windows, on the windows' own scratch) is read on the serving thread between
rounds, as is every chunk of a model that returns more rows than its grid (`PrefillRequest::between` says the windows run
between its chunks).

A model whose cost a row is not smooth in a window's rows has its rounds shaped by what they measured (`measured_rounds`,
`batch_plan.hpp`); every other model keeps one group up to its row limit and drafts every round. Such a round's windows are cut
into groups (`GroupPolicy`): for each row-count class
(4, 8, 12, 16, 24, 32, 48 and more rows) a running mean of the rows a millisecond of one to four near-equal groups; a round takes
the number that ran fastest, a number not measured yet is tried every 8th round and every 24th round tries the next one, so the
means follow the state; a retry that leaves its number clearly behind doubles the wait before the next (up to 16 times). A dense or resident model that is faster with the probing alone keeps the default. The model states only its row limit
(`batch_rows`). A pool admits a slot only with the VRAM for its state above the reserve and a few window graphs' room, so the
requests past what memory admits wait (BWAIT) instead of failing.

Whether such a round's slots draft is measured the same way (`SpecPolicy`): for each
class of running slots the tokens a millisecond of the whole round (windows, commits and drafts) with drafts and with one row a
slot, each arm held for a run of four rounds whose first is not counted, the other arm retried every 32nd run (backing off the
same way, up to 8 times). A draft row is
worth its cost only where a window's row is cheap next to the drafter's pass. A model whose windows' bits
depend on its drafter having seen every window keeps the default.

Whether a round runs every ready slot or one of them while the others wait is measured the same way (`SerialPolicy`), so a
batched round is never slower than serving its slots in turn: the slot served keeps its turn while it runs (its solo windows
stay bound), else the one that started first takes it. Rows of different conversations share few routed experts, so on an offloaded
MoE a lone slot's window with its full drafts can give more tokens a ms than a batch of a few slots.

## The hooks a model provides

| Hook | What it does |
| --- | --- |
| `kv_back(positions)`, `kv_trim(positions)`, `kv_pool_line()`, `kv_bytes()` | the session's cells from the model's pool; `core::PooledKv` (`add_cells`: every per-position cache in one range, the kernels reading cells `KvInt8::cs` apart; `add_fixed`: the state) and `core::SharedKvPool` do the work |
| `save_cells(kv, positions)`, `restore_cells(kv, positions)` | swap preemption, the conversation cache |
| `running_state(pos, save, rs)`, `running_restored(pos, head)` | the recurrent state's checkpoints |
| `prefill_window_rows()`, `prefill_beside_rows()`, `prefill_chunk(r)` with `r.beside` | the canonical grid, the shortest chunk read beside windows, and reads beside windows |
| `batch_rows()`, `round_rows(slots)`, `ModelAdapter::max_slots()` | the rows a batch window holds, the draft rows a round of that many slots fills, the most slots |
| `measured_rounds()` | true when the engine cuts a round into groups by measured cost (`GroupPolicy`) and lets it run one row a slot (`SpecPolicy`) or one slot while the others wait (`SerialPolicy`) where that measured more tokens a ms |
| `BatchSession` hooks (`batch_stage`, `batch_forward`, ...) | the decode rows, as in [batched decoding](batching.md) |
| `round_begin(slots)` | the model's work before a round's windows (an adaptive tier follows what the slots route); runs also when a model's rounds are sequential windows (`batch_rows` 0) |
| `slot_logit_bias()` | true when each slot's own `logit_bias` applies to its windows |
| `draft_batch(peers, anchors, pos, n, count)` | every slot's drafts in one pass where the drafter can |

## Porting a model

1. Back the per-position caches from a `core::PooledKv` (one `add` per cache over the whole context) and implement `kv_back`
   and `kv_trim` on it; size the pool at start from what the weights, the slots' own state and the scratch leave.
2. Make `prefill_chunk` read on any thread: its own scratch, streams and product contexts; `core::OnDevice` at its entry.
3. Cut prompt chunks on the canonical grid and pick prompt-row arithmetic by class, not count.
4. Pace a beside read: between slices of layers, wait on `beside_credit` and `beside_yield` (`model/beside.hpp`).
5. Batch the drafter's steps across sessions (`draft_batch`).
6. Run `--diag-batch-check` (it runs the mixed-step check too: a prompt read beside rounds, every window bitwise its solo run)
   and the serve identity with prompts arriving mid-decode.
