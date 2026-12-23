# blood-attention

Reusable incremental and prefill causal attention with grouped-query attention
(GQA) on Apple Metal for [Blood](https://github.com/anomalyco/blood) 0.0.19.
The package is `attention` and the namespace is `attention`.

The implementation is a model-agnostic extraction of the working LFM3 attention
kernel. It keeps the specialized 128-wide head path and the exact floating-point
reduction order of the original kernel: 8 warps (256 threads) per query head,
`float4` dot products reduced with `simd_sum`, stable softmax with
`precise::exp`, per-warp V accumulation in key order, and warp-order summation.
Active windows of at most 2048 scores always use that original single-pass
kernel unchanged (including sliding windows over a larger cache), even for
`pos` beyond 8192. Active windows of 2049..8192 scores use the existing
deterministic tiled two-pass kernel with the same fixed 2048-float score tile:
pass 1 computes the global row maximum over 2048-key tiles, and pass 2
recomputes scores tile by tile to accumulate `precise::exp` weights, the row
sum in key order, and V in per-warp key order.

Active windows above 8192 scores use a parallel tiled split-KV path for up to
16 query heads. One 256-thread block per `(query head, 2048-key split)` computes
a split-local stable FP32 softmax (maximum, sum, and unnormalized V accumulator)
with the same 8-warp deterministic order and writes a compact partial to a
preallocated scratch buffer. A second 256-thread block per query head combines
the partials in ascending split order using stable FP32 rescaling
(`precise::exp(m - global_max)`), normalizes once, and applies the optional
gate. The scratch is a bounded fixed-size buffer allocated once by
`Attention.new` for up to 16 batch rows (`16 * 1,081,344 = 17,301,504` bytes,
about 16.5 MiB); there are no per-step allocations. Query-head counts above 16
fall back to the deterministic sequential tiled kernel for active windows
above 8192 (correct, but slower).

Sliding layers can use a minimal physical KV ring. When `window > 0` and the
cache capacity equals `window`, the cache is addressed modulo `capacity` for
both writes (`pos % capacity`) and reads (`absolute_key % capacity`) while RoPE
still uses the absolute token position. In that ring mode `pos` may be at or
above `capacity` up to `262143`. A 256-row ring (`window = 256`, `capacity =
256`) uses the short single-pass kernel and preserves its exact reduction order
and parity across wrap; the long and split kernels also honor ring addressing.

Changing head counts, window, frequencies, gate width, or optional norm/gate
does not reorder any reductions.

Requires `~/.blood/bin/blood` 0.0.19 and a Metal-capable Apple Silicon GPU. On
Apple M5 with macOS 26.3 or newer (Metal 4.0 / MetalPerformancePrimitives
TensorOps), `Attention.new` also compiles an optional MPP batch attention
kernel; if MPP or Metal 4.0 is unavailable, `Attention.new` still succeeds and
uses the exact existing batch kernels unchanged. The dependency is
[blood-metal](https://github.com/0xZKnw/blood-metal) pinned in
`package.lock` at `bea2805845553347b49a84c7d8587ea07be5619a` (path `metal`,
`allow_ffi: true`). The Makefile fetches it; a separate checkout is not needed.

```sh
make check   # blood check + blood lint
make test    # blood test attention --release
```

## Operations

Each call to `Attention.run*` appends compute dispatches plus buffer barriers
to the caller's `metal.Encoder` (no command-buffer commit or wait):

1. **Prepare.** One 64-thread group per query head and per KV head. Each
   thread owns the split-half RoPE pair `(tid, tid + 64)` of the 128-wide head.
   It optionally applies per-head RMSNorm with epsilon `1e-5` using raw BF16
   weights, rotates the pair when `tid < rope_pairs` with
   `angle = pos * freq[tid]` (absolute `pos`), writes Q/K back in place, and
   for K groups appends rotated K and raw V at cache row `pos` (or
   `pos % capacity` in ring mode).
2. **Attention.**
   - At most 2048 active scores: one 256-thread (8-warp) block per query head
     runs the original single-pass `attention_causal_128`. It computes causal
     logits against keys `start..pos`, softmaxes them, accumulates V in the
     shared KV head (`kv_head = head / (q_heads / kv_heads)`), optionally
     multiplies each head by `sigmoid(dot(x, gate[head]))`, and writes FP32
     output.
   - 2049..8192 active scores, or more than 8192 active scores with more than
     16 query heads: `attention_causal_128_long` runs the deterministic tiled
     two-pass computation with the same fixed 2048-float score tile and output
     layout.
   - More than 8192 active scores with at most 16 query heads:
     `attention_causal_128_split` dispatches one block per query head and
     2048-key split (up to 128 splits) and writes partials to the preallocated
     scratch buffer. After a buffer barrier, `attention_causal_128_reduce`
     dispatches one block per query head to combine the splits deterministically
     and write output. Both dispatches are followed by buffer barriers.

Ring mode applies to every kernel: reads at absolute key `t` use row
`t % capacity` and writes at `pos` use row `pos % capacity`, while logit, RoPE
and softmax ordering stay based on absolute positions.

Half-split RoPE means pairs are `(i, i + 64)` for `i = 0..63`, and
`rope_pairs` selects how many leading pairs rotate; the rest stay identity.
Frequencies are caller-supplied FP32 data in a `freq` buffer of 64 floats
(256 bytes). For a model with partial RoPE, pass the full-head frequencies and
a smaller `rope_pairs` (for example, LFM3 rotates 32 of 64 pairs with theta
1e6 for full attention and all 64 pairs with theta 1e4 for sliding attention).

Window semantics: `window = 0` is unbounded causal attention; a nonzero
`window` keeps keys with `pos - key < window`, so the query itself is included
(`start = max(0, pos + 1 - window)`, `count = pos + 1 - start`).

## API

```blood
@derive(Copy, Eq, Show)
pub struct Config {
    pub q_heads: u64,
    pub kv_heads: u64,
    pub window: u64 = 0,      // 0 = unbounded, otherwise 1..262144
    pub rope_pairs: u64 = 0,  // leading split-half pairs, 0..64
}

pub struct Attention { /* compiled pipelines + bounded scratch */ }

pub fn Attention.new(dev: metal.Device) -> Attention
    needs { metal.MetalSys } fails { metal.Error }

pub fn Attention.new_without_mpp(dev: metal.Device) -> Attention
    needs { metal.MetalSys } fails { metal.Error }

pub fn Attention.has_mpp_batch(a: Attention) -> bool

pub fn Attention.close(move a: Attention) needs { metal.MetalSys }
```

`q_heads` must be positive, `kv_heads` must be positive and divide `q_heads`.
Query heads in each contiguous group of `q_heads / kv_heads` share one KV head.
`Attention` is reusable across configs; all shape/window/RoPE settings are
runtime parameters of the compiled pipelines. Choose a config per call and pass
the desired frequency buffer. `Attention.new` compiles the prepare, short,
long, split, and reduce compute pipelines and allocates the bounded split-KV
scratch buffer once; it also attempts (but does not require) compilation of the
optional MPP/TensorOps batch pipeline. `Attention.has_mpp_batch` reports
whether that pipeline is available on the instance.
Use one instance per concurrently executing queue. The split-KV path reuses
the instance's scratch buffer between ordered dispatches.

Four feature combinations are available, each with a single-row entry point and
a `*_row` variant taking a final 0-based `row: u64`:

| No norm / no gate | With norm | With gate | With norm + gate |
|---|---|---|---|
| `Attention.run` | `Attention.run_norm` | `Attention.run_gate` | `Attention.run_norm_gate` |
| `Attention.run_row` | `Attention.run_norm_row` | `Attention.run_gate_row` | `Attention.run_norm_gate_row` |

The non-row functions call the corresponding `*_row` function with `row = 0`.
The single-row entry points and argument lists are unchanged from the
8192-token version.

Two batched prefill entry points process `rows` in `1..=16` contiguous token
positions in shared dispatches while preserving the single-row arithmetic and
reduction order for each row:

- `Attention.run_norm_gate_batch(enc, cfg, freq, x, gate, q, k, v, q_norm,
  k_norm, keys, vals, out, base_pos, first_row, rows)?` requires unbounded
  attention (`cfg.window == 0`). Buffers contain `rows` contiguous rows
  starting at `first_row` for `q/k/v/out`, and absolute positions are
  `base_pos + first_row .. base_pos + first_row + rows - 1`. It batches Q/K
  norm+RoPE+cache writes and the full-attention kernel across the fast, medium
  and split KV ranges. The non-ring cache must have capacity at least
  `base_pos + first_row + rows`.
- `Attention.run_norm_gate_batch_ring(enc, cfg, freq, x, gate, q, k, v, q_norm,
  k_norm, keys, vals, backup_k, backup_v, out, base_pos, rows)?` requires a
  physical ring (`cfg.window` in `1..=2048`, cache capacity equal to
  `cfg.window`). It first copies overwritten ring rows into `backup_k` and
  `backup_v` (each at least `rows * kv_heads * 128 * 4` bytes), then batches
  Q/K preparation and short-window attention. `q/k/v/out` hold `rows` rows
  starting at row 0 and positions start at `base_pos`.

Both return no value and append their dispatches and buffer barriers to `enc`.
Rows are independent apart from causal visibility of earlier rows; validate
the result against per-row `run_norm_gate_row` calls when integrating.

For wider prefill chunks, `Attention.run_norm_gate_batch_wide` accepts
`rows` in `1..=256` and splits them into ascending 16-row slices through the
`first_row` buffer index (MPP remains available on 16-row slices), and
`Attention.run_norm_gate_batch_ring_wide` accepts `rows` in `1..=256`,
binding each 16-row slice at buffer offsets with its own ring backup slice and
adjusted absolute base position. `run_norm_gate_batch_ring_wide` needs backup
buffers for `min(rows, 16)` rows. The 16-row entry points keep their original
validation and results unchanged.

### Optional MPP/TensorOps full-attention batch (Apple M5, macOS 26.3+)

When the optional MPP pipeline is available, `run_norm_gate_batch` (unbounded
full attention, `window == 0`) uses a TensorOps `matmul2d` kernel for QK^T and
PV with an online FP32 softmax in 16-row × 128-key tiles under these exact
conditions:

- `rows == 16` and `first_row == 0`;
- `max_active = base_pos + first_row + rows` is in `64..=8192`;
- the cache capacity covers the aligned key range
  `ceil(max_active / 128) * 128` (whole 128-key tiles inside the cache);
- the optional MPP library/pipeline compiled successfully.

One 256-thread block per query head processes all 16 rows together (Q/K/V and
the KV cache stay FP32); the output gate is applied in the kernel. Outside
these conditions (partial batches, `first_row != 0`, `max_active < 64`,
`max_active > 8192`, unaligned/short caches, sliding rings, or a host without
MPP support), the pre-existing batch kernels are used and remain bit-exact
with the single-row arithmetic. On the MPP path, TensorOps reduction order and
online softmax introduce a very light numeric difference (measured max output
error about `6e-6` on random inputs); top-1 tokens are preserved and tests
compare MPP outputs against the existing batch kernels with tolerance `1e-4`
relative to `max(1, |reference|)`. Numeric parity is not bit-exact on the MPP
path. `Attention.new_without_mpp` explicitly builds only the legacy exact
kernels (for tests or strict parity callers).

Common arguments:

- `cfg: Config`, `freq: metal.Buffer` — FP32 [64] inverse frequencies (256 bytes
  minimum; only the first 64 floats are read).
- `q: metal.Buffer` — FP32 `[rows, q_heads, 128]`; rotated in place at the
  selected row. Each row is `q_heads * 128 * 4` bytes.
- `k: metal.Buffer`, `v: metal.Buffer` — FP32 `[rows, kv_heads, 128]`.
  `k` is rotated in place at the selected row; `v` is read.
- `keys: metal.Buffer`, `vals: metal.Buffer` — shared (not row-offset) FP32
  caches with rows `[kv_heads, 128]`, capacity `keys.length() / row_bytes`
  (at most 262144), and equal byte lengths. They are preserved except that the
  cache row written by prepare (`pos`, or `pos % capacity` for a ring) is
  updated. For a ring (`window > 0` and `capacity == window`), `pos` may be
  greater than or equal to capacity up to `262143`; otherwise `pos < capacity`.
- `out: metal.Buffer` — FP32 `[rows, q_heads, 128]`; the selected row is
  overwritten.
- `pos: u64` — current absolute token position (`0`-based, below `262144`).

For the row variants, `x`, `q`, `k`, `v`, and `out` are contiguous larger
buffers; each is bound at its selected row's byte offset via
`Encoder.set_buffer(..., offset)` and the kernel sees a 128-wide row relative to
that offset. The offset arithmetic is checked: `row * width` and
`row * width + width` must not overflow `u64`, and the buffer must be at least
that large for its own width (`x` and `q`/`out` and `k`/`v` widths differ, so
each is checked separately). Buffers larger than the required minimum are
accepted. Cache buffers, norms, gate weights, and frequencies are never
offset and remain shared across the batch. Rows other than the selected one are
untouched, as are all cache rows except the row written at `pos` (or
`pos % capacity` in ring mode).

Feature-specific arguments:

- Norm (`run_norm*`): `q_norm`, `k_norm` are raw BF16 [128] (256 bytes
  minimum), applied per head with epsilon `1e-5`.
- Gate (`run_gate*`, `run_norm_gate*`): `x` is FP32 `[rows, hidden]`;
  `gate` is raw F16 `[q_heads, hidden]` (shared across rows). The gate width is
  `hidden = gate.length() / (q_heads * 2)` and must be positive and fit 32-bit
  indexing; `x` must contain at least `row + 1` rows of `hidden` floats. Each
  query head output is multiplied by `sigmoid(x[row] . gate[head])` computed in
  FP32.

All referenced buffer ranges must be distinct and non-overlapping. Flattened
memory layouts are row-major with no padding; buffer lengths are in bytes and
row widths in bytes are `q_heads * 512` for Q/out, `kv_heads * 512` for K/V,
`hidden * 4` for X, `kv_heads * 512` for each cache row, `256` for norms and
frequencies, and `q_heads * hidden * 2` for gate. Q/K/V/out row indexing uses
32-bit offsets relative to the bound row, so `q_heads * 128` etc. must fit
32-bit element indexing.

**Context limit:** positions are limited to **262144 tokens** (`pos` in
`0..262143`) and cache capacity to **262144 rows** (larger buffers and
`window > 262144` fail validation). For unbounded or normal caches `pos` must
be below capacity. For a physical ring (`window > 0 && capacity == window`),
`pos` may exceed capacity up to `262143`; writes and reads wrap modulo
`capacity`. The library does not implement rollback; a caller that needs to
rewind a ring (or in-place Q/K rotations) must save and restore the affected
cache rows and vectors as needed.

Active windows of at most 2048 scores use the original single-pass kernel with
a fixed 2048-float threadgroup score array. Active windows of 2049..8192 use
the deterministic tiled two-pass kernel with the same scratch. Active windows
above 8192 and at most 16 query heads use split-KV with a bounded preallocated
scratch buffer of 1,081,344 bytes (16 heads × 128 splits × 132 floats);
more than 16 query heads fall back to the sequential tiled two-pass kernel.
No per-step buffer allocation, larger threadgroup scratch, or atomics are
used.

After all calls, the caller ends the encoder, commits and waits on the command
buffer before reading buffers from the CPU, and closes all Metal resources
including `Attention`.

## Validation

The library validates before binding: positive head counts with
`q_heads % kv_heads == 0`, `q_heads`/`kv_heads <= 65535`, window at most
262144, `rope_pairs <= 64`, minimum buffer lengths, cache row
alignment/capacity (at most 262144 rows)/equal lengths, `pos < 262144`,
non-ring `pos < capacity` (ring mode allows `pos >= capacity` when
`window > 0` and `capacity == window`), batched rows in `1..=16`, positive gate
width, and checked row offsets (bounds and `u64` overflow). The batched ring
entry point also requires `window` in `1..=2048`, a cache capacity equal to
`window`, and adequately sized backup buffers. Errors are returned as
`metal.Error`.

## Tests

`attention/attention_tests.blood` runs 22 GPU tests and compares results and
cache rows against an independent CPU reference (including BF16 norm weights, F16 gate decoding,
RoPE cos/sin at absolute positions, causal softmax, GQA groups, window start,
ring modulo addressing, and sigmoid gate). Run the test process under the
same exclusive GPU lock as other workloads on a shared machine.
Peak test memory stays below 3 GiB (the largest full-context case
uses 128 MiB key and value buffers plus matching host references).
Cases cover:

- general GQA (4 Q / 2 KV) with window 5, 3 rotating RoPE pairs, 12 token
  positions, all four norm/gate combinations;
- LFM3-shaped 16 Q / 4 KV, 128-wide heads, 2048-wide gate, partial (32 pairs)
  and full (64 pairs) RoPE, unbounded window and window 256;
- sliding window crossing the 256-token boundary and including the query;
- `run_row` selecting rows 1, 0, and 3 of a 4-row batch with norms and gate,
  checking selected output, unchanged non-selected rows, untouched norm/gate/freq
  buffers, and preserved future cache rows;
- rejection of rows past buffer bounds and `u64` offset overflow, while valid
  `run_row(row = 1)` and `run(row = 0)` succeed on larger buffers;
- long-context GQA (4 Q / 2 KV) at 2306 active scores (two tiles) and long
  norm + gate with LFM3-shaped 16 Q / 4 KV heads and a 2048-wide gate at 2301
  active scores, compared against the independent CPU reference with
  pre-filled caches;
- sliding-window attention beyond 2048 active scores (5000 rows, window 2500),
  plus fast-path cases in larger caches: 6001 rows at exactly 2048 and 1200
  active scores with norm/gate variants, and 8192 rows with 1501 unbounded
  active scores;
- the 8192 boundary (`pos = 8191`, 8192-row cache) for unbounded and
  `window = 8192`, including norm + gate;
- ring streaming: 300 token positions through a physical 256-row ring
  (`window = 256`) with norm + gate and absolute RoPE, checking every output and
  the final ring contents after wrap;
- direct short-kernel parity: at `pos = 300` with `window = 256`, a wrapped
  256-row ring and a 512-row full cache holding the same logical window produce
  bit-identical FP32 outputs;
- prefilled ring cases at `pos = 262143` with `capacity == window`: 256-row
  LFM3-shaped 16 Q / 4 KV with norm + gate (short kernel), 2500-row ring (long
  kernel), and 9000-row ring (split-KV kernel), checking output and every ring
  slot (untouched slots preserved, write slot updated);
- split-KV cases above 8192 active scores: 4 Q / 2 KV unbounded at 9001 active
  scores, LFM3-shaped 16 Q / 4 KV with norm + gate at 9001 active scores, and
  the generic >16-head fallback (17 Q / 1 KV) at 8194 active scores;
- full 262144-token cache at `pos = 262143` (2 Q / 1 KV, norm + gate,
  nonuniform keys/values across all 262144 positions) compared against the CPU
  reference;
- rejection of `window = 262145`, cache capacity 262145, and out-of-range
  `pos = 262144` (including in ring mode), plus acceptance of
  `window = 262144` and ring mode at `pos = 262143` with a 256-row cache;
- batched full-attention `run_norm_gate_batch` on partial and full 1..16-row
  ranges, checked bit-for-bit against equivalent sequential
  `run_norm_gate_row` calls (including x/q/k/v/out buffers, caches and
  untouched rows);
- batched ring `run_norm_gate_batch_ring` across wraparound and partial lots,
  checking cache backup, untouched slots and bit-for-bit parity with
  sequential rows;
- rejection of invalid batched rows (0 and 17), short buffers, overflowed
  position/capacity and window/ring mismatches;
- preserved short-context cases (general GQA and the 128-wide LFM3-shaped
  paths) whose CPU comparisons guard the unchanged fast-path reduction order;
- optional MPP batch path on Apple M5/macOS 26.3+ (when
  `Attention.has_mpp_batch()` is true): 16-row full-attention batches at
  `max_active` 64, 136, 512 and 2048 with aligned caches, compared against
  `Attention.new_without_mpp` legacy batch outputs with tolerance `1e-4`
  relative to `max(1, |reference|)`, checking unchanged untouched rows and
  identical preparation/cache writes;
- MPP fallback conditions bit-exact against the legacy batch path:
  `rows != 16`, `max_active < 64`, cache not covering the aligned 128-key
  tile, `first_row != 0`, and `max_active > 8192` (legacy split-KV path).

No model weights or full model runtime are included.
