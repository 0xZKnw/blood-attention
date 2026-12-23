# blood-attention

Reusable single-token incremental causal attention with grouped-query attention
(GQA) on Apple Metal for [Blood](https://github.com/anomalyco/blood) 0.0.19.
The package is `attention` and the namespace is `attention`.

The implementation is a model-agnostic extraction of the working LFM3 attention
kernel. It keeps the specialized 128-wide head path and the exact floating-point
reduction order of the original kernel: 8 warps (256 threads) per query head,
`float4` dot products reduced with `simd_sum`, stable softmax with
`precise::exp`, per-warp V accumulation in key order, and warp-order summation.
Active windows of at most 2048 scores always use that original single-pass
kernel unchanged, even when the cache capacity is larger. Active windows above
2048 scores (up to 8192) use a tiled two-pass kernel with the same fixed
2048-float score tile: pass 1 computes the global row maximum over 2048-key
tiles, and pass 2 recomputes scores tile by tile to accumulate `precise::exp`
weights, the row sum in key order, and V in per-warp key order. Tile sums are
accumulated deterministically in key order and warp partials are reduced in warp
order; no per-step allocations or larger threadgroup scratch are used.
Changing head counts, window, frequencies, gate width, or optional norm/gate
does not reorder any reductions.

Requires `~/.blood/bin/blood` 0.0.19 and a Metal-capable Apple Silicon GPU. The
dependency is [blood-metal](https://github.com/0xZKnw/blood-metal) pinned in
`package.lock` at `bea2805845553347b49a84c7d8587ea07be5619a` (path `metal`,
`allow_ffi: true`). The Makefile fetches it; a separate checkout is not needed.

```sh
make check   # blood check + blood lint
make test    # blood test attention --release
```

## Operations

Each call to `Attention.run*` appends two compute dispatches plus buffer
barriers to the caller's `metal.Encoder` (no command-buffer commit or wait):

1. **Prepare.** One 64-thread group per query head and per KV head. Each
   thread owns the split-half RoPE pair `(tid, tid + 64)` of the 128-wide head.
   It optionally applies per-head RMSNorm with epsilon `1e-5` using raw BF16
   weights, rotates the pair when `tid < rope_pairs` with
   `angle = pos * freq[tid]`, writes Q/K back in place, and for K groups appends
   rotated K and raw V at row `pos` of the shared FP32 cache.
2. **Attention.** One 256-thread (8-warp) block per query head. It computes
   causal logits against cache rows `start..pos`, softmaxes them, accumulates V
   in the shared KV head (`kv_head = head / (q_heads / kv_heads)`), optionally
   multiplies each head by `sigmoid(dot(x, gate[head]))`, and writes the FP32
   output. With at most 2048 active scores it dispatches the original
   single-pass `attention_causal_128` pipeline; with 2049..8192 active scores
   it dispatches `attention_causal_128_long`, which reuses the same 2048-float
   score tile across deterministic passes and keeps the same output layout.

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
    pub window: u64 = 0,      // 0 = unbounded, otherwise 1..8192
    pub rope_pairs: u64 = 0,  // leading split-half pairs, 0..64
}

pub struct Attention { /* compiled pipelines */ }

pub fn Attention.new(dev: metal.Device) -> Attention
    needs { metal.MetalSys } fails { metal.Error }

pub fn Attention.close(move a: Attention) needs { metal.MetalSys }
```

`q_heads` must be positive, `kv_heads` must be positive and divide `q_heads`.
Query heads in each contiguous group of `q_heads / kv_heads` share one KV head.
`Attention` is reusable across configs; all shape/window/RoPE settings are
runtime parameters of the compiled pipelines. Choose a config per call and pass
the desired frequency buffer.

Four feature combinations are available, each with a single-row entry point and
a `*_row` variant taking a final 0-based `row: u64`:

| No norm / no gate | With norm | With gate | With norm + gate |
|---|---|---|---|
| `Attention.run` | `Attention.run_norm` | `Attention.run_gate` | `Attention.run_norm_gate` |
| `Attention.run_row` | `Attention.run_norm_row` | `Attention.run_gate_row` | `Attention.run_norm_gate_row` |

The non-row functions call the corresponding `*_row` function with `row = 0`.

Common arguments:

- `cfg: Config`, `freq: metal.Buffer` — FP32 [64] inverse frequencies (256 bytes
  minimum; only the first 64 floats are read).
- `q: metal.Buffer` — FP32 `[rows, q_heads, 128]`; rotated in place at the
  selected row. Each row is `q_heads * 128 * 4` bytes.
- `k: metal.Buffer`, `v: metal.Buffer` — FP32 `[rows, kv_heads, 128]`.
  `k` is rotated in place at the selected row; `v` is read.
- `keys: metal.Buffer`, `vals: metal.Buffer` — shared (not row-offset) FP32
  caches with rows `[kv_heads, 128]`, capacity `keys.length() / row_bytes`,
  and `pos < capacity`. Both buffers must have equal byte length. They are
  preserved except that row `pos` is written by prepare.
- `out: metal.Buffer` — FP32 `[rows, q_heads, 128]`; the selected row is
  overwritten.
- `pos: u64` — current token position (`0`-based, must be below cache capacity).

For the row variants, `x`, `q`, `k`, `v`, and `out` are contiguous larger
buffers; each is bound at its selected row's byte offset via
`Encoder.set_buffer(..., offset)` and the kernel sees a 128-wide row relative to
that offset. The offset arithmetic is checked: `row * width` and
`row * width + width` must not overflow `u64`, and the buffer must be at least
that large for its own width (`x` and `q`/`out` and `k`/`v` widths differ, so
each is checked separately). Buffers larger than the required minimum are
accepted. Cache buffers, norms, gate weights, and frequencies are never
offset and remain shared across the batch. Rows other than the selected one are
untouched, as are all cache rows except `pos`.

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

**Context limit:** cache capacity is limited to **8192 tokens** (documented and
checked; larger keys buffers fail validation), and `pos` must be below capacity.
The score scratch remains a fixed 2048-float threadgroup array in both
attention kernels. For at most 2048 active scores the original single-pass
kernel and reduction order are used unchanged (including sliding windows over a
larger cache); for 2049..8192 active scores the long kernel performs the
deterministic two-pass tiled computation with the same scratch size and the same
API and buffers.

After all calls, the caller ends the encoder, commits and waits on the command
buffer before reading buffers from the CPU, and closes all Metal resources
including `Attention`.

## Validation

The library validates before binding: positive head counts with
`q_heads % kv_heads == 0`, `q_heads`/`kv_heads <= 65535`, window at most 8192,
`rope_pairs <= 64`, minimum buffer lengths, cache row alignment/capacity (at
most 8192 rows)/equal lengths, `pos < capacity`, positive gate width, and
checked row offsets (bounds and `u64` overflow). Errors are returned as
`metal.Error`.

## Tests

`attention/attention_tests.blood` compares GPU results and cache rows against an
independent CPU reference (including BF16 norm weights, F16 gate decoding,
RoPE cos/sin, causal softmax, GQA groups, window start, and sigmoid gate). Cases
cover:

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
- rejection of `window = 8193`, cache capacity 8193, and out-of-range
  `pos = 8192` / `8193`;
- preserved short-context cases (general GQA and the 128-wide LFM3-shaped
  paths) whose CPU comparisons guard the unchanged fast-path reduction order.

No model weights or full model runtime are included.
