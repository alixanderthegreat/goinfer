# Prefill GEMM: what llama.cpp's MMQ does that gemm_w4a8_mma does not

Notes for a new tensor-core prefill GEMM (now `backend/cuda/gemm_w4a8_tc80.cu`, the fast GEMM on sm_80+), written from a read of llama.cpp's
`ggml/src/ggml-cuda/{mmq.cuh,mmq-load-tiles.cuh,mmq-vec-dot.cuh,mmq-config-*.cuh}` (MIT) against
`backend/cuda/gemm_w4a8_mma.cu`.

## Why

On a 27B hybrid split over two 16 GB sm_120 cards, a 3000-token prefill spends ~5.2 s of 7.5 s in the
weight GEMMs. That is 2·27e9·3000 ≈ 1.6e14 int ops at ~17 TOPS per card. llama.cpp prefills the same
model at ~940 tok/s with its layers run one card at a time, which is ≈ 50 TOPS per card from MMQ.
The card's dense int8 tensor peak is several times that, so both kernels are far from the roof and
the gap between them is schedule, not hardware.

Turning the DeltaNet exclusion off (docs/code-notes/cuda.md) moved recurrent models onto
gemm_w4a8_mma and bought ~17% on a 9B, less on the 27B: the kernel itself is the ceiling.

## The two kernels side by side

| | gemm_w4a8_mma (ours) | MMQ, q4_0 on Ampere+/Blackwell (llama.cpp) |
|---|---|---|
| MMA shape | m8n8k16 s8 (sm_75 form), two per 32-group | m16n8k32 s8 (`tile<16,8,int>` A, `tile<8,8,int>` B) |
| block | 128 threads, 64 M × 64 N | 256 threads (8 warps), I=128 weight rows × J≤128 tokens |
| weights | each lane reads its word **from global**, per group, per warp; unpacked nibble→int8 in registers at every use | `load_tiles` copies a 128-row × 256-k slab **into shared** once, unpacking nibbles to int8 there (`__vsub4(q & 0x0F0F0F0F, 0x08080808)`), shared by all 8 warps |
| weight scales | per thread per group from global, stride `Kgroups` (uncoalesced) | copied into the same shared tile row (`x_df`), beside the quants |
| activations | int8 words staged in shared, read back per word | pre-quantized to `block_q8_1_mmq` (quants and scales interleaved) so the tile load is one contiguous copy; read with `ldmatrix` |
| fragment loads | scalar `Ash[...]` loads | `ldmatrix` (`load_ldmatrix`) for both A and B, from a padded stride (`stride % 8 == 4`) |
| K per pass | 128 | 256 (`MMQ_ITER_K`), split into two 32-word halves of y |
| last wave | grid of tiles, whatever is left idles | stream-k (arXiv 2301.03598): one block per SM walks a K-range across tiles; a fixup kernel adds partial tiles |
| scale fold | `facc += float(c) * gs` per group, fp32 | `sum += C * dA * dB` per 32-block, fp32 — the same fold |
| pipelining | load → sync → compute | the same: no cp.async, no double buffer |

Two things worth noticing:

1. **MMQ is not exotic.** No cp.async, no double buffering, no warp specialization. Its speed comes from
   tile size (128 × up to 128), the m16n8k32 shape, weights unpacked once into shared and reused by
   eight warps, ldmatrix, and stream-k. Each is a known technique we can take one at a time and measure.
2. **The numerics match ours.** Both fold an exact int32 dot per 32-wide group into fp32 by its scale.
   A kernel with MMQ's schedule over our w4a8 layout keeps the integer math of the exact kernel, and
   differs from it only in fp32 summation order, as gemm_w4a8_mma already does. The noise-band
   fidelity test applies unchanged.

## What maps onto goinfer's layout

- **Weights**: our packed int4 word with the pack-time permutation (`permuteFast`/`nibblePosFast`)
  already yields four consecutive k from `w & 0x0F0F0F0F` and `(w >> 4) & 0x0F0F0F0F`. The loader can
  write those to shared as int8 in k order, the same as `load_tiles_q4_0`, so the mma side sees plain
  int8 rows and can use ldmatrix.
- **Group scales**: f16 per 32 elements, the same granularity as q4_0's `d`. Stage them beside the
  quants in the shared row, as `x_df`.
- **Activations**: ours carry one fp32 scale per row (`aScale[m]`), applied in the epilogue, where
  q8_1 carries one per 32-block. Ours is simpler: no per-block `dB`, one fewer multiply in the inner fold.
- **Chunking**: prefill runs in 256-token chunks (`GOINFER_PREFILL_CHUNK`). With J=128 that is two
  token tiles per chunk; with 64-wide tiles it is four reads of each weight per chunk. Worth measuring
  512 once the kernel exists.

## Target, measured

llama.cpp's `test-backend-ops perf -o MUL_MAT` at b12728 (its own libggml-cuda,
one sm_120 card, f32 activations so the q8_1 quantization is inside the time), at the 27B's weight shapes:

| W (N x K) | role | q4_0, 256 tok | q4_0, 512 tok | q6_K, 256 tok | q6_K, 512 tok |
|---|---|---|---|---|---|
| 17408 x 5120 | FFN gate, up | 68.2 | 69.3 | 47.9 | 47.8 |
| 5120 x 17408 | FFN down | 67.2 | 68.3 | 47.5 | 46.2 |
| 10240 x 5120 | DeltaNet qkv | 69.7 | 71.0 | 48.3 | 48.0 |
| 6144 x 5120 | DeltaNet gate | 71.6 | 70.8 | 47.0 | 48.5 |
| 5120 x 6144 | DeltaNet / attn out | 70.5 | 69.9 | 46.2 | 48.0 |
| 12288 x 5120 | attn q (+gate) | 71.1 | 70.6 | 49.0 | 48.3 |
| 1024 x 5120 | attn k, v | 54.2 | 61.6 | 40.7 | 44.3 |

TOPS. q4_0 (f16 scale per 32, offset 8) is the same weight format as goinfer's int4 path, so **~70 TOPS** is the
like-for-like target, 4x gemm_w4a8_mma's ~17. q6_K, what the model is served at under llama.cpp, runs ~48: the
~940 tok/s llama.cpp prefill is consistent with it. Token count barely matters from 256 up: 256-token chunks
are not what holds us back.

At 70 TOPS the 27B's weight GEMMs for a 3000-token prefill (2 x 24.3e9 x 3000 = 1.46e14 ops, half on each
card) take ~1.0 s per card, against ~5.2 s now.

## Ours, measured

`TestGemvTile_speed` (backend/cuda/kernels, `GOINFER_MEASURE_TESTS=1 GOINFER_TILE_BENCH_M=256,512`), same card,
same shapes, int8 TOPS:

| W (N x K) | role | tile (exact), 256 / 512 | gemm_w4a8_mma, 256 / 512 | MMQ q4_0, 256 / 512 |
|---|---|---|---|---|
| 17408 x 5120 | FFN gate, up | 17.1 / 16.9 | 19.7 / 21.3 | 68.2 / 69.3 |
| 5120 x 17408 | FFN down | 20.7 / 20.7 | 17.4 / 22.6 | 67.2 / 68.3 |
| 10240 x 5120 | DeltaNet qkv | 17.0 / 17.3 | 23.8 / 26.0 | 69.7 / 71.0 |
| 6144 x 5120 | DeltaNet z | 17.8 / 17.6 | 27.6 / 29.0 | 71.6 / 70.8 |
| 5120 x 6144 | out | 18.7 / 18.7 | 25.9 / 29.7 | 70.5 / 69.9 |
| 12288 x 5120 | attn q+gate | 17.0 / 17.2 | 20.7 / 23.3 | 71.1 / 70.6 |
| 1024 x 5120 | attn k, v | 16.4 / 17.3 | 11.8 / 20.2 | 54.2 / 61.6 |
| all seven | | 18.0 / 18.1 | 20.4 / 23.7 | |

The MMA kernel is only 1.1-1.3x the exact kernel in isolation, and its weakest shapes are the two that carry the most
work (FFN gate/up and down, 3 of every layer's ~4.3 matmuls by ops). MMQ is ~3x it on every shape.

Answered: the split pipeline (pipelineChunk, split_pipeline.go) cuts a prompt into passes of about sqrt(5n) rows so both
cards stay busy: 48 rows at 600 tokens, 128 at 2000 and 3000. A prompt of a few thousand tokens never runs a pass above 128 rows, and
that is where gemm_w4a8_mma is weakest. Per-category profile of the 27B split (prefillProf, a test-only per-category timer), per card:
matmuls 1.15 -> 1.52 s at 600 tokens with the fast kernels, attention/recurrence/glue unchanged. Small-pass numbers,
all seven shapes together, int8 TOPS:

| rows per pass | 32 | 48 | 64 | 96 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|
| tile (exact) | 16.6 | 16.9 | 17.3 | 17.6 | 17.7 | 18.0 | 18.1 |
| gemm_w4a8_mma | 8.3 | 11.0 | 13.0 | 15.3 | 18.5 | 20.4 | 23.7 |
| MMQ q4_0 | 37.6 | 48.0 | 53.5 | 62.0 | 65.7 | 68.9 | 69.6 |

So the new kernel's design point is 48-128 rows, not 256+. MMQ has per-J configs (8..128 tokens) for exactly this.

The harness takes a candidate: `GOINFER_MMA_PTX` (+ `_NAME`, `_BM`, `_BN`, `_THREADS`, `_SHMEM`) loads a scratch build
with gemm_w4a8_mma's argument list, checks it against gemv_w4a8_rn at TestGemmMMA_vsExact's bar, then times it.

## Plan

1. **Target.** Done: ~70 TOPS (above).
2. **Harness.** Done: TestGemvTile_speed with a candidate hook (above).
3. **Steps, each measured:**
   - weights to shared, unpacked once per block, shared across warps (largest expected win: removes
     the per-lane uncoalesced global reads);
   - scales to shared;
   - m16n8k32 with ldmatrix;
   - 128 × 128 tile, 8 warps;
   - stream-k for the tail wave (36 SMs; at 256 tokens the 27B's narrow projections leave partial waves).
4. **Fidelity**: the noise-band test (exact vs 1-ulp nudge vs fast) on a dense model, a DeltaNet model
   and the 27B split, as done for the DeltaNet change.

## Second lever: fused attention at head dim 256

The fidelity sweep showed the fused-attention lever launching zero times on the Qwen3.5/3.8 hybrids while the
dense control launched it on every attention layer (and prefilled 1.8x faster at 2000 tokens). The cause is
not a policy gate: `attnFusedFor` (prefill_kernels.go) knows only hd 64 and 128, the two instantiations
attn_fused.cu emits, and these models' attention layers are hd 256. Everything else falls to attn_batched,
the scalar exact kernel. Gemma 3 (<=12B) hits the same wall; the Metal audits recorded it (A-B03) and left it.

What an hd256 variant costs in attn_fused's current shape (BM 64 = 4 warps x 16 rows, BN 64):

- shared: 2 x (BN x (256+8) + 256 x (BN+8)) halves = 70.6 KB at BN 64, 35 KB at BN 32. Fits sm_120's opt-in
  limit either way.
- registers: the O accumulator is 16 x 256 fp32 per warp = 128 per thread, before Q fragments and softmax
  state. The kernel's `acc[OT][4]` with OT = HD/8 is exactly that. Tight; likely spills unless Q comes from shared.

llama.cpp's fattn-mma-f16 serves (256, 256) with 128-256 threads, a K/V batch of 32-64 keys, K and V staged in
128-half2 slices (`nbatch_K2`/`nbatch_V2` = 128, i.e. the 256 dims in one go as half2), Q kept in registers,
and a 2-stage cp.async pipeline where available. So: BN 32, Q in registers, O in registers, K/V through shared.

Size of the prize on the 27B: 16 of its 64 layers are attention. The ~1.4 s "attn" range of a 3000-token
prefill is the upper bound; how much of it is attn_batched versus the range's own projections needs a
per-kernel timing before writing anything.

Also fixed alongside: `prefillSpanScratchPass` (prefill_splitkv.go) mirrors the pass's fused-or-not question
for scratch sizing, and still excluded DeltaNet. It now asks recurrentExact, as choosePassKernels does.

## gemm_w4a8_tc80, first results

m16n8k32 (compute_80 PTX, its own module: the directory's compute_75 PTX stays for Turing), weights staged in shared
with 16-byte loads and unpacked to int8 once, group scales beside them, ldmatrix for both operands, exact int32 -> fp32 by
the magic-number add, the next 128-k pass prefetched into registers while this one computes. Token tile 16..128 rows,
chosen per pass. Every shape passes the TestGemmMMA_vsExact bar against gemv_w4a8_rn before it is timed.

All seven 27B shapes together, int8 TOPS, one sm_120 card:

| rows per pass (token tile) | exact tile | gemm_w4a8_mma | tc80, 8 warps | tc80, 4 warps | MMQ q4_0 |
|---|---|---|---|---|---|
| 32 (32) | 16.6 | 8.3 | 28.6 | 31.8 | 37.6 |
| 48 (48) | 16.9 | 11.0 | 39.0 | 45.0 | 48.0 |
| 64 (64) | 17.3 | 13.0 | 45.2 | 52.2 | 53.5 |
| 128 (64) | 17.7 | 18.5 | 57.5 | 59.6 | 65.7 |
| 256 (64) | 17.9 | 20.4 | 65.3 | 64.9 | 68.9 |

What moved it: the staged, coalesced weights and m16n8k32 took it from ~11 to ~28 at 48 rows; the register prefetch from
28 to 39; 4 warps (64 weight rows a block, more blocks for 36 SMs) from 39 to 45. Tiles of 96 and 128 tokens need
143-156 registers and fit one block per SM: two 64-row tiles beat one 128-row tile.

## Wired in

`useGemmMMA` takes gemm_w4a8_tc80 wherever its module loads (compute_80 PTX: an older device's JIT refuses it and keeps
gemm_w4a8_mma), at launchgeom.GemmTC80Tile's token tile, with no 16-row floor (gemmRowFree). It is **bit-identical to
gemm_w4a8_mma** (TestGemmTC80_vsExact compares every output's bits), so the fast path's fidelity evidence carries over unchanged.
Built by build_ptx.sh at NVRTC 12.9.86 like the rest; the shared tile addresses are 32-bit in the source because NVRTC 12.9 did
not hoist the generic-to-shared conversion out of the inner loop (~10% at 128 rows).

The 27B hybrid split over two cards, PrefillLast wall time, exact kernels against the fast levers with gemm_w4a8_tc80:

| prompt | exact | fast | per card, weight GEMMs exact -> fast | attention (unchanged) |
|---|---|---|---|---|
| 600 | 1348 ms | 780 ms | 1.15 -> 0.59 s | 0.06 s |
| 2000 | 4540 ms | 2500 ms | 3.49 -> 1.55 s | 0.63 s |
| 3000 | 7200 ms | 4145 ms | 5.26 -> 2.28 s | 1.41 s |

## Attention at head dim 256

These layers are head dim 256, which attn_fused did not instantiate (64 and 128 only), so they ran attn_batched, the exact
kernel: a third of a 3000-token prefill. attn_fused_hd256 is the same kernel at 32-key tiles (Q and O stay in registers, ~37 KB
of shared memory, no spills on sm_75 or sm_120; the hd64/hd128 entries' PTX is byte-identical). The 27B split, PrefillLast:

| prompt | exact | fast GEMM | fast GEMM + fused hd256 attention | attention per card |
|---|---|---|---|---|
| 600 | 1348 ms | 780 ms | 782 ms | 0.06 -> 0.05 s |
| 2000 | 4540 ms | 2500 ms | 2020 ms | 0.63 -> 0.19 s |
| 3000 | 7200 ms | 4145 ms | 3080 ms | 1.41 -> 0.43 s |

llama.cpp prefills the same 3000 tokens in ~3.2 s.
