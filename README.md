# CVMM

Conditional vector-matrix multiplication kernels for MoE-style projections. Used by [MoEUT](https://github.com/RobertCsordas/moeut) and [σ-MoE](https://github.com/RobertCsordas/moe_layer/blob/master/triton_src/moe_layer/cvmm.py).
This is a vibe-optimized version of the kernel using Codex 6.3. Should be used with caution.

On **PG199**, CVMM ran **3.58×** as fast as the
[original Triton implementation](https://github.com/RobertCsordas/cvmm/blob/c79ed8c2aea65bca8b1539fe11b68d3beb45dd69/cvmm_triton.py)
across ten BF16 MoE feed-forward layers, including routing, both projections,
GELU and backward with dense gradients. Across 24 isolated projections the
speedup was **3.81×**. See the [results](#benchmarks) and
[benchmark commands](#running-the-benchmarks).

The kernels are tuned primarily for NVIDIA DRIVE-PG199-PROD (32 GiB, SM80)
and tested on RTX 3090 (SM86). Both use the scheduled kernels by default.
Set `CVMM_DISABLE_EXPERT_SCHEDULE=1` before importing `cvmm` to force the
legacy kernels on devices with compute capability 8.0 or newer.

V100 (Volta, SM70) is the oldest target. It automatically uses the legacy
kernels. On Volta with PyTorch 2.2 or newer, CVMM's existing guard rejects
CUDA autocast. Use FP32 with autocast disabled on a Volta-compatible PyTorch
and Triton installation. This revision has yet to be tested on a physical V100.

## Preparing a selector

For top-k routing, pass the number of experts once and reuse the selector
for the two projections. With `x` shaped `[batch, tokens, width]`, the
router supplies `ids` and `weights` shaped `[batch, tokens, top_k]`.
The expert matrices `w_up` and `w_down` have shapes
`[experts, width, hidden]` and `[experts, hidden, width]` respectively.

```python
import torch
from cvmm import cvmm, cvmm_prepare_sel2

with torch.autocast("cuda", torch.bfloat16):
    up = cvmm_prepare_sel2(ids, n_experts=w_up.shape[0])
    hidden = torch.nn.functional.gelu(cvmm(x, up, w_up))
    down = cvmm_prepare_sel2(up, weights, route_input=True)
    y = cvmm(hidden, down, w_down)
```

Expert IDs must be integers in `[0, n_experts)`. With the expert count,
the scheduled path can group routes with GPU histograms, prefix sums
and a scatter into unpadded ranges. This produces int32 indices. The
order within each expert can vary, which can change floating-point rounding.
The fast selector requires contiguous int32 or int64 CUDA input, at least
8,192 routes, up to 1,024 experts and Triton's `tl.histogram`. At 131,072
routes and above, it scatters the expert and route IDs in a single 32-bit
word and unpacks them in place with contiguous memory accesses. The route
limit is 2³² divided by the expert count rounded up to a power of two
with a minimum of 128. For example, 512 experts allow 8,388,608 routes.
Other cases, including omitting `n_experts` or enabling deterministic
algorithms, use PyTorch sort.
Passing raw IDs directly to `cvmm` already supplies the expert count internally.

## How the kernels work

A GPU kernel builds a list of tiles from the sorted expert IDs. Each tile
handles one expert. The wide projections can switch to a smaller matrix
multiply for a partially occupied final tile. Forward and backward generally
share one schedule. On SM80, narrow SwitchHead value projections can use
larger tiles for forward.

- The input-gradient kernel also computes requested gate gradients.
  The weight-gradient kernel gathers both operands directly. It runs after
  the input-gradient scratch buffer is released. Long reductions with few
  experts can split work across SMs with up to 8 MiB of FP32 partial sums.
- Weighted outputs and shared input gradients reuse a buffer across
  groups of output columns. The target is 512 MiB. On very long sequences
  a single tile of up to 128 columns can exceed that target. The kernel
  retries with fewer columns if allocation fails.
- On SM80, some high-fan-in SwitchHead input gradients accumulate directly
  into an FP32 output, skipping the route buffer. PyTorch deterministic
  mode disables this optimization. Reductions use FP32 accumulation.
- On Triton 3.9, eager execution caches up to 256 compiled launchers
  keyed by device, layout, alignment and specialization. Each invocation
  uses the current tensors and stream. TorchDynamo traces the JIT calls.

## Benchmarks

For a transformer, the **full MoE feed-forward layer** is the most relevant
measurement here. Each step uses `y.backward(grad)` with a distinct random
BF16 gradient per token and output feature. The gradient is generated once
on the GPU outside timing. These results cover the MoE layer only and
exclude attention, normalization, the optimizer and host transfers.

The optional `--summed-loss` flag is for debugging. `y.sum().backward()`
broadcasts a single gradient across the output and lets the kernels reuse
work across tokens and features. The training tables exclude that case.

**Original** means the weighted Triton implementation from
[RobertCsordas/cvmm at `c79ed8c`](https://github.com/RobertCsordas/cvmm/blob/c79ed8c2aea65bca8b1539fe11b68d3beb45dd69/cvmm_triton.py)
on the `triton2` branch. The benchmark replaces the hardcoded `tl.float16`
and `torch.float16` types with their BF16 equivalents in a temporary copy.
The kernel algorithms, FP32 accumulators and autotuning configurations
are unchanged.
**Current** means the default kernels in this checkout.

All speedups below are **original time ÷ current time** measured directly
on the same GPU with the same seeded inputs. The summary gives each shape
equal weight in the geometric mean. Measurements are from 2026-12-25.

| GPU | BF16 workload | Shapes | Geometric mean speedup | Range |
| --- | --- | ---: | ---: | ---: |
| PG199 | Full MoE FFN | 10 | **3.580×** | 2.77–4.29× |
| PG199 | Projections | 24 | **3.813×** | 2.36–4.66× |
| PG199 | Projections, widths 1024 and 2048 | 16 | **3.752×** | 2.36–4.66× |
| RTX 3090 | Projections | 24 | **2.339×** | 1.56–2.98× |

### Running the benchmarks

[benchmark_original.py](benchmark_original.py) reads the pinned commit from
a local clone of [RobertCsordas/cvmm](https://github.com/RobertCsordas/cvmm)
using `git show`. Set `--repo` to that clone and `CUDA_VISIBLE_DEVICES`
to the GPU to measure. The script runs both implementations and prints
per-shape timings, speedups and peak memory.

```bash
# Compare all 10 MoE layers, then all 24 projections
python3 benchmark_original.py --repo ../cvmm --ffn
python3 benchmark_original.py --repo ../cvmm

# Isolate switch_v_2048_h32
python3 benchmark_original.py --repo ../cvmm --shape-index 14

# Compare BF16 outputs and gradients
python3 benchmark_original.py --repo ../cvmm --ffn --check
python3 benchmark_original.py --repo ../cvmm --check
```

`--check` reports the L2 norm of each difference divided by the L2
norm of the corresponding upstream tensor.

The [projection](benchmark_moe_shapes.py) and [FFN](benchmark_ffn_moe.py)
scripts use separate zero-based shape lists. To time the current version
alone, run `python3 benchmark_moe_shapes.py --graph 10` or
`python3 benchmark_ffn_moe.py cvmm 10 --graph`. The local
`CVMM_DISABLE_EXPERT_SCHEDULE` switch selects a later fallback implementation
and cannot reproduce the upstream baseline.

### Full FFN results

These PG199 measurements include router logits, softmax, top-8 selection,
weight normalization, both projections, GELU and backward. Both versions
reuse the up projection's route permutation for the weighted down projection.
The router and expert weights are initialized with standard deviation
`1 / sqrt(input_width)` to keep logits and activations at a similar scale
across widths. This avoids saturating the router at initialization.

**PG199 with dense gradients**

| # | FFN | Original ms | Current ms | Speedup | Peak MiB, original → current |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `ffn_1024` | 14.883 | 5.372 | 2.770× | 1,480.1 → 1,283.0 |
| 1 | `ffn_2048` | 19.165 | 5.769 | 3.322× | 2,472.6 → 2,246.0 |
| 2 | `ffn_768` | 5.724 | 1.933 | 2.961× | 555.7 → 465.1 |
| 3 | `ffn_4096_stress` | 24.967 | 6.647 | 3.756× | 4,308.6 → 4,202.1 |
| 4 | `ffn_1024_h256` | 25.061 | 7.467 | 3.356× | 2,536.1 → 2,307.0 |
| 5 | `ffn_1024_h512` | 45.362 | 11.807 | 3.842× | 4,648.1 → 4,390.6 |
| 6 | `ffn_2048_h256` | 33.898 | 8.951 | 3.787× | 4,536.6 → 4,294.0 |
| 7 | `ffn_2048_h512` | 66.294 | 15.436 | 4.295× | 8,664.6 → 8,407.8 |
| 8 | `ffn_4096_h256_stress` | 47.404 | 11.997 | 3.952× | 8,408.6 → 8,298.1 |
| 9 | `ffn_4096_h512_stress` | 91.252 | 22.384 | 4.077× | 16,608.6 → 16,490.1 |

### Projection results

Times include selector preparation, forward and backward. They exclude
the router, optimizer, compilation and host transfers. Inputs and
gradients stay on the GPU throughout timing, including on the RTX 3090.

`ff_up` and `ff_down` use top-8 routing and an expert hidden width of 128
unless the name specifies `h256` or `h512`. `switch_v` and `switch_o` are
SwitchHead value and output projections with a head width of 64. The row
number is the script's `--shape-index`.

**PG199 with dense gradients.** The largest speedup was 4.66× on
`ff_down_2048_h512_weighted`. The largest memory saving was 2.08 GiB
on `switch_o_2048_h32_weighted`, where peak allocation fell from
3,355 to 1,228 MiB.

| # | Projection | Original ms | Current ms | Speedup | Peak MiB, original → current |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `ff_up_1024` | 6.016 | 1.757 | 3.424× | 900.0 → 642.5 |
| 1 | `ff_down_1024_weighted` | 7.173 | 1.875 | 3.826× | 940.9 → 643.0 |
| 2 | `ff_up_1024_h256` | 10.892 | 2.701 | 4.033× | 1,476.0 → 1,218.5 |
| 3 | `ff_down_1024_h256_weighted` | 12.324 | 2.890 | 4.264× | 1,548.9 → 1,219.0 |
| 4 | `ff_up_1024_h512` | 20.624 | 4.663 | 4.423× | 2,628.0 → 2,370.5 |
| 5 | `ff_down_1024_h512_weighted` | 22.554 | 5.019 | 4.494× | 2,764.9 → 2,371.0 |
| 6 | `ff_up_2048` | 8.580 | 2.327 | 3.688× | 1,378.0 → 1,121.3 |
| 7 | `ff_down_2048_weighted` | 9.526 | 2.366 | 4.027× | 1,402.5 → 1,121.5 |
| 8 | `ff_up_2048_h256` | 16.026 | 3.859 | 4.153× | 2,434.0 → 2,177.3 |
| 9 | `ff_down_2048_h256_weighted` | 17.001 | 3.907 | 4.351× | 2,474.5 → 2,177.5 |
| 10 | `ff_up_2048_h512` | 31.694 | 6.997 | 4.530× | 4,546.0 → 4,289.3 |
| 11 | `ff_down_2048_h512_weighted` | 33.261 | 7.138 | 4.660× | 4,618.5 → 4,289.5 |
| 12 | `switch_v_1024` | 8.896 | 3.767 | 2.362× | 1,488.0 → 458.1 |
| 13 | `switch_o_1024_weighted` | 12.674 | 4.052 | 3.128× | 1,563.1 → 780.1 |
| 14 | `switch_v_2048_h32` | 20.401 | 7.521 | 2.713× | 3,280.0 → 1,226.1 |
| 15 | `switch_o_2048_h32_weighted` | 25.162 | 8.302 | 3.031× | 3,355.1 → 1,228.1 |
| 16 | `ff_up_768` | 2.384 | 0.679 | 3.509× | 346.0 → 249.3 |
| 17 | `switch_o_768_weighted` | 4.285 | 1.228 | 3.489× | 543.8 → 413.0 |
| 18 | `ff_up_4096_stress` | 11.916 | 3.069 | 3.883× | 2,216.5 → 2,088.3 |
| 19 | `ff_down_4096_weighted_stress` | 12.787 | 3.093 | 4.135× | 2,228.7 → 2,088.4 |
| 20 | `ff_up_4096_h256_stress` | 23.168 | 5.747 | 4.031× | 4,272.5 → 4,144.3 |
| 21 | `ff_down_4096_h256_weighted_stress` | 23.830 | 5.742 | 4.150× | 4,288.7 → 4,144.4 |
| 22 | `ff_up_4096_h512_stress` | 45.546 | 11.024 | 4.131× | 8,384.5 → 8,256.3 |
| 23 | `ff_down_4096_h512_weighted_stress` | 46.200 | 10.857 | 4.255× | 8,408.7 → 8,256.4 |

<details>
<summary>RTX 3090 projections with dense gradients</summary>

| # | Projection | Original ms | Current ms | Speedup | Peak MiB, original → current |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `ff_up_1024` | 5.613 | 2.752 | 2.039× | 900.0 → 642.5 |
| 1 | `ff_down_1024_weighted` | 6.348 | 2.856 | 2.222× | 940.9 → 643.0 |
| 2 | `ff_up_1024_h256` | 9.981 | 4.589 | 2.175× | 1,476.0 → 1,218.5 |
| 3 | `ff_down_1024_h256_weighted` | 11.098 | 4.788 | 2.318× | 1,548.9 → 1,219.0 |
| 4 | `ff_up_1024_h512` | 19.526 | 8.352 | 2.338× | 2,628.0 → 2,370.5 |
| 5 | `ff_down_1024_h512_weighted` | 20.921 | 8.670 | 2.413× | 2,764.9 → 2,371.0 |
| 6 | `ff_up_2048` | 8.309 | 3.472 | 2.393× | 1,378.0 → 1,121.3 |
| 7 | `ff_down_2048_weighted` | 8.979 | 3.538 | 2.538× | 1,402.5 → 1,121.5 |
| 8 | `ff_up_2048_h256` | 15.988 | 5.846 | 2.735× | 2,434.0 → 2,177.3 |
| 9 | `ff_down_2048_h256_weighted` | 16.601 | 5.954 | 2.788× | 2,474.5 → 2,177.5 |
| 10 | `ff_up_2048_h512` | 31.732 | 10.819 | 2.933× | 4,546.0 → 4,289.3 |
| 11 | `ff_down_2048_h512_weighted` | 32.577 | 10.947 | 2.976× | 4,618.5 → 4,289.5 |
| 12 | `switch_v_1024` | 9.244 | 5.929 | 1.559× | 1,488.0 → 842.1 |
| 13 | `switch_o_1024_weighted` | 11.771 | 6.105 | 1.928× | 1,563.1 → 780.1 |
| 14 | `switch_v_2048_h32` | 20.807 | 12.308 | 1.691× | 3,280.0 → 1,226.1 |
| 15 | `switch_o_2048_h32_weighted` | 24.727 | 12.560 | 1.969× | 3,355.1 → 1,228.1 |
| 16 | `ff_up_768` | 2.235 | 1.035 | 2.159× | 346.0 → 249.3 |
| 17 | `switch_o_768_weighted` | 3.855 | 1.829 | 2.108× | 543.8 → 413.0 |
| 18 | `ff_up_4096_stress` | 10.771 | 4.476 | 2.406× | 2,216.5 → 2,088.3 |
| 19 | `ff_down_4096_weighted_stress` | 11.329 | 4.511 | 2.511× | 2,228.7 → 2,088.4 |
| 20 | `ff_up_4096_h256_stress` | 21.173 | 8.250 | 2.566× | 4,272.5 → 4,144.3 |
| 21 | `ff_down_4096_h256_weighted_stress` | 21.810 | 8.305 | 2.626× | 4,288.7 → 4,144.4 |
| 22 | `ff_up_4096_h512_stress` | 42.718 | 15.728 | 2.716× | 8,384.5 → 8,256.3 |
| 23 | `ff_down_4096_h512_weighted_stress` | 43.456 | 15.923 | 2.729× | 8,408.7 → 8,256.4 |

</details>

### Measurement details

- The comparison used PyTorch 2.16.0+cu132 and Triton 3.9.0 with BF16
  activations and FP32 expert and gate weights. The upstream adapter uses
  `cvmm_prepare_sel2` for shared inputs and `cvmm_prepare_sel` for one
  input per route.
- The PG199 workaround replaces CUDA event timing in Triton autotuning
  with synchronized wall-clock timing of CUDA graph replays. The comparison
  script enables it automatically on PG199. On both GPUs the reported step
  times use synchronized wall clocks.
- Each shape ran twice in alternating order with identical seeds. Each
  trial used the median per-replay time over five batches of ten graph
  replays. The tables report medians across trials. Speedups use unrounded
  times.
- Peak memory measures live PyTorch tensor allocations during a warmed
  eager step before graph capture. The script collects Python garbage
  after autotuning and before resetting the peak counter. The peak includes
  inputs and gradients and excludes unused allocator reserves.

On PG199 we compared BF16 outputs and all input, expert and gate gradients
against the upstream BF16 baseline for the 34 dense-gradient cases. The
largest relative L2 differences per tensor were 0.266% for projections
and 0.413% for full FFNs. The [correctness suite](test_cvmm_correctness.py)
also checks a residual MoE sublayer with layer normalization and a downstream
cross-entropy loss against a PyTorch reference. It passed on PG199 and RTX 3090.

### Large route counts on the current kernels

[benchmark_detailed.py](benchmark_detailed.py) measures unweighted projections
with dense BF16 gradients on PG199. These are mean eager times over 100 steps,
with a synchronization after each phase. The route count is batch size
times sequence length times top-k.

| Batch × tokens | Input → output width | Experts | Top-k | Routes | Selector ms | Forward ms | Backward ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 1,024 | 1,024 → 128 | 512 | 16 | 8,388,608 | 1.006 | 20.684 | 64.980 |
| 8 × 16,384 | 1,024 → 128 | 512 | 16 | 2,097,152 | 0.444 | 5.310 | 16.877 |
| 8,192 × 1,024 | 64 → 64 | 32 | 4 | 33,554,432 | 2.446 | 9.964 | 19.861 |

## Historical benchmarks from June 2026

These archived timings used a summed loss for debugging. The historical
“vs original” ratios used local commit `27554dc` and excluded selection.
Use the [dense-gradient results](#benchmarks) above for transformer training.
The commands in the archive refer to the scripts as they ran in June.

<details>
<summary>June 2026 results, including framework comparisons and RTX 3090 probes</summary>

Measured on an `NVIDIA DRIVE-PG199-PROD` on 2026-06-28 with the PG199
CUDA-event workaround enabled in `benchmark_moe_shapes.py`.

The raw score columns are milliseconds per iteration from
`python3 benchmark_moe_shapes.py 8`.

The original/current correctness benchmark compares this checkout with the
historical baseline commit `27554dc` in separate Python processes, using a
temporary `cvmm_original.py` module so the current `cvmm.py` is not modified or
shadowed in-repo:

```bash
python3 benchmark_correctness_original.py --n-iters 1
```

Use `--dtype float32`, `--dtype bf16_amp`, or `--dtype bf16_params` to run one
precision mode, and `--case <name>` to run one shape.


The ratio columns use kernel time only (`fw + bw`):

- `vs original`: `(original cvmm fw+bw) / (current fw+bw)`, using commit
  `27554dc` as the original baseline.
- `vs dense`: `(current fw+bw) / (dense equivalent fw+bw)`. The dense
  equivalent is a single shared dense weight with pre-materialized route-shaped
  input and the same number of route matmuls. Selection is excluded because
  the dense equivalent has no selector.

Values below `1.0x` in `vs dense` mean this benchmark run measured CVMM faster
than the dense-equivalent probe for that shape.

`scratch / base` is the estimated peak extra scratchpad as a percentage of
the already-required training tensors: input, output, grad input, grad output,
weights, grad weights, and weighted-reduction weights/grads when present. The
estimate uses the benchmark dtypes (BF16 activations and FP32 weights), includes
CVMM-prepared selector metadata and temporary route/group buffers, and excludes
CUDA allocator cache, allocator fragmentation, and the router's original
selection tensor.

`ScatterMoE / CVMM` is the total projection time ratio:
`(ScatterMoE prep + fw + bw) / (CVMM sel + fw + bw)`, so lower is faster and
`1.0x` is parity with CVMM. ScatterMoE was measured from source commit
`47b5e15` using its native BF16 `ParallelLinear` path; its backward returns
BF16 weight/gate gradients, so these numbers are a speed reference rather than
a precision-identical replacement.

| Shape | sel ms | fw ms | bw ms | total ms | vs original | vs dense | scratch / base | ScatterMoE / CVMM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ff_up_1024` | 0.416 | 1.249 | 2.431 | 4.096 | 2.04x | 2.44x | 45.5% | 1.30x |
| `ff_down_1024_weighted` | 0.330 | 1.816 | 2.190 | 4.335 | 2.91x | 0.87x | 40.2% | 2.98x |
| `ff_up_2048` | 0.408 | 1.631 | 2.788 | 4.826 | 2.24x | 2.72x | 24.4% | 1.39x |
| `ff_down_2048_weighted` | 0.386 | 2.017 | 2.786 | 5.189 | 2.69x | 1.05x | 22.9% | 2.90x |
| `switch_v_1024` | 0.383 | 1.530 | 4.336 | 6.250 | 1.87x | 1.47x | 78.5% | 1.39x |
| `switch_o_1024_weighted` | 0.279 | 3.364 | 3.825 | 7.468 | 2.18x | 0.82x | 228.3% | 5.32x |
| `switch_v_2048_h32` | 0.296 | 2.688 | 8.324 | 11.308 | 2.05x | 1.45x | 50.0% | 1.38x |
| `switch_o_2048_h32_weighted` | 0.250 | 6.438 | 7.305 | 13.993 | 1.76x | 0.99x | 168.5% | 5.35x |
| `ff_up_768` | 0.450 | 0.852 | 1.394 | 2.695 | 1.69x | 2.17x | 45.8% | 1.52x |
| `switch_o_768_weighted` | 0.378 | 1.646 | 1.747 | 3.770 | 2.04x | 1.07x | 133.8% | 3.50x |
| `ff_up_4096_stress` | 0.376 | 1.900 | 3.379 | 5.655 | 2.41x | 5.29x | 6.3% | 1.53x |
| `ff_down_4096_weighted_stress` | 0.288 | 2.013 | 3.269 | 5.570 | 2.68x | 2.02x | 6.1% | 3.04x |


### Larger FFN expert-width probes

Measured on the same GPU on 2026-06-28 with the PG199 CUDA-event workaround
enabled. These rows extend the FFN up/down projection probes to hidden widths
256 and 512; all fit with the batch sizes shown in `benchmark_moe_shapes.py`.
Raw score columns are milliseconds per iteration from 8 iterations. Original
baseline columns use kernel time (`fw + bw`) from commit `27554dc`; the temporary
selector shim only adapts that baseline to the current route-input benchmark
shape API and does not change its kernels.

| Shape | sel ms | fw ms | bw ms | total ms | orig fw+bw ms | vs original |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ff_up_1024_h256` | 0.371 | 1.716 | 3.511 | 5.599 | 12.435 | 2.38x |
| `ff_down_1024_h256_weighted` | 0.322 | 2.266 | 3.782 | 6.371 | 16.196 | 2.68x |
| `ff_up_1024_h512` | 0.326 | 2.697 | 6.145 | 9.169 | 22.114 | 2.50x |
| `ff_down_1024_h512_weighted` | 0.292 | 3.206 | 6.791 | 10.289 | 26.252 | 2.63x |
| `ff_up_2048_h256` | 0.372 | 2.548 | 4.257 | 7.176 | 17.321 | 2.55x |
| `ff_down_2048_h256_weighted` | 0.319 | 2.499 | 4.599 | 7.418 | 18.942 | 2.67x |
| `ff_up_2048_h512` | 0.288 | 4.549 | 8.609 | 13.446 | 32.856 | 2.50x |
| `ff_down_2048_h512_weighted` | 0.261 | 4.310 | 8.523 | 13.095 | 32.588 | 2.54x |
| `ff_up_4096_h256_stress` | 0.340 | 3.090 | 5.695 | 9.125 | 24.645 | 2.81x |
| `ff_down_4096_h256_weighted_stress` | 0.257 | 3.212 | 5.472 | 8.941 | 23.934 | 2.76x |
| `ff_up_4096_h512_stress` | 0.264 | 5.360 | 10.225 | 15.849 | 47.290 | 3.03x |
| `ff_down_4096_h512_weighted_stress` | 0.222 | 5.310 | 9.964 | 15.496 | 44.059 | 2.88x |

### FFN stack

Measured on the same GPU on 2026-06-28 with the PG199 CUDA-event workaround
enabled. Rows are full top-k MoE FFN stacks: gate matmul, softmax/top-k, up projection,
GELU, weighted down projection/combine, and backward. Raw score columns are
milliseconds per iteration from `benchmark_ffn_moe.py cvmm 5 --pg199-workaround`.
Tutel was measured from Microsoft Tutel source commit `add1bf1`. `Tutel / CVMM`
is the total-time ratio, so lower is faster and `1.0x` is parity with the CVMM
FFN stack.

| Shape | CVMM fw ms | CVMM bw ms | CVMM total ms | Tutel fw ms | Tutel bw ms | Tutel total ms | Tutel / CVMM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ffn_1024` | 4.050 | 4.692 | 8.742 | 22.870 | 17.100 | 39.970 | 4.57x |
| `ffn_1024_h256` | 5.038 | 7.413 | 12.451 | 24.253 | 20.049 | 44.303 | 3.56x |
| `ffn_1024_h512` | 7.178 | 13.348 | 20.526 | 25.919 | 25.985 | 51.904 | 2.53x |
| `ffn_2048` | 4.153 | 5.296 | 9.449 | 18.580 | 17.724 | 36.304 | 3.84x |
| `ffn_2048_h256` | 5.712 | 8.820 | 14.532 | 19.529 | 23.663 | 43.192 | 2.97x |
| `ffn_2048_h512` | 9.732 | 17.355 | 27.087 | 22.948 | 34.973 | 57.921 | 2.14x |
| `ffn_768` | 2.715 | 2.584 | 5.299 | 8.934 | 6.436 | 15.371 | 2.90x |
| `ffn_4096_stress` | 4.421 | 6.211 | 10.632 | 10.900 | 17.389 | 28.289 | 2.66x |
| `ffn_4096_h256_stress` | 6.787 | 10.816 | 17.603 | 14.362 | 27.881 | 42.243 | 2.40x |
| `ffn_4096_h512_stress` | 11.308 | 20.072 | 31.380 | 21.226 | 49.606 | 70.832 | 2.26x |

### Framework MoE stack probes

Measured on the same GPU on 2026-06-28 with the PG199 CUDA-event workaround
enabled. Rows are smaller full MoE FFN stacks from `benchmark_framework_moe.py`
using 5 iterations; these shapes are intentionally small enough for DeepSpeed's
native dense-dispatch path and Megatron's local legacy MoE path to run.
`DeepSpeed / CVMM` and `Megatron / CVMM` are total-time ratios, so lower is
faster and `1.0x` is parity with CVMM.

| Shape | CVMM total ms | DeepSpeed total ms | DeepSpeed / CVMM | Megatron total ms | Megatron / CVMM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tiny_d128_h32_e16_k4` | 5.033 | 10.967 | 2.18x | 18.761 | 3.73x |
| `small_d256_h64_e32_k4` | 5.219 | 21.692 | 4.16x | 32.933 | 6.31x |
| `small_d512_h128_e64_k4` | 5.734 | 37.624 | 6.56x | 56.159 | 9.79x |

### RTX 3090 probes

Measured on an `NVIDIA GeForce RTX 3090` on 2026-06-28 with
`CUDA_VISIBLE_DEVICES=4`. The PG199 workaround was disabled because this GPU
does not have the broken CUDA event counters. All projection shapes fit in 24 GB
VRAM. Projection rows are from `benchmark_moe_shapes.py` with 8 iterations; FFN
stack rows are from `benchmark_ffn_moe.py cvmm 5`.

| Projection shape | sel ms | fw ms | bw ms | total ms |
| --- | ---: | ---: | ---: | ---: |
| `ff_up_1024` | 0.407 | 1.565 | 3.136 | 5.108 |
| `ff_down_1024_weighted` | 0.281 | 2.112 | 2.518 | 4.911 |
| `ff_up_1024_h256` | 0.367 | 2.238 | 4.708 | 7.313 |
| `ff_down_1024_h256_weighted` | 0.283 | 3.050 | 4.551 | 7.884 |
| `ff_up_1024_h512` | 0.322 | 3.882 | 7.905 | 12.110 |
| `ff_down_1024_h512_weighted` | 0.230 | 4.906 | 8.606 | 13.742 |
| `ff_up_2048` | 0.382 | 2.186 | 3.948 | 6.516 |
| `ff_down_2048_weighted` | 0.344 | 2.612 | 3.313 | 6.269 |
| `ff_up_2048_h256` | 0.331 | 3.739 | 6.283 | 10.354 |
| `ff_down_2048_h256_weighted` | 0.304 | 3.768 | 6.019 | 10.091 |
| `ff_up_2048_h512` | 0.300 | 6.849 | 11.256 | 18.404 |
| `ff_down_2048_h512_weighted` | 0.252 | 6.528 | 11.258 | 18.037 |
| `switch_v_1024` | 0.330 | 2.133 | 5.866 | 8.330 |
| `switch_o_1024_weighted` | 0.256 | 4.249 | 3.776 | 8.280 |
| `switch_v_2048_h32` | 0.313 | 4.313 | 12.110 | 16.736 |
| `switch_o_2048_h32_weighted` | 0.236 | 8.142 | 7.467 | 15.845 |
| `ff_up_768` | 0.465 | 0.958 | 1.681 | 3.104 |
| `switch_o_768_weighted` | 0.465 | 1.863 | 1.693 | 4.022 |
| `ff_up_4096_stress` | 0.331 | 2.596 | 4.407 | 7.335 |
| `ff_down_4096_weighted_stress` | 0.283 | 2.635 | 4.196 | 7.113 |
| `ff_up_4096_h256_stress` | 0.286 | 4.266 | 7.415 | 11.967 |
| `ff_down_4096_h256_weighted_stress` | 0.216 | 4.038 | 7.442 | 11.696 |
| `ff_up_4096_h512_stress` | 0.270 | 7.684 | 13.426 | 21.381 |
| `ff_down_4096_h512_weighted_stress` | 0.204 | 7.333 | 13.906 | 21.443 |

| FFN shape | CVMM fw ms | CVMM bw ms | CVMM total ms |
| --- | ---: | ---: | ---: |
| `ffn_1024` | 4.402 | 6.192 | 10.594 |
| `ffn_1024_h256` | 6.186 | 9.914 | 16.100 |
| `ffn_1024_h512` | 9.828 | 17.386 | 27.214 |
| `ffn_2048` | 4.997 | 7.374 | 12.372 |
| `ffn_2048_h256` | 8.169 | 12.611 | 20.780 |
| `ffn_2048_h512` | 13.732 | 22.627 | 36.359 |
| `ffn_768` | 3.014 | 2.686 | 5.700 |
| `ffn_4096_stress` | 5.449 | 8.238 | 13.686 |
| `ffn_4096_h256_stress` | 8.846 | 14.523 | 23.369 |
| `ffn_4096_h512_stress` | 15.451 | 27.070 | 42.522 |

The weighted down/O projections are now close to the dense-equivalent bound on
the main 1024-2048 shapes. The remaining large gap is mostly in the unweighted
up/V projections, especially the 2048 and 4096 stress cases.

</details>
