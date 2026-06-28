# CVMM

Conditional vector-matrix multiplication kernels for MoE-style projections. Used by [MoEUT](https://github.com/RobertCsordas/moeut) and [σ-MoE](https://github.com/RobertCsordas/moe_layer/blob/master/triton_src/moe_layer/cvmm.py).

This is a vibe-optimized version of the kernel using Codex 5.5. Should be used with caution.

The code is optimized on NVIDIA DRIVE-PG199-PROD (in my home GPU server), which is a 32Gb A100 variant. Should work equally well on standard A100s.

## Benchmarks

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
