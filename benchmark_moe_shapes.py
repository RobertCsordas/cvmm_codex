from dataclasses import dataclass
from typing import List
import argparse
import gc
import os
import statistics
import subprocess
import sys
import time

import torch
import triton

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import cvmm as cvmm_module
from cvmm import CVMMSel, cvmm, cvmm_prepare_sel2


def install_pg199_benchmark_workaround():
    for i in range(torch.cuda.device_count()):
        if "PG199" in torch.cuda.get_device_name(i):
            print("PG199 detected. Timing Triton autotuning with CUDA graph replay and synchronized wall clocks.")

            def do_bench(fn, *, quantiles=None, return_mode="mean", **kwargs):
                # Triton 3.9's do_bench_cudagraph still uses CUDA events.
                # Compile before capture, then finish preparing the inputs
                # before the benchmark stream reads them.
                fn()
                torch.cuda.current_stream().synchronize()
                with torch.cuda.stream(torch.cuda.Stream()):
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin()
                    fn()
                    graph.capture_end()
                    graph.replay()
                    samples = _time_replays(graph, 4)
                return triton.testing._summarize_statistics(samples, quantiles, return_mode)

            triton.testing.do_bench = do_bench
            break


@dataclass(frozen=True)
class ExperimentShape:
    name: str
    B: int
    T: int
    N: int
    E: int
    K: int
    N_E: int
    weighted: bool = False
    route_input: bool = False


experiments: List[ExperimentShape] = [
    # SigmaMoE feed-forward up/down projections from moeut.py.
    ExperimentShape("ff_up_1024", 8, 2048, 1024, 128, 8, 512),
    ExperimentShape("ff_down_1024_weighted", 8, 2048, 128, 1024, 8, 512, weighted=True, route_input=True),
    ExperimentShape("ff_up_1024_h256", 8, 2048, 1024, 256, 8, 512),
    ExperimentShape("ff_down_1024_h256_weighted", 8, 2048, 256, 1024, 8, 512, weighted=True, route_input=True),
    ExperimentShape("ff_up_1024_h512", 8, 2048, 1024, 512, 8, 512),
    ExperimentShape("ff_down_1024_h512_weighted", 8, 2048, 512, 1024, 8, 512, weighted=True, route_input=True),
    ExperimentShape("ff_up_2048", 4, 2048, 2048, 128, 8, 512),
    ExperimentShape("ff_down_2048_weighted", 4, 2048, 128, 2048, 8, 512, weighted=True, route_input=True),
    ExperimentShape("ff_up_2048_h256", 4, 2048, 2048, 256, 8, 512),
    ExperimentShape("ff_down_2048_h256_weighted", 4, 2048, 256, 2048, 8, 512, weighted=True, route_input=True),
    ExperimentShape("ff_up_2048_h512", 4, 2048, 2048, 512, 8, 512),
    ExperimentShape("ff_down_2048_h512_weighted", 4, 2048, 512, 2048, 8, 512, weighted=True, route_input=True),
    # SwitchHead v/o projections. N_E is n_heads * n_experts and K is n_heads * moe_k.
    ExperimentShape("switch_v_1024", 8, 2048, 1024, 64, 32, 512),
    ExperimentShape("switch_o_1024_weighted", 8, 2048, 64, 1024, 32, 512, weighted=True, route_input=True),
    ExperimentShape("switch_v_2048_h32", 4, 2048, 2048, 64, 64, 1024),
    ExperimentShape("switch_o_2048_h32_weighted", 4, 2048, 64, 2048, 64, 1024, weighted=True, route_input=True),
    # Smaller consumer-GPU oriented model shapes.
    ExperimentShape("ff_up_768", 4, 2048, 768, 128, 8, 256),
    ExperimentShape("switch_o_768_weighted", 4, 2048, 64, 768, 24, 384, weighted=True, route_input=True),
    # Larger-model stress probes; 1024-2048 is the main decision range.
    ExperimentShape("ff_up_4096_stress", 2, 1024, 4096, 128, 8, 512),
    ExperimentShape("ff_down_4096_weighted_stress", 2, 1024, 128, 4096, 8, 512, weighted=True, route_input=True),
    ExperimentShape("ff_up_4096_h256_stress", 2, 1024, 4096, 256, 8, 512),
    ExperimentShape("ff_down_4096_h256_weighted_stress", 2, 1024, 256, 4096, 8, 512, weighted=True, route_input=True),
    ExperimentShape("ff_up_4096_h512_stress", 2, 1024, 4096, 512, 8, 512),
    ExperimentShape("ff_down_4096_h512_weighted_stress", 2, 1024, 512, 4096, 8, 512, weighted=True, route_input=True),
]


def prepare_selection(sel: torch.Tensor, weights: torch.Tensor | None, route_input: bool,
                      n_experts: int | None = None) -> CVMMSel:
    return cvmm_prepare_sel2(sel, weights, route_input=route_input, n_experts=n_experts)


def _make_inputs(s: ExperimentShape):
    device = "cuda"

    x_shape = (s.B, s.T, s.K, s.N) if s.route_input else (s.B, s.T, s.N)
    test_data = torch.randn(*x_shape, dtype=torch.bfloat16, device=device, requires_grad=True)
    w = torch.randn(s.N_E, s.N, s.E, dtype=torch.float32, device=device, requires_grad=True)
    sel = torch.randn(s.B, s.T, s.N_E, dtype=torch.bfloat16, device=device).topk(s.K, dim=-1).indices
    weights = None
    if s.weighted:
        weights = torch.randn(s.B, s.T, s.K, dtype=torch.float32, device=device, requires_grad=True)
    return test_data, w, sel, weights


def _make_cvmm_projection(s: ExperimentShape, impl=cvmm_module):
    x, w, sel, weights = _make_inputs(s)

    def forward():
        routes = impl.cvmm_prepare_sel2(sel, weights, route_input=s.route_input, n_experts=s.N_E)
        with torch.autocast("cuda", torch.bfloat16):
            return impl.cvmm(x, routes, w)

    params = [x, w] if weights is None else [x, w, weights]
    return params, forward


def projection_grad(s: ExperimentShape, x: torch.Tensor):
    """One independent gradient per output element, allocated outside timing."""
    shape = (s.B, s.T, s.E) if s.weighted else (s.B, s.T, s.K, s.E)
    return torch.randn(shape, device=x.device, dtype=x.dtype)


def benchmark_graph(s: ExperimentShape, n_iters: int, *, summed_loss: bool = False, impl=cvmm_module):
    """Measure a whole projection step, including selector preparation."""
    with torch.cuda.stream(torch.cuda.Stream()):
        params, forward = _make_cvmm_projection(s, impl)
        grad = None if summed_loss else projection_grad(s, params[0])

        def step():
            for p in params:
                p.grad = None
            y = forward()
            if summed_loss:
                y.sum().backward()
            else:
                y.backward(grad)

        return measure_graph_step(step, n_iters, params)


def measure_graph_step(step, n_iters: int, params=()):
    """Time a warmed training step on the caller's non-default CUDA stream."""
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    # Autotuning can leave warmup tensors in Python reference cycles.
    # Release those before measuring a live eager step or reserving a graph pool.
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    # CUDA graph capture uses a separate allocator pool. Drop eager gradients
    # before graph entry releases cached blocks, especially for large banks.
    for p in params:
        p.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        step()
    for _ in range(3):
        graph.replay()
    return statistics.median(_time_replays(graph, n_iters)), peak / 2**20


def _time_replays(graph, n_iters):
    torch.cuda.synchronize()
    # Synchronized wall time avoids PG199 event counters. Inputs and
    # upstream gradients stay on the device throughout the timed region.
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(n_iters):
            graph.replay()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000 / n_iters)
    return samples


def benchmark(s: ExperimentShape, n_iters: int):
    test_data, w, sel, weights = _make_inputs(s)
    grad = projection_grad(s, test_data)

    sel2 = prepare_selection(sel, weights, s.route_input, s.N_E)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        r = cvmm(test_data, sel2, w)
    r.backward(grad)
    torch.cuda.synchronize()

    tsum_sel = 0.0
    tsum_fw = 0.0
    tsum_bw = 0.0
    for _ in range(n_iters):
        test_data.grad = None
        w.grad = None
        if weights is not None:
            weights.grad = None

        start = time.perf_counter()
        sel2 = prepare_selection(sel, weights, s.route_input, s.N_E)
        torch.cuda.synchronize()
        t_sel = time.perf_counter()

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            r = cvmm(test_data, sel2, w)
        torch.cuda.synchronize()
        t_fw = time.perf_counter()

        r.backward(grad)
        torch.cuda.synchronize()
        t_bw = time.perf_counter()

        tsum_sel += t_sel - start
        tsum_fw += t_fw - t_sel
        tsum_bw += t_bw - t_fw

    return tsum_sel / n_iters, tsum_fw / n_iters, tsum_bw / n_iters


def run_one(index: int, n_iters: int):
    install_pg199_benchmark_workaround()
    if os.environ.get("CVMM_FORCE_LOWMEM_BACKWARD") == "1":
        cvmm_module.cvmm_use_lowmem_grouped_backward = True
        cvmm_module.cvmm_lowmem_min_top_k = 0
        if "CVMM_LOWMEM_CHUNK_SIZE" in os.environ:
            cvmm_module.cvmm_lowmem_chunk_size = int(os.environ["CVMM_LOWMEM_CHUNK_SIZE"])
    print("Selected GPU type:", torch.cuda.get_device_name(torch.cuda.current_device()))
    print("Upstream gradient: dense random")
    e = experiments[index]
    torch.manual_seed(123 + index)
    sel_time, fw_time, bw_time = benchmark(e, n_iters)
    print(
        f"Shape: {e.name} | B={e.B}, T={e.T}, N={e.N}, E={e.E}, K={e.K}, N_E={e.N_E}, "
        f"weighted={e.weighted}, route_input={e.route_input} | "
        f"sel: {sel_time * 1000:.6f}ms, fw: {fw_time * 1000:.6f}ms, bw: {bw_time * 1000:.6f}ms"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark MoE projections.")
    parser.add_argument("iters", nargs="?", type=int, default=20)
    parser.add_argument("--shape-index", type=int, choices=range(len(experiments)))
    parser.add_argument("--graph", action="store_true", help="Time CUDA graph replay with dense random gradients")
    parser.add_argument("--summed-loss", action="store_true", help="Debug only: broadcast a unit gradient during graph replay")
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("iters must be positive")
    if args.summed_loss and not args.graph:
        parser.error("--summed-loss is a debug option for --graph")
    if args.graph:
        install_pg199_benchmark_workaround()
        print("Selected GPU type:", torch.cuda.get_device_name())
        print("Upstream gradient:", "debug (summed loss)" if args.summed_loss else "dense random")
        for i, shape in enumerate(experiments):
            if args.shape_index is not None and args.shape_index != i:
                continue
            torch.manual_seed(123 + i)
            ms, mib = benchmark_graph(shape, args.iters, summed_loss=args.summed_loss)
            print(f"Shape: {shape.name} | graph: {ms:.6f}ms | peak allocated: {mib:.2f} MiB", flush=True)
            # Autotune failures can hold previous shapes' graph pools in
            # traceback cycles. Release them outside the measured region.
            gc.collect()
    elif args.shape_index is not None:
        run_one(args.shape_index, args.iters)
    else:
        for i in range(len(experiments)):
            subprocess.run([sys.executable, __file__, "--shape-index", str(i), str(args.iters)], check=True)
