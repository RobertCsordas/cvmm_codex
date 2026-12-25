"""Compare the original RobertCsordas/cvmm Triton kernels with this checkout in BF16."""

import argparse
from functools import partial
import gc
import importlib.util
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import torch

import cvmm
from benchmark_ffn_moe import _make_cvmm_ffn, benchmark_cvmm_graph, ffn_shapes
from benchmark_moe_shapes import (
    _make_cvmm_projection, benchmark_graph, experiments, install_pg199_benchmark_workaround,
)


# RobertCsordas/cvmm, triton2 branch.
UPSTREAM = "c79ed8c2aea65bca8b1539fe11b68d3beb45dd69"


class OriginalCVMM:
    def __init__(self, repo: Path, directory: Path):
        # Read the commit directly so local edits cannot affect the baseline.
        path = directory / "cvmm_triton.py"
        source = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{UPSTREAM}:cvmm_triton.py"]
        )
        # Upstream hardcodes the half type even under BF16 autocast.
        # Keep the kernels, FP32 accumulators and tuning space otherwise intact.
        source = source.replace(b"tl.float16", b"tl.bfloat16")
        path.write_bytes(source.replace(b"torch.float16", b"torch.bfloat16"))
        spec = importlib.util.spec_from_file_location("cvmm_upstream", path)
        self.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.module
        spec.loader.exec_module(self.module)
        self.cvmm = self.module.cvmm

    def cvmm_prepare_sel2(self, ids, weights=None, *, route_input=False, n_experts=None):
        if not route_input:
            return self.module.cvmm_prepare_sel2(ids, weights)
        # The original API uses a plain permutation for one input per
        # route. Reuse the up projection's permutation in a full FFN.
        if isinstance(ids, self.module.CVMMSel):
            return self.module.CVMMSel(ids.raw_sel, ids.sel, ids.out_index, None, weights)
        routes = self.module.cvmm_prepare_sel(ids, n_experts)
        routes.reduction_weight = weights
        return routes


def _relative_l2(reference, current):
    if reference.shape != current.shape or reference.dtype != current.dtype:
        raise ValueError(f"Expected {reference.shape} {reference.dtype}, got {current.shape} {current.dtype}")
    # Bound scratch space even for the multi-GiB expert gradients.
    chunk = 1 << 24
    error = norm = 0.0
    for a, b in zip(reference.flatten().split(chunk), current.flatten().split(chunk)):
        error = error + (a.float() - b.float()).norm().square()
        norm = norm + a.float().norm().square()
    result = (error / norm.clamp_min(1e-12)).sqrt().item()
    if not math.isfinite(result):
        raise ValueError("Non-finite output or gradient")
    return result


def retained_mib(impl, shape, seed, make_inputs):
    """Live training allocations added by the FFN, including its output."""
    torch.manual_seed(seed)
    params, forward = make_inputs(shape, impl)
    forward()
    torch.cuda.synchronize()
    gc.collect()
    start = torch.cuda.memory_allocated()
    y = forward()
    torch.cuda.synchronize()
    return (torch.cuda.memory_allocated() - start) / 2**20


def check_shape(original, shape, seed, *, ffn, summed_loss, make_inputs):
    def evaluate(impl):
        torch.manual_seed(seed)
        params, forward = make_inputs(shape, impl)
        y = forward()
        if y.dtype != torch.bfloat16:
            raise ValueError(f"Expected BF16 output, got {y.dtype}")
        if summed_loss:
            grads = torch.autograd.grad(y.sum(), params)
        else:
            grads = torch.autograd.grad(y, params, torch.randn_like(y))
        return (y.detach(), *grads)

    reference = evaluate(original)
    current = evaluate(cvmm)
    names = ["output", "dx", "dgate", "dup", "ddown"] if ffn else ["output", "dx", "dw"]
    if not ffn and shape.weighted:
        names.append("dgate")
    return {key: _relative_l2(a, b) for key, a, b in zip(names, reference, current, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Local clone of RobertCsordas/cvmm")
    parser.add_argument("--ffn", action="store_true", help="Time both projections, GELU and routing")
    parser.add_argument("--torch-router", action="store_true", help="Use the same PyTorch router for both FFNs")
    parser.add_argument("--recompute", action="store_true", help="Recompute the current FFN up projection in backward")
    parser.add_argument("--summed-loss", action="store_true", help="Debug only: broadcast a unit gradient")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Compare outputs and gradients instead of timing")
    mode.add_argument("--retained", action="store_true", help="Measure live FFN memory after forward")
    parser.add_argument("--shape-index", type=int, action="append", help="Zero-based index, repeatable")
    parser.add_argument("--iters", type=int, default=10, help="CUDA graph replays in each timed batch")
    parser.add_argument("--trials", type=int, default=2, help="Paired trials with alternating order")
    args = parser.parse_args()
    shapes = ffn_shapes if args.ffn else experiments
    if (args.torch_router or args.retained or args.recompute) and not args.ffn:
        parser.error("--torch-router, --retained and --recompute require --ffn")
    if args.ffn:
        bench = partial(benchmark_cvmm_graph, use_torch_router=args.torch_router, recompute=args.recompute)
        make_inputs = partial(_make_cvmm_ffn, use_torch_router=args.torch_router, recompute=args.recompute)
    else:
        bench, make_inputs = benchmark_graph, _make_cvmm_projection
    indices = args.shape_index or range(len(shapes))
    if any(i < 0 or i >= len(shapes) for i in indices):
        parser.error(f"shape indices must be between 0 and {len(shapes) - 1}")
    if min(args.iters, args.trials) < 1:
        parser.error("iters and trials must be positive")

    install_pg199_benchmark_workaround()
    print(torch.cuda.get_device_name(), "BF16", "debug (summed loss)" if args.summed_loss else "dense", UPSTREAM)
    if args.ffn:
        print("Router: PyTorch for original,", "PyTorch" if args.torch_router else "cvmm_topk", "for current")
        if args.recompute:
            print("Recomputing the current FFN up projection in backward")
    ratios = []
    with tempfile.TemporaryDirectory(prefix="cvmm_upstream_") as tmp:
        original = OriginalCVMM(args.repo, Path(tmp))
        for i in indices:
            shape = shapes[i]
            seed = (180 if args.ffn else 123) + i
            if args.retained:
                old = retained_mib(original, shape, seed, make_inputs)
                new = retained_mib(cvmm, shape, seed, make_inputs)
                print(f"{i} {shape.name} | retained MiB {old:.3f} -> {new:.3f}", flush=True)
                continue
            if args.check:
                errors = check_shape(original, shape, seed, ffn=args.ffn, summed_loss=args.summed_loss,
                                     make_inputs=make_inputs)
                fields = " ".join(f"{key}={value:.6%}" for key, value in errors.items())
                print(f"{i} {shape.name} | relative L2 | {fields}", flush=True)
                continue
            samples = {original: [], cvmm: []}
            for trial in range(args.trials):
                order = (original, cvmm) if (i + trial) % 2 == 0 else (cvmm, original)
                for impl in order:
                    torch.manual_seed(seed)
                    result = bench(shape, args.iters, summed_loss=args.summed_loss, impl=impl)
                    samples[impl].append(result)
                    gc.collect()
                    torch.cuda.empty_cache()
            old, old_mem = map(statistics.median, zip(*samples[original]))
            new, new_mem = map(statistics.median, zip(*samples[cvmm]))
            ratios.append(old / new)
            print(f"{i} {shape.name} | original {old:.6f} ms | current {new:.6f} ms | "
                  f"speedup {old / new:.4f}x | peak MiB {old_mem:.3f} -> {new_mem:.3f}", flush=True)
    if ratios:
        print(f"Geometric mean over {len(ratios)} shapes: {statistics.geometric_mean(ratios):.4f}x")


if __name__ == "__main__":
    main()
