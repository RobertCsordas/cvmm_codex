from dataclasses import dataclass
import argparse
import gc
import os
import time
from typing import Callable

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
import torch.nn.functional as F

import cvmm as cvmm_module


@dataclass(frozen=True)
class FFNShape:
    name: str
    B: int
    T: int
    D: int
    H: int
    K: int
    E: int


ffn_shapes = [
    FFNShape("ffn_1024", 8, 2048, 1024, 128, 8, 512),
    FFNShape("ffn_2048", 4, 2048, 2048, 128, 8, 512),
    FFNShape("ffn_768", 4, 2048, 768, 128, 8, 256),
    FFNShape("ffn_4096_stress", 2, 1024, 4096, 128, 8, 512),
    FFNShape("ffn_1024_h256", 8, 2048, 1024, 256, 8, 512),
    FFNShape("ffn_1024_h512", 8, 2048, 1024, 512, 8, 512),
    FFNShape("ffn_2048_h256", 4, 2048, 2048, 256, 8, 512),
    FFNShape("ffn_2048_h512", 4, 2048, 2048, 512, 8, 512),
    FFNShape("ffn_4096_h256_stress", 2, 1024, 4096, 256, 8, 512),
    FFNShape("ffn_4096_h512_stress", 2, 1024, 4096, 512, 8, 512),
]


@dataclass(frozen=True)
class BenchResult:
    fw_ms: float
    bw_ms: float

    @property
    def total_ms(self) -> float:
        return self.fw_ms + self.bw_ms


def _sync() -> None:
    torch.cuda.synchronize()


def _zero_grads(params) -> None:
    for p in params:
        if p is not None:
            p.grad = None


def _bench(n_iters: int, params, forward: Callable[[], torch.Tensor]) -> BenchResult:
    out = forward()
    grad = torch.randn_like(out)
    out.backward(grad)
    _sync()
    _zero_grads(params)

    fw_sum = 0.0
    bw_sum = 0.0
    for _ in range(n_iters):
        _zero_grads(params)
        t0 = time.perf_counter()
        out = forward()
        _sync()
        t1 = time.perf_counter()
        out.backward(grad)
        _sync()
        t2 = time.perf_counter()
        fw_sum += t1 - t0
        bw_sum += t2 - t1
    scale = 1000.0 / n_iters
    return BenchResult(fw_sum * scale, bw_sum * scale)


def torch_router(logits: torch.Tensor, k: int):
    weights, ids = torch.softmax(logits.float(), dim=-1).topk(k, dim=-1)
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20), ids


def _make_cvmm_ffn(s: FFNShape, impl=cvmm_module, *, use_torch_router=False, recompute=False):
    x = torch.randn(s.B, s.T, s.D, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def weight(*shape):
        # Keep logits and activations near unit scale as model width grows.
        # Unit-variance gate weights saturate the top-k softmax.
        w = torch.randn(*shape, device="cuda", dtype=torch.float32)
        return w.mul_(shape[-2] ** -0.5).requires_grad_()

    gate = weight(s.D, s.E)
    w_up = weight(s.E, s.D, s.H)
    w_down = weight(s.E, s.H, s.D)
    router = torch_router if use_torch_router else getattr(impl, "cvmm_topk", torch_router)

    def forward() -> torch.Tensor:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = x @ gate
            weights, sel = router(logits, s.K)
            if hasattr(impl, "cvmm_ffn"):
                if recompute:
                    return impl.cvmm_ffn(x, sel, weights, w_up, w_down, recompute=True)
                return impl.cvmm_ffn(x, sel, weights, w_up, w_down)
            sel_up = impl.cvmm_prepare_sel2(sel, n_experts=s.E)
            hidden = F.gelu(impl.cvmm(x, sel_up, w_up))
            sel_down = impl.cvmm_prepare_sel2(sel_up, weights, route_input=True)
            return impl.cvmm(hidden.view(s.B, s.T, s.K, s.H), sel_down, w_down)

    return [x, gate, w_up, w_down], forward


def benchmark_cvmm_ffn(s: FFNShape, n_iters: int, *, recompute=False) -> BenchResult:
    return _bench(n_iters, *_make_cvmm_ffn(s, recompute=recompute))


def benchmark_cvmm_graph(s: FFNShape, n_iters: int, *, summed_loss: bool = False, impl=cvmm_module,
                         use_torch_router=False, recompute=False):
    from benchmark_moe_shapes import measure_graph_step

    with torch.cuda.stream(torch.cuda.Stream()):
        params, forward = _make_cvmm_ffn(s, impl, use_torch_router=use_torch_router, recompute=recompute)
        grad = None if summed_loss else torch.randn_like(params[0])

        def step():
            _zero_grads(params)
            out = forward()
            if summed_loss:
                out.sum().backward()
            else:
                out.backward(grad)

        return measure_graph_step(step, n_iters, params)


def _init_tutel_once() -> None:
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        return
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29573")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("LOCAL_SIZE", "1")
    from tutel import system
    system.init_data_model_parallel(backend="nccl")


def benchmark_tutel_ffn(s: FFNShape, n_iters: int) -> BenchResult:
    _init_tutel_once()
    from tutel import moe as tutel_moe

    model = tutel_moe.moe_layer(
        gate_type={"type": "top", "k": s.K, "capacity_factor": 0.0, "fp32_gate": False},
        experts={
            "type": "ffn",
            "num_experts_per_device": s.E,
            "hidden_size_per_expert": s.H,
            "activation_fn": F.gelu,
            "has_fc1_bias": False,
            "has_fc2_bias": False,
        },
        model_dim=s.D,
        seeds=(1, 2, 3),
    ).cuda()
    x = torch.randn(s.B, s.T, s.D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    params = [x, *list(model.parameters())]

    def forward() -> torch.Tensor:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(x)

    return _bench(n_iters, params, forward)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark full MoE FFN stacks.")
    parser.add_argument("backend", choices=["cvmm", "tutel"])
    parser.add_argument("n_iters", nargs="?", type=int, default=5)
    parser.add_argument("--shape-index", type=int, choices=range(len(ffn_shapes)))
    parser.add_argument("--pg199-workaround", action="store_true")
    parser.add_argument("--graph", action="store_true", help="Time a whole CVMM FFN step with dense random gradients")
    parser.add_argument("--recompute", action="store_true", help="Recompute the grouped up projection in backward")
    parser.add_argument("--summed-loss", action="store_true", help="Debug only: broadcast a unit gradient during graph replay")
    args = parser.parse_args()

    if args.n_iters < 1:
        parser.error("n_iters must be positive")
    if args.summed_loss and not args.graph:
        parser.error("--summed-loss is a debug option for --graph")
    if (args.graph or args.recompute) and args.backend != "cvmm":
        parser.error("--graph and --recompute require the cvmm backend")
    if args.pg199_workaround or args.backend == "cvmm":
        from benchmark_moe_shapes import install_pg199_benchmark_workaround
        install_pg199_benchmark_workaround()
    print("Selected GPU type:", torch.cuda.get_device_name(torch.cuda.current_device()))
    print("Upstream gradient:", "debug (summed loss)" if args.summed_loss else "dense random")
    if args.recompute:
        print("Recomputing the grouped up projection in backward")
    shape_indices = range(len(ffn_shapes)) if args.shape_index is None else [args.shape_index]
    for idx in shape_indices:
        s = ffn_shapes[idx]
        torch.manual_seed(180 + idx)
        if args.graph:
            ms, mib = benchmark_cvmm_graph(s, args.n_iters, summed_loss=args.summed_loss, recompute=args.recompute)
            print(f"Shape: {s.name} | graph: {ms:.6f}ms | peak allocated: {mib:.2f} MiB")
            gc.collect()
            torch.cuda.empty_cache()
            continue
        if args.backend == "cvmm":
            result = benchmark_cvmm_ffn(s, args.n_iters, recompute=args.recompute)
        elif args.backend == "tutel":
            result = benchmark_tutel_ffn(s, args.n_iters)
        else:
            raise AssertionError(args.backend)
        print(
            f"Backend: {args.backend} | Shape: {s.name} | B={s.B}, T={s.T}, D={s.D}, H={s.H}, K={s.K}, E={s.E} | "
            f"fw: {result.fw_ms:.6f}ms, bw: {result.bw_ms:.6f}ms, total: {result.total_ms:.6f}ms"
        )


if __name__ == "__main__":
    main()
