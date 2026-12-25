import argparse
import os

import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from benchmark_moe_shapes import (
    _make_inputs, experiments, install_pg199_benchmark_workaround, prepare_selection, projection_grad,
)
from cvmm import cvmm


def make_inputs(index: int):
    shape = experiments[index]
    x, w, sel, weights = _make_inputs(shape)
    sel2 = prepare_selection(sel, weights, shape.route_input, shape.N_E)
    return shape, x, w, weights, sel2


def clear_grads(x: torch.Tensor, w: torch.Tensor, weights: torch.Tensor | None):
    x.grad = None
    w.grad = None
    if weights is not None:
        weights.grad = None


def main():
    parser = argparse.ArgumentParser(description="Profile one CVMM benchmark shape with CUDA profiler ranges.")
    parser.add_argument("--shape-index", type=int, required=True)
    parser.add_argument("--phase", choices=("forward", "backward", "both"), default="both")
    parser.add_argument("--warmups", type=int, default=2)
    args = parser.parse_args()

    install_pg199_benchmark_workaround()
    torch.manual_seed(123 + args.shape_index)
    shape, x, w, weights, sel2 = make_inputs(args.shape_index)
    grad = projection_grad(shape, x) if args.warmups or args.phase != "forward" else None
    print("Selected GPU type:", torch.cuda.get_device_name(torch.cuda.current_device()))
    print("Shape:", shape)

    for _ in range(args.warmups):
        clear_grads(x, w, weights)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            y = cvmm(x, sel2, w)
        y.backward(grad)
    torch.cuda.synchronize()

    clear_grads(x, w, weights)
    if args.phase == "forward":
        torch.cuda.cudart().cudaProfilerStart()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            y = cvmm(x, sel2, w)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    elif args.phase == "backward":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            y = cvmm(x, sel2, w)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        y.backward(grad)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    else:
        torch.cuda.cudart().cudaProfilerStart()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            y = cvmm(x, sel2, w)
        y.backward(grad)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
