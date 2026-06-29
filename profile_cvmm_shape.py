import argparse
import os

import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from benchmark_moe_shapes import experiments, prepare_selection
from cvmm import cvmm


def make_inputs(index: int):
    shape = experiments[index]
    device = "cuda"
    x_shape = (shape.B, shape.T, shape.K, shape.N) if shape.route_input else (shape.B, shape.T, shape.N)
    x = torch.randn(*x_shape, dtype=torch.bfloat16, device=device, requires_grad=True)
    w = torch.randn(shape.N_E, shape.N, shape.E, dtype=torch.float32, device=device, requires_grad=True)
    sel = torch.randn(shape.B, shape.T, shape.N_E, dtype=torch.bfloat16, device=device).topk(shape.K, dim=-1).indices
    weights = None
    if shape.weighted:
        weights = torch.randn(shape.B, shape.T, shape.K, dtype=torch.float32, device=device, requires_grad=True)
    sel2 = prepare_selection(sel, weights, shape.route_input)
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

    shape, x, w, weights, sel2 = make_inputs(args.shape_index)
    print("Selected GPU type:", torch.cuda.get_device_name(torch.cuda.current_device()))
    print("Shape:", shape)

    for _ in range(args.warmups):
        clear_grads(x, w, weights)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            y = cvmm(x, sel2, w)
        y.sum().backward()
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
        y.sum().backward()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    else:
        torch.cuda.cudart().cudaProfilerStart()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            y = cvmm(x, sel2, w)
        y.sum().backward()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
