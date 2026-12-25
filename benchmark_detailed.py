import torch
import os
from dataclasses import dataclass
import time
import subprocess
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from benchmark_moe_shapes import install_pg199_benchmark_workaround
from cvmm import cvmm_prepare_sel2, cvmm


@dataclass
class ExperimentShape:
    B: int
    T: int
    N: int
    E: int
    K: int
    N_E: int


experiments: list[ExperimentShape] = [
    ExperimentShape(512, 1024, 1024, 128, 16, 512),
    ExperimentShape(8, 16384, 1024, 128, 16, 512),
    ExperimentShape(8192, 1024, 64, 64, 4, 32)
]


def benchmark(s: ExperimentShape, N: int = 100):
        device = 'cuda'

        test_data = torch.randn(s.B, s.T, s.N, dtype=torch.bfloat16, device=device, requires_grad=True)
        w = torch.randn(s.N_E, s.N, s.E, dtype=torch.float32, device=device, requires_grad=True)
        sel = torch.randn(s.B, s.T, s.N_E, dtype=torch.bfloat16, device=device).topk(s.K, dim=-1).indices

        sel2 = cvmm_prepare_sel2(sel, n_experts=s.N_E)

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            r = cvmm(test_data, sel2, w)  # warmup

        grad = torch.randn_like(r)
        r.backward(grad)

        torch.cuda.synchronize()

        tsum_sel = 0
        tsum_fw = 0
        tsum_bw = 0
        for i in range(N):
            test_data.grad = None
            w.grad = None
            sel.grad = None

            start = time.perf_counter()
            sel2 = cvmm_prepare_sel2(sel, n_experts=s.N_E)

            torch.cuda.synchronize()
            t_sel = time.perf_counter()

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                r = cvmm(test_data, sel2, w)

            torch.cuda.synchronize()
            fw = time.perf_counter()

            r.backward(grad)
            torch.cuda.synchronize()
            bw = time.perf_counter()

            tsum_sel += t_sel - start
            tsum_fw += fw - t_sel
            tsum_bw += bw - fw

        return tsum_sel / N, tsum_fw / N, tsum_bw / N


def run_one(index: int):
    install_pg199_benchmark_workaround()
    print("Selected GPU type:", torch.cuda.get_device_name(torch.cuda.current_device()))
    print("Upstream gradient: dense random")
    torch.manual_seed(123 + index)
    e = experiments[index]
    sel_time, fw_time, bw_time = benchmark(e)
    print(f"Shape: B={e.B}, T={e.T}, N={e.N}, E={e.E}, K={e.K}, N_E={e.N_E} | sel: {sel_time*1000:.6f}ms, fw: {fw_time*1000:.6f}ms, bw: {bw_time*1000:.6f}ms")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--shape-index":
        run_one(int(sys.argv[2]))
    else:
        for i in range(len(experiments)):
            subprocess.run([sys.executable, __file__, "--shape-index", str(i)], check=True)
