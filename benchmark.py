import torch
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from benchmark_moe_shapes import install_pg199_benchmark_workaround
from cvmm import cvmm_prepare_sel2, cvmm

install_pg199_benchmark_workaround()

B, T, N = 512, 1024, 1024
E=128
K=16
N_E = 512
device = 'cuda'

test_data = torch.randn(B, T, N, dtype=torch.bfloat16, device=device, requires_grad=True)
w = torch.randn(N_E, N, E, dtype=torch.float32, device=device, requires_grad=True)
sel = torch.randn(B, T, N_E, dtype=torch.bfloat16, device=device).topk(K, dim=-1).indices

print(sel.min().item(), sel.max().item())
sel2 = cvmm_prepare_sel2(sel, n_experts=N_E)

with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
    r = cvmm(test_data, sel2, w)  # warmup
print(r.shape)

r.backward(torch.randn_like(r))
