from typing import Union, Optional
import math
import os
import torch
from dataclasses import dataclass
import triton
import triton.language as tl
from packaging import version

# Based on https://github.com/openai/triton/blob/main/python/tutorials/03-matrix-multiplication.py
# torch.compile() fixes by Julian Büchel <jub@zurich.ibm.com>, based on https://github.com/pytorch/pytorch/issues/115344

@dataclass
class CVMMSel:
    raw_sel: torch.Tensor
    sel: torch.Tensor
    sel_index: torch.Tensor
    out_index: Optional[torch.Tensor] = None
    reduction_weight: Optional[torch.Tensor] = None

    def clone(self) -> 'CVMMSel':
        return CVMMSel(self.raw_sel, self.sel, self.sel_index, self.out_index, self.reduction_weight)


def cvmm_prepare_sel(sel: torch.Tensor, n_experts: int) -> CVMMSel:
    if _can_count_routes(sel, n_experts):
        return _count_routes(sel, n_experts, None, route_input=True)
    fsel = sel.flatten().to(torch.int32)
    ssel, sel_index = fsel.sort()
    return CVMMSel(fsel.view_as(sel), ssel.view_as(sel), sel_index, None)


def get_dtype():
    if not torch.is_autocast_enabled():
        return torch.float32
    return torch.get_autocast_gpu_dtype()


def dtype_to_type_id(dtype: torch.dtype):
    if dtype == torch.float32:
        return 0
    elif dtype == torch.float16:
        return 1
    elif dtype == torch.bfloat16:
        return 2

    raise ValueError("Unknown dtype")


cvmm_triton_call = None
cvmm_triton_into_call = None
cvmm_triton_accumulate_call = None
cvmm_triton_reduction_call = None
cvmm_group_routes_call = None
cvmm_route_sum_call = None
cvmm_expert_offsets_call = None
cvmm_grouped_backward_call = None
cvmm_grouped_backward_lowmem_call = None
cvmm_grouped_backward_weighted_w_call = None
cvmm_weighted_route_bwd_x_call = None
cvmm_weighted_store_call = None
cvmm_weighted_reduce_call = None
cvmm_reduction_tuned_shapes = set()
cvmm_use_expert_schedule = os.environ.get("CVMM_DISABLE_EXPERT_SCHEDULE", "0").lower() not in ("1", "true", "yes", "on")
_ROUTE_BUFFER_BYTES = 512 << 20
cvmm_use_lowmem_grouped_backward = os.environ.get("CVMM_DISABLE_LOWMEM_GROUPED_BACKWARD", "0").lower() not in ("1", "true", "yes", "on")
cvmm_use_triton_expert_offsets = os.environ.get("CVMM_DISABLE_TRITON_EXPERT_OFFSETS", "0").lower() not in ("1", "true", "yes", "on")
cvmm_fast_single_expert_indexed_forward = os.environ.get("CVMM_FAST_SINGLE_EXPERT_INDEXED_FORWARD", "auto").lower()
cvmm_lowmem_min_top_k = int(os.environ.get("CVMM_LOWMEM_MIN_TOP_K", "32"))
cvmm_lowmem_chunk_size = int(os.environ.get("CVMM_LOWMEM_CHUNK_SIZE", "0"))
cvmm_force_gather_x_grad_w = os.environ.get("CVMM_GATHER_X_GRAD_W", "0").lower() in ("1", "true", "yes", "on")
cvmm_gather_x_grad_w_max_top_k = int(os.environ.get("CVMM_GATHER_X_GRAD_W_MAX_TOP_K", "8"))
cvmm_use_weighted_reduce = os.environ.get("CVMM_DISABLE_WEIGHTED_REDUCE", "0").lower() not in ("1", "true", "yes", "on")
# Opt-in: faster weighted forward for route-input FFN down projections, but it
# stores weighted route outputs in BF16 before summing, changing intermediate rounding.
cvmm_use_fast_weighted_store = os.environ.get("CVMM_ENABLE_FAST_WEIGHTED_STORE", "0").lower() in ("1", "true", "yes", "on")
cvmm_fast_weighted_store_max_top_k = int(os.environ.get("CVMM_FAST_WEIGHTED_STORE_MAX_TOP_K", "8"))
cvmm_use_route_sum = os.environ.get("CVMM_DISABLE_ROUTE_SUM", "0").lower() not in ("1", "true", "yes", "on")
cvmm_route_sum_max_input_dim = int(os.environ.get("CVMM_ROUTE_SUM_MAX_INPUT_DIM", "1024"))
cvmm_route_sum_max_top_k = int(os.environ.get("CVMM_ROUTE_SUM_MAX_TOP_K", "8"))



def _cvmm_expert_offsets(sorted_experts: torch.Tensor, n_experts: int) -> torch.Tensor:
    if cvmm_use_triton_expert_offsets and cvmm_expert_offsets_call is not None and sorted_experts.is_cuda:
        return cvmm_expert_offsets_call(sorted_experts, n_experts)

    unique_experts, counts = torch.unique_consecutive(sorted_experts, return_counts=True)
    if unique_experts.numel() == n_experts:
        return counts.cumsum(0)

    expert_counts = torch.zeros((n_experts,), device=sorted_experts.device, dtype=counts.dtype)
    expert_counts[unique_experts.long()] = counts
    return expert_counts.cumsum(0)

def _cvmm_lowmem_chunk_size(top_k: int) -> int:
    chunk_size = cvmm_lowmem_chunk_size
    if chunk_size <= 0:
        chunk_size = top_k
    return min(top_k, chunk_size)

def _cvmm_use_fast_single_expert_indexed_forward(device: torch.device) -> bool:
    setting = cvmm_fast_single_expert_indexed_forward
    if setting in ("0", "false", "no", "off", "disable", "disabled"):
        return False
    if setting in ("1", "true", "yes", "on", "enable", "enabled"):
        return True
    props = torch.cuda.get_device_properties(device)
    return props.major == 8 and props.minor == 0

def create_kernels():
    global cvmm_backward_kernel3, cvmm_triton_call, cvmm_triton_into_call, cvmm_triton_accumulate_call, cvmm_triton_reduction_call, cvmm_group_routes_call, cvmm_route_sum_call, cvmm_expert_offsets_call, cvmm_grouped_backward_call, cvmm_grouped_backward_lowmem_call, cvmm_grouped_backward_weighted_w_call, cvmm_weighted_route_bwd_x_call, cvmm_weighted_store_call, cvmm_weighted_reduce_call

    if cvmm_triton_call is not None:
        return

    @triton.autotune(
        configs=[
            triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
            triton.Config({'BLOCK_SIZE_M': 256, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 256, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=2),
            triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=2),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        ],
        key=['M', 'N', 'K', 'dtype_id', 'out_dtype_id', 'allow_tf32', 'FAST_SINGLE_EXPERT']
    )
    @triton.jit
    def cvmm_kernel(
        # Pointers to matrices
        a_ptr, b_ptr, c_ptr, index_ptr, sel_ptr, out_index_ptr,
        # Matrix dimensions
        M, N, K,
        # The stride variables represent how much to increase the ptr by when moving by 1
        # element in a particular dimension. E.g. `stride_am` is how much to increase `a_ptr`
        # by to get the element one row down (A has M rows).
        stride_am, stride_ak,
        stride_bo, stride_bk, stride_bn,
        stride_cm, stride_cn,
        stride_index, stride_sel, stride_out_index,
        out_index_is_none: tl.constexpr,
        dtype_id: tl.constexpr, out_dtype_id: tl.constexpr, allow_tf32: tl.constexpr,
        ACCUMULATE_OUTPUT: tl.constexpr, FAST_SINGLE_EXPERT: tl.constexpr,
        # Meta-parameters
        BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr
    ):
        """Kernel for computing the matmul C = A x B.
        A has shape (M, K), B has shape (K, N) and C has shape (M, N)
        """
        # -----------------------------------------------------------
        # Map program ids `pid` to the block of C it should compute.
        # This is done in a grouped ordering to promote L2 data reuse.
        # See above `L2 Cache Optimizations` section for details.
        pid = tl.program_id(axis=0)

        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_n = (pid % num_pid_in_group) // group_size_m

        pid_m = first_pid_m + (pid % group_size_m)

        sel_first = tl.load(sel_ptr + pid_m * BLOCK_SIZE_M * stride_sel)
        sel_last = tl.load(sel_ptr + (min((pid_m + 1) * BLOCK_SIZE_M, M) - 1) * stride_sel)
        if FAST_SINGLE_EXPERT:
            single_expert_block = sel_first == sel_last
        else:
            sel_all = tl.load(sel_ptr + stride_sel * ((pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M))

        for matrix_id in range(sel_first, sel_last + 1):
            # ----------------------------------------------------------
            # Create pointers for the first blocks of A and B.
            # We will advance this pointer as we move in the K direction
            # and accumulate
            # `a_ptrs` is a block of [BLOCK_SIZE_M, BLOCK_SIZE_K] pointers
            # `b_ptrs` is a block of [BLOCK_SIZE_K, BLOCK_SIZE_N] pointers
            # See above `Pointer Arithmetics` section for details
            offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
            offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

            remap_offs_am = tl.load(index_ptr + stride_index * offs_am)

            # Create offset pointers
            offs_k = tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + (remap_offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
            b_ptrs = b_ptr + matrix_id * stride_bo + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

            # -----------------------------------------------------------
            # Iterate to compute a block of the C matrix.
            # We accumulate into a `[BLOCK_SIZE_M, BLOCK_SIZE_N]` block
            # of fp32 values for higher accuracy.
            # `accumulator` will be converted back to fp16 after the loop.
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
                # Load the next block of A and B, generate a mask by checking the K dimension.
                # If it is out of bounds, set it to 0.
                a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
                b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_bn[None, :] < N), other=0.0)
                # We accumulate along the K dimension.

                # Triton was unhappy with passing dtypes as vars.
                if dtype_id == 1:
                    a = a.to(tl.float16)
                    b = b.to(tl.float16)
                elif dtype_id == 2:
                    a = a.to(tl.bfloat16)
                    b = b.to(tl.bfloat16)

                accumulator += tl.dot(a, b, allow_tf32=allow_tf32)

                # Advance the ptrs to the next K block.
                a_ptrs += BLOCK_SIZE_K * stride_ak
                b_ptrs += BLOCK_SIZE_K * stride_bk


            if out_dtype_id == 1:
                c = accumulator.to(tl.float16)
            elif out_dtype_id == 2:
                c = accumulator.to(tl.bfloat16)
            else:
                c = accumulator

            # -----------------------------------------------------------
            # Write back the block of the output matrix C with masks.
            offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

            if out_index_is_none:
                remap_offs_cm = remap_offs_am
            else:
                remap_offs_cm = tl.load(out_index_ptr + stride_out_index * offs_am)

            offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            c_ptrs = c_ptr + stride_cm * remap_offs_cm[:, None] + stride_cn * offs_cn[None, :]
            if FAST_SINGLE_EXPERT:
                if single_expert_block:
                    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
                else:
                    sel_all = tl.load(sel_ptr + stride_sel * (offs_cm % M))
                    c_mask = ((offs_cm[:, None] < M) & (sel_all[:, None] == matrix_id)) & (offs_cn[None, :] < N)
            else:
                c_mask = ((offs_cm[:, None] < M) & (sel_all[:, None] == matrix_id)) & (offs_cn[None, :] < N)
            if ACCUMULATE_OUTPUT:
                c_prev = tl.load(c_ptrs, mask=c_mask, other=0.0)
                tl.store(c_ptrs, c_prev + c, mask=c_mask)
            else:
                tl.store(c_ptrs, c, mask=c_mask)


    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}, num_stages=5, num_warps=2),
            triton.Config({"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}, num_stages=5, num_warps=2),
            triton.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        ],
        key=["M", "N", "K", "dtype_id", "out_dtype_id", "allow_tf32"],
    )
    @triton.jit
    def weighted_store_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        index_ptr,
        sel_ptr,
        weight_ptr,
        M,
        N: tl.constexpr,
        K: tl.constexpr,
        stride_am,
        stride_ak,
        stride_bo,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        stride_index,
        stride_sel,
        stride_weight,
        dtype_id: tl.constexpr,
        out_dtype_id: tl.constexpr,
        allow_tf32: tl.constexpr,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)

        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_n = (pid % num_pid_in_group) // group_size_m
        pid_m = first_pid_m + (pid % group_size_m)

        offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        remap_m = tl.load(index_ptr + stride_index * offs_m)
        sel_first = tl.load(sel_ptr + pid_m * BLOCK_SIZE_M * stride_sel)
        sel_last = tl.load(sel_ptr + (min((pid_m + 1) * BLOCK_SIZE_M, M) - 1) * stride_sel)
        sel_all = tl.load(sel_ptr + stride_sel * offs_m)
        route_weight = tl.load(weight_ptr + remap_m * stride_weight)

        for expert in range(sel_first, sel_last + 1):
            offs_k = tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + remap_m[:, None] * stride_am + offs_k[None, :] * stride_ak
            b_ptrs = b_ptr + expert * stride_bo + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
            acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for k_start in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
                k_mask = offs_k < K - k_start * BLOCK_SIZE_K
                a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0)
                if dtype_id == 1:
                    a = a.to(tl.float16)
                    b = b.to(tl.float16)
                elif dtype_id == 2:
                    a = a.to(tl.bfloat16)
                    b = b.to(tl.bfloat16)
                acc += tl.dot(a, b, allow_tf32=allow_tf32)
                a_ptrs += BLOCK_SIZE_K * stride_ak
                b_ptrs += BLOCK_SIZE_K * stride_bk

            if dtype_id == 1:
                route_vals = acc.to(tl.float16).to(tl.float32)
            elif dtype_id == 2:
                route_vals = acc.to(tl.bfloat16).to(tl.float32)
            else:
                route_vals = acc
            weighted = route_vals * route_weight[:, None].to(tl.float32)
            if out_dtype_id == 1:
                out_vals = weighted.to(tl.float16)
            elif out_dtype_id == 2:
                out_vals = weighted.to(tl.bfloat16)
            else:
                out_vals = weighted
            c_ptrs = c_ptr + remap_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
            mask = ((pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M))[:, None] < M) & (sel_all[:, None] == expert) & (offs_n[None, :] < N)
            tl.store(c_ptrs, out_vals, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
            triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
        ],
        key=['M', 'N', 'K', 'dtype_id', 'REDUCE_SIZE', 'allow_tf32']
    )
    @triton.jit
    def cvmm_reduction_kernel(
        a_ptr, b_ptr, c_ptr, index_ptr, sel_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bo, stride_bk, stride_bn,
        stride_cm, stride_cn,
        stride_index, stride_sel,
        dtype_id: tl.constexpr, allow_tf32: tl.constexpr, REDUCE_SIZE: tl.constexpr,
        BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr
    ):
        pid = tl.program_id(axis=0)

        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_n = (pid % num_pid_in_group) // group_size_m
        pid_m = first_pid_m + (pid % group_size_m)

        sel_first = tl.load(sel_ptr + pid_m * BLOCK_SIZE_M * stride_sel)
        sel_last = tl.load(sel_ptr + (min((pid_m + 1) * BLOCK_SIZE_M, M) - 1) * stride_sel)
        sel_all = tl.load(sel_ptr + stride_sel * ((pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M))

        for matrix_id in range(sel_first, sel_last + 1):
            offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
            offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            remap_offs_am = tl.load(index_ptr + stride_index * offs_am)

            offs_k = tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + (remap_offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
            b_ptrs = b_ptr + matrix_id * stride_bo + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
                a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
                b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_bn[None, :] < N), other=0.0)
                if dtype_id == 1:
                    a = a.to(tl.float16)
                    b = b.to(tl.float16)
                elif dtype_id == 2:
                    a = a.to(tl.bfloat16)
                    b = b.to(tl.bfloat16)
                accumulator += tl.dot(a, b, allow_tf32=allow_tf32)
                a_ptrs += BLOCK_SIZE_K * stride_ak
                b_ptrs += BLOCK_SIZE_K * stride_bk

            offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            remap_offs_cm = remap_offs_am // REDUCE_SIZE
            c_ptrs = c_ptr + stride_cm * remap_offs_cm[:, None] + stride_cn * offs_cn[None, :]
            c_mask = ((offs_cm[:, None] < M) & (sel_all[:, None] == matrix_id)) & (offs_cn[None, :] < N)
            tl.atomic_add(c_ptrs, accumulator, mask=c_mask)


    @triton.jit
    def cvmm_expert_offsets_kernel(
        sel_ptr, out_ptr,
        TOTAL_ROUTES: tl.constexpr, N_EXPERTS: tl.constexpr, stride_sel,
        MAX_STEPS: tl.constexpr, BLOCK_E: tl.constexpr
    ):
        pid = tl.program_id(0)
        experts = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        active = experts < N_EXPERTS
        lo = tl.zeros((BLOCK_E,), dtype=tl.int64)
        hi = tl.full((BLOCK_E,), TOTAL_ROUTES, dtype=tl.int64)

        for _ in range(0, MAX_STEPS):
            searching = active & (lo < hi)
            mid = (lo + hi) // 2
            vals = tl.load(sel_ptr + mid * stride_sel, mask=searching, other=N_EXPERTS)
            go_right = vals <= experts
            lo = tl.where(searching & go_right, mid + 1, lo)
            hi = tl.where(searching & ~go_right, mid, hi)

        tl.store(out_ptr + experts, lo, mask=active)


    @triton.jit
    def cvmm_group_routes_kernel(
        src_ptr, index_ptr, out_ptr,
        N_ROUTES: tl.constexpr, D: tl.constexpr, FAN_OUT: tl.constexpr,
        stride_src_m, stride_src_d, stride_index, stride_out_m, stride_out_d,
        BLOCK_ROUTES: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_m = pid_m * BLOCK_ROUTES + tl.arange(0, BLOCK_ROUTES)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        route_idx = tl.load(index_ptr + offs_m * stride_index, mask=offs_m < N_ROUTES, other=0)
        src_idx = route_idx // FAN_OUT
        vals = tl.load(
            src_ptr + src_idx[:, None] * stride_src_m + offs_d[None, :] * stride_src_d,
            mask=(offs_m[:, None] < N_ROUTES) & (offs_d[None, :] < D),
            other=0.0
        )
        tl.store(
            out_ptr + offs_m[:, None] * stride_out_m + offs_d[None, :] * stride_out_d,
            vals,
            mask=(offs_m[:, None] < N_ROUTES) & (offs_d[None, :] < D)
        )


    @triton.autotune(
        configs=[
            triton.Config({'BLOCK_TOKENS': 8, 'BLOCK_N': 128}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_TOKENS': 16, 'BLOCK_N': 64}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_TOKENS': 8, 'BLOCK_N': 256}, num_stages=4, num_warps=8),
            triton.Config({'BLOCK_TOKENS': 16, 'BLOCK_N': 128}, num_stages=4, num_warps=8),
        ],
        key=['TOKENS', 'N', 'TOP_K', 'out_dtype_id']
    )
    @triton.jit
    def cvmm_route_sum_kernel(
        src_ptr, out_ptr,
        TOKENS: tl.constexpr, N: tl.constexpr, TOP_K: tl.constexpr,
        stride_src_m, stride_src_n, stride_out_m, stride_out_n,
        out_dtype_id: tl.constexpr,
        BLOCK_TOKENS: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_t = pid_t * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_t[:, None] < TOKENS) & (offs_n[None, :] < N)
        acc = tl.zeros((BLOCK_TOKENS, BLOCK_N), dtype=tl.float32)
        for route in range(0, TOP_K):
            vals = tl.load(
                src_ptr + (offs_t[:, None] * TOP_K + route) * stride_src_m + offs_n[None, :] * stride_src_n,
                mask=mask,
                other=0.0,
            )
            acc += vals.to(tl.float32)
        if out_dtype_id == 1:
            out_vals = acc.to(tl.float16)
        elif out_dtype_id == 2:
            out_vals = acc.to(tl.bfloat16)
        else:
            out_vals = acc
        tl.store(
            out_ptr + offs_t[:, None] * stride_out_m + offs_n[None, :] * stride_out_n,
            out_vals,
            mask=mask,
        )


    @triton.autotune(
        configs=[
            triton.Config({'BLOCK_ROUTES': 128, 'BLOCK_N': 128, 'BLOCK_K': 64}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 128, 'BLOCK_N': 64, 'BLOCK_K': 64}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 64, 'BLOCK_N': 128, 'BLOCK_K': 64}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 128, 'BLOCK_N': 128, 'BLOCK_K': 32}, num_stages=4, num_warps=4),
        ],
        key=['M', 'N', 'K', 'dtype_id', 'out_dtype_id', 'allow_tf32']
    )
    @triton.jit
    def cvmm_grouped_bwd_x_kernel(
        grad_ptr, key_ptr, out_ptr, route_index_ptr, sel_ptr,
        M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, E: tl.constexpr,
        stride_gm, stride_gk,
        stride_ke, stride_kk, stride_kn,
        stride_om, stride_on,
        stride_route_index, stride_sel,
        dtype_id: tl.constexpr, out_dtype_id: tl.constexpr, allow_tf32: tl.constexpr,
        BLOCK_ROUTES: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_ROUTES + tl.arange(0, BLOCK_ROUTES)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N
        expert_ids = tl.load(sel_ptr + offs_m * stride_sel, mask=m_mask, other=E)
        first_expert = tl.min(expert_ids)
        last_expert = tl.minimum(tl.max(expert_ids), E - 1)

        for expert in range(first_expert, last_expert + 1):
            row_mask = expert_ids == expert
            acc = tl.zeros((BLOCK_ROUTES, BLOCK_N), dtype=tl.float32)
            offs_k = tl.arange(0, BLOCK_K)
            grad_ptrs = grad_ptr + offs_m[:, None] * stride_gm + offs_k[None, :] * stride_gk
            key_ptrs = key_ptr + expert * stride_ke + offs_k[:, None] * stride_kk + offs_n[None, :] * stride_kn
            for k_start in range(0, tl.cdiv(K, BLOCK_K)):
                k_mask = offs_k < K - k_start * BLOCK_K
                g = tl.load(grad_ptrs, mask=row_mask[:, None] & k_mask[None, :], other=0.0)
                w = tl.load(key_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                if dtype_id == 1:
                    g = g.to(tl.float16)
                    w = w.to(tl.float16)
                elif dtype_id == 2:
                    g = g.to(tl.bfloat16)
                    w = w.to(tl.bfloat16)
                acc += tl.dot(g, w, allow_tf32=allow_tf32)
                grad_ptrs += BLOCK_K * stride_gk
                key_ptrs += BLOCK_K * stride_kk

            if out_dtype_id == 1:
                out_vals = acc.to(tl.float16)
            elif out_dtype_id == 2:
                out_vals = acc.to(tl.bfloat16)
            else:
                out_vals = acc
            route_idx = tl.load(route_index_ptr + offs_m * stride_route_index, mask=m_mask, other=0)
            out_ptrs = out_ptr + route_idx[:, None] * stride_om + offs_n[None, :] * stride_on
            tl.store(out_ptrs, out_vals, mask=row_mask[:, None] & n_mask[None, :])


    @triton.autotune(
        configs=[
            triton.Config({'BLOCK_ROUTES': 32, 'BLOCK_M': 128, 'BLOCK_N': 128}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 32, 'BLOCK_M': 128, 'BLOCK_N': 64}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 32, 'BLOCK_M': 64, 'BLOCK_N': 128}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 64, 'BLOCK_M': 64, 'BLOCK_N': 64}, num_stages=4, num_warps=4),
        ],
        key=['M', 'N', 'TOTAL_ROUTES', 'dtype_id', 'allow_tf32']
    )
    @triton.jit
    def cvmm_grouped_bwd_w_kernel(
        x_ptr, grad_ptr, out_ptr, offsets_ptr,
        M: tl.constexpr, N: tl.constexpr, TOTAL_ROUTES: tl.constexpr,
        stride_xr, stride_xm,
        stride_gr, stride_gn,
        stride_oe, stride_om, stride_on,
        dtype_id: tl.constexpr, allow_tf32: tl.constexpr,
        BLOCK_ROUTES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        expert = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        zero = tl.full((), 0, dtype=tl.int64)
        start = tl.load(offsets_ptr + expert - 1) if expert > 0 else zero
        end = tl.load(offsets_ptr + expert)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        route_start = start
        while route_start < end:
            offs_r = route_start + tl.arange(0, BLOCK_ROUTES)
            route_mask = offs_r < end
            x = tl.load(
                x_ptr + offs_r[None, :] * stride_xr + offs_m[:, None] * stride_xm,
                mask=route_mask[None, :] & (offs_m[:, None] < M),
                other=0.0
            )
            g = tl.load(
                grad_ptr + offs_r[:, None] * stride_gr + offs_n[None, :] * stride_gn,
                mask=route_mask[:, None] & (offs_n[None, :] < N),
                other=0.0
            )
            if dtype_id == 1:
                x = x.to(tl.float16)
                g = g.to(tl.float16)
            elif dtype_id == 2:
                x = x.to(tl.bfloat16)
                g = g.to(tl.bfloat16)
            acc += tl.dot(x, g, allow_tf32=allow_tf32)
            route_start += BLOCK_ROUTES

        out_ptrs = out_ptr + expert * stride_oe + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


    @triton.autotune(
        configs=[
            triton.Config({'BLOCK_ROUTES': 32, 'BLOCK_M': 128, 'BLOCK_N': 128}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 32, 'BLOCK_M': 128, 'BLOCK_N': 64}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 32, 'BLOCK_M': 64, 'BLOCK_N': 128}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 64, 'BLOCK_M': 64, 'BLOCK_N': 64}, num_stages=4, num_warps=4),
        ],
        key=['M', 'N', 'TOTAL_ROUTES', 'TOP_K', 'dtype_id', 'allow_tf32']
    )
    @triton.jit
    def cvmm_grouped_bwd_w_gather_x_kernel(
        x_ptr, grad_ptr, out_ptr, offsets_ptr, route_index_ptr,
        M: tl.constexpr, N: tl.constexpr, TOTAL_ROUTES: tl.constexpr, TOP_K: tl.constexpr,
        stride_xt, stride_xm,
        stride_gr, stride_gn,
        stride_oe, stride_om, stride_on,
        stride_route_index,
        dtype_id: tl.constexpr, allow_tf32: tl.constexpr,
        BLOCK_ROUTES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        expert = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        zero = tl.full((), 0, dtype=tl.int64)
        start = tl.load(offsets_ptr + expert - 1) if expert > 0 else zero
        end = tl.load(offsets_ptr + expert)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        route_start = start
        while route_start < end:
            offs_r = route_start + tl.arange(0, BLOCK_ROUTES)
            route_mask = offs_r < end
            route_ids = tl.load(route_index_ptr + offs_r * stride_route_index, mask=route_mask, other=0)
            token_ids = route_ids // TOP_K
            x = tl.load(
                x_ptr + token_ids[None, :] * stride_xt + offs_m[:, None] * stride_xm,
                mask=route_mask[None, :] & (offs_m[:, None] < M),
                other=0.0
            )
            g = tl.load(
                grad_ptr + offs_r[:, None] * stride_gr + offs_n[None, :] * stride_gn,
                mask=route_mask[:, None] & (offs_n[None, :] < N),
                other=0.0
            )
            if dtype_id == 1:
                x = x.to(tl.float16)
                g = g.to(tl.float16)
            elif dtype_id == 2:
                x = x.to(tl.bfloat16)
                g = g.to(tl.bfloat16)
            acc += tl.dot(x, g, allow_tf32=allow_tf32)
            route_start += BLOCK_ROUTES

        out_ptrs = out_ptr + expert * stride_oe + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


    @triton.autotune(
        configs=[
            triton.Config({'BLOCK_ROUTES': 128, 'BLOCK_M': 128, 'BLOCK_N': 64}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 32, 'BLOCK_M': 128, 'BLOCK_N': 128}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 32, 'BLOCK_M': 128, 'BLOCK_N': 64}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 32, 'BLOCK_M': 64, 'BLOCK_N': 128}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_ROUTES': 64, 'BLOCK_M': 64, 'BLOCK_N': 64}, num_stages=4, num_warps=4),
        ],
        key=['M', 'N', 'TOTAL_ROUTES', 'REDUCE_SIZE', 'dtype_id', 'allow_tf32']
    )
    @triton.jit
    def cvmm_grouped_bwd_w_weighted_kernel(
        x_ptr, grad_ptr, out_ptr, offsets_ptr, x_index_ptr, route_index_ptr, weight_ptr,
        M: tl.constexpr, N: tl.constexpr, TOTAL_ROUTES: tl.constexpr, REDUCE_SIZE: tl.constexpr,
        stride_xt, stride_xm,
        stride_gt, stride_gn,
        stride_oe, stride_om, stride_on,
        stride_x_index, stride_route_index, stride_weight,
        dtype_id: tl.constexpr, allow_tf32: tl.constexpr,
        BLOCK_ROUTES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        expert = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        zero = tl.full((), 0, dtype=tl.int64)
        start = tl.load(offsets_ptr + expert - 1) if expert > 0 else zero
        end = tl.load(offsets_ptr + expert)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        route_start = start
        while route_start < end:
            offs_r = route_start + tl.arange(0, BLOCK_ROUTES)
            route_mask = offs_r < end
            x_ids = tl.load(x_index_ptr + offs_r * stride_x_index, mask=route_mask, other=0)
            route_ids = tl.load(route_index_ptr + offs_r * stride_route_index, mask=route_mask, other=0)
            grad_ids = route_ids // REDUCE_SIZE
            x = tl.load(
                x_ptr + x_ids[None, :] * stride_xt + offs_m[:, None] * stride_xm,
                mask=route_mask[None, :] & (offs_m[:, None] < M),
                other=0.0
            )
            g = tl.load(
                grad_ptr + grad_ids[:, None] * stride_gt + offs_n[None, :] * stride_gn,
                mask=route_mask[:, None] & (offs_n[None, :] < N),
                other=0.0
            )
            weights = tl.load(weight_ptr + route_ids * stride_weight, mask=route_mask, other=0.0)
            if dtype_id == 1:
                x = x.to(tl.float16)
                g = g.to(tl.float16)
                weights = weights.to(tl.float16)
            elif dtype_id == 2:
                x = x.to(tl.bfloat16)
                g = g.to(tl.bfloat16)
                weights = weights.to(tl.bfloat16)
            g *= weights[:, None]
            acc += tl.dot(x, g, allow_tf32=allow_tf32)
            route_start += BLOCK_ROUTES

        out_ptrs = out_ptr + expert * stride_oe + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


    def _prune_backward_configs(configs, named_args, **kwargs):
        k = named_args["K"]
        valid = []
        for config in configs:
            block_size_k = config.kwargs["BLOCK_SIZE_K"]
            k_blocks = config.kwargs["K_BLOCKS"]
            grid_y = (k + block_size_k * k_blocks - 1) // (block_size_k * k_blocks)
            if grid_y <= 65535:
                valid.append(config)
        return valid or [max(configs, key=lambda config: config.kwargs["K_BLOCKS"])]

    @triton.autotune(
        configs=[
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 512}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 256}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 128}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 64}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 32}, num_stages=4, num_warps=4),

            triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 512}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 128}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 64}, num_stages=4, num_warps=4),

            triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 512}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 512}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 128}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 128}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 64}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'K_BLOCKS': 64}, num_stages=4, num_warps=4),
        ],
        key=['M', 'N', 'K', 'out_dtype_id', 'allow_tf32', 'dtype_id', 'HAS_WEIGHT', 'REDUCE_SIZE'],
        prune_configs_by={"early_config_prune": _prune_backward_configs},
        reset_to_zero=['c_ptr']
    )
    @triton.jit
    def cvmm_backward_kernel3(
        # Pointers to matrices
        a_ptr, b_ptr, c_ptr, index_ptr, sel_ptr, out_index_ptr, weight_ptr,
        # Matrix dimensions
        M, N, K,
        # The stride variables represent how much to increase the ptr by when moving by 1
        # element in a particular dimension. E.g. `stride_am` is how much to increase `a_ptr`
        # by to get the element one row down (A has M rows).
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_co, stride_cm, stride_cn,
        stride_index, stride_sel, stride_out_index, stride_weight,
        out_index_is_none: tl.constexpr,
        out_dtype_id: tl.constexpr, allow_tf32: tl.constexpr, dtype_id: tl.constexpr,
        HAS_WEIGHT: tl.constexpr, REDUCE_SIZE: tl.constexpr,
        # Meta-parameters
        BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr, K_BLOCKS: tl.constexpr
    ):
        """Kernel for computing the matmul C = A x B.
        A has shape (M, K), B has shape (K, N) and C has shape (M, N)
        """
        # -----------------------------------------------------------
        # Map program ids `pid` to the block of C it should compute.
        # This is done in a grouped ordering to promote L2 data reuse.
        # See above `L2 Cache Optimizations` section for details.
        pid = tl.program_id(axis=0)
        k_block_id = tl.program_id(axis=1)

        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        # ----------------------------------------------------------
        # Create pointers for the first blocks of A and B.
        # We will advance this pointer as we move in the K direction
        # and accumulate
        # `a_ptrs` is a block of [BLOCK_SIZE_M, BLOCK_SIZE_K] pointers
        # `b_ptrs` is a block of [BLOCK_SIZE_K, BLOCK_SIZE_N] pointers
        # See above `Pointer Arithmetics` section for details
        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N

        # -----------------------------------------------------------
        # Iterate to compute a block of the C matrix.
        # We accumulate into a `[BLOCK_SIZE_M, BLOCK_SIZE_N]` block
        # of fp32 values for higher accuracy.
        # `accumulator` will be converted back to fp16 after the loop.

        a_ptrs_this = a_ptr + offs_am[:, None] * stride_am
        b_ptrs_this = b_ptr + offs_bn[None, :] * stride_bn

        # Kactual = end_i - start_i
        # Nblocks = (Kactual + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K

        # WORK_PER_WORKER = (Nblocks + K_BLOCKS - 1) // K_BLOCKS
        # WORK_PER_WORKER = WORK_PER_WORKER if WORK_PER_WORKER > MIN_WORK_SIZE else MIN_WORK_SIZE


        # # Kloop_start = (Kactual + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K

        # first_block_k = k_block_id * WORK_PER_WORKER
        # last_block_k = min((k_block_id+1) * WORK_PER_WORKER, Nblocks)

        block_start_index = k_block_id * BLOCK_SIZE_K * K_BLOCKS
        block_end_index = min(block_start_index + BLOCK_SIZE_K * K_BLOCKS, K) - 1

        first_mat = tl.load(sel_ptr + stride_sel * block_start_index)
        last_mat = tl.load(sel_ptr + stride_sel * block_end_index)


        for matrix_index in range(first_mat, last_mat + 1):
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

            start_i = block_start_index
            end_i = block_end_index + 1
            while start_i < end_i:
                middle = (start_i + end_i) // 2
                middle_matrix = tl.load(sel_ptr + middle * stride_sel)
                if middle_matrix < matrix_index:
                    start_i = middle + 1
                else:
                    end_i = middle


            # # Continue binary search: find the first matrix that is > matrix_index
            start_i2 = start_i
            end_i = block_end_index + 1
            while start_i2 < end_i:
                middle = (start_i2 + end_i) // 2
                middle_matrix = tl.load(sel_ptr + middle * stride_sel)
                if middle_matrix <= matrix_index:
                    start_i2 = middle + 1
                else:
                    end_i = middle

            end_i = start_i2

            count = end_i - start_i

            block_mem_indices_f_base = start_i  + tl.arange(0, BLOCK_SIZE_K)

            if count > 0:
                for k in range((count + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K):
                    # block_mem_indices = (k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)) % K
                    block_mem_indices_f = block_mem_indices_f_base + k * BLOCK_SIZE_K
                    block_mem_indices = block_mem_indices_f % K
                    a_index = tl.load(index_ptr + stride_index * block_mem_indices)
                    if out_index_is_none:
                        route_index = a_index
                    else:
                        route_index = tl.load(out_index_ptr + stride_out_index * block_mem_indices)
                    if HAS_WEIGHT:
                        b_index = route_index // REDUCE_SIZE
                    else:
                        b_index = route_index
                    sel_ok = block_mem_indices_f < end_i

                    a_ptrs = a_ptrs_this + a_index[None, :] * stride_ak
                    b_ptrs = b_ptrs_this + b_index[:, None] * stride_bk

                    # Load the next block of A and B, generate a mask by checking the K dimension.
                    # If it is out of bounds, set it to 0.
                    a = tl.load(a_ptrs, mask=sel_ok[None, :], other=0.0)
                    b = tl.load(b_ptrs, mask=sel_ok[:, None], other=0.0)

                    if dtype_id == 1:
                        a = a.to(tl.float16)
                        b = b.to(tl.float16)
                    elif dtype_id == 2:
                        a = a.to(tl.bfloat16)
                        b = b.to(tl.bfloat16)

                    if HAS_WEIGHT:
                        weights = tl.load(weight_ptr + route_index * stride_weight, mask=sel_ok, other=0.0)
                        if dtype_id == 1:
                            weights = weights.to(tl.float16)
                        elif dtype_id == 2:
                            weights = weights.to(tl.bfloat16)
                        b *= weights[:, None]

                    # We accumulate along the K dimension.
                    accumulator += tl.dot(a, b, allow_tf32=allow_tf32)

                if out_dtype_id == 1:
                    c = accumulator.to(tl.float16)
                elif out_dtype_id == 2:
                    c = accumulator.to(tl.bfloat16)
                else:
                    c = accumulator

                # -----------------------------------------------------------
                # Write back the block of the output matrix C with masks.
                offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
                offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
                c_ptrs = c_ptr + stride_co * matrix_index + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
                c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
                # tl.store(c_ptrs, c, mask=c_mask)
                tl.atomic_add(c_ptrs, c, mask=c_mask)


    if version.parse(torch.__version__) >= version.parse("2.2.0"):
        torch.library.define("mylib::cvmm_triton", "(Tensor x, Tensor sel_index, Tensor sel, Tensor keys, ScalarType out_dtype, Tensor out_index, ScalarType op_dtype) -> Tensor")
        lib_decorator = torch.library.impl("mylib::cvmm_triton", "default")
    else:
        lib_decorator = lambda x: x

    @lib_decorator
    def cvmm_triton(
        x: torch.Tensor,
        sel_index: torch.Tensor,
        sel: torch.Tensor,
        keys: torch.Tensor,
        out_dtype: torch.dtype,
        out_index: torch.Tensor,
        op_dtype: torch.dtype
    ):
        x = x.flatten(end_dim=-2)
        assert x.shape[-1] == keys.shape[1]

        sel_shape = sel.shape
        sel = sel.flatten()

        M = sel.shape[0]
        O, K, N = keys.shape
        # Allocates output.
        out = torch.empty((M, N), device=x.device, dtype=out_dtype)
        # out = torch.zeros((M, N), device=x.device, dtype=out_dtype)
        # 1D launch kernel where each block gets its own program.

        # expected_m_per_matrix = int(math.ceil(M / O * 1.5))
        # expected_m_per_matrix = M

        grid = lambda META: (
            triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
        )

        out_index_is_none = out_index.ndim == 0

        fast_single_expert = (out_index_is_none and N <= 1024) or (
            not out_index_is_none and N <= 1024 and _cvmm_use_fast_single_expert_indexed_forward(x.device)
        )

        cvmm_kernel[grid](
            x, keys, out, sel_index, sel, out_index,
            M, N, K,
            x.stride(0), x.stride(1),
            keys.stride(0), keys.stride(1), keys.stride(2),
            out.stride(0), out.stride(1),
            sel_index.stride(0), sel.stride(0), 0 if out_index_is_none else out_index.stride(0),
            out_index_is_none=out_index_is_none,
            dtype_id=dtype_to_type_id(op_dtype),
            out_dtype_id=dtype_to_type_id(out.dtype),
            allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
            ACCUMULATE_OUTPUT=False,
            FAST_SINGLE_EXPERT=fast_single_expert,
        )

        return out.view(*sel_shape, N)


    def cvmm_triton_into(
        x: torch.Tensor,
        sel_index: torch.Tensor,
        sel: torch.Tensor,
        keys: torch.Tensor,
        out: torch.Tensor,
        out_index: torch.Tensor,
        op_dtype: torch.dtype
    ):
        x = x.flatten(end_dim=-2)
        assert x.shape[-1] == keys.shape[1]
        sel = sel.flatten()
        M = sel.shape[0]
        O, K, N = keys.shape
        assert out.shape == (M, N)

        grid = lambda META: (
            triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
        )

        out_index_is_none = out_index.ndim == 0

        fast_single_expert = (out_index_is_none and N <= 1024) or (
            not out_index_is_none and N <= 1024 and _cvmm_use_fast_single_expert_indexed_forward(x.device)
        )

        cvmm_kernel[grid](
            x, keys, out, sel_index, sel, out_index,
            M, N, K,
            x.stride(0), x.stride(1),
            keys.stride(0), keys.stride(1), keys.stride(2),
            out.stride(0), out.stride(1),
            sel_index.stride(0), sel.stride(0), 0 if out_index_is_none else out_index.stride(0),
            out_index_is_none=out_index_is_none,
            dtype_id=dtype_to_type_id(op_dtype),
            out_dtype_id=dtype_to_type_id(out.dtype),
            allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
            ACCUMULATE_OUTPUT=False,
            FAST_SINGLE_EXPERT=fast_single_expert,
        )


    def cvmm_triton_accumulate(
        x: torch.Tensor,
        sel_index: torch.Tensor,
        sel: torch.Tensor,
        keys: torch.Tensor,
        out: torch.Tensor,
        op_dtype: torch.dtype,
        accumulate: bool
    ):
        x = x.flatten(end_dim=-2)
        assert x.shape[-1] == keys.shape[1]

        sel = sel.flatten()
        M = sel.shape[0]
        O, K, N = keys.shape
        assert out.shape == (M, N)

        out_index = sel_index.new_empty(())
        grid = lambda META: (
            triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
        )

        cvmm_kernel[grid](
            x, keys, out, sel_index, sel, out_index,
            M, N, K,
            x.stride(0), x.stride(1),
            keys.stride(0), keys.stride(1), keys.stride(2),
            out.stride(0), out.stride(1),
            sel_index.stride(0), sel.stride(0), 0,
            out_index_is_none=True,
            dtype_id=dtype_to_type_id(op_dtype),
            out_dtype_id=dtype_to_type_id(out.dtype),
            allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
            ACCUMULATE_OUTPUT=accumulate,
            FAST_SINGLE_EXPERT=False,
        )


    def cvmm_triton_reduction(
        x: torch.Tensor,
        sel_index: torch.Tensor,
        sel: torch.Tensor,
        keys: torch.Tensor,
        op_dtype: torch.dtype,
        out_dtype: torch.dtype,
        reduce_size: int
    ):
        x = x.flatten(end_dim=-2)
        assert x.shape[-1] == keys.shape[1]

        sel_shape = sel.shape
        sel = sel.flatten()

        M = sel.shape[0]
        O, K, N = keys.shape
        assert M % reduce_size == 0

        out = torch.zeros((M // reduce_size, N), device=x.device, dtype=out_dtype)
        grid = lambda META: (
            triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
        )

        dtype_id = dtype_to_type_id(op_dtype)
        tune_key = (x.device.index, M, N, K, dtype_id, reduce_size)
        if tune_key not in cvmm_reduction_tuned_shapes:
            scratch = torch.empty_like(out)
            cvmm_reduction_kernel[grid](
                x, keys, scratch, sel_index, sel,
                M, N, K,
                x.stride(0), x.stride(1),
                keys.stride(0), keys.stride(1), keys.stride(2),
                scratch.stride(0), scratch.stride(1),
                sel_index.stride(0), sel.stride(0),
                dtype_id=dtype_id,
                allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
                REDUCE_SIZE=reduce_size,
            )
            cvmm_reduction_tuned_shapes.add(tune_key)

        cvmm_reduction_kernel[grid](
            x, keys, out, sel_index, sel,
            M, N, K,
            x.stride(0), x.stride(1),
            keys.stride(0), keys.stride(1), keys.stride(2),
            out.stride(0), out.stride(1),
            sel_index.stride(0), sel.stride(0),
            dtype_id=dtype_id,
            allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
            REDUCE_SIZE=reduce_size,
        )

        return out.view(*sel_shape[:-1], N)


    @triton.autotune(
        configs=[
            triton.Config({'BLOCK_TOKENS': 8, 'BLOCK_N': 128}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_TOKENS': 16, 'BLOCK_N': 64}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_TOKENS': 8, 'BLOCK_N': 256}, num_stages=4, num_warps=8),
            triton.Config({'BLOCK_TOKENS': 16, 'BLOCK_N': 128}, num_stages=4, num_warps=8),
            triton.Config({'BLOCK_TOKENS': 32, 'BLOCK_N': 64}, num_stages=4, num_warps=8),
        ],
        key=['TOKENS', 'N', 'REDUCE_SIZE', 'out_dtype_id']
    )
    @triton.jit
    def cvmm_weighted_reduce_kernel(
        src_ptr, weight_ptr, out_ptr,
        TOKENS: tl.constexpr, N: tl.constexpr, REDUCE_SIZE: tl.constexpr,
        stride_src_m, stride_src_n, stride_weight_t, stride_weight_r, stride_out_m, stride_out_n,
        out_dtype_id: tl.constexpr,
        BLOCK_TOKENS: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_t = pid_t * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_t[:, None] < TOKENS) & (offs_n[None, :] < N)
        acc = tl.zeros((BLOCK_TOKENS, BLOCK_N), dtype=tl.float32)
        for route in range(0, REDUCE_SIZE):
            vals = tl.load(
                src_ptr + (offs_t[:, None] * REDUCE_SIZE + route) * stride_src_m + offs_n[None, :] * stride_src_n,
                mask=mask,
                other=0.0,
            )
            weights = tl.load(
                weight_ptr + offs_t * stride_weight_t + route * stride_weight_r,
                mask=offs_t < TOKENS,
                other=0.0,
            )
            acc += vals.to(tl.float32) * weights[:, None].to(tl.float32)
        if out_dtype_id == 1:
            out_vals = acc.to(tl.float16)
        elif out_dtype_id == 2:
            out_vals = acc.to(tl.bfloat16)
        else:
            out_vals = acc
        tl.store(
            out_ptr + offs_t[:, None] * stride_out_m + offs_n[None, :] * stride_out_n,
            out_vals,
            mask=mask,
        )


    def cvmm_weighted_store_reduce(
        x: torch.Tensor,
        sel_index: torch.Tensor,
        sel: torch.Tensor,
        keys: torch.Tensor,
        weights: torch.Tensor,
        op_dtype: torch.dtype,
        out_dtype: torch.dtype,
    ):
        x = x.flatten(end_dim=-2)
        sel_shape = sel.shape
        sel = sel.flatten()
        sel_index = sel_index.flatten()
        weights_flat = weights.flatten()
        M = sel.shape[0]
        O, K, N = keys.shape
        scratch = torch.empty((M, N), device=x.device, dtype=out_dtype)
        grid = lambda META: (
            triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
        )
        weighted_store_kernel[grid](
            x, keys, scratch, sel_index, sel, weights_flat,
            M, N, K,
            x.stride(0), x.stride(1),
            keys.stride(0), keys.stride(1), keys.stride(2),
            scratch.stride(0), scratch.stride(1),
            sel_index.stride(0), sel.stride(0), weights_flat.stride(0),
            dtype_id=dtype_to_type_id(op_dtype),
            out_dtype_id=dtype_to_type_id(out_dtype),
            allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
        )
        return cvmm_route_sum(scratch, weights.shape[-1]).view(*sel_shape[:-1], N)


    def cvmm_weighted_reduce(src: torch.Tensor, weights: torch.Tensor):
        reduce_size = weights.shape[-1]
        n = src.shape[-1]
        tokens = weights.numel() // reduce_size
        src_flat = src.reshape(tokens * reduce_size, n)
        weight_flat = weights.reshape(tokens, reduce_size)
        out = torch.empty((*weights.shape[:-1], n), device=src.device, dtype=src.dtype)
        out_flat = out.reshape(tokens, n)
        grid = lambda META: (
            triton.cdiv(tokens, META['BLOCK_TOKENS']),
            triton.cdiv(n, META['BLOCK_N']),
        )
        cvmm_weighted_reduce_kernel[grid](
            src_flat, weight_flat, out_flat,
            TOKENS=tokens, N=n, REDUCE_SIZE=reduce_size,
            stride_src_m=src_flat.stride(0), stride_src_n=src_flat.stride(1),
            stride_weight_t=weight_flat.stride(0), stride_weight_r=weight_flat.stride(1),
            stride_out_m=out_flat.stride(0), stride_out_n=out_flat.stride(1),
            out_dtype_id=dtype_to_type_id(src.dtype),
        )
        return out


    @triton.autotune(
        configs=[
            triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
            triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        ],
        key=['M', 'N', 'K', 'dtype_id', 'out_dtype_id', 'NEED_GRAD_X', 'NEED_GRAD_WEIGHT', 'allow_tf32'],
        reset_to_zero=['grad_weight_ptr']
    )
    @triton.jit
    def cvmm_weighted_route_bwd_x_kernel(
        grad_ptr, key_ptr, x_ptr, grad_x_ptr, grad_weight_ptr, route_index_ptr, sel_ptr, weight_ptr,
        M, N, K,
        stride_gt, stride_gk,
        stride_ke, stride_kk, stride_kn,
        stride_xr, stride_xn,
        stride_gxr, stride_gxn,
        stride_route_index, stride_sel, stride_weight, stride_grad_weight,
        dtype_id: tl.constexpr, out_dtype_id: tl.constexpr, allow_tf32: tl.constexpr, REDUCE_SIZE: tl.constexpr,
        NEED_GRAD_X: tl.constexpr, NEED_GRAD_WEIGHT: tl.constexpr,
        BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr
    ):
        pid = tl.program_id(axis=0)

        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_n = (pid % num_pid_in_group) // group_size_m
        pid_m = first_pid_m + (pid % group_size_m)

        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        route_ids = tl.load(route_index_ptr + (offs_m % M) * stride_route_index)
        token_ids = route_ids // REDUCE_SIZE
        route_weight = tl.load(weight_ptr + route_ids * stride_weight)
        sel_first = tl.load(sel_ptr + pid_m * BLOCK_SIZE_M * stride_sel)
        sel_last = tl.load(sel_ptr + (min((pid_m + 1) * BLOCK_SIZE_M, M) - 1) * stride_sel)
        sel_all = tl.load(sel_ptr + stride_sel * (offs_m % M))

        for expert in range(sel_first, sel_last + 1):
            offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            offs_k = tl.arange(0, BLOCK_SIZE_K)
            grad_ptrs = grad_ptr + token_ids[:, None] * stride_gt + offs_k[None, :] * stride_gk
            key_ptrs = key_ptr + expert * stride_ke + offs_k[:, None] * stride_kk + offs_n[None, :] * stride_kn

            acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
                k_mask = offs_k < K - k * BLOCK_SIZE_K
                g = tl.load(grad_ptrs, mask=k_mask[None, :], other=0.0)
                w = tl.load(key_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0)
                if dtype_id == 1:
                    g = g.to(tl.float16)
                    w = w.to(tl.float16)
                elif dtype_id == 2:
                    g = g.to(tl.bfloat16)
                    w = w.to(tl.bfloat16)
                acc += tl.dot(g, w, allow_tf32=allow_tf32)
                grad_ptrs += BLOCK_SIZE_K * stride_gk
                key_ptrs += BLOCK_SIZE_K * stride_kk

            route_mask = (offs_m[:, None] < M) & (sel_all[:, None] == expert) & (offs_n[None, :] < N)
            if NEED_GRAD_X:
                if dtype_id == 1:
                    weighted_grad = acc.to(tl.float16) * route_weight.to(tl.float16)[:, None]
                elif dtype_id == 2:
                    weighted_grad = acc.to(tl.bfloat16) * route_weight.to(tl.bfloat16)[:, None]
                else:
                    weighted_grad = acc * route_weight[:, None]

                if out_dtype_id == 1:
                    weighted_out = weighted_grad.to(tl.float16)
                elif out_dtype_id == 2:
                    weighted_out = weighted_grad.to(tl.bfloat16)
                else:
                    weighted_out = weighted_grad
                gx_ptrs = grad_x_ptr + route_ids[:, None] * stride_gxr + offs_n[None, :] * stride_gxn
                tl.store(gx_ptrs, weighted_out, mask=route_mask)

            if NEED_GRAD_WEIGHT:
                x_vals = tl.load(
                    x_ptr + route_ids[:, None] * stride_xr + offs_n[None, :] * stride_xn,
                    mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
                    other=0.0
                )
                if dtype_id == 1:
                    gate_vals = acc.to(tl.float16).to(tl.float32) * x_vals.to(tl.float32)
                elif dtype_id == 2:
                    gate_vals = acc.to(tl.bfloat16).to(tl.float32) * x_vals.to(tl.float32)
                else:
                    gate_vals = acc * x_vals.to(tl.float32)
                gate_part = tl.sum(tl.where(route_mask, gate_vals, 0.0), axis=1)
                tl.atomic_add(grad_weight_ptr + route_ids * stride_grad_weight, gate_part, mask=offs_m < M)


    def cvmm_expert_offsets(sorted_experts: torch.Tensor, n_experts: int):
        sorted_experts = sorted_experts.flatten()
        out = torch.empty((n_experts,), device=sorted_experts.device, dtype=torch.int64)
        total_routes = sorted_experts.numel()
        max_steps = max(1, total_routes.bit_length())
        grid = (triton.cdiv(n_experts, 64),)
        cvmm_expert_offsets_kernel[grid](
            sorted_experts, out,
            TOTAL_ROUTES=total_routes, N_EXPERTS=n_experts,
            stride_sel=sorted_experts.stride(0),
            MAX_STEPS=max_steps, BLOCK_E=64,
        )
        return out


    def cvmm_group_routes(src: torch.Tensor, route_index: torch.Tensor, fan_out: int):
        src = src.flatten(end_dim=-2)
        route_index = route_index.flatten()
        n_routes = route_index.numel()
        d = src.shape[-1]
        out = torch.empty((n_routes, d), device=src.device, dtype=src.dtype)
        grid = (triton.cdiv(n_routes, 256), triton.cdiv(d, 128))
        cvmm_group_routes_kernel[grid](
            src, route_index, out,
            N_ROUTES=n_routes, D=d, FAN_OUT=fan_out,
            stride_src_m=src.stride(0), stride_src_d=src.stride(1),
            stride_index=route_index.stride(0),
            stride_out_m=out.stride(0), stride_out_d=out.stride(1),
            BLOCK_ROUTES=256, BLOCK_D=128,
        )
        return out


    def cvmm_route_sum(src: torch.Tensor, top_k: int):
        if top_k == 1:
            return src
        total_routes = src.shape[0]
        assert total_routes % top_k == 0
        tokens = total_routes // top_k
        n = src.shape[-1]
        out = torch.empty((tokens, n), device=src.device, dtype=src.dtype)
        grid = lambda META: (
            triton.cdiv(tokens, META['BLOCK_TOKENS']),
            triton.cdiv(n, META['BLOCK_N']),
        )
        cvmm_route_sum_kernel[grid](
            src, out,
            TOKENS=tokens, N=n, TOP_K=top_k,
            stride_src_m=src.stride(0), stride_src_n=src.stride(1),
            stride_out_m=out.stride(0), stride_out_n=out.stride(1),
            out_dtype_id=dtype_to_type_id(src.dtype),
        )
        return out


    def cvmm_grouped_backward(
        x: torch.Tensor,
        sel_index: torch.Tensor,
        sel: torch.Tensor,
        grads: torch.Tensor,
        keys: torch.Tensor,
        n_experts: int,
        key_dtype: torch.dtype,
        op_dtype: torch.dtype,
        top_k: int,
        need_grad_x: bool,
        need_grad_w: bool
    ):
        x_flat = x.flatten(end_dim=-2)
        grads_flat = grads.flatten(end_dim=-2)
        sel_flat = sel.flatten()
        total_routes = sel_flat.numel()
        assert total_routes == grads_flat.shape[0]

        offsets = _cvmm_expert_offsets(sel_flat, n_experts)
        grouped_grads = cvmm_group_routes(grads_flat, sel_index, 1)

        grouped_x = None
        grad_w = None
        if need_grad_w:
            M = x_flat.shape[-1]
            N = grads_flat.shape[-1]
            grad_w = torch.empty((n_experts, M, N), device=x.device, dtype=torch.float32)
            grid = lambda META: (
                triton.cdiv(M, META['BLOCK_M']),
                triton.cdiv(N, META['BLOCK_N']),
                n_experts,
            )
            use_gather_x_grad_w = cvmm_force_gather_x_grad_w or (cvmm_gather_x_grad_w_max_top_k > 0 and top_k <= cvmm_gather_x_grad_w_max_top_k)
            if use_gather_x_grad_w:
                cvmm_grouped_bwd_w_gather_x_kernel[grid](
                    x_flat, grouped_grads, grad_w, offsets, sel_index,
                    M, N, total_routes, top_k,
                    x_flat.stride(0), x_flat.stride(1),
                    grouped_grads.stride(0), grouped_grads.stride(1),
                    grad_w.stride(0), grad_w.stride(1), grad_w.stride(2),
                    sel_index.stride(0),
                    dtype_id=dtype_to_type_id(op_dtype),
                    allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
                )
            else:
                grouped_x = cvmm_group_routes(x_flat, sel_index, top_k)
                cvmm_grouped_bwd_w_kernel[grid](
                    grouped_x, grouped_grads, grad_w, offsets,
                    M, N, total_routes,
                    grouped_x.stride(0), grouped_x.stride(1),
                    grouped_grads.stride(0), grouped_grads.stride(1),
                    grad_w.stride(0), grad_w.stride(1), grad_w.stride(2),
                    dtype_id=dtype_to_type_id(op_dtype),
                    allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
                )
            if key_dtype != torch.float32:
                grad_w = grad_w.to(key_dtype)

        grad_x = None
        if need_grad_x:
            if grouped_x is None:
                grouped_x = torch.empty((total_routes, x_flat.shape[-1]), device=x.device, dtype=x.dtype)
            keys_t = keys.transpose(1, 2)
            M = total_routes
            N = x_flat.shape[-1]
            K = grads_flat.shape[-1]
            grid = lambda META: (
                triton.cdiv(M, META['BLOCK_ROUTES']),
                triton.cdiv(N, META['BLOCK_N']),
            )
            cvmm_grouped_bwd_x_kernel[grid](
                grouped_grads, keys_t, grouped_x, sel_index, sel_flat,
                M, N, K, n_experts,
                grouped_grads.stride(0), grouped_grads.stride(1),
                keys_t.stride(0), keys_t.stride(1), keys_t.stride(2),
                grouped_x.stride(0), grouped_x.stride(1),
                sel_index.stride(0), sel_flat.stride(0),
                dtype_id=dtype_to_type_id(op_dtype),
                out_dtype_id=dtype_to_type_id(grouped_x.dtype),
                allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
            )
            if cvmm_use_route_sum and top_k <= cvmm_route_sum_max_top_k and N <= cvmm_route_sum_max_input_dim and cvmm_route_sum_call is not None and grouped_x.is_cuda:
                grad_x = cvmm_route_sum_call(grouped_x, top_k).to(x.dtype).view_as(x)
            else:
                grad_x = grouped_x.view(*x.shape[:-1], top_k, x.shape[-1]).sum(-2).to(x.dtype).view_as(x)

        return grad_x, grad_w


    def cvmm_grouped_backward_lowmem(
        x: torch.Tensor,
        sel_index: torch.Tensor,
        sel: torch.Tensor,
        grads: torch.Tensor,
        keys: torch.Tensor,
        n_experts: int,
        key_dtype: torch.dtype,
        op_dtype: torch.dtype,
        top_k: int,
        need_grad_x: bool,
        need_grad_w: bool
    ):
        x_flat = x.flatten(end_dim=-2)
        grads_flat = grads.flatten(end_dim=-2)
        sel_flat = sel.flatten()
        total_routes = sel_flat.numel()
        assert total_routes == grads_flat.shape[0]

        grad_w = None
        grouped_grads = None
        if need_grad_w:
            offsets = _cvmm_expert_offsets(sel_flat, n_experts)
            grouped_grads = cvmm_group_routes(grads_flat, sel_index, 1)
            M = x_flat.shape[-1]
            N = grads_flat.shape[-1]
            grad_w = torch.empty((n_experts, M, N), device=x.device, dtype=torch.float32)
            grid = lambda META: (
                triton.cdiv(M, META['BLOCK_M']),
                triton.cdiv(N, META['BLOCK_N']),
                n_experts,
            )
            cvmm_grouped_bwd_w_gather_x_kernel[grid](
                x_flat, grouped_grads, grad_w, offsets, sel_index,
                M, N, total_routes, top_k,
                x_flat.stride(0), x_flat.stride(1),
                grouped_grads.stride(0), grouped_grads.stride(1),
                grad_w.stride(0), grad_w.stride(1), grad_w.stride(2),
                sel_index.stride(0),
                dtype_id=dtype_to_type_id(op_dtype),
                allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
            )
            if key_dtype != torch.float32:
                grad_w = grad_w.to(key_dtype)

        grad_x = None
        if need_grad_x:
            tokens = x_flat.shape[0]
            chunk_size = _cvmm_lowmem_chunk_size(top_k)
            keys_t = keys.transpose(1, 2)
            N = x_flat.shape[-1]
            K = grads_flat.shape[-1]

            if chunk_size >= top_k:
                if grouped_grads is None:
                    grouped_grads = cvmm_group_routes(grads_flat, sel_index, 1)
                chunk_grad_x = torch.empty((total_routes, N), device=x.device, dtype=x.dtype)
                M = total_routes
                grid = lambda META: (
                    triton.cdiv(M, META['BLOCK_ROUTES']),
                    triton.cdiv(N, META['BLOCK_N']),
                )
                cvmm_grouped_bwd_x_kernel[grid](
                    grouped_grads, keys_t, chunk_grad_x, sel_index, sel_flat,
                    M, N, K, n_experts,
                    grouped_grads.stride(0), grouped_grads.stride(1),
                    keys_t.stride(0), keys_t.stride(1), keys_t.stride(2),
                    chunk_grad_x.stride(0), chunk_grad_x.stride(1),
                    sel_index.stride(0), sel_flat.stride(0),
                    dtype_id=dtype_to_type_id(op_dtype),
                    out_dtype_id=dtype_to_type_id(chunk_grad_x.dtype),
                    allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
                )
                if cvmm_use_route_sum and top_k <= cvmm_route_sum_max_top_k and N <= cvmm_route_sum_max_input_dim and cvmm_route_sum_call is not None and chunk_grad_x.is_cuda:
                    grad_x = cvmm_route_sum_call(chunk_grad_x, top_k).view_as(x)
                else:
                    grad_x = chunk_grad_x.view(tokens, top_k, N).sum(1).view_as(x)
            else:
                grad_x = torch.zeros_like(x_flat)
                raw_sel = torch.empty_like(sel_flat)
                raw_sel[sel_index] = sel_flat
                raw_sel = raw_sel.view(tokens, top_k)
                grad_routes = grads_flat.view(tokens, top_k, grads_flat.shape[-1])

                for chunk_start in range(0, top_k, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, top_k)
                    route_count = chunk_end - chunk_start
                    sel_chunk = raw_sel[:, chunk_start:chunk_end].reshape(-1)
                    sel_chunk, sel_chunk_index = sel_chunk.sort()
                    grad_chunk = grad_routes[:, chunk_start:chunk_end, :].reshape(-1, grads_flat.shape[-1])
                    grouped_grad_chunk = cvmm_group_routes(grad_chunk, sel_chunk_index, 1)
                    chunk_routes = sel_chunk.numel()
                    chunk_grad_x = torch.empty((chunk_routes, N), device=x.device, dtype=x.dtype)
                    M = chunk_routes
                    grid = lambda META: (
                        triton.cdiv(M, META['BLOCK_ROUTES']),
                        triton.cdiv(N, META['BLOCK_N']),
                    )
                    cvmm_grouped_bwd_x_kernel[grid](
                        grouped_grad_chunk, keys_t, chunk_grad_x, sel_chunk_index, sel_chunk,
                        M, N, K, n_experts,
                        grouped_grad_chunk.stride(0), grouped_grad_chunk.stride(1),
                        keys_t.stride(0), keys_t.stride(1), keys_t.stride(2),
                        chunk_grad_x.stride(0), chunk_grad_x.stride(1),
                        sel_chunk_index.stride(0), sel_chunk.stride(0),
                        dtype_id=dtype_to_type_id(op_dtype),
                        out_dtype_id=dtype_to_type_id(chunk_grad_x.dtype),
                        allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
                    )
                    if cvmm_use_route_sum and top_k <= cvmm_route_sum_max_top_k and N <= cvmm_route_sum_max_input_dim and cvmm_route_sum_call is not None and chunk_grad_x.is_cuda:
                        grad_x += cvmm_route_sum_call(chunk_grad_x, route_count)
                    else:
                        grad_x += chunk_grad_x.view(tokens, route_count, N).sum(1)

                grad_x = grad_x.view_as(x)

        return grad_x, grad_w


    def cvmm_grouped_backward_weighted_w(
        x: torch.Tensor,
        x_index: torch.Tensor,
        route_index: torch.Tensor,
        sel: torch.Tensor,
        grads: torch.Tensor,
        reduction_weight: torch.Tensor,
        n_experts: int,
        key_dtype: torch.dtype,
        op_dtype: torch.dtype,
        reduce_size: int,
    ):
        x_flat = x.flatten(end_dim=-2)
        grads_flat = grads.flatten(end_dim=-2)
        sel_flat = sel.flatten()
        x_index = x_index.flatten()
        route_index = route_index.flatten()
        reduction_weight = reduction_weight.flatten()
        total_routes = sel_flat.numel()
        assert x_index.numel() == total_routes
        assert route_index.numel() == total_routes
        assert reduction_weight.numel() == total_routes

        offsets = _cvmm_expert_offsets(sel_flat, n_experts)
        M = x_flat.shape[-1]
        N = grads_flat.shape[-1]
        grad_w = torch.empty((n_experts, M, N), device=x.device, dtype=torch.float32)
        grid = lambda META: (
            triton.cdiv(M, META['BLOCK_M']),
            triton.cdiv(N, META['BLOCK_N']),
            n_experts,
        )
        cvmm_grouped_bwd_w_weighted_kernel[grid](
            x_flat, grads_flat, grad_w, offsets, x_index, route_index, reduction_weight,
            M, N, total_routes, reduce_size,
            x_flat.stride(0), x_flat.stride(1),
            grads_flat.stride(0), grads_flat.stride(1),
            grad_w.stride(0), grad_w.stride(1), grad_w.stride(2),
            x_index.stride(0), route_index.stride(0), reduction_weight.stride(0),
            dtype_id=dtype_to_type_id(op_dtype),
            allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
        )
        return grad_w if key_dtype == torch.float32 else grad_w.to(key_dtype)


    def cvmm_weighted_route_bwd_x(
        x: torch.Tensor,
        sel_index: torch.Tensor,
        sel: torch.Tensor,
        grads: torch.Tensor,
        keys: torch.Tensor,
        reduction_weight: torch.Tensor,
        op_dtype: torch.dtype,
        need_grad_x: bool,
        need_grad_weight: bool,
    ):
        x_flat = x.flatten(end_dim=-2)
        grads_flat = grads.flatten(end_dim=-2)
        keys_t = keys.transpose(1, 2)
        sel_flat = sel.flatten()
        route_index = sel_index.flatten()
        reduction_weight_flat = reduction_weight.flatten()
        total_routes = sel_flat.numel()
        assert x_flat.shape[0] == total_routes
        assert route_index.numel() == total_routes
        assert reduction_weight_flat.numel() == total_routes

        M = total_routes
        N = x_flat.shape[-1]
        K = grads_flat.shape[-1]
        grad_x = torch.empty_like(x_flat) if need_grad_x else x_flat.new_empty((1, 1))
        grad_weight = torch.zeros((M,), device=x.device, dtype=torch.float32) if need_grad_weight else x_flat.new_empty((1,), dtype=torch.float32)
        grid = lambda META: (
            triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
        )
        cvmm_weighted_route_bwd_x_kernel[grid](
            grads_flat, keys_t, x_flat, grad_x, grad_weight, route_index, sel_flat, reduction_weight_flat,
            M, N, K,
            grads_flat.stride(0), grads_flat.stride(1),
            keys_t.stride(0), keys_t.stride(1), keys_t.stride(2),
            x_flat.stride(0), x_flat.stride(1),
            grad_x.stride(0), grad_x.stride(1),
            route_index.stride(0), sel_flat.stride(0), reduction_weight_flat.stride(0), grad_weight.stride(0),
            dtype_id=dtype_to_type_id(op_dtype),
            out_dtype_id=dtype_to_type_id(x.dtype),
            allow_tf32=False, #torch.backends.cuda.matmul.allow_tf32
            REDUCE_SIZE=reduction_weight.shape[-1],
            NEED_GRAD_X=need_grad_x,
            NEED_GRAD_WEIGHT=need_grad_weight,
        )
        grad_x_out = grad_x.view_as(x) if need_grad_x else None
        grad_weight_out = grad_weight.view_as(reduction_weight).to(reduction_weight.dtype) if need_grad_weight else None
        return grad_x_out, grad_weight_out


    if version.parse(torch.__version__) >= version.parse("2.2.0"):
        if version.parse(triton.__version__) >= version.parse("3.0.0"):
            decorator = torch.library.register_fake
        else:
            decorator = torch.library.impl_abstract

        @decorator("mylib::cvmm_triton", cvmm_triton)
        def cvmm_triton_abstract(x, sel_idx, sel, keys, out_dtype, out_index, op_dtype):
            sel_shape = sel.shape
            sel = sel.flatten()
            M = sel.shape[0]
            O, K, N = keys.shape
            out = torch.empty((M, N), device=x.device, dtype=out_dtype)
            sel_shape = sel.shape
            return out.view(*sel_shape, N)


    if version.parse(torch.__version__) >= version.parse("2.2.0"):
        cvmm_triton_call = torch.ops.mylib.cvmm_triton
    else:
        cvmm_triton_call = cvmm_triton
    cvmm_triton_into_call = cvmm_triton_into
    cvmm_triton_accumulate_call = cvmm_triton_accumulate
    cvmm_triton_reduction_call = cvmm_triton_reduction
    cvmm_group_routes_call = cvmm_group_routes
    cvmm_route_sum_call = cvmm_route_sum
    cvmm_expert_offsets_call = cvmm_expert_offsets
    cvmm_grouped_backward_call = cvmm_grouped_backward
    cvmm_grouped_backward_lowmem_call = cvmm_grouped_backward_lowmem
    cvmm_grouped_backward_weighted_w_call = cvmm_grouped_backward_weighted_w
    cvmm_weighted_route_bwd_x_call = cvmm_weighted_route_bwd_x
    cvmm_weighted_store_call = cvmm_weighted_store_reduce
    cvmm_weighted_reduce_call = cvmm_weighted_reduce

# torch.library.define("mylib::cvmm_triton_backward", "(Tensor x, Tensor sel_index, Tensor sel, Tensor grads, int n_experts, ScalarType key_dtype, bool op_float16, Tensor out_index) -> Tensor")

# @torch.library.impl("mylib::cvmm_triton_backward", "default")
def cvmm_triton_backward(
    x: torch.Tensor,
    sel_index: torch.Tensor,
    sel: torch.Tensor,
    grads: torch.Tensor,
    n_experts: int,
    key_dtype: torch.dtype,
    op_dtype: torch.dtype,
    out_index: torch.Tensor,
    reduction_weight: Optional[torch.Tensor] = None,
    reduce_size: int = 1
):
    x = x.flatten(end_dim=-2)
    x = x.transpose(0, 1)
    grads = grads.flatten(end_dim=-2)
    sel = sel.flatten()
    M, _ = x.shape
    grad_rows, N = grads.shape
    K = sel.shape[0]
    has_weight = reduction_weight is not None
    if not has_weight:
        assert grad_rows == K
        reduction_weight = grads.new_empty((1,))
    else:
        reduction_weight = reduction_weight.flatten()
        assert reduction_weight.numel() == K
    out = torch.zeros((n_experts, M, N), device=x.device, dtype=torch.float32)
    grid = lambda META: (
        triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']), triton.cdiv(K, META['BLOCK_SIZE_K'] * META['K_BLOCKS'])
    )
    out_index_is_none = out_index.ndim == 0

    cvmm_backward_kernel3[grid](
        x, grads, out, sel_index, sel, out_index, reduction_weight,
        M, N, K,
        x.stride(0), x.stride(1),
        grads.stride(0), grads.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        sel_index.stride(0), sel.stride(0), 0 if out_index_is_none else out_index.stride(0), reduction_weight.stride(0),
        out_index_is_none=out_index_is_none,
        out_dtype_id=dtype_to_type_id(out.dtype),
        dtype_id=dtype_to_type_id(op_dtype),
        HAS_WEIGHT=has_weight,
        REDUCE_SIZE=reduce_size,
        allow_tf32=False #torch.backends.cuda.matmul.allow_tf32
    )
    return out if key_dtype == torch.float32 else out.to(key_dtype)


_device_capabilities = {}


def _capability(device):
    # Tensor.device is always indexed. The device capability stays fixed
    # across projections, including when switching between CUDA devices.
    if device not in _device_capabilities:
        _device_capabilities[device] = torch.cuda.get_device_capability(device)
    return _device_capabilities[device]


# On Triton 3.9 we can use CompiledKernel[grid] to avoid repeating JIT
# argument specialization. Other versions and Dynamo use normal JIT calls.
_cache_launches = (version.parse(triton.__version__).release[:2] == (3, 9)
                   and hasattr(getattr(torch, "compiler", None), "is_compiling"))
_launchers = {}


def _launch(kernel, grid, tensors, *args, num_warps=4, num_stages=3):
    # All scalar arguments (including strides and constexprs) are part of
    # the key. Tensor pointers can change on every invocation. Keep only
    # their type and alignment, never references to inputs or CUDA streams.
    cacheable = _cache_launches and not torch.compiler.is_compiling()
    if cacheable:
        pointers = tuple(None if t is None else (t.dtype, t.data_ptr() % 16) for t in tensors)
        key = (kernel, tensors[0].device, grid, num_warps, num_stages, args, pointers)
        launch = _launchers.get(key)
        if launch is not None:
            launch(*tensors, *args)
            return
    compiled = kernel[grid](*tensors, *args, num_warps=num_warps, num_stages=num_stages)
    if cacheable and compiled is not None:
        if len(_launchers) >= 256:
            _launchers.clear()
        _launchers[key] = compiled[grid + (1,) * (3 - len(grid))]


# The scheduled path uses one small tensor throughout forward and backward.
# Its first E entries are cumulative route counts for dW. Each subsequent
# triple describes an independent GEMM tile (expert, first row, expert end).
@triton.jit
def _expert_schedule_kernel(sel, plan, routes, stride_sel, STEPS: tl.constexpr, BM: tl.constexpr):
    # One warp per expert. Even and odd lanes find its right and left boundaries.
    expert = tl.program_id(0)
    lane = tl.arange(0, 32)
    target = expert - (lane & 1)
    lo = tl.zeros((32,), tl.int32)
    hi = tl.full((32,), routes, tl.int32)
    for _ in range(STEPS):
        mid = lo + (hi - lo) // 2
        val = tl.load(sel + mid * stride_sel, mask=mid < routes, other=0x7fffffff)
        right = val <= target
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    _schedule_expert(plan, expert, tl.min(lo, 0), tl.max(lo, 0), BM)


@triton.jit
def _schedule_from_offsets(offsets, plan, routes, BM: tl.constexpr):
    expert = tl.program_id(0)
    start = tl.load(offsets + expert)
    end = tl.load(offsets + expert + 1, mask=expert + 1 < tl.num_programs(0), other=routes)
    _schedule_expert(plan, expert, start, end, BM)


@triton.jit
def _schedule_expert(plan, expert, start, end, BM: tl.constexpr):
    lane = tl.arange(0, 32)
    tl.store(plan + expert, end)

    # Expert e owns slots [e + floor(start / BM), e + floor(end / BM)].
    # This is enough for ceil((end - start) / BM) tiles, with at most one
    # empty slot. Adjacent experts write disjoint ranges, including empty experts.
    count = end // BM - start // BM + 1
    ptr = plan + tl.num_programs(0) + 3 * (expert + start // BM)
    for j in range(0, count, 32):
        tile = j + lane
        tl.store(ptr + 3 * tile, expert, mask=tile < count)
        tl.store(ptr + 3 * tile + 1, start + tile * BM, mask=tile < count)
        tl.store(ptr + 3 * tile + 2, end, mask=tile < count)


def _expert_schedule(sel, experts, block_m, *, offsets=None):
    routes = sel.numel()
    num_tiles = routes // block_m + experts
    plan = torch.empty(experts + 3 * num_tiles, device=sel.device, dtype=torch.int32)
    if offsets is not None:
        _launch(_schedule_from_offsets, (experts,), (offsets, plan), routes, block_m, num_warps=1)
        return plan
    flat = sel.flatten()
    _launch(
        _expert_schedule_kernel, (experts,), (flat, plan), routes, flat.stride(0), routes.bit_length(), block_m, num_warps=1
    )
    return plan


@triton.jit
def _expert_matmul_tile(
    a, b, out, in_index, out_index, expert, base, end, col, x, gate, dgate,
    N, K, stride_am, stride_ak, stride_be, stride_bk, stride_bn,
    stride_om, stride_on, stride_i, stride_o, stride_xm, stride_xn, stride_g,
    OP: tl.constexpr, FAN_IN: tl.constexpr, WIDE: tl.constexpr,
    SCALAR: tl.constexpr, EVEN_K: tl.constexpr, SHORT_K: tl.constexpr,
    ROUTES_PER_X: tl.constexpr, ONE_COL: tl.constexpr,
    SUM_ROUTES: tl.constexpr, EVEN_N: tl.constexpr, GROUPED_IN: tl.constexpr, GROUPED_OUT: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rows = base + tl.arange(0, BM)
    valid = rows < end
    idx = tl.load(in_index + rows * stride_i, mask=valid, other=0).to(tl.int32)
    if out_index is None:
        dest = idx
    else:
        dest = tl.load(out_index + rows * stride_o, mask=valid, other=0).to(tl.int32)
    # Between the two projections of an FFN, rows are already in expert
    # order. Only the token side of the product needs an indirect index.
    src = rows if GROUPED_IN else idx // FAN_IN
    if GROUPED_OUT:
        dest = rows
    if WIDE:
        src = src.to(tl.int64)
        dest = dest.to(tl.int64)

    n = col * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    ap = a + src[:, None] * stride_am + k[None, :] * stride_ak
    bp = b + expert.to(tl.int64) * stride_be + k[:, None] * stride_bk + n[None, :] * stride_bn
    acc = tl.zeros((BM, BN), tl.float32)
    steps = SHORT_K // BK if SHORT_K else tl.cdiv(K, BK)
    for step in range(0, steps):
        if SCALAR:
            av = tl.full((BM, BK), tl.load(a), OP)
            bv = tl.load(bp, mask=(k[:, None] < K - step * BK) & (n[None, :] < N), other=0.)
        elif EVEN_K and EVEN_N:
            av = tl.load(ap, mask=valid[:, None], other=0.)
            bv = tl.load(bp)
        elif EVEN_K:
            av = tl.load(ap, mask=valid[:, None], other=0.)
            bv = tl.load(bp, mask=n[None, :] < N, other=0.)
        else:
            active = k < K - step * BK
            av = tl.load(ap, mask=valid[:, None] & active[None, :], other=0.)
            bv = tl.load(bp, mask=active[:, None] & (n[None, :] < N), other=0.)
        acc = tl.dot(av.to(OP), bv.to(OP), acc, allow_tf32=False)
        ap += BK * stride_ak
        bp += BK * stride_bk

    mask = valid[:, None] & (n[None, :] < N)
    if dgate is not None:
        # Reuse the unweighted input gradient for the router's dot product.
        x_rows = dest // ROUTES_PER_X
        xv = tl.load(x + x_rows[:, None] * stride_xm + n[None, :] * stride_xn, mask=mask, other=0.)
        dg = tl.sum(acc.to(OP).to(tl.float32) * xv.to(tl.float32), 1)
        if ONE_COL:
            tl.store(dgate + dest, dg, mask=valid)
        else:
            tl.atomic_add(dgate + dest, dg, mask=valid, sem="relaxed")

    if out is not None:
        if gate is not None:
            g = tl.load(gate + dest * stride_g, mask=valid, other=0.)
            result = acc.to(OP) * g[:, None].to(OP)
        else:
            result = acc
        ptr = out + (dest // SUM_ROUTES)[:, None] * stride_om + n[None, :] * stride_on
        if SUM_ROUTES > 1:
            # Enabled only with complete column tiles.
            tl.atomic_add(ptr, result.to(OP).to(tl.float32), mask=valid[:, None], sem="relaxed")
        elif EVEN_N and (SHORT_K or not SCALAR):
            tl.store(ptr, result, mask=valid[:, None], eviction_policy="evict_first")
        else:
            tl.store(ptr, result, mask=mask)


@triton.jit
def _expert_matmul_kernel(
    a, b, out, in_index, out_index, tiles, x, gate, dgate,
    N, K, stride_am, stride_ak, stride_be, stride_bk, stride_bn,
    stride_om, stride_on, stride_i, stride_o, stride_xm, stride_xn, stride_g,
    OP: tl.constexpr, FAN_IN: tl.constexpr, WIDE: tl.constexpr,
    SCALAR: tl.constexpr, EVEN_K: tl.constexpr, SHORT_K: tl.constexpr,
    ROUTES_PER_X: tl.constexpr, ONE_COL: tl.constexpr, FLAT_GRID: tl.constexpr,
    SUM_ROUTES: tl.constexpr, EVEN_N: tl.constexpr, HALF: tl.constexpr,
    GROUPED_IN: tl.constexpr, GROUPED_OUT: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # For direct accumulation, keep one strip of the result hot across
    # experts. Otherwise process all columns of the same expert together.
    if SUM_ROUTES > 1:
        tile = tl.program_id(0)
        col = tl.program_id(1)
    elif FLAT_GRID:
        cols = tl.cdiv(N, BN)
        tile = tl.program_id(0) // cols
        col = tl.program_id(0) % cols
    else:
        tile = tl.program_id(1)
        col = tl.program_id(0)
    expert = tl.load(tiles + 3 * tile)
    base = tl.load(tiles + 3 * tile + 1)
    end = tl.load(tiles + 3 * tile + 2)
    if base >= end:
        return

    # A partially filled last tile is common when the mean load per
    # expert is a multiple of BM. Avoid issuing half of its matrix products.
    if HALF and end - base <= BM // 2:
        _expert_matmul_tile(
            a, b, out, in_index, out_index, expert, base, end, col, x, gate, dgate,
            N, K, stride_am, stride_ak, stride_be, stride_bk, stride_bn,
            stride_om, stride_on, stride_i, stride_o, stride_xm, stride_xn, stride_g,
            OP, FAN_IN, WIDE, SCALAR, EVEN_K, SHORT_K, ROUTES_PER_X, ONE_COL,
            SUM_ROUTES, EVEN_N, GROUPED_IN, GROUPED_OUT, BM // 2, BN, BK,
        )
    else:
        _expert_matmul_tile(
            a, b, out, in_index, out_index, expert, base, end, col, x, gate, dgate,
            N, K, stride_am, stride_ak, stride_be, stride_bk, stride_bn,
            stride_om, stride_on, stride_i, stride_o, stride_xm, stride_xn, stride_g,
            OP, FAN_IN, WIDE, SCALAR, EVEN_K, SHORT_K, ROUTES_PER_X, ONE_COL,
            SUM_ROUTES, EVEN_N, GROUPED_IN, GROUPED_OUT, BM, BN, BK,
        )


@triton.jit
def _expert_dw_kernel(
    x, dy, dw, x_index, route_index, offsets, gate, M, N,
    stride_xr, stride_xm, stride_yr, stride_yn, stride_we, stride_wm, stride_wn,
    stride_i, stride_r, stride_g,
    OP: tl.constexpr, FAN_IN: tl.constexpr, WIDE: tl.constexpr,
    SCALAR: tl.constexpr, SPLIT: tl.constexpr, GROUPED_K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BR: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    part = tl.program_id(2)
    if SPLIT > 1:
        experts = tl.num_programs(2) // SPLIT
        expert = part % experts
    else:
        expert = part
    start = tl.load(offsets + expert - 1, mask=expert > 0, other=0)
    end = tl.load(offsets + expert)
    if SPLIT > 1:
        span = tl.cdiv(end - start, SPLIT * BR) * BR
        start = tl.minimum(end, start + (part // experts) * span)
        end = tl.minimum(end, start + span)
    acc = tl.zeros((BM, BN), tl.float32)
    # A counted loop lets Triton pipeline the indirect loads with the dot.
    for j in range(0, tl.cdiv(end - start, BR)):
        rows = start + j * BR + tl.arange(0, BR)
        active = rows < end
        ix = tl.load(x_index + rows * stride_i, mask=active, other=0).to(tl.int32)
        if route_index is None:
            route = ix
        else:
            route = tl.load(route_index + rows * stride_r, mask=active, other=0).to(tl.int32)
        iy = route // FAN_IN
        if GROUPED_K:
            # The up projection gathers X, the down projection gathers dY.
            if gate is None:
                ix = route // GROUPED_K
                iy = rows
            else:
                ix = rows
        if WIDE:
            ix = ix.to(tl.int64)
            iy = iy.to(tl.int64)
        xv = tl.load(x + ix[None, :] * stride_xr + m[:, None] * stride_xm,
                     mask=active[None, :] & (m[:, None] < M), other=0.)
        if SCALAR:
            grad = tl.full((BR, BN), tl.load(dy), OP)
        else:
            grad = tl.load(dy + iy[:, None] * stride_yr + n[None, :] * stride_yn,
                           mask=active[:, None] & (n[None, :] < N), other=0.)
        # The grouped FFN has already scaled the hidden operand while
        # reconstructing GELU. Standalone projections scale dY here.
        if gate is not None and not GROUPED_K:
            weight = tl.load(gate + route * stride_g, mask=active, other=0.)
            grad = grad.to(OP) * weight.to(OP)[:, None]
        acc = tl.dot(xv.to(OP), grad.to(OP), acc, allow_tf32=False)
    wp = dw + part.to(tl.int64) * stride_we + m[:, None] * stride_wm + n[None, :] * stride_wn
    tl.store(wp, acc, mask=(m[:, None] < M) & (n[None, :] < N), eviction_policy="evict_first")


def _wide_rows(t):
    return t is not None and t.shape[0] * t.stride(0) >= 2**31


@triton.jit
def _repeat_columns_kernel(src, dst, rows, n, BM: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    values = tl.load(src + m, mask=m < rows, other=0.)
    ptr = dst + m[:, None].to(tl.int64) * n + col[None, :]
    tl.store(ptr, tl.broadcast_to(values[:, None], (BM, BN)),
             mask=(m[:, None] < rows) & (col[None, :] < n), eviction_policy="evict_first")


def _expert_dw(x, dy, keys, index, out_index, plan, weights, op, *, grouped_k=0):
    experts, m, n = keys.shape
    # Give Dynamo an explicit 2D view, including for dynamic token counts.
    x = x.reshape(-1, m)
    dy = dy.flatten(end_dim=-2)
    gate = None if weights is None else weights.flatten()
    # When features share a gradient, every dW column is identical.
    # Compute just one per expert and restore the usual dense gradient
    # layout in a bandwidth-bound pass.
    repeated = dy.stride(1) == 0 and 64 <= n <= 2**20 and experts * m <= 2**21
    if repeated:
        n = 1
    bm = 128 if m >= 128 else 64
    bn = 128 if n >= 128 else 64
    # Wider gathers amortize the index loads for narrow SwitchHead values
    # on sm80. The smaller shared memory on sm86 favors the normal block.
    br = 64
    if (n == 64 and m >= 128 and index.numel() >= 512 * experts
            and _capability(x.device) == (8, 0)):
        br = 128
    stages = 3
    warps = 4
    # A short reduction cannot fill a deep pipeline. Use more output
    # blocks and spend fewer registers on each one.
    if index.numel() <= 48 * experts and m >= 128 and n >= 128:
        if (min(m, n) == 128 and max(m, n) >= 2048
                and x.dtype == dy.dtype == torch.bfloat16 and dy.stride(1) == 1
                and op == tl.bfloat16 and _capability(x.device) == (8, 0)):
            # A single tile spans the hidden dimension. Double the other
            # dimension to amortize the gather across eight warps.
            bm, bn = (256, 128) if m > n else (128, 256)
            br, warps = 32, 8
        else:
            if m >= n:
                bn = 64
            else:
                bm = 64
            stages = 2
    if dy.stride(1) == 0 and gate is not None:
        if m <= 64:
            bn = 64
        else:
            br = 32
    if x.element_size() + dy.element_size() > 4:
        br = 32
    if op == tl.float32:
        bm, bn, br = 64, 64, 32
    if repeated:
        bn = 16
    # A few small experts can leave most SMs idle on long sequences. Split
    # only long reductions, bounding the temporary FP32 partials at 8 MiB.
    grid_m, grid_n = triton.cdiv(m, bm), triton.cdiv(n, bn)
    blocks = grid_m * grid_n * experts
    max_parts = (8 << 20) // (4 * keys.numel())
    split = max(1, min(8, 256 // blocks, index.numel() // (512 * experts), max_parts))
    if split > 1:
        dw = torch.empty((split, experts, m, n), device=keys.device, dtype=torch.float32)
    else:
        dw = torch.empty((experts, m, n), device=keys.device, dtype=keys.dtype)
    grid = (grid_m, grid_n, experts * split)
    _launch(
        _expert_dw_kernel, grid, (x, dy, dw, index, out_index, plan, gate), m, n,
        *x.stride(), *dy.stride(), *dw.stride()[-3:],
        index.stride(0), 0 if out_index is None else out_index.stride(0),
        0 if gate is None else gate.stride(0),
        op, 1 if weights is None else weights.shape[-1], _wide_rows(x) or _wide_rows(dy),
        dy.stride() == (0, 0), split, grouped_k, bm, bn, br, num_warps=warps, num_stages=stages,
    )
    if split > 1:
        dw = dw.sum(0).to(keys.dtype)
    if repeated:
        full = torch.empty(keys.shape, device=keys.device, dtype=keys.dtype)
        width = keys.shape[2]
        rows = experts * m
        bm, bn = (4, 1024) if width >= 1024 else (32, 64)
        _launch(
            _repeat_columns_kernel, (triton.cdiv(rows, bm), triton.cdiv(width, bn)),
            (dw, full), rows, width, bm, bn,
        )
        return full
    return dw


def _expert_matmul(a, b, out, index, out_index, plan, bm, op, *,
                   x=None, gate=None, dgate=None, fan_in=1, split=False, sum_routes=1,
                   grouped_in=False, grouped_out=False):
    experts, k, n = b.shape
    tiles = plan[experts:]
    if bm == 256:
        bn, bk = 64, 32
    elif n <= 64 or (n <= 512 and k >= 2048 and bm == 128):
        bn, bk = 64, 64
    elif bm <= 64 and k >= 1024:
        bn, bk = 128, 64
    else:
        bn, bk = 128, 32
    if a.element_size() == 4:
        bk = 32
    if op == tl.float32:
        bn = 64
    stages = 3 if bk == 64 or a.element_size() == 4 else 4
    # SwitchHead's wide projection has a short, fixed reduction. Use the
    # whole K dimension on sm80, two steps on GPUs with less shared memory.
    short_k = k == 64 and n % 128 == 0 and op != tl.float32 and a.element_size() == 2
    if sum_routes > 1:
        bn, bk, stages = 64, 64, 2
    elif short_k:
        bn = 128
        bk, stages = (64, 2) if _capability(a.device) == (8, 0) else (32, 3)
    static_k = k if short_k or (k == 128 and n >= 768 and bm == 128) else 0
    warps = 4
    if (op == tl.bfloat16 and a.dtype == torch.bfloat16 and b.dtype == torch.float32
            and a.stride(1) == 1 and (b.stride(1) == 1 or b.stride(2) == 1)
            and _capability(a.device) == (8, 0)):
        # Specialize common loop trip counts. For the up projection a
        # wide tile reuses each gathered input across 256 hidden units.
        # Its transposed counterpart can instead load longer runs of K.
        if bm == 128 and k in (768, 1024, 2048) and n <= 512 and n % 128 == 0:
            static_k = k
            bn, bk, stages = 128, 32, 3
            if k == 2048:
                if b.stride(1) == 1:
                    bk, stages = 64, 2
                elif n % 256 == 0:
                    bn, warps = 256, 8
            elif n >= 256:
                stages = 4
        elif bm == 64 and k == 4096 and n <= 512 and n % 128 == 0:
            if n % 256 == 0 and b.stride(2) == 1:
                bn, bk, stages, warps = 256, 32, 3, 8
            else:
                stages = 2
            static_k = k
        elif k in (128, 256, 512) and n >= 768:
            static_k = k
            if bm == 64:
                if b.stride(1) == 1:
                    bk, stages = 64, 3
                elif n % 256 == 0:
                    bn, warps, stages = 256, 8, 3
    cols, tiles_m = triton.cdiv(n, bn), tiles.numel() // 3
    flat_grid = tiles_m > 65535
    if sum_routes > 1:
        grid = (tiles_m, cols)
    else:
        grid = (cols * tiles_m,) if flat_grid else (cols, tiles_m)
    half_tile = bm == 128 and 128 <= k <= 512 and n >= 1024
    _launch(
        _expert_matmul_kernel, grid, (a, b, out, index, out_index, tiles, x, gate, dgate), n, k,
        *a.stride(), *b.stride(), *((0, 0) if out is None else out.stride()),
        index.stride(0), 0 if out_index is None else out_index.stride(0),
        *((0, 0) if x is None else x.stride()), 0 if gate is None else gate.stride(0),
        op, fan_in, _wide_rows(a) or _wide_rows(out) or _wide_rows(x),
        a.stride() == (0, 0), k % bk == 0, static_k,
        1 if x is None else index.numel() // x.shape[0], n <= bn and not split,
        flat_grid, sum_routes, n % bn == 0, half_tile, grouped_in, grouped_out, bm, bn, bk,
        num_warps=warps, num_stages=stages,
    )


@triton.jit
def _combine_kernel(
    src, weights, out, tokens, n, stride_r, stride_wt, stride_wr, stride_out,
    FAN_IN: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr,
):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = (t[:, None] < tokens) & (cols[None, :] < n)
    acc = tl.zeros((BT, BN), tl.float32)
    for i in range(FAN_IN):
        values = tl.load(src + (t[:, None] * FAN_IN + i) * stride_r + cols[None, :],
                         mask=mask, other=0.).to(tl.float32)
        if weights is not None:
            g = tl.load(weights + t * stride_wt + i * stride_wr, mask=t < tokens, other=0.)
            values *= g.to(tl.float32)[:, None]
        acc += values
    tl.store(out + t[:, None].to(tl.int64) * stride_out + cols[None, :], acc, mask=mask)


def _project_reduce(a, b, index, out_index, plan, bm, op, shape, dtype, weights=None, *,
                    x=None, dgate=None, grad_fan_in=1, grouped_in=False):
    # Split the output features, never the reduction. Each route is computed
    # once and the final sum keeps a single FP32 accumulator per element.
    a = a.flatten(end_dim=-2)
    routes = index.numel()
    n = b.shape[2]
    tokens = math.prod(shape[:-1])
    fan_in = routes // tokens
    # High-fan-in SwitchHead dX on sm80. Each group of programs updates
    # the same 64 columns across tokens, saving a full write/read of all
    # route activations. Keep the regular reduction for deterministic runs.
    if (
        fan_in >= 32 and weights is None and out_index is None and bm == 128
        and b.shape[1] == 64 and n % 128 == 0 and n // 64 <= 65535
        and tokens * n * 4 <= _ROUTE_BUFFER_BYTES and tokens <= 16384
        and dtype == torch.bfloat16 and op == tl.bfloat16 and a.stride(1) != 0
        and _capability(a.device) == (8, 0)
        and not torch.are_deterministic_algorithms_enabled()
    ):
        acc = torch.zeros((tokens, n), device=a.device, dtype=torch.float32)
        _expert_matmul(a, b, acc, index, None, plan, bm, op, sum_routes=fan_in, grouped_in=grouped_in)
        return acc.to(dtype).view(shape)
    out = torch.empty(shape, device=a.device, dtype=dtype)
    flat = out.view(-1, n)
    if fan_in == 1 and weights is None:
        _expert_matmul(a, b, flat, index, out_index, plan, bm, op, grouped_in=grouped_in)
        return out
    if weights is not None:
        weights = weights.reshape(tokens, fan_in)
    # Target 512 MiB, allowing at least one tile on very long sequences.
    # Exactly 2**31 elements still fit (the last index is 2**31 - 1).
    max_elements = _ROUTE_BUFFER_BYTES // out.element_size()
    if cvmm_use_lowmem_grouped_backward and fan_in >= cvmm_lowmem_min_top_k and cvmm_lowmem_chunk_size > 0:
        max_elements = min(max_elements, tokens * n * cvmm_lowmem_chunk_size)
    chunk = min(n, max(128, max_elements // routes // 128 * 128), 2**31 // routes)
    while True:
        try:
            scratch = torch.empty((routes, chunk), device=a.device, dtype=dtype)
            break
        except torch.OutOfMemoryError:
            if chunk == 1:
                raise
            chunk //= 2
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        width = stop - start
        buf = scratch if width == chunk else scratch[:, :width]
        _expert_matmul(
            a, b if chunk == n else b[:, :, start:stop], buf, index, out_index, plan, bm, op,
            x=None if x is None else x[:, start:stop], dgate=dgate, fan_in=grad_fan_in, split=chunk < n,
            grouped_in=grouped_in,
        )
        grid = (triton.cdiv(tokens, 8), triton.cdiv(width, 256))
        _launch(
            _combine_kernel, grid, (buf, weights, flat if chunk == n else flat[:, start:stop]),
            tokens, width, chunk,
            *((0, 0) if weights is None else weights.stride()), n,
            fan_in, 8, 256, num_warps=8,
        )
    return out


@triton.jit
def _expert_matvec_kernel(dy, w, table, m, n, se, sm, sn, sy, OP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    # The upstream vector is shared by all tokens. Multiply it by each
    # expert once and leave the results in a small [experts, features] table.
    e = tl.program_id(1)
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, n, BN):
        k = start + tl.arange(0, BN)
        wp = w + e.to(tl.int64) * se + row[:, None] * sm + k[None, :] * sn
        v = tl.load(wp, mask=(row[:, None] < m) & (k[None, :] < n), other=0.)
        grad = tl.load(dy + k * sy, mask=k < n, other=0.)
        acc += v.to(OP).to(tl.float32) * grad[None, :].to(OP).to(tl.float32)
    tl.store(table + e * m + row, tl.sum(acc, 1), mask=row < m)


@triton.jit
def _gather_matvec_kernel(table, raw, x, gate, dx, dg, tokens, m, stride_xm, stride_xn, stride_g,
                          OP: tl.constexpr, FAN: tl.constexpr, ONE_COL: tl.constexpr,
                          BT: tl.constexpr, BM: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    col = tl.program_id(1) * BM + tl.arange(0, BM)
    mask = (t[:, None] < tokens) & (col[None, :] < m)
    if dg is not None:
        xp = x + t[:, None].to(tl.int64) * stride_xm + col[None, :] * stride_xn
        xv = tl.load(xp, mask=mask, other=0.).to(tl.float32)
    acc = tl.zeros((BT, BM), tl.float32)
    for i in range(FAN):
        route = t * FAN + i
        expert = tl.load(raw + route, mask=t < tokens, other=0)
        v = tl.load(table + expert[:, None] * m + col[None, :], mask=mask, other=0.).to(tl.float32)
        if dg is not None:
            grad = tl.sum(v * xv, 1)
            if ONE_COL:
                tl.store(dg + route, grad, mask=t < tokens)
            else:
                tl.atomic_add(dg + route, grad, mask=t < tokens, sem="relaxed")
        if dx is not None:
            if gate is not None:
                weight = tl.load(gate + route * stride_g, mask=t < tokens, other=0.)
                v *= weight.to(OP).to(tl.float32)[:, None]
            acc += v
    if dx is not None:
        if gate is not None:
            acc = acc.to(OP).to(tl.float32)
        tl.store(dx + t[:, None].to(tl.int64) * m + col[None, :], acc, mask=mask)


def _broadcast_dx(dy, keys, xf, raw, weights, dg, need_x, op, op_type):
    experts, m, n = keys.shape
    table = torch.empty((experts, m), device=xf.device, dtype=xf.dtype if weights is None else op_type)
    bm, bn = (2, 1024) if n >= 1024 else (16, min(256, triton.next_power_of_2(n)))
    _launch(
        _expert_matvec_kernel, (triton.cdiv(m, bm), experts), (dy, keys, table), m, n, *keys.stride(), dy.stride(-1), op, bm, bn,
    )
    dx = torch.empty(xf.shape, device=xf.device, dtype=xf.dtype) if need_x else None
    gate = None if weights is None else weights.flatten()
    tokens = xf.shape[0]
    bm = 128 if m <= 128 else 256
    _launch(
        _gather_matvec_kernel, (triton.cdiv(tokens, 8), triton.cdiv(m, bm)),
        (table, raw.contiguous(), xf, gate, dx, dg), tokens, m,
        *xf.stride(), 0 if gate is None else gate.stride(0),
        op, raw.numel() // tokens, m <= bm, 8, bm, num_warps=4,
    )
    return dx


def _expert_backward(ctx, grad_output, x, keys, sel_index, out_index, weights, plan, raw):
    need_x, need_w, need_gate = ctx.needs_input_grad[0], ctx.needs_input_grad[4], ctx.needs_input_grad[6]
    bm = ctx.block_m
    op = ctx.op
    dw = dx = dg = None
    if need_x or need_gate:
        route = sel_index if out_index is None else out_index
        xf = x.flatten(end_dim=-2)
        fan_in = 1 if weights is None else weights.shape[-1]
        if need_gate:
            dg = torch.zeros(weights.numel(), device=x.device, dtype=torch.float32)
        # Reuse a single projected vector per expert for losses that expand
        # the upstream gradient across tokens. Bound the table at 8 MiB.
        if (grad_output.ndim >= 2 and grad_output.stride(-2) == 0
                and all(s == 0 or size == 1 for s, size in zip(grad_output.stride()[:-1], grad_output.shape[:-1]))
                and raw.numel() == route.numel() and raw.numel() >= 16 * keys.shape[0]
                and keys.shape[0] * keys.shape[1] <= 2**21):
            dx = _broadcast_dx(grad_output, keys, xf, raw, weights, dg, need_x, op, ctx.op_type)
            if need_x:
                dx = dx.view_as(x)
        elif need_x and route.numel() != xf.shape[0]:
            # Several routes feed the same input. Combine the unweighted
            # products in FP32, rounding gates to the matmul precision.
            dtype = ctx.op_type if weights is not None else x.dtype
            dx = _project_reduce(
                grad_output, keys.transpose(1, 2), route, None, plan, bm, op, x.shape, dtype,
                None if weights is None else weights.to(dtype),
                x=xf if need_gate else None, dgate=dg, grad_fan_in=fan_in,
            ).to(x.dtype)
        else:
            # One input per route, so the epilogue can apply the gate directly.
            dx = torch.empty(xf.shape, device=x.device, dtype=x.dtype) if need_x else None
            _expert_matmul(
                grad_output.flatten(end_dim=-2), keys.transpose(1, 2), dx, route, None, plan, bm, op,
                x=xf if need_gate else None, gate=weights.flatten() if need_x and weights is not None else None,
                dgate=dg, fan_in=fan_in,
            )
            if need_x:
                dx = dx.view_as(x)
        if need_gate:
            dg = dg.view_as(weights).to(weights.dtype)
    # Release the route buffer before allocating the full weight gradient.
    if need_w:
        dw = _expert_dw(x, grad_output, keys, sel_index, out_index, plan, weights, op)
    return dx, None, None, None, dw, None, dg


class CVMM(torch.autograd.Function):
    warned = False

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        raw_sel: torch.Tensor,
        sel_index: torch.Tensor,
        sel: torch.Tensor,
        keys: torch.Tensor,
        out_index: Optional[torch.Tensor] = None,
        reduction_weight: Optional[torch.Tensor] = None
    ):
        out_type = get_dtype()
        routes = sel.numel()
        experts = keys.shape[0]
        ctx.op_type = out_type
        ctx.block_m = 0
        if (
            cvmm_use_expert_schedule and cvmm_use_triton_expert_offsets
            and x.is_cuda and _capability(x.device)[0] >= 8
            and 0 < routes < 2**30 and 0 < experts <= 65535
            and 0 < x.shape[-1] == keys.shape[1] and keys.shape[2] > 0
            and (cvmm_use_route_sum or out_index is None)
            and (reduction_weight is None or (cvmm_use_weighted_reduce and not cvmm_use_fast_weighted_store))
        ):
            if sel_index.numel() != routes or (out_index is not None and out_index.numel() != routes):
                raise ValueError("Expected one index per route")
            if reduction_weight is not None and reduction_weight.numel() != routes:
                raise ValueError("Expected one reduction weight per route")
            rows = x.numel() // x.shape[-1]
            if not rows or routes % rows or (out_index is None and rows != routes):
                raise ValueError("Input rows must match the selector's token or route count")
            ctx.op = (tl.float32, tl.float16, tl.bfloat16)[dtype_to_type_id(out_type)]
            ctx.block_m = 64 if routes < 64 * experts or out_type == torch.float32 else 128
            plan = _expert_schedule(sel, experts, ctx.block_m)
            ctx.save_for_backward(x, keys, sel_index, out_index, reduction_weight, plan, raw_sel)
            shape = sel.shape if reduction_weight is None else reduction_weight.shape[:-1]
            bm = ctx.block_m
            # SwitchHead value projections reuse each 64-column weight
            # tile across more rows. Keep the 128-row schedule for dX.
            if (bm == 128 and reduction_weight is None and keys.shape[2] == 64
                    and keys.shape[1] >= 1024 and routes >= 512 * experts
                    and x.element_size() == 2 and _capability(x.device) == (8, 0)):
                bm = 256
                plan = _expert_schedule(sel, experts, bm)
            return _project_reduce(
                x, keys, sel_index, out_index, plan, bm, ctx.op,
                (*shape, keys.shape[2]), out_type, reduction_weight,
            )

        create_kernels()
        ctx.save_for_backward(x, keys, raw_sel, sel, sel_index, out_index, reduction_weight)

        if out_index is None:
            # A real index is a vector even for one route. Use rank to
            # signal its absence without reading a device scalar on the host.
            out_index = sel_index.new_empty(())

        use_fast_weighted_store = (
            reduction_weight is not None and
            out_index.ndim == 0 and
            cvmm_use_fast_weighted_store and
            cvmm_weighted_store_call is not None and
            x.is_cuda and
            x.shape[:-1] == reduction_weight.shape and
            reduction_weight.shape[-1] <= cvmm_fast_weighted_store_max_top_k and
            out_type == torch.bfloat16
        )

        if use_fast_weighted_store:
            res = cvmm_weighted_store_call(x, sel_index, sel, keys, reduction_weight, out_type, out_type)
        else:
            res = cvmm_triton_call(x, sel_index, sel, keys, out_type, out_index, out_type)

            if reduction_weight is not None:
                res = res.view(*reduction_weight.shape, res.shape[-1])
                if cvmm_use_weighted_reduce and res.is_cuda and cvmm_weighted_reduce_call is not None:
                    res = cvmm_weighted_reduce_call(res, reduction_weight)
                else:
                    res = (reduction_weight.unsqueeze(-2).type_as(res) @ res).squeeze(-2)

        ctx.keys_type = keys.dtype
        ctx.dtype = out_type
        return res

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.block_m:
            return _expert_backward(ctx, grad_output, *ctx.saved_tensors)
        x, keys, raw_sel, sel, sel_index, out_index, reduction_weight = ctx.saved_tensors
        keys_dt = keys

        need_grad_x = ctx.needs_input_grad[0]
        need_grad_keys = ctx.needs_input_grad[4]
        need_grad_reduction_weight = ctx.needs_input_grad[6] and reduction_weight is not None

        out_index_is_none = False
        if out_index is None:
            out_index_is_none = True
            out_index = sel_index.new_empty(())

        top_k = raw_sel.shape[-1] if raw_sel.ndim > 0 else 1
        grad_w = None
        grad_x = None
        grad_w_off = None

        can_grouped_backward = (
            reduction_weight is None and
            not out_index_is_none and
            top_k > 1 and
            (need_grad_x or need_grad_keys)
        )
        use_lowmem_grouped_backward = False
        if can_grouped_backward:
            total_routes = sel.numel()
            op_bytes = torch.finfo(ctx.op_type).bits // 8
            use_lowmem_grouped_backward = (
                cvmm_use_lowmem_grouped_backward and
                need_grad_x and
                top_k >= cvmm_lowmem_min_top_k
            )
            if use_lowmem_grouped_backward:
                tokens = total_routes // top_k
                chunk_routes = tokens * _cvmm_lowmem_chunk_size(top_k)
                grouped_bytes = 0
                if need_grad_keys:
                    grouped_bytes += total_routes * grad_output.shape[-1] * op_bytes
                    grouped_bytes += keys_dt.numel() * torch.finfo(torch.float32).bits // 8
                if need_grad_x:
                    grouped_bytes += x.numel() * x.element_size()
                    grouped_bytes += total_routes * sel.element_size()
                    grouped_bytes += chunk_routes * (x.shape[-1] + grad_output.shape[-1]) * op_bytes
                    grouped_bytes += chunk_routes * (sel.element_size() + sel_index.element_size())
            else:
                grouped_bytes = total_routes * (x.shape[-1] + grad_output.shape[-1]) * op_bytes
                if need_grad_keys:
                    grouped_bytes += keys_dt.numel() * torch.finfo(torch.float32).bits // 8
                if need_grad_x:
                    grouped_bytes += total_routes * out_index.element_size()

            free_vram, total_vram = torch.cuda.mem_get_info(x.device)
            reserve_bytes = max(total_vram // 20, 512 * 1024 * 1024)
            scratch_limit = max(free_vram - reserve_bytes, 0) // 2
            if grouped_bytes <= scratch_limit:
                can_grouped_backward = True
            else:
                allocator_slack = torch.cuda.memory_reserved(x.device) - torch.cuda.memory_allocated(x.device)
                available_vram = free_vram + max(allocator_slack, 0)
                scratch_limit = max(available_vram - reserve_bytes, 0) // 2
                can_grouped_backward = grouped_bytes <= scratch_limit

        if can_grouped_backward:
            grouped_backward_call = cvmm_grouped_backward_lowmem_call if use_lowmem_grouped_backward else cvmm_grouped_backward_call
            try:
                grad_x, grad_w = grouped_backward_call(
                    x,
                    out_index,
                    sel,
                    grad_output,
                    keys_dt,
                    keys_dt.shape[0],
                    ctx.keys_type,
                    ctx.dtype,
                    top_k,
                    need_grad_x,
                    need_grad_keys
                )
            except torch.OutOfMemoryError:
                grad_x = None
                grad_w = None

        if need_grad_keys and grad_w is None and reduction_weight is not None:
            route_index = sel_index if out_index_is_none else out_index
            try:
                grad_w = cvmm_grouped_backward_weighted_w_call(
                    x,
                    sel_index,
                    route_index,
                    sel,
                    grad_output,
                    reduction_weight,
                    keys_dt.shape[0],
                    ctx.keys_type,
                    ctx.dtype,
                    reduction_weight.shape[-1],
                )
            except torch.OutOfMemoryError:
                grad_w = None

        if need_grad_keys and grad_w is None:
            # Backward for weight
            grad_w = cvmm_triton_backward(
                x,
                sel_index,
                sel,
                grad_output,
                keys_dt.shape[0],
                ctx.keys_type,
                ctx.dtype,
                out_index=out_index,
                reduction_weight=reduction_weight,
                reduce_size=1 if reduction_weight is None else reduction_weight.shape[-1]
            )

        need_weighted_x_work = (need_grad_x and grad_x is None) or (need_grad_reduction_weight and grad_w_off is None)
        if need_weighted_x_work and reduction_weight is not None and out_index_is_none and x.shape[:-1] == reduction_weight.shape:
            try:
                grad_x, grad_w_off = cvmm_weighted_route_bwd_x_call(
                    x,
                    sel_index,
                    sel,
                    grad_output,
                    keys_dt,
                    reduction_weight,
                    ctx.op_type,
                    need_grad_x,
                    need_grad_reduction_weight,
                )
            except torch.OutOfMemoryError:
                grad_x = None
                grad_w_off = None

        need_weighted_x_work = (need_grad_x and grad_x is None) or (need_grad_reduction_weight and grad_w_off is None)
        if need_weighted_x_work:
            bw_index = sel_index if out_index_is_none else out_index
            bw_index_out = sel_index.new_empty(())
            if reduction_weight is not None:
                # Hack the output indices to emulate repeats.
                bw_index_out = bw_index
                bw_index = bw_index // reduction_weight.shape[-1]

            can_reduce_routes = reduction_weight is None and need_grad_x and not out_index_is_none and top_k > 1
            grad_x_elements = x.numel()
            use_atomic_reduction = can_reduce_routes and grad_x_elements <= 16 * 1024 * 1024
            use_route_accumulation = can_reduce_routes and not use_atomic_reduction and x.shape[-1] <= 64

            if use_atomic_reduction:
                grad_x = cvmm_triton_reduction_call(
                    grad_output,
                    bw_index,
                    sel,
                    keys_dt.transpose(1, 2),
                    ctx.op_type,
                    x.dtype,
                    top_k
                )
            elif use_route_accumulation:
                route_sel, route_sel_index = raw_sel.reshape(-1, top_k).transpose(0, 1).sort(dim=1)
                grad_output_routes = grad_output.flatten(end_dim=-3)
                grad_x = torch.empty((grad_output_routes.shape[0], x.shape[-1]), device=x.device, dtype=x.dtype)
                keys_t = keys_dt.transpose(1, 2)
                for route in range(route_sel.shape[0]):
                    cvmm_triton_accumulate_call(
                        grad_output_routes[:, route, :],
                        route_sel_index[route],
                        route_sel[route],
                        keys_t,
                        grad_x,
                        ctx.op_type,
                        route != 0
                    )
            else:
                grad_x_full = cvmm_triton_call(
                    grad_output,
                    bw_index,
                    sel,
                    keys_dt.transpose(1, 2),
                    x.dtype if reduction_weight is None else ctx.op_type,
                    bw_index_out,
                    ctx.op_type
                )

                grad_x_full = grad_x_full.view(*x.shape[:-1], -1, x.shape[-1])
                if reduction_weight is not None:
                    if need_grad_x:
                        weights = reduction_weight.view(*grad_x_full.shape[:-1]).type_as(grad_x_full)
                        if grad_x_full.shape[-2] == 1:
                            grad_x = grad_x_full.squeeze(-2) * weights.squeeze(-1).unsqueeze(-1)
                        else:
                            grad_x = (weights.unsqueeze(-2) @ grad_x_full).squeeze(-2)
                    if need_grad_reduction_weight:
                        grad_w_off = (grad_x_full.type_as(reduction_weight) @ x.unsqueeze(-1).type_as(reduction_weight)).squeeze(-1).view_as(reduction_weight)
                elif need_grad_x and grad_x_full.shape[-2] != 1:
                    grad_x = grad_x_full.sum(-2)
                elif need_grad_x:
                    grad_x = grad_x_full

            if grad_x is not None:
                grad_x = grad_x.to(x.dtype).view_as(x)

        return grad_x, None, None, None, grad_w, None, grad_w_off


_torch_22 = version.parse(torch.__version__) >= version.parse("2.2.0")


def cvmm(x: torch.Tensor, sel: Union[torch.Tensor, CVMMSel], keys: torch.Tensor):
    # Torch 2.2 on Volta GPUs is broken.
    major, minor = _capability(x.device)
    if _torch_22 and major == 7 and minor < 5 and torch.is_autocast_enabled():
        print("------------------------------- ERROR -------------------------------")
        print("ERROR: PyTorch >= 2.2 with AMP is be broken on Volta GPUs.")
        print("Triton kernels returns zeroes only. Please downgrade to 2.1 series.")
        print("Alternatively, disable mixed precision training")
        print("See: https://github.com/pytorch/pytorch/issues/127157")
        print("---------------------------------------------------------------------")
        raise RuntimeError("PyTorch >= 2.2 Triton with AMP is to be broken on Volta GPUs.")

    if not isinstance(sel, CVMMSel):
        sel = cvmm_prepare_sel(sel, keys.shape[0])

    return CVMM.apply(x, sel.raw_sel, sel.sel_index, sel.sel, keys, sel.out_index, sel.reduction_weight)


def cvmm_prepare_sel2(
    sel: Union[torch.Tensor, CVMMSel], w: Optional[torch.Tensor] = None,
    route_input: bool = False, *, n_experts: Optional[int] = None,
) -> CVMMSel:
    """Prepare a top-k selector. Supply the expert count to enable GPU counting sort.

    Expert IDs must be in [0, n_experts). The fast path returns int32 indices
    and can vary the order of routes within an expert.
    """
    if isinstance(sel, CVMMSel):
        if route_input:
            route_index = sel.out_index if sel.out_index is not None else sel.sel_index
            return CVMMSel(sel.raw_sel, sel.sel, route_index, None, w)
        return CVMMSel(sel.raw_sel, sel.sel, sel.sel_index, sel.out_index, w)

    if _can_count_routes(sel, n_experts):
        return _count_routes(sel, n_experts, w, route_input)

    n_per_batch = sel.shape[-1]
    fsel = sel.flatten().to(torch.int32)
    ssel, sel_index = fsel.sort()

    if route_input:
        return CVMMSel(fsel.view_as(sel), ssel.view_as(sel), sel_index, None, w)

    in_index = torch.div(sel_index, n_per_batch, rounding_mode="trunc")
    return CVMMSel(fsel.view_as(sel), ssel.view_as(sel), in_index, sel_index, w)


def _can_count_routes(sel, n_experts):
    return (
        n_experts is not None and 1 <= n_experts <= 1024
        and sel.dtype in (torch.int32, torch.int64)
        # Large selectors scatter one packed (expert, route) per row.
        and 8192 <= sel.numel() <= 2**32 // max(128, triton.next_power_of_2(n_experts))
        and cvmm_use_expert_schedule and cvmm_use_triton_expert_offsets
        and sel.is_cuda and sel.is_contiguous() and hasattr(tl, "histogram")
        and _capability(sel.device)[0] >= 8
        and not torch.are_deterministic_algorithms_enabled()
    )


@triton.jit
def _route_histogram(sel, raw, counts, routes, experts, B: tl.constexpr, E: tl.constexpr):
    group = tl.program_id(0)
    row = group * B + tl.arange(0, B)
    ids = tl.load(sel + row, mask=row < routes, other=-1).to(tl.int32)
    if raw is not None:
        tl.store(raw + row, ids, mask=row < routes)
    # Negative IDs are ignored by histogram. Count only valid routes, so
    # the global prefix also checks the user-supplied number of experts.
    hist = tl.histogram(tl.where(ids < experts, ids, -1), E)
    tl.store(counts + group * E + tl.arange(0, E), hist)


@triton.jit
def _route_group_offsets(counts, totals, groups, E: tl.constexpr, G: tl.constexpr, P: tl.constexpr):
    # Scan groups independently for each expert. Each group gets its own
    # counter, avoiding a single hot atomic address for popular experts.
    e = tl.program_id(0) * P + tl.arange(0, P)
    g = tl.arange(0, G)
    p = counts + e[:, None] + g[None, :] * E
    h = tl.load(p, mask=g[None, :] < groups, other=0)
    tl.store(p, tl.cumsum(h, 1) - h, mask=g[None, :] < groups)
    tl.store(totals + e, tl.sum(h, 1))


@triton.jit
def _route_expert_offsets(totals, routes, E: tl.constexpr):
    e = tl.arange(0, E)
    counts = tl.load(totals + e)
    tl.store(totals + e, tl.cumsum(counts, 0) - counts)
    tl.store(totals + E, tl.sum(counts, 0) == routes)


@triton.jit
def _route_scatter(raw, counters, offsets, sorted_ids, route_idx, token_idx,
                   routes, experts, B: tl.constexpr, E: tl.constexpr, K: tl.constexpr,
                   R: tl.constexpr, SHIFT: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    ids = tl.load(raw + row, mask=row < routes, other=-1).to(tl.int32)
    valid = (ids >= 0) & (ids < experts)
    start = tl.load(offsets + ids, mask=valid, other=0)
    group = tl.program_id(0) // (B // R)
    local = tl.atomic_add(counters + group * E + ids, 1, mask=valid, sem="relaxed")
    pos = start + local
    if SHIFT:
        # One irregular store instead of three. Unpack in place in a
        # separate pass where all reads and writes are contiguous.
        tl.store(route_idx + pos, row | (ids << SHIFT), mask=valid)
    else:
        tl.store(route_idx + pos, row, mask=valid)
        if sorted_ids is not None:
            tl.store(sorted_ids + pos, ids, mask=valid)
        if token_idx is not None:
            tl.store(token_idx + pos, row // K, mask=valid)


@triton.jit
def _route_unpack(route_idx, sorted_ids, token_idx, routes, K: tl.constexpr, SHIFT: tl.constexpr):
    pos = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    valid = pos < routes
    packed = tl.load(route_idx + pos, mask=valid, other=0).to(tl.uint32)
    row = packed & ((1 << SHIFT) - 1)
    tl.store(route_idx + pos, row, mask=valid)
    tl.store(sorted_ids + pos, packed >> SHIFT, mask=valid)
    if token_idx is not None:
        tl.store(token_idx + pos, row // K, mask=valid)


def _count_routes(sel, n_experts, weights, route_input, *, plan_bm=0):
    routes = sel.numel()
    block = 2048 if routes <= 524288 else (4096 if routes <= 2**22 else 8192)
    groups = triton.cdiv(routes, block)
    per_scan = 4 if groups <= 2048 else 1
    bins = max(128, triton.next_power_of_2(n_experts))
    counts = torch.empty((groups, bins), device=sel.device, dtype=torch.int32)
    offsets = counts.new_empty(bins + 1)
    # The paired FFN only consumes a permutation and the tile schedule.
    # The prefix scan already found every boundary needed by that schedule.
    raw = None if plan_bm else counts.new_empty(sel.shape)
    sorted_ids = None if plan_bm else torch.empty_like(raw)
    route_idx = counts.new_empty(routes)
    token_idx = None if route_input else torch.empty_like(route_idx)
    k = 1 if route_input else sel.shape[-1]
    shift = (routes - 1).bit_length() if not plan_bm and routes >= 131072 else 0
    scatter_block = 512 if routes >= 131072 else 128
    _launch(_route_histogram, (groups,), (sel, raw, counts), routes, n_experts, block, bins)
    _launch(
        _route_group_offsets, (bins // per_scan,), (counts, offsets),
        groups, bins, triton.next_power_of_2(groups), per_scan,
    )
    _launch(_route_expert_offsets, (1,), (offsets,), routes, bins)
    torch._assert_async(offsets[-1], "Expert ID outside [0, n_experts)")
    _launch(
        _route_scatter, (triton.cdiv(routes, scatter_block),),
        (sel if raw is None else raw, counts, offsets, sorted_ids, route_idx, token_idx),
        routes, n_experts, block, bins, k, scatter_block, shift,
    )
    if plan_bm:
        return route_idx, _expert_schedule(sel, n_experts, plan_bm, offsets=offsets)
    if shift:
        _launch(_route_unpack, (triton.cdiv(routes, 1024),), (route_idx, sorted_ids, token_idx), routes, k, shift)
    if route_input:
        return CVMMSel(raw, sorted_ids, route_idx, None, weights)
    return CVMMSel(raw, sorted_ids, token_idx, route_idx, weights)


@triton.jit
def _topk_softmax_kernel(logits, weights, ids, E: tl.constexpr, K: tl.constexpr,
                         BE: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BE)
    vals = tl.load(logits + row * E + col, mask=col < E, other=-float("inf")).to(tl.float32)
    # BF16 converts exactly to FP32 with the low 16 bits clear. Map the
    # high half to signed integer order and break ties by lower expert ID.
    # A single warp max then finds both the value and its index.
    bits = vals.to(tl.int32, bitcast=True)
    bits = tl.where(vals == 0.0, 0, bits)
    bits = tl.where(vals != vals, 0x7fc00000, bits)
    key = tl.where(bits < 0, bits ^ 0x7fff0000, bits) | (65535 - col)
    key = tl.where(col < E, key, -2147483648)
    lane = tl.arange(0, BK)
    selected = tl.full((BK,), -2147483648, tl.int32)
    for i in tl.static_range(K):
        best = tl.max(key, 0)
        key = tl.where(key == best, -2147483648, key)
        selected = tl.where(lane == i, best, selected)

    expert = 65535 - (selected & 65535)
    unpacked = tl.where(selected < 0, selected ^ 0x7fff0000, selected) & -65536
    scores = tl.where(lane < K, unpacked.to(tl.float32, bitcast=True), -float("inf"))
    probs = tl.exp(scores - tl.max(scores, 0))
    probs = probs / tl.sum(probs, 0)
    tl.store(weights + row * K + lane, probs, mask=lane < K)
    tl.store(ids + row * K + lane, expert, mask=lane < K)


@triton.jit
def _topk_softmax_backward(weights, ids, grad, out, rows, E: tl.constexpr, K: tl.constexpr,
                           BK: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    lane = tl.arange(0, BK)
    pos = row[:, None] * K + lane[None, :]
    valid = (row[:, None] < rows) & (lane[None, :] < K)
    w = tl.load(weights + pos, mask=valid, other=0.)
    g = tl.load(grad + pos, mask=valid, other=0.)
    expert = tl.load(ids + pos, mask=valid, other=0)
    dx = w * (g - tl.sum(g * w, 1)[:, None])
    tl.store(out + row[:, None] * E + expert, dx, mask=valid)


class _TopKSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, k):
        experts = logits.shape[-1]
        rows = logits.numel() // experts
        shape = (*logits.shape[:-1], k)
        weights = logits.new_empty(shape, dtype=torch.float32)
        ids = logits.new_empty(shape, dtype=torch.int32)
        _launch(
            _topk_softmax_kernel, (rows,), (logits, weights, ids),
            experts, k, triton.next_power_of_2(experts), triton.next_power_of_2(k), num_warps=1,
        )
        ctx.save_for_backward(weights, ids)
        ctx.experts = experts
        return weights, ids

    @staticmethod
    def backward(ctx, grad, _):
        weights, ids = ctx.saved_tensors
        k = ids.shape[-1]
        rows = ids.numel() // k
        dx = weights.new_zeros((*ids.shape[:-1], ctx.experts), dtype=torch.bfloat16)
        _launch(
            _topk_softmax_backward, (triton.cdiv(rows, 64),), (weights, ids, grad.contiguous(), dx),
            rows, ctx.experts, k, triton.next_power_of_2(k), 64,
        )
        return dx, None


def cvmm_topk(logits: torch.Tensor, k: int):
    """Return FP32 softmax weights and int32 expert IDs for the top k logits.

    For gates renormalized after top-k, softmax needs only the winning logits.
    The BF16 fast path favors the lower expert ID when logits tie.
    """
    if (logits.is_cuda and logits.dtype == torch.bfloat16 and logits.is_contiguous()
            and logits.ndim >= 1 and 1 <= k <= min(logits.shape[-1], 16)
            and logits.shape[-1] <= 1024 and 0 < logits.numel() < 2**31
            and _capability(logits.device)[0] >= 8):
        return _TopKSoftmax.apply(logits, k)
    values, ids = logits.topk(k, dim=-1)
    return torch.softmax(values.float(), dim=-1), ids.int()


@triton.jit
def _gelu_gate_backward(v, dh, route, gate, h, dg, rows, width,
                        NEED_DV: tl.constexpr, B: tl.constexpr, H: tl.constexpr):
    # Rebuild the activation for dW while computing the gate gradient and
    # applying the exact GELU derivative. Each program owns complete rows.
    row = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, H)
    valid = row < rows
    r = tl.load(route + row, mask=valid, other=0)
    mask = valid[:, None] & (col[None, :] < width)
    pos = row[:, None] * width + col[None, :]
    value = tl.load(v + pos, mask=mask, other=0.).to(tl.float32)
    if dh is not None:
        grad = tl.load(dh + pos, mask=mask, other=0.)
    cdf = 0.5 * (1. + tl.erf(value * 0.7071067811865476))
    activation = value * cdf
    if h is not None or NEED_DV:
        weights = tl.load(gate + r, mask=valid, other=0.)
    if h is not None:
        # dW = (gate * GELU(v)).T @ dY. Scale each hidden row once,
        # before BF16 rounding, instead of scaling dY in every dW tile.
        tl.store(h + pos, activation * weights.to(tl.float32)[:, None], mask=mask)
    if dg is not None:
        dot = tl.sum(activation.to(tl.bfloat16).to(tl.float32) * grad.to(tl.float32), 1)
        tl.store(dg + r, dot, mask=valid)
    if NEED_DV:
        deriv = cdf + (value * 0.3989422804014327) * tl.exp(-0.5 * value * value)
        scaled = (grad * weights.to(tl.bfloat16)[:, None]).to(tl.bfloat16)
        # This private gradient buffer is dead once its rows have been
        # consumed here. Reuse it for the input to the up projection's backward.
        tl.store(dh + pos, scaled.to(tl.float32) * deriv, mask=mask)


def _grouped_up(x, w, route, plan, bm, k):
    out = x.new_empty((route.numel(), w.shape[-1]))
    _expert_matmul(x.reshape(-1, w.shape[1]), w, out, route, None, plan, bm, tl.bfloat16,
                   fan_in=k, grouped_out=True)
    return out


# Separate autograd nodes let PyTorch free the preactivation and the down
# projection's temporary tensors before allocating the up weight gradient.
class _GroupedUp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, route, plan, bm, k):
        ctx.save_for_backward(x, w, route, plan)
        ctx.bm, ctx.k = bm, k
        return _grouped_up(x, w, route, plan, bm, k)

    @staticmethod
    def backward(ctx, grad):
        x, w, route, plan = ctx.saved_tensors
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = _project_reduce(grad, w.transpose(1, 2), route, None, plan, ctx.bm,
                                 tl.bfloat16, x.shape, x.dtype, grouped_in=True)
        if ctx.needs_input_grad[1]:
            dw = _expert_dw(x, grad, w, route, None, plan, None, tl.bfloat16, grouped_k=ctx.k)
        return dx, dw, None, None, None, None


class _GroupedGeluDown(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, w, gate, route, plan, bm, x, w_up):
        # For recomputation, keep references to the inputs _GroupedUp
        # already saves. The gradient still flows through v alone.
        ctx.save_for_backward(v if x is None else None, w, gate, route, plan, x, w_up)
        ctx.bm = bm
        return _project_reduce(
            torch.nn.functional.gelu(v), w, route, None, plan, bm, tl.bfloat16,
            (*gate.shape[:-1], w.shape[2]), v.dtype, gate, grouped_in=True,
        )

    @staticmethod
    def backward(ctx, grad):
        v, w, gate, route, plan, x, w_up = ctx.saved_tensors
        need_v, need_w, need_gate = ctx.needs_input_grad[:3]
        k = gate.shape[-1]
        if v is None:
            v = _grouped_up(x, w_up, route, plan, ctx.bm, k)
        dh = dw = None
        if need_v or need_gate:
            dh = torch.empty_like(v)
            _expert_matmul(grad.reshape(-1, w.shape[-1]), w.transpose(1, 2), dh, route,
                           None, plan, ctx.bm, tl.bfloat16, fan_in=k, grouped_out=True)
        h = torch.empty_like(v) if need_w else None
        dv = dh if need_v else None
        dg = torch.empty_like(gate) if need_gate else None
        rows, width = v.shape
        bh = triton.next_power_of_2(width)
        block = 1024 // bh
        _launch(
            _gelu_gate_backward, (triton.cdiv(rows, block),),
            (v, dh, route, gate, h, dg), rows, width, need_v, block, bh,
        )
        del dh, v
        if need_w:
            dw = _expert_dw(h, grad, w, route, None, plan, gate, tl.bfloat16, grouped_k=k)
        return dv, dw, dg, None, None, None, None, None


def cvmm_ffn(x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
             w_up: torch.Tensor, w_down: torch.Tensor, *, recompute: bool = False):
    """Apply a routed GELU FFN, combining the down projection with the supplied gate weights.

    ids and weights have shape (*x.shape[:-1], top_k). The expert banks
    have shapes (experts, input, hidden) and (experts, hidden, output).
    On the grouped BF16 path, recompute=True rebuilds the preactivation
    in backward, saving two bytes per route per hidden unit.
    """
    experts, d, hidden = w_up.shape
    if (ids.shape != weights.shape or ids.shape[:-1] != x.shape[:-1]
            or x.shape[-1] != d or w_down.shape[:2] != (experts, hidden)):
        raise ValueError("Inconsistent MoE input, routing or expert weight shapes")
    rows = ids.numel()
    k = ids.shape[-1]
    if (cvmm_use_expert_schedule and cvmm_use_triton_expert_offsets
            and cvmm_use_route_sum and cvmm_use_weighted_reduce and not cvmm_use_fast_weighted_store
            and x.is_cuda and _capability(x.device)[0] >= 8
            and x.dtype == torch.bfloat16 and get_dtype() == torch.bfloat16
            and w_up.dtype in (torch.float32, torch.bfloat16) and w_down.dtype in (torch.float32, torch.bfloat16)
            and weights.dtype in (torch.float32, torch.bfloat16)
            and 0 < experts <= 65535 and 0 < hidden <= 1024 and d > 0 and w_down.shape[2] > 0
            and 0 < rows < 2**30 and rows * hidden < 2**31):
        # Keep just the route permutation. Token IDs are route IDs divided by k.
        bm = 64 if rows < 64 * experts else 128
        if _can_count_routes(ids, experts):
            route, plan = _count_routes(ids, experts, None, True, plan_bm=bm)
        else:
            sel = cvmm_prepare_sel2(ids, route_input=True)
            route = sel.sel_index
            plan = _expert_schedule(sel.sel, experts, bm)
        v = _GroupedUp.apply(x, w_up, route, plan, bm, k)
        return _GroupedGeluDown.apply(v, w_down, weights.contiguous(), route, plan, bm,
                                      x.detach() if recompute else None, w_up.detach() if recompute else None)

    sel = cvmm_prepare_sel2(ids, n_experts=experts)
    h = torch.nn.functional.gelu(cvmm(x, sel, w_up))
    return cvmm(h, cvmm_prepare_sel2(sel, weights, route_input=True), w_down)
