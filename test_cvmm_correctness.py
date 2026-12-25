import torch
import torch.nn.functional as F

import cvmm as cvmm_module
from cvmm import cvmm, cvmm_prepare_sel2


def _reference(x, sel, keys, weights=None):
    selected = keys[sel].float()
    if x.shape[:-1] == sel.shape:
        out = (x.float().unsqueeze(-1) * selected).sum(dim=-2)
    else:
        out = (x.float().unsqueeze(-2).unsqueeze(-1) * selected).sum(dim=-2)
    if weights is not None:
        out = (weights.unsqueeze(-1).float() * out).sum(dim=-2)
    return out


def _check_case(weighted: bool, route_input: bool = False):
    torch.manual_seed(1234 + int(weighted) + 17 * int(route_input))
    device = "cuda"
    b, t, d, out_d, n_experts, top_k = 3, 5, 16, 11, 7, 3

    x_shape = (b, t, top_k, d) if route_input else (b, t, d)
    x = torch.randn(*x_shape, device=device, dtype=torch.bfloat16, requires_grad=True)
    keys = torch.randn(n_experts, d, out_d, device=device, dtype=torch.float32, requires_grad=True)
    sel = torch.randint(0, n_experts, (b, t, top_k), device=device)
    weights = None
    if weighted:
        weights = torch.randn(b, t, top_k, device=device, dtype=torch.float32, requires_grad=True)

    sel2 = cvmm_prepare_sel2(sel, weights, route_input=route_input)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        actual = cvmm(x, sel2, keys)
    expected = _reference(x, sel, keys, weights)
    ref_rtol = 5e-2 if route_input else 2e-2
    ref_atol = 1e-1 if route_input else 2e-2
    torch.testing.assert_close(actual.float(), expected.float(), rtol=ref_rtol, atol=ref_atol)

    grad = torch.randn_like(actual.float())
    actual.backward(grad.to(actual.dtype))
    actual_grads = [x.grad.float(), keys.grad.float()]
    if weighted:
        actual_grads.append(weights.grad.float())

    x_ref = x.detach().clone().requires_grad_(True)
    keys_ref = keys.detach().clone().requires_grad_(True)
    weights_ref = None if weights is None else weights.detach().clone().requires_grad_(True)
    expected = _reference(x_ref, sel, keys_ref, weights_ref)
    expected.backward(grad)
    expected_grads = [x_ref.grad.float(), keys_ref.grad.float()]
    if weighted:
        expected_grads.append(weights_ref.grad.float())

    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        grad_rtol = 6e-2 if route_input else 3e-2
        grad_atol = 1e-1 if route_input else 3e-2
        torch.testing.assert_close(actual_grad, expected_grad, rtol=grad_rtol, atol=grad_atol)


def test_unweighted():
    _check_case(False)


def test_weighted():
    _check_case(True)


def test_weighted_route_input():
    _check_case(True, route_input=True)


def test_expert_offsets_kernel():
    cvmm_module.create_kernels()
    old_call = cvmm_module.cvmm_expert_offsets_call
    try:
        for n_experts in (1, 7, 64, 512):
            for total_routes in (1, 13, 1000):
                sel = torch.randint(0, n_experts, (total_routes,), device="cuda", dtype=torch.int32).sort().values
                fast = cvmm_module._cvmm_expert_offsets(sel, n_experts)
                cvmm_module.cvmm_expert_offsets_call = None
                ref = cvmm_module._cvmm_expert_offsets(sel, n_experts)
                cvmm_module.cvmm_expert_offsets_call = old_call
                torch.testing.assert_close(fast.cpu(), ref.cpu(), rtol=0, atol=0)
    finally:
        cvmm_module.cvmm_expert_offsets_call = old_call


def test_top32_lowmem_unweighted():
    torch.manual_seed(2026)
    device = "cuda"
    b, t, d, out_d, n_experts, top_k = 2, 5, 32, 16, 64, 32

    x = torch.randn(b, t, d, device=device, dtype=torch.bfloat16, requires_grad=True)
    keys = torch.randn(n_experts, d, out_d, device=device, dtype=torch.float32, requires_grad=True)
    sel = torch.randint(0, n_experts, (b, t, top_k), device=device)
    old_chunk_size = cvmm_module.cvmm_lowmem_chunk_size
    cvmm_module.cvmm_lowmem_chunk_size = 0
    try:
        sel2 = cvmm_prepare_sel2(sel)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            actual = cvmm(x, sel2, keys)
        expected = _reference(x, sel, keys)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=5e-2, atol=1e-1)

        grad = torch.randn_like(actual.float())
        actual.backward(grad.to(actual.dtype))
        actual_x_grad = x.grad.float()
        actual_keys_grad = keys.grad.float()

        x_ref = x.detach().clone().requires_grad_(True)
        keys_ref = keys.detach().clone().requires_grad_(True)
        expected = _reference(x_ref, sel, keys_ref)
        expected.backward(grad)
        torch.testing.assert_close(actual_x_grad, x_ref.grad.float(), rtol=3e-1, atol=6e-1)
        torch.testing.assert_close(actual_keys_grad, keys_ref.grad.float(), rtol=1e-1, atol=1e-1)
    finally:
        cvmm_module.cvmm_lowmem_chunk_size = old_chunk_size


def test_weighted_route_input_reused_selector():
    torch.manual_seed(1251)
    device = "cuda"
    b, t, d, out_d, n_experts, top_k = 3, 5, 16, 11, 7, 3
    x = torch.randn(b, t, top_k, d, device=device, dtype=torch.bfloat16, requires_grad=True)
    keys = torch.randn(n_experts, d, out_d, device=device, dtype=torch.float32, requires_grad=True)
    sel = torch.randint(0, n_experts, (b, t, top_k), device=device)
    weights = torch.randn(b, t, top_k, device=device, dtype=torch.float32, requires_grad=True)

    base_sel = cvmm_prepare_sel2(sel)
    reused = cvmm_prepare_sel2(base_sel, weights, route_input=True)
    fresh = cvmm_prepare_sel2(sel, weights, route_input=True)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        actual = cvmm(x, reused, keys)
        expected = cvmm(x, fresh, keys)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)


def test_moe_sublayer_backward():
    # A downstream classifier supplies nonuniform gradients through the
    # residual connection, weighted projection, GELU and router.
    torch.manual_seed(307)
    tokens, width, hidden, experts, k = 2048, 64, 32, 16, 4
    x = torch.randn(tokens, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gate = (torch.randn(width, experts, device="cuda") / width**0.5).requires_grad_()
    up = (torch.randn(experts, width, hidden, device="cuda") / width**0.5).requires_grad_()
    down = (torch.randn(experts, hidden, width, device="cuda") / hidden**0.5).requires_grad_()
    classifier = torch.randn(width, 128, device="cuda") / width**0.5
    target = torch.randint(128, (tokens,), device="cuda")

    def run(reference):
        with torch.autocast("cuda", torch.bfloat16):
            z = F.layer_norm(x.float(), (width,)).bfloat16()
            weights, ids = (z @ gate).float().softmax(-1).topk(k)
            weights = weights / weights.sum(-1, keepdim=True)
            if reference:
                h = F.gelu(_reference(z, ids, up.bfloat16().float()).bfloat16())
                y = _reference(h, ids, down.bfloat16().float(), weights).bfloat16()
            else:
                routes = cvmm_prepare_sel2(ids, n_experts=experts)
                h = F.gelu(cvmm(z, routes, up))
                combine = cvmm_prepare_sel2(routes, weights, route_input=True)
                y = cvmm(h, combine, down)
            loss = F.cross_entropy((x + y) @ classifier, target)
        return (y.detach(), *torch.autograd.grad(loss, (x, gate, up, down)))

    for name, actual, expected in zip(("output", "input", "router", "up", "down"), run(False), run(True)):
        diff = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert diff < 0.02, (name, diff.item())


def test_expert_schedule():
    # Empty experts, boundaries on both sides of a tile, and an expert
    # large enough to need more than one warp's worth of tile descriptors.
    counts = [0, 1, 63, 64, 0, 65, 127, 128, 129, 5000, 0]
    ids = torch.arange(len(counts), dtype=torch.int32).repeat_interleave(torch.tensor(counts)).cuda()
    for block in (64, 128):
        plan = cvmm_module._expert_schedule(ids, len(counts), block).cpu()
        assert plan[:len(counts)].tolist() == torch.tensor(counts).cumsum(0).tolist()
        cursor = 0
        for expert, start, end in plan[len(counts):].view(-1, 3).tolist():
            if start < end:
                assert cursor == start
                assert end == sum(counts[:expert + 1])
                cursor = min(end, start + block)
        assert cursor == ids.numel()


def test_skewed_routes_and_partial_gradients():
    # Integer-valued inputs keep all intermediate products exactly representable.
    # Both feature dimensions cross tile boundaries. Force a narrow last chunk.
    torch.manual_seed(421)
    counts = [0, 1, 127, 0, 128, 129, 639, 0]
    routes = sum(counts)
    sel = torch.arange(len(counts)).repeat_interleave(torch.tensor(counts))
    sel = sel[torch.randperm(routes)].view(256, 4).cuda()
    old_budget = cvmm_module._ROUTE_BUFFER_BYTES
    cvmm_module._ROUTE_BUFFER_BYTES = routes * 128 * 2
    try:
        for route_input, weighted, needs in (
            (False, False, (True, True, False)),
            (False, True, (True, True, True)),
            (True, True, (True, True, True)),
            (True, True, (False, False, True)),
            (True, True, (True, False, False)),
            (False, True, (False, True, False)),
        ):
            prefix = sel.shape if route_input else sel.shape[:-1]
            x = torch.randint(-1, 2, (*prefix, 131), device="cuda").bfloat16().requires_grad_(needs[0])
            keys = torch.randint(-1, 2, (len(counts), 133, 131), device="cuda").float()
            keys = keys.transpose(1, 2).requires_grad_(needs[1])
            weights = None
            if weighted:
                weights = torch.randint(-1, 2, sel.shape, device="cuda").float().requires_grad_(needs[2])
            params = [p for p in (x, keys, weights) if p is not None and p.requires_grad]
            with torch.autocast("cuda", torch.bfloat16):
                out = cvmm(x, cvmm_prepare_sel2(sel, weights, route_input), keys)
            ref = _reference(x, sel, keys, weights)
            torch.testing.assert_close(out, ref.bfloat16(), rtol=0, atol=0)
            grad = torch.randint(-1, 2, (*out.shape, 2), device="cuda").bfloat16()[..., 0]
            actual = torch.autograd.grad(out, params, grad)
            expected = torch.autograd.grad(ref, params, grad.float())
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        cvmm_module._ROUTE_BUFFER_BYTES = old_budget


def test_single_route_and_broadcast_gradient():
    torch.manual_seed(791)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        sel = torch.tensor([[3]], device="cuda")
        x = torch.randn(1, 1, 64, device="cuda", dtype=dtype, requires_grad=True)
        keys = torch.randn(5, 64, 128, device="cuda", dtype=dtype, requires_grad=True)
        with torch.autocast("cuda", dtype, enabled=dtype != torch.float32):
            out = cvmm(x, sel, keys)
        ref = _reference(x, sel, keys)
        torch.testing.assert_close(out, ref.to(dtype), rtol=1e-4, atol=1e-4)
        actual = torch.autograd.grad(out.sum(), (x, keys))
        expected = torch.autograd.grad(ref.sum(), (x, keys))
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_split_weight_gradient():
    # Most of the per-expert partitions are empty for experts 0 and 1.
    torch.manual_seed(278)
    sel = torch.full((4096, 2), 2, device="cuda", dtype=torch.long)
    sel[:13, 0] = 0
    x = torch.randint(-1, 2, (4096, 17), device="cuda").bfloat16()
    keys = torch.randn(3, 17, 19, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cuda", torch.bfloat16):
        out = cvmm(x, cvmm_prepare_sel2(sel), keys)
    grad = torch.randint(-1, 2, out.shape, device="cuda").bfloat16()
    actual, = torch.autograd.grad(out, keys, grad)
    expected, = torch.autograd.grad(_reference(x, sel, keys), keys, grad.float())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_high_fan_in_input_gradient():
    # Exercise the direct FP32 accumulation on sm80 with repeated expert IDs.
    torch.manual_seed(691)
    sel = torch.randint(0, 8, (32, 32), device="cuda")
    x = torch.randint(-1, 2, (32, 128), device="cuda").bfloat16().requires_grad_()
    keys = torch.randint(-1, 2, (8, 128, 64), device="cuda").float()
    with torch.autocast("cuda", torch.bfloat16):
        out = cvmm(x, cvmm_prepare_sel2(sel), keys)
    grad = torch.randint(-1, 2, out.shape, device="cuda").bfloat16()
    actual, = torch.autograd.grad(out, x, grad)
    expected, = torch.autograd.grad(_reference(x, sel, keys), x, grad.float())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_counting_sort():
    # Several complete groups, a short group and many empty experts.
    torch.manual_seed(796)
    ids = torch.randint(0, 7, (2093, 4), device="cuda")
    ids[:1100] = 382
    sorted_ids = ids.flatten().sort().values
    for route_input in (False, True):
        sel = cvmm_prepare_sel2(ids, route_input=route_input, n_experts=383)
        idx = sel.sel_index if route_input else sel.out_index
        assert torch.equal(sel.raw_sel, ids)
        assert torch.equal(sel.sel.flatten(), sorted_ids)
        assert torch.equal(ids.flatten()[idx], sorted_ids)
        assert torch.equal(idx.sort().values, torch.arange(ids.numel(), device=ids.device))
        if not route_input:
            assert torch.equal(sel.sel_index, idx // ids.shape[-1])
            reused = cvmm_prepare_sel2(sel, route_input=True)
            assert reused.sel_index is idx


def test_packed_selector():
    # 22 route bits plus 10 expert bits. The last expert sets the sign
    # bit in the temporary int32 permutation. Include a short final group.
    ids = torch.randint(0, 1024, (699051, 3), device="cuda", dtype=torch.int32)
    ids[-1] = 1023
    expected = ids.flatten().sort().values
    for route_input in (False, True):
        sel = cvmm_prepare_sel2(ids, route_input=route_input, n_experts=1024)
        perm = sel.sel_index if route_input else sel.out_index
        assert torch.equal(sel.sel.flatten(), expected)
        assert torch.equal(ids.flatten()[perm], expected)
        assert torch.equal(perm.sort().values, torch.arange(ids.numel(), device="cuda"))
        if not route_input:
            assert torch.equal(sel.sel_index, perm // 3)


def test_repeated_launches():
    # Reuse specializations with new pointers on another stream, then change
    # the alignment of otherwise contiguous input slices.
    torch.manual_seed(827)
    stream = torch.cuda.Stream()
    for active_stream, offset in ((torch.cuda.current_stream(), 0), (stream, 0), (stream, 1)):
        with torch.cuda.stream(active_stream):
            ids = torch.randint(0, 17, (8192 + offset,), device="cuda")[offset:].view(2048, 4)
            x = torch.randint(-1, 2, (2048 * 16 + offset,), device="cuda").bfloat16()
            x = x[offset:].view(2048, 16).requires_grad_()
            keys = torch.randint(-1, 2, (17, 16, 16), device="cuda").float().requires_grad_()
            with torch.autocast("cuda", torch.bfloat16):
                out = cvmm(x, cvmm_prepare_sel2(ids, n_experts=17), keys)
            grad = torch.randint(-1, 2, out.shape, device="cuda").bfloat16()
            ref = _reference(x, ids, keys)
            torch.testing.assert_close(out, ref.bfloat16(), rtol=0, atol=0)
            result = torch.autograd.grad(out, (x, keys), grad)
            expected = torch.autograd.grad(ref, (x, keys), grad.float())
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_broadcast_gradients():
    # Check both broadcast directions separately and together. Small integers
    # keep the sums exact across the different reduction orders.
    torch.manual_seed(530)
    sel = torch.randint(0, 7, (67, 3), device="cuda")
    for route_input, weighted in ((False, False), (True, True), (False, True)):
        prefix = sel.shape if route_input else sel.shape[:-1]
        x = torch.randint(-1, 2, (*prefix, 133), device="cuda").bfloat16().requires_grad_()
        keys = torch.randint(-1, 2, (7, 133, 65), device="cuda").float().requires_grad_()
        weights = torch.randint(-1, 2, sel.shape, device="cuda").float().requires_grad_() if weighted else None
        params = [p for p in (x, keys, weights) if p is not None]
        routes = cvmm_prepare_sel2(sel, weights, route_input)
        with torch.autocast("cuda", torch.bfloat16):
            actual = cvmm(x, routes, keys)
        ref = _reference(x, sel, keys, weights)
        for shape in ((), (65,), (*actual.shape[:-1], 1)):
            grad = torch.randint(-1, 2, shape, device="cuda").bfloat16().expand_as(actual)
            grads = torch.autograd.grad(actual, params, grad, retain_graph=True)
            expected = torch.autograd.grad(ref, params, grad.float(), retain_graph=True)
            torch.testing.assert_close(grads, expected, rtol=0, atol=0)
            assert grads[1].is_contiguous()


def test_partial_wide_tiles():
    # The second expert uses the half-height tile, the first a full tile.
    sel = torch.tensor([0] * 128 + [1] * 64 + [2], device="cuda")
    x = torch.randint(-1, 2, (sel.numel(), 128), device="cuda").bfloat16()
    keys = torch.randint(-1, 2, (3, 128, 1024), device="cuda").float()
    with torch.autocast("cuda", torch.bfloat16):
        result = cvmm(x, sel, keys)
    torch.testing.assert_close(result, _reference(x, sel, keys).bfloat16(), rtol=0, atol=0)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for cvmm correctness tests")
    test_unweighted()
    test_weighted()
    test_weighted_route_input()
    test_expert_offsets_kernel()
    test_top32_lowmem_unweighted()
    test_weighted_route_input_reused_selector()
    test_moe_sublayer_backward()
    test_expert_schedule()
    test_skewed_routes_and_partial_gradients()
    test_single_route_and_broadcast_gradient()
    test_split_weight_gradient()
    test_high_fan_in_input_gradient()
    test_counting_sort()
    test_packed_selector()
    test_repeated_launches()
    test_broadcast_gradients()
    test_partial_wide_tiles()
    print("cvmm correctness tests passed")
