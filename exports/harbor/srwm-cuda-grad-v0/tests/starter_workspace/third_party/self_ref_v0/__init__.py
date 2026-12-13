# Adaptation of causal_product/__init__.py (Idiap Research Institute, 2020)
# Modified for self-referential weight matrices (Kazuki Irie, 2021)

import os
import torch
from torch.utils.cpp_extension import load

dirname = os.path.dirname(__file__)
filename = os.path.join(dirname, "self_ref_v0.cu")

_verbose = os.environ.get("SELF_REF_VERBOSE", "0") == "1"
_ext = load(
    extra_cuda_cflags=["--ftemplate-depth=1024"],
    name="self_ref_v0_ext",
    sources=[filename],
    verbose=_verbose,
)

self_ref_fwd_cuda = _ext.self_ref_forward
self_ref_bwd_cuda = _ext.self_ref_backward


class SelfRefv0(torch.autograd.Function):
    dot = {"cuda": self_ref_fwd_cuda}
    dot_backward = {"cuda": self_ref_bwd_cuda}

    @staticmethod
    def forward(ctx, x, W_y, W_q, W_k, w_b):
        device = x.device
        N, H, L, E = x.shape

        assert W_y.shape == (N, H, E, E), "Reshape/unsqueeze if needed."
        assert W_q.shape == (N, H, E, E), "Reshape/unsqueeze if needed."
        assert W_k.shape == (N, H, E, E), "Reshape/unsqueeze if needed."
        assert w_b.shape == (N, H, E, 4), "Reshape/unsqueeze if needed."

        out = torch.zeros((N, H, L, E), device=device, dtype=x.dtype)
        q_main = torch.zeros((N, H, L, E), device=device, dtype=x.dtype)
        k_main = torch.zeros((N, H, L, E), device=device, dtype=x.dtype)
        beta_main = torch.zeros((N, H, L, 4), device=device, dtype=x.dtype)

        y_diff = torch.zeros((N, H, L, E), device=device, dtype=x.dtype)
        q_diff = torch.zeros((N, H, L, E), device=device, dtype=x.dtype)
        k_diff = torch.zeros((N, H, L, E), device=device, dtype=x.dtype)
        beta_diff = torch.zeros((N, H, L, 4), device=device, dtype=x.dtype)

        SelfRefv0.dot[device.type](
            x, W_y, W_q, W_k, w_b,
            q_main, k_main, beta_main,
            y_diff, q_diff, k_diff, beta_diff,
            out,
        )

        ctx.save_for_backward(
            x, q_main, k_main, beta_main,
            y_diff, q_diff, k_diff, beta_diff,
            W_y, W_q, W_k, w_b,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (x, q, k, beta, y_diff, q_diff, k_diff, beta_diff,
         W_y, W_q, W_k, w_b) = ctx.saved_tensors

        grad_x = torch.zeros_like(x)
        grad_W_y = torch.zeros_like(W_y)
        grad_W_q = torch.zeros_like(W_q)
        grad_W_k = torch.zeros_like(W_k)
        grad_w_b = torch.zeros_like(w_b)

        SelfRefv0.dot_backward[x.device.type](
            x, q, k, beta, y_diff, q_diff, k_diff, beta_diff, grad_out,
            W_y, W_q, W_k, w_b,
            grad_x, grad_W_y, grad_W_q, grad_W_k, grad_w_b,
        )
        return grad_x, grad_W_y, grad_W_q, grad_W_k, grad_w_b


class StatefulSelfRefv0(torch.autograd.Function):
    dot = {"cuda": self_ref_fwd_cuda}
    dot_backward = {"cuda": self_ref_bwd_cuda}

    @staticmethod
    def forward(ctx, x, W_y, W_q, W_k, w_b):
        device = x.device
        N, H, L, E = x.shape

        assert W_y.shape == (N, H, E, E), "Reshape/unsqueeze if needed."
        assert W_q.shape == (N, H, E, E), "Reshape/unsqueeze if needed."
        assert W_k.shape == (N, H, E, E), "Reshape/unsqueeze if needed."
        assert w_b.shape == (N, H, E, 4), "Reshape/unsqueeze if needed."

        out = torch.zeros((N, H, L, E), device=device, dtype=x.dtype)
        q_main = torch.zeros((N, H, L, E), device=device, dtype=x.dtype)
        k_main = torch.zeros((N, H, L, E), device=device, dtype=x.dtype)
        beta_main = torch.zeros((N, H, L, 4), device=device, dtype=x.dtype)

        y_diff = torch.zeros((N, H, L, E), device=device, dtype=x.dtype)
        q_diff = torch.zeros((N, H, L, E), device=device, dtype=x.dtype)
        k_diff = torch.zeros((N, H, L, E), device=device, dtype=x.dtype)
        beta_diff = torch.zeros((N, H, L, 4), device=device, dtype=x.dtype)

        SelfRefv0.dot[device.type](
            x, W_y, W_q, W_k, w_b,
            q_main, k_main, beta_main,
            y_diff, q_diff, k_diff, beta_diff,
            out,
        )

        ctx.save_for_backward(
            x, q_main, k_main, beta_main,
            y_diff, q_diff, k_diff, beta_diff,
            W_y, W_q, W_k, w_b,
        )
        return out, W_y, W_q, W_k, w_b

    @staticmethod
    def backward(ctx, grad_out, grad_W_y, grad_W_q, grad_W_k, grad_w_b):
        (x, q, k, beta, y_diff, q_diff, k_diff, beta_diff,
         W_y, W_q, W_k, w_b) = ctx.saved_tensors

        grad_x = torch.zeros_like(x)

        SelfRefv0.dot_backward[x.device.type](
            x, q, k, beta, y_diff, q_diff, k_diff, beta_diff, grad_out,
            W_y, W_q, W_k, w_b,
            grad_x, grad_W_y, grad_W_q, grad_W_k, grad_w_b,
        )
        return grad_x, grad_W_y, grad_W_q, grad_W_k, grad_w_b


self_ref_v0 = SelfRefv0.apply
stateful_self_ref_v0 = StatefulSelfRefv0.apply
