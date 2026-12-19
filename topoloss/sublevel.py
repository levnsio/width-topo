"""
This file to replace the sublevel.py in https://github.com/bruel-gabrielsson/TopologyLayer/tree/master/topologylayer/functional
Then Re-run the setup.py file according to the instructions in https://github.com/bruel-gabrielsson/TopologyLayer.
"""

import threading

import torch
import torch.nn.functional as F
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from .persistence import (
    SimplicialComplex,  # Keep this symbol available to upstream callers.
    persistenceBackward,
    persistenceForwardCohom,
    persistenceForwardHom,
)


WT_RADIUS = 2  # Set the square window radius to 0 for standard PH gradients.
WT_EPS = 1.0 / 16.0

# The C++ extension stores the latest critical-point map on X.
# Track which forward pass owns it without retaining the computation graph.
_lookup_lock = threading.RLock()
_latest_token = None


def _diagrams(ctx, f):
    """Compute sublevel diagrams and refresh the map on X while holding the lock."""
    global _latest_token
    _latest_token = None
    x = f.detach().to(device="cpu", dtype=torch.float32).contiguous().view(-1)
    ctx.X.extendFloat(x)
    if ctx.alg == "cohom":
        result = persistenceForwardCohom(ctx.X, ctx.maxdim)
    elif ctx.alg in ("hom", "hom2"):
        result = persistenceForwardHom(ctx.X, ctx.maxdim, int(ctx.alg == "hom2"))
    else:
        raise ValueError("alg must be 'hom', 'hom2' or 'cohom'")
    _latest_token = ctx.token
    return tuple(result)


def _spread(x, coeff, radius, eps):
    """Normalize each window over valid pixels and sum overlapping contributions."""
    h, w = x.shape
    k = 2 * radius + 1
    padded = F.pad(x[None, None], (radius,) * 4, value=float("-inf"))
    patches = F.unfold(padded, kernel_size=k)  # [1, k*k, H*W]
    weights = torch.softmax(patches / eps, dim=1)
    cols = weights * coeff.reshape(1, 1, -1)
    return F.fold(cols, (h, w), kernel_size=k, padding=radius)[0, 0]


class SubLevelSetDiagram(Function):
    """
    Compute sub-level set persistence on a space
    forward inputs:
        X - simplicial complex
        f - torch.float tensor of function values on vertices of X
        maxdim - maximum homology dimension
        alg - algorithm
            'hom' = homology (default)
            'hom2' = nz suppressing homology variant
            'cohom' = cohomology
    """

    @staticmethod
    def forward(ctx, X, f, maxdim, alg="hom"):
        if not f.is_floating_point():
            raise TypeError("f must be a floating-point tensor")
        if not isinstance(WT_RADIUS, int) or WT_RADIUS < 0 or WT_EPS <= 0:
            raise ValueError("WT_RADIUS must be a nonnegative integer and WT_EPS positive")

        ctx.X = X
        ctx.maxdim = maxdim
        ctx.alg = alg
        ctx.token = object()
        ctx.radius = WT_RADIUS if f.ndim == 2 else 0
        ctx.eps = WT_EPS
        with _lookup_lock:
            diagrams = _diagrams(ctx, f)

        # The second column contains death values in the sublevel diagram.
        # Exclude zero-length and infinite bars before spreading endpoint gradients.
        valid = tuple(
            torch.isfinite(d).all(dim=1) & (d[:, 1] > d[:, 0])
            for d in diagrams
        )
        ctx.save_for_backward(f, *valid)
        return tuple(d.to(f.device) for d in diagrams)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_dgms):
        f, *masks = ctx.saved_tensors
        raw, birth, death = [], [], []
        for grad, valid in zip(grad_dgms, masks):
            # The extension expects one contiguous CPU float32 tensor of shape [N, 2] per dimension.
            if grad is None:
                g = torch.zeros((valid.numel(), 2), dtype=torch.float32, device="cpu")
            else:
                g = grad.detach().to(device="cpu", dtype=torch.float32).contiguous()

            if ctx.radius == 0:
                raw.append(g)
                continue

            # Separate endpoints by column and preserve the signs of the upstream gradients.
            g = g.masked_fill(~valid[:, None], 0.0)
            zero = torch.zeros_like(g[:, 0])
            birth.append(torch.stack((g[:, 0], zero), dim=1))
            death.append(torch.stack((zero, g[:, 1]), dim=1))

        with _lookup_lock:
            if _latest_token is not ctx.token:
                # Restore the pairings if another forward pass has run since this one.
                _diagrams(ctx, f)
            if ctx.radius == 0:
                grad_f = persistenceBackward(ctx.X, raw).reshape_as(f).to(f)
                return None, grad_f, None, None
            b = persistenceBackward(ctx.X, birth)
            d = persistenceBackward(ctx.X, death)

        # Births use softmin on f and deaths use softmax on f.
        # For f = -u, these correspond to dilation and erosion of u, respectively.
        x = f if f.dtype == torch.float64 else f.float()
        grad_f = _spread(-x, b.to(x), ctx.radius, ctx.eps)
        grad_f = grad_f + _spread(x, d.to(x), ctx.radius, ctx.eps)
        return None, grad_f.to(f.dtype), None, None
