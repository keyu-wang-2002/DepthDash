"""Static HC, 2 streams, v2: the same function as baselines/shc2.py, written for whole-model torch.compile.

Streams are two separate (B, T, D) tensors a, b; the connection is elementwise with per-sublayer learned scalars
(pre, A[source, destination], post), so it fuses into the sublayer's prologue / epilogue:
    u = F(LN(pre_a a + pre_b b));  a <- A_aa a + A_ba b + post_a u;  b <- A_ab a + A_bb b + post_b u
Init as HC: read stream i % 2, A = I, post = 1. Streams summed at the end. Run with --compile model.
"""
import torch
from torch import nn

from model import RMSNorm

ROUTING_LR = 0.001


class Residual(nn.Module):
    def __init__(self, dim: int, num_sublayers: int):
        super().__init__()
        self.norms = nn.ModuleList(RMSNorm(dim) for _ in range(num_sublayers))
        pre = torch.zeros(num_sublayers, 2)
        pre[torch.arange(num_sublayers), torch.arange(num_sublayers) % 2] = 1
        self.pre = nn.Parameter(pre)
        self.mix = nn.Parameter(torch.eye(2).repeat(num_sublayers, 1, 1))
        self.post = nn.Parameter(torch.ones(num_sublayers, 2))

    def optim_groups(self):
        return [dict(params=self.norms.parameters()),
                dict(params=[self.pre, self.mix, self.post], lr=ROUTING_LR, weight_decay=0.0)]

    def forward(self, x, sublayers):
        a = b = x
        pre, mix, post = self.pre.to(x.dtype), self.mix.to(x.dtype), self.post.to(x.dtype)
        for i, (norm, f) in enumerate(zip(self.norms, sublayers)):
            u = f(norm(pre[i, 0] * a + pre[i, 1] * b))
            m = mix[i]
            a, b = m[0, 0] * a + m[1, 0] * b + post[i, 0] * u, m[0, 1] * a + m[1, 1] * b + post[i, 1] * u
        return a + b


# torch 2.11's dynamo re-imports a traced function's module by name to read its globals; train_gpt.load_entry runs
# this file as module "residual" without registering it in sys.modules, so register it here.
import sys as _sys, types as _types  # noqa: E401,E402
if __name__ not in _sys.modules:
    _module = _types.ModuleType(__name__)
    _module.__dict__.update(globals())
    _sys.modules[__name__] = _module
