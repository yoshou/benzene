"""Kimi Delta Attention (KDA, the channel-wise gated delta rule of Kimi Linear) in PyTorch, standing in for fla's.

The HorizonStream checkout's GLA blocks (horizonstream/runtime/layers/attention.py GLAAttention) wrap
fla.layers.kda.KimiDeltaAttention (flash-linear-attention), whose kernels are Triton (CUDA). KimiDeltaAttention here
is that layer in plain PyTorch, with fla's parameters, constructor and cache protocol; register_as_fla() makes it what
`from fla.layers.kda import KimiDeltaAttention` imports. Per token x (fla's definition, chunk and recurrent modes):

  q, k, v   silu of a causal depthwise convolution (conv_size taps, no bias) of q_proj / k_proj / v_proj (x); the
            convolutions continue across calls through the cache (their last conv_size - 1 inputs)
  g         -exp(A_log[h]) * softplus(f_proj(x) + dt_bias): log decay per head h and key dimension (f_proj low rank)
  beta      sigmoid(b_proj(x)) per head
  q, k      per head divided by sqrt(sum x^2 + 1e-6); q times 1 / sqrt(head_dim)
  state     per head S [K][V]: S <- Diag(exp g) S, then S <- S + beta k (v - S^T k)^T; o = S^T q
  output    o_proj(RMSNorm(o; eps norm_eps) * o_norm.weight * sigmoid(g_proj(x))) per head (g_proj low rank, bias)

The delta rule runs in fp32 whatever the autocast (as fla's kernels), in chunks of CHUNK tokens (gated_delta_rule);
naive_gated_delta_rule is the token-by-token recurrence it is checked against.
"""

from __future__ import annotations

import sys
import types

import torch
import torch.nn.functional as F
from torch import nn

CHUNK = 64
L2_EPSILON = 1e-6


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    """x / sqrt(sum x^2 + 1e-6) over the last dimension (fla's l2norm), fp32."""
    x = x.float()
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + L2_EPSILON)


def kda_gate(f: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor, heads: int) -> torch.Tensor:
    """-exp(A_log[h]) * softplus(f + dt_bias), [..., H * K] -> [..., H, K] fp32 (fla's naive_kda_gate)."""
    g = (f.float() + dt_bias.float()).unflatten(-1, (heads, -1))
    return -A_log.float().exp()[:, None] * F.softplus(g)


def short_convolution(x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor | None) -> tuple[torch.Tensor,
                                                                                                 torch.Tensor]:
    """silu of the causal depthwise convolution of x [B][T][D] with weight [D][1][W] (no bias), continuing from state
    (the previous W - 1 inputs [B][W - 1][D]; None: zeros) -> (output [B][T][D] in x's dtype, the new state)."""
    B, T, D = x.shape
    W = weight.shape[-1]
    if state is None:
        state = x.new_zeros(B, W - 1, D)
    padded = torch.cat([state.to(x.dtype), x], dim=1)
    y = sum(padded[:, i : i + T].float() * weight[:, 0, i].float() for i in range(W))
    return F.silu(y).to(x.dtype), padded[:, T:].detach().clone()


def naive_gated_delta_rule(q, k, v, g, beta, state=None):
    """Token-by-token reference: q, k [B][T][H][K], v [B][T][H][V], g [B][T][H][K] (log decay), beta [B][T][H],
    state [B][H][K][V] or None -> (o [B][T][H][V], final state), fp32; q is taken as already scaled."""
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    B, T, H, K = q.shape
    S = q.new_zeros(B, H, K, v.shape[-1]) if state is None else state.float().clone()
    o = torch.empty_like(v)
    for t in range(T):
        S = S * g[:, t].exp()[..., None]
        delta = v[:, t] - (k[:, t][..., None] * S).sum(-2)
        S = S + (beta[:, t, :, None] * k[:, t])[..., None] * delta[..., None, :]
        o[:, t] = (q[:, t][..., None] * S).sum(-2)
    return o, S


def gated_delta_rule(q, k, v, g, beta, state=None, chunk: int = CHUNK, group: int = 32):
    """The same as naive_gated_delta_rule, in chunks of `chunk` tokens (fp32):
    within a chunk with G = cumsum(g) (inclusive) and the chunk's initial state S0, the pseudo values U solve
    (I + strict_lower(beta A)) U = beta (V - (K exp(G)) S0) with A_tj = sum_d k_td k_jd exp(G_td - G_jd); then
    O = (Q exp(G)) S0 + lower(B) U with B_tj = sum_d q_td k_jd exp(G_td - G_jd) (t >= j), and the next state
    exp(G_last) S0 + (K exp(G_last - G))^T U. The pairwise decays exp(G_t - G_j), t >= j, are at most 1 (no overflow);
    they are formed for `group` chunks at a time. The tail is padded with q = k = v = g = beta = 0 (no effect)."""
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    B, T, H, K = q.shape
    V = v.shape[-1]
    pad = (-T) % chunk
    if pad:
        q, k, v, g = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v, g))
        beta = F.pad(beta, (0, 0, 0, pad))
    N = (T + pad) // chunk
    # [B, H, N, C, ...]
    q, k, v, g = (t.reshape(B, N, chunk, H, -1).permute(0, 3, 1, 2, 4) for t in (q, k, v, g))
    beta = beta.reshape(B, N, chunk, H).permute(0, 3, 1, 2)
    G = g.cumsum(-2)
    lower = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril(-1)
    lower_inclusive = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    A = torch.empty(B, H, N, chunk, chunk, device=q.device)
    Bq = torch.empty_like(A)
    for n0 in range(0, N, group):
        n1 = min(N, n0 + group)
        Gc = G[:, :, n0:n1]
        decay = (Gc[..., :, None, :] - Gc[..., None, :, :]).masked_fill(~lower_inclusive[..., None], 0).exp()
        decay = decay.masked_fill(~lower_inclusive[..., None], 0)  # [.., t, j, d], t >= j
        A[:, :, n0:n1] = (k[:, :, n0:n1, :, None, :] * k[:, :, n0:n1, None, :, :] * decay).sum(-1)
        Bq[:, :, n0:n1] = (q[:, :, n0:n1, :, None, :] * k[:, :, n0:n1, None, :, :] * decay).sum(-1)
    identity = torch.eye(chunk, device=q.device)
    system = identity + (beta[..., None] * A).masked_fill(~lower, 0)
    Bq = Bq.masked_fill(~lower_inclusive, 0)
    k_start = k * G.exp()
    q_start = q * G.exp()
    k_end = k * (G[..., -1:, :] - G).exp()
    S = q.new_zeros(B, H, K, V) if state is None else state.float().clone()
    o = torch.empty_like(v)
    for n in range(N):
        rhs = beta[:, :, n, :, None] * (v[:, :, n] - k_start[:, :, n] @ S)
        U = torch.linalg.solve_triangular(system[:, :, n], rhs, upper=False, unitriangular=True)
        o[:, :, n] = q_start[:, :, n] @ S + Bq[:, :, n] @ U
        S = G[:, :, n, -1, :, None].exp() * S + k_end[:, :, n].transpose(-1, -2) @ U
    o = o.permute(0, 2, 3, 1, 4).reshape(B, N * chunk, H, V)[:, :T]
    return o, S


class GatedRmsNorm(nn.Module):
    """fla's FusedRMSNormGated with the sigmoid gate: x / sqrt(mean x^2 + eps) * weight * sigmoid(g), fp32."""

    def __init__(self, dimensions: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimensions))
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x = x.float()
        y = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps) * self.weight.float()
        return y * torch.sigmoid(gate.float())


class KimiDeltaAttention(nn.Module):
    """fla.layers.kda.KimiDeltaAttention's parameters and forward (see the module docstring); fla's constructor
    arguments, of which HorizonStream uses hidden_size, expand_v 1, head_dim, num_heads, use_short_conv, conv_size,
    conv_bias False, allow_neg_eigval False, layer_idx and norm_eps."""

    def __init__(self, hidden_size: int = 2048, expand_v: float = 1, head_dim: int = 128, num_heads: int = 16,
                 num_v_heads: int | None = None, mode: str = "chunk", use_short_conv: bool = True,
                 allow_neg_eigval: bool = False, conv_size: int = 4, conv_bias: bool = False,
                 layer_idx: int | None = None, norm_eps: float = 1e-5, **kwargs):
        super().__init__()
        if expand_v != 1 or (num_v_heads not in (None, num_heads)) or not use_short_conv or conv_bias or \
                allow_neg_eigval:
            raise NotImplementedError("HorizonStream's KDA: expand_v 1, no GVA, short convolutions without bias")
        self.hidden_size, self.num_heads, self.head_dim = hidden_size, num_heads, head_dim
        self.conv_size, self.layer_idx, self.mode = conv_size, layer_idx, mode
        dim = num_heads * head_dim
        self.q_proj = nn.Linear(hidden_size, dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, dim, bias=False)
        for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            setattr(self, name, nn.Conv1d(dim, dim, conv_size, groups=dim, bias=False))
        self.f_proj = nn.Sequential(nn.Linear(hidden_size, head_dim, bias=False), nn.Linear(head_dim, dim, bias=False))
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(num_heads))
        self.dt_bias = nn.Parameter(torch.zeros(dim))
        self.g_proj = nn.Sequential(nn.Linear(hidden_size, head_dim, bias=False), nn.Linear(head_dim, dim, bias=True))
        self.o_norm = GatedRmsNorm(head_dim, norm_eps)
        self.o_proj = nn.Linear(dim, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None, past_key_values=None,
                use_cache: bool = False, output_attentions: bool = False, **kwargs):
        if attention_mask is not None:
            raise NotImplementedError("padding masks")
        x = hidden_states
        last = past_key_values[self.layer_idx] if (past_key_values is not None and
                                                   len(past_key_values) > self.layer_idx) else None
        conv_states = last["conv_state"] if last is not None else (None, None, None)
        h, d = self.num_heads, self.head_dim
        q, sq = short_convolution(self.q_proj(x), self.q_conv1d.weight, conv_states[0])
        k, sk = short_convolution(self.k_proj(x), self.k_conv1d.weight, conv_states[1])
        v, sv = short_convolution(self.v_proj(x), self.v_conv1d.weight, conv_states[2])
        g = kda_gate(self.f_proj(x), self.A_log, self.dt_bias, h)
        beta = torch.sigmoid(self.b_proj(x).float())
        q = l2_normalize(q.unflatten(-1, (h, d))) * d ** -0.5
        k = l2_normalize(k.unflatten(-1, (h, d)))
        o, state = gated_delta_rule(q, k, v.unflatten(-1, (h, d)), g, beta,
                                    last["recurrent_state"] if last is not None else None)
        if past_key_values is not None:
            past_key_values.update(recurrent_state=state, conv_state=(sq, sk, sv), layer_idx=self.layer_idx,
                                   offset=x.shape[1])
        o = self.o_norm(o, self.g_proj(x).unflatten(-1, (h, d))).flatten(-2)
        return self.o_proj(o.to(x.dtype)), None, past_key_values


def register_as_fla() -> None:
    """Makes `from fla.layers.kda import KimiDeltaAttention` import this module's layer (fla is not in the venv; the
    references are this PyTorch layer even where it is)."""
    module = sys.modules.get("fla.layers.kda")
    if module is not None and getattr(module, "KimiDeltaAttention", None) is KimiDeltaAttention:
        return
    package = types.ModuleType("fla")
    package.__path__ = []
    layers = types.ModuleType("fla.layers")
    layers.__path__ = []
    module = types.ModuleType("fla.layers.kda")
    module.KimiDeltaAttention = KimiDeltaAttention
    package.layers = layers
    layers.kda = module
    sys.modules.update({"fla": package, "fla.layers": layers, "fla.layers.kda": module})
