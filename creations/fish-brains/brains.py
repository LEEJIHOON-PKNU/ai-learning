"""물고기 뇌 5종. 입력은 최근 T스텝의 감각 (B, T, OBS), 출력은 행동 평균과 가치."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from sim import OBS

T = 16   # 기억 길이


class Attention(nn.Module):              # GPT: 과거 중 중요한 순간을 골라 본다
    def __init__(s, d, h=4):
        super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
    def split(s, x):
        B, L, D = x.shape
        return s.qkv(x).view(B, L, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
    def forward(s, x):
        q, k, v = s.split(x)
        return s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(x.shape))


class Retention(Attention):              # RetNet: softmax 없이, 머리마다 다른 속도로 과거를 잊는다
    def __init__(s, d, h=4):
        super().__init__(d, h)
        i = torch.arange(T); gap = (i[:, None] - i[None]).float()
        gam = 1 - 2. ** (-1 - torch.arange(h).float())
        s.register_buffer("decay", torch.where(gap >= 0, gam[:, None, None] ** gap.clamp_min(0), 0.))
        s.n = nn.GroupNorm(h, d); s.gate = nn.Linear(d, d, bias=False)
    def forward(s, x):
        q, k, v = s.split(x); B, L, D = x.shape
        y = ((q @ k.transpose(-1, -2)) * q.shape[-1] ** -.5 * s.decay[:, :L, :L]) @ v
        y = s.n(y.transpose(1, 2).reshape(B * L, D)).view(B, L, D)
        return s.o(F.silu(s.gate(x)) * y)


class Mamba(nn.Module):                  # Mamba: 입력을 보고 무엇을 기억하고 잊을지 정한다
    def __init__(s, d, n=8, conv=3):
        super().__init__(); e = 2 * d; s.n, s.e, s.c = n, e, conv
        s.i = nn.Linear(d, 2 * e, bias=False); s.o = nn.Linear(e, d, bias=False)
        s.conv = nn.Conv1d(e, e, conv, groups=e, padding=conv - 1)
        s.bc = nn.Linear(e, 2 * n, bias=False)
        s.dt = nn.Sequential(nn.Linear(e, 4, bias=False), nn.Linear(4, e))
        dt = torch.exp(torch.rand(e) * math.log(50) + math.log(.01))
        s.dt[1].bias.data = dt + torch.log(-torch.expm1(-dt))
        s.logA = nn.Parameter(torch.arange(1, n + 1).float().log().repeat(e, 1)); s.D = nn.Parameter(torch.ones(e))
    def forward(s, x):
        L = x.shape[1]
        u, g = s.i(x).chunk(2, -1)
        u = F.silu(s.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))
        b, c = s.bc(u).chunk(2, -1); dt = F.softplus(s.dt(u))[..., None]
        A = torch.exp(-dt * s.logA.exp()); Bu = dt * b[:, :, None] * u[..., None]
        h = torch.zeros_like(Bu[:, 0]); hs = []
        for a, bu in zip(A.unbind(1), Bu.unbind(1)):
            h = torch.addcmul(bu, a, h); hs.append(h)
        y = torch.einsum("blen,bln->ble", torch.stack(hs, 1), c)
        return s.o((y + u * s.D) * F.silu(g))


class FFN(nn.Sequential):
    def __init__(s, d, m=2): super().__init__(nn.Linear(d, m * d), nn.GELU(), nn.Linear(m * d, d))


class MoE(nn.Module):                    # MoE: 작은 전문가 4명 중 상황에 맞는 2명만 쓴다
    def __init__(s, d, n=4):
        super().__init__(); s.r = nn.Linear(d, n, bias=False)
        s.a = nn.Parameter(torch.randn(n, d, d // 2) * d ** -.5); s.b = nn.Parameter(torch.randn(n, d // 2, d) * (d / 2) ** -.5)
    def forward(s, x):
        v, i = s.r(x).topk(2, -1)
        w = torch.zeros(*x.shape[:-1], s.r.out_features, device=x.device, dtype=v.dtype).scatter(-1, i, v.softmax(-1))
        s.last = w.detach()
        y = torch.einsum("blnh,nhd->blnd", F.gelu(torch.einsum("bld,ndh->blnh", x, s.a)), s.b)
        return (y * w[..., None]).sum(2)


class Block(nn.Module):
    def __init__(s, d, mix, ffn):
        super().__init__(); s.n1 = nn.LayerNorm(d); s.mix = mix
        s.ffn = ffn; s.n2 = nn.LayerNorm(d) if ffn else None
    def forward(s, x):
        x = x + s.mix(s.n1(x))
        return x + s.ffn(s.n2(x)) if s.ffn else x


class Brain(nn.Module):
    def __init__(s, kind):
        super().__init__(); s.kind = kind
        if kind == "MLP":
            d = 160; s.net = nn.Sequential(nn.Linear(OBS, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        else:
            d = 48; s.emb = nn.Linear(OBS, d)
            s.pos = nn.Parameter(torch.randn(T, d) * .02) if kind in ("GPT", "MoE") else None
            mk = {"GPT": lambda: Block(d, Attention(d), FFN(d)), "MoE": lambda: Block(d, Attention(d), MoE(d)),
                  "RetNet": lambda: Block(d, Retention(d), FFN(d)), "Mamba": lambda: Block(d, Mamba(d), None)}[kind]
            s.blocks = nn.Sequential(mk(), mk()); s.norm = nn.LayerNorm(d)
        s.pi = nn.Linear(d, 2); s.v = nn.Linear(d, 1); s.logstd = nn.Parameter(torch.full((2,), -.5))
        s.pi.weight.data *= .01; s.pi.bias.data.zero_()
    def forward(s, w):
        if s.kind == "MLP": x = s.net(w[:, -1])
        else:
            x = s.emb(w)
            if s.pos is not None: x = x + s.pos
            x = s.norm(s.blocks(x))[:, -1]
        return s.pi(x), s.v(x)[:, 0]


KINDS = ["MLP", "GPT", "MoE", "Mamba", "RetNet"]
