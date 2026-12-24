"""GPU 수조: 물고기 여러 마리가 먹이를 찾고, 규칙으로 움직이는 상어를 피한다."""
import math
import torch

W, H = 160.0, 100.0
SECT = 8                       # 시야를 나눈 방향 수 (물고기 머리 기준)
OBS = 4 * SECT + 3             # 상어·동료·먹이·벽/바위 + 에너지·체력·유효 표시
FISH_V, SHARK_V = 1.0, 1.15
FISH_SEE, SHARK_SEE = 32.0, 40.0
CATCH, EAT = 2.5, 2.5


class Tank:
    def __init__(self, worlds, fish=16, sharks=2, food=12, rocks=5, device="cuda", seed=0, respawn=True):
        self.E, self.N, self.K, self.F, self.R = worlds, fish, sharks, food, rocks
        self.dev, self.respawn = device, respawn
        self.g = torch.Generator(device=device).manual_seed(seed)
        self.rock = self._pos(rocks, margin=15)
        self.rock_r = 5 + 5 * self._u(worlds, rocks)
        self.p = self._free(fish); self.a = self._ang(fish)
        self.sp = self._free(sharks); self.sa = self._ang(sharks)
        self.food = self._free(food)
        self.energy = torch.ones(worlds, fish, device=device)
        self.stam = torch.ones(worlds, fish, device=device)
        self.sstam = torch.ones(worlds, sharks, device=device)
        self.full = torch.zeros(worlds, sharks, device=device)
        self.alive = torch.ones(worlds, fish, dtype=torch.bool, device=device)

    def _u(self, *s): return torch.rand(*s, generator=self.g, device=self.dev)
    def _ang(self, n): return self._u(self.E, n) * 2 * math.pi - math.pi
    def _pos(self, n, margin=3):
        u = self._u(self.E, n, 2)
        return margin + u * (torch.tensor([W, H], device=self.dev) - 2 * margin)
    def _free(self, n): return self._push(self._pos(n))

    def _push(self, p):
        """바위 밖, 벽 안으로 밀어낸다."""
        d = p[:, :, None] - self.rock[:, None]
        dist = d.norm(dim=-1).clamp_min(1e-4)
        over = (self.rock_r[:, None] + 1 - dist).clamp_min(0)
        p = p + (d / dist[..., None] * over[..., None]).sum(2)
        return torch.stack([p[..., 0].clamp(1, W - 1), p[..., 1].clamp(1, H - 1)], -1)

    def _hidden(self, a, b):
        """a에서 b를 볼 때 바위가 시선을 막는가."""
        ab = (b[:, None] - a[:, :, None])[:, :, :, None]
        ar = (self.rock[:, None] - a[:, :, None])[:, :, None]
        t = ((ar * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-6)).clamp(0, 1)
        d = (ar - t[..., None] * ab).norm(dim=-1)
        return (d < self.rock_r[:, None, None]).any(-1)

    def _sense(self, a, ang, b, ok, see, radius=None):
        rel = b[:, None] - a[:, :, None]
        d = rel.norm(dim=-1)
        if radius is not None: d = (d - radius[:, None]).clamp_min(0)
        else: ok = ok & ~self._hidden(a, b)
        th = torch.atan2(rel[..., 1], rel[..., 0]) - ang[..., None]
        sec = (torch.remainder(th + math.pi, 2 * math.pi) / (2 * math.pi) * SECT).long().clamp(0, SECT - 1)
        val = (1 - d / see).clamp_min(0) * ok
        return torch.zeros(*a.shape[:2], SECT, device=self.dev).scatter_reduce(2, sec, val, "amax")

    def _walls(self, a, ang, see):
        c = ang[..., None] - math.pi + (torch.arange(SECT, device=self.dev) + .5) * 2 * math.pi / SECT
        dx, dy = c.cos(), c.sin()
        tx = torch.where(dx > 0, W - a[..., :1], a[..., :1]) / dx.abs().clamp_min(1e-4)
        ty = torch.where(dy > 0, H - a[..., 1:], a[..., 1:]) / dy.abs().clamp_min(1e-4)
        return (1 - torch.minimum(tx, ty) / see).clamp_min(0)

    def observe(self):
        one = lambda n: torch.ones(self.E, self.N, n, dtype=torch.bool, device=self.dev)
        kin = self.alive[:, None] & ~torch.eye(self.N, dtype=torch.bool, device=self.dev)
        rock = self._sense(self.p, self.a, self.rock, one(self.R), FISH_SEE, self.rock_r)
        return torch.cat([
            self._sense(self.p, self.a, self.sp, one(self.K), FISH_SEE),
            self._sense(self.p, self.a, self.p, kin, FISH_SEE),
            self._sense(self.p, self.a, self.food, one(self.F), FISH_SEE),
            torch.maximum(rock, self._walls(self.p, self.a, FISH_SEE)),
            self.energy[..., None], self.stam[..., None], torch.ones_like(self.stam)[..., None]], -1)

    @staticmethod
    def _swim(p, a, st, turn, thr, vmax, tmax):
        a = torch.remainder(a + turn * tmax + math.pi, 2 * math.pi) - math.pi
        thr = torch.where(st <= 0.02, thr.clamp(max=.5), thr)   # 지치면 전력 질주 불가
        st = (st + .012 - .05 * (thr - .5).clamp_min(0)).clamp(0, 1)
        return p + torch.stack([a.cos(), a.sin()], -1) * (thr * vmax)[..., None], a, st, thr

    def _sharks(self):
        """규칙 상어: 보이는 가장 가까운 물고기를 쫓고, 없으면 배회. 모든 모델에 동일."""
        rel = self.p[:, None] - self.sp[:, :, None]
        d = rel.norm(dim=-1)
        see = self.alive[:, None] & (d < SHARK_SEE) & ~self._hidden(self.sp, self.p)
        dist, j = torch.where(see, d, torch.full_like(d, 1e6)).min(-1)
        r = rel.gather(2, j[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        diff = torch.remainder(torch.atan2(r[..., 1], r[..., 0]) - self.sa + math.pi, 2 * math.pi) - math.pi
        near = self._walls(self.sp, self.sa, 15.)
        rock = self._sense(self.sp, self.sa, self.rock, torch.ones(self.E, self.K, self.R, dtype=torch.bool, device=self.dev), 12., self.rock_r)
        front = torch.maximum(near, rock)[..., SECT // 2 - 1:SECT // 2 + 1].amax(-1)
        hunt = (dist < 1e5) & (self.full <= 0)
        turn = torch.where(hunt, (diff / .16).clamp(-1, 1), (self._u(self.E, self.K) - .5) + (front > .2) * 1.)
        thr = torch.where(hunt, torch.where(dist < 25, 1., .7), torch.tensor(.45, device=self.dev))
        self.sp, self.sa, self.sstam, _ = self._swim(self.sp, self.sa, self.sstam, turn.clamp(-1, 1), thr, SHARK_V, .16)
        self.sp = self._push(self.sp)

    def step(self, act):
        """act[...,0] 회전(-1~1), act[...,1] 추진(-1~1). 보상, 죽음, 먹은 수를 돌려준다."""
        act = act.clamp(-1, 1)
        was = self.alive
        p, a, st, thr = self._swim(self.p, self.a, self.stam, act[..., 0], (act[..., 1] + 1) / 2, FISH_V, .35)
        self.p = torch.where(was[..., None], self._push(p), self.p)
        self.a = torch.where(was, a, self.a); self.stam = torch.where(was, st, self.stam)
        self._sharks()
        # 먹이 하나는 가장 가까운 한 마리만 먹는다
        d = torch.cdist(self.p, self.food).masked_fill(~was[..., None], 1e6)
        m, who = d.min(1)
        got = m < EAT
        ate = torch.zeros(self.E, self.N, device=self.dev).scatter_add(1, who, got.float())
        self.food = torch.where(got[..., None], self._free(self.F), self.food)
        self.energy = torch.where(was, (self.energy - .002 - .002 * thr + .35 * ate).clamp(max=1), self.energy)
        # 상어 한 마리는 한 번에 한 마리만 잡고 잠시 쉰다
        ds = torch.cdist(self.sp, self.p).masked_fill(~was[:, None], 1e6)
        m, who = ds.min(-1)
        bite = (m < CATCH) & (self.full <= 0)
        eaten = torch.zeros(self.E, self.N, device=self.dev).scatter_add(1, who, bite.float()) > 0
        self.full = torch.where(bite, torch.full_like(self.full, 25.), (self.full - 1).clamp_min(0))
        dead = was & (eaten | (self.energy <= 0))
        reward = .3 * ate + .01 * was - 3. * dead
        if self.respawn:
            self.p = torch.where(dead[..., None], self._free(self.N), self.p)
            self.energy = torch.where(dead, 1., self.energy); self.stam = torch.where(dead, 1., self.stam)
        else:
            self.alive = was & ~dead
        return reward, dead, ate, dead & eaten


def rule_fish(o):
    """사람이 짠 규칙: 상어가 보이면 반대로, 아니면 먹이로, 벽은 피한다."""
    c = -math.pi + (torch.arange(SECT, device=o.device) + .5) * 2 * math.pi / SECT
    u = torch.stack([c.cos(), c.sin()], -1)
    sh, fo, wa = o[..., :8], o[..., 16:24], o[..., 24:32]
    danger = sh.amax(-1, keepdim=True) > .15
    best = torch.nn.functional.one_hot(fo.argmax(-1), 8) * (fo.amax(-1, keepdim=True) > 0)
    v = torch.where(danger, -(sh @ u) * 2, best.float() @ u) - ((wa - .6).clamp_min(0) * 2) @ u
    v[..., 0] += 1e-3
    ang = torch.atan2(v[..., 1], v[..., 0])
    thr = torch.where(danger[..., 0], 1., .0)
    return torch.stack([(ang / .35).clamp(-1, 1), thr], -1)
