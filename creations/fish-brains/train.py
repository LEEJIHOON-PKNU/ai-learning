"""PPO 학습. 모든 뇌가 같은 수조, 상어, 보상, 학습량을 쓴다.  python train.py --iters 300 --seeds 0 1 2"""
import argparse, json, time
from pathlib import Path
import torch
from torch.distributions import Normal
from sim import Tank, OBS, rule_fish
from brains import Brain, KINDS, T

OUT = Path(__file__).parent / "outputs"; OUT.mkdir(exist_ok=True)
D = "cuda"


def push(win, o, dead=None):
    """창을 한 칸 밀고 새 감각을 넣는다. 죽었다 다시 태어나면 기억을 지운다."""
    if dead is not None: win = win * ~dead.view(-1, 1, 1)
    return torch.cat([win[:, 1:], o.reshape(-1, 1, OBS)], 1)


@torch.no_grad()
def evaluate(policy, sharks=2, worlds=128, steps=600, seed=9000, memory=True):
    """학습에 안 쓴 수조, 부활 없음. 같은 seed면 모든 뇌가 같은 시작 상태."""
    torch.manual_seed(seed)
    env = Tank(worlds, sharks=sharks, seed=seed, respawn=False)
    win = torch.zeros(worlds * env.N, T, OBS, device=D); life = food = caught = 0.
    for _ in range(steps):
        o = env.observe(); win = push(win if memory else win * 0, o)
        a = policy(o, win).view(worlds, env.N, 2)
        life += env.alive.float().mean().item()
        _, _, ate, eaten = env.step(a)
        food += ate.mean().item(); caught += eaten.float().mean().item()
    return dict(life=life / steps, survive=env.alive.float().mean().item(), food=food, caught=caught)


def brain_policy(net): return lambda o, w: net(w)[0]
BASE = {"무작위": lambda o, w: torch.rand(*o.shape[:2], 2, device=D) * 2 - 1, "사람 규칙": lambda o, w: rule_fish(o)}


def train(kind, seed, iters, worlds=64, L=32, epochs=3, batches=8, micro=4096):
    torch.manual_seed(seed)
    net = Brain(kind).to(D); opt = torch.optim.Adam(net.parameters(), lr=7e-4, eps=1e-5)
    env = Tank(worlds, seed=100 + seed); n = worlds * env.N
    win = push(torch.zeros(n, T, OBS, device=D), env.observe()); curve = []; t0 = time.time()
    for it in range(iters + 1):
        if it % 50 == 0:
            r = evaluate(brain_policy(net), worlds=64, seed=5000); curve.append(dict(it=it, steps=it * n * L, sec=time.time() - t0, **r))
            print(f"{kind:7s} s{seed} it{it:4d} 생존시간 {r['life']:.3f} 끝까지 {r['survive']:.3f} 먹이 {r['food']:.2f} {time.time()-t0:.0f}s", flush=True)
            torch.save(net.state_dict(), OUT / f"{kind}_s{seed}_{'init' if it == 0 else 'last'}.pt")
        if it == iters: break
        for gr in opt.param_groups: gr["lr"] = 7e-4 * (1 - it / iters)
        Ws, As, Ps, Vs, Rs, Ds = [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(L):
                mu, v = net(win); dist = Normal(mu, net.logstd.exp()); a = dist.sample()
                r, dead, _, _ = env.step(a.view(worlds, -1, 2))
                Ws.append(win); As.append(a); Ps.append(dist.log_prob(a).sum(-1)); Vs.append(v); Rs.append(r.view(-1)); Ds.append(dead.view(-1))
                win = push(win, env.observe(), dead.view(-1))
            last = net(win)[1]; adv = torch.zeros(L, n, device=D); g = 0.
            for t in reversed(range(L)):
                nv = last if t == L - 1 else Vs[t + 1]; live = (~Ds[t]).float()
                g = Rs[t] + .99 * nv * live - Vs[t] + .99 * .95 * live * g; adv[t] = g
        Ws, As, Ps, Vs = torch.cat(Ws), torch.cat(As), torch.cat(Ps), torch.cat(Vs); adv = adv.view(-1); ret = adv + Vs
        for _ in range(epochs):
            for i in torch.randperm(n * L, device=D).split(n * L // batches):
                A = (adv[i] - adv[i].mean()) / (adv[i].std() + 1e-8)
                opt.zero_grad()
                for j, Aj in zip(i.split(micro), A.split(micro)):   # 메모리를 아끼려고 나눠서 기울기 누적
                    mu, v = net(Ws[j]); dist = Normal(mu, net.logstd.exp()); ratio = (dist.log_prob(As[j]).sum(-1) - Ps[j]).exp()
                    loss = -torch.min(ratio * Aj, ratio.clamp(.8, 1.2) * Aj).mean() + .5 * (v - ret[j]).pow(2).mean() - .003 * dist.entropy().sum(-1).mean()
                    (loss * len(j) / len(i)).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), .5); opt.step()
    return net, curve


def tests(policy, learned=False):
    r = {"상어2": evaluate(policy), "상어4": evaluate(policy, sharks=4)}
    if learned: r["기억끔"] = evaluate(policy, memory=False)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0]); ap.add_argument("--kinds", nargs="+", default=KINDS)
    ap.add_argument("--worlds", type=int, default=64); ap.add_argument("--out", default="results.json"); a = ap.parse_args()
    res = {"baseline": {k: tests(p) for k, p in BASE.items()}, "runs": []}
    for k, v in res["baseline"].items(): print(k, v, flush=True)
    for s in a.seeds:
        for k in a.kinds:
            net, curve = train(k, s, a.iters, a.worlds)
            res["runs"].append(dict(kind=k, seed=s, params=sum(p.numel() for p in net.parameters()), curve=curve, test=tests(brain_policy(net), True)))
            print(k, s, res["runs"][-1]["params"], res["runs"][-1]["test"], flush=True)
            (OUT / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
