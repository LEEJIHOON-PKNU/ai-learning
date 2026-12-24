"""같은 시작 상태의 수조를 뇌마다 재생해 index.html 한 파일로 만든다.  python record.py results.json"""
import json, sys
from pathlib import Path
import torch
from sim import Tank, OBS, rule_fish
from brains import Brain, KINDS, T
from train import push, brain_policy, OUT

D = "cpu"   # 수조 하나라 CPU로 충분, 학습 중인 GPU를 방해하지 않는다
torch.set_num_threads(4)

STEPS, SEED = 600, 777   # 수조는 결과를 보기 전에 고정


@torch.no_grad()
def play(policy):
    env = Tank(1, device=D, seed=SEED, respawn=False); win = torch.zeros(env.N, T, OBS, device=D); fr = []; n = 0
    q = lambda x: (x * 10).round().int().flatten().tolist()
    for _ in range(STEPS):
        o = env.observe(); win = push(win, o)
        fr.append([q(env.p[0]), (env.a[0] * 100).round().int().tolist(), env.alive[0].int().tolist(),
                   q(env.sp[0]), (env.sa[0] * 100).round().int().tolist(), q(env.food[0]), n])
        n += int(env.step(policy(o, win).view(1, env.N, 2))[2].sum())
    return dict(rock=q(env.rock[0]), r=q(env.rock_r[0]), frames=fr)


def load(kind, when):
    net = Brain(kind).to(D); net.load_state_dict(torch.load(OUT / f"{kind}_s0_{when}.pt", map_location=D, weights_only=True)); return brain_policy(net)


runs, base = [], {}
for f in sys.argv[1:]:
    j = json.loads(Path(f).read_text(encoding="utf-8")); runs += j["runs"]; base = j["baseline"]
data = dict(kinds=KINDS, base=base, runs=[{k: r[k] for k in ("kind", "seed", "params", "test")} for r in runs],
            plays={"사람 규칙": {"last": play(lambda o, w: rule_fish(o))},
                   **{k: {w: play(load(k, w)) for w in ("init", "last")} for k in KINDS}})
here = Path(__file__).parent
html = (here / "viewer_template.html").read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
(here / "index.html").write_text(html, encoding="utf-8"); print("index.html", len(html) // 1024, "KB")
