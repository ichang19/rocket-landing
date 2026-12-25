"""Record landing replays (PID vs PPO on identical scenarios) for the visual replay page."""
import json, numpy as np
from stable_baselines3 import PPO
from env import RocketLandingEnv, OBS_SCALE
from pid import PIDController
from evaluate import pid_policy_factory
import sim
m = PPO.load("ppo_rocket", device="cpu"); pid = PIDController(); fpid = pid_policy_factory(pid)
def roll(policy, seed, hard):
    kw = dict(gust_std=0.8, noise_scale=2.0) if hard else {}
    env = RocketLandingEnv(seed=seed, **kw); o, _ = env.reset(seed=seed); pid.reset()
    fr = []; d = False
    while not d:
        a = policy(o, env); o, r, te, tr, i = env.step(a)
        s, e = env.s, env.ekf.x
        fr.append([round(float(v), 2) for v in (s[0], max(s[1], 0), s[4], (a[0] + 1) / 2, a[1] * sim.MAX_GIMBAL, e[0], e[1])])
        d = te or tr
    return dict(frames=fr, success=bool(i["success"]), vy=round(float(abs(env.s[3])), 2), x=round(float(env.s[0]), 2))
ppo = lambda o, e: m.predict(o, deterministic=True)[0]
out = []
for k, (seed, hard) in enumerate([(2024, False), (7, False), (31, True), (45, True), (99, True), (123, True)]):
    out.append(dict(label=f"Scenario {k+1} ({'gusts + noisy sensors' if hard else 'standard'})", seed=seed, PID=roll(fpid, seed, hard), PPO=roll(ppo, seed, hard)))
json.dump(dict(replays=out, results=json.load(open("results.json"))), open("replays.json", "w"), separators=(",", ":"))
print([(r["label"], r["PID"]["success"], r["PPO"]["success"], len(r["PID"]["frames"]), len(r["PPO"]["frames"])) for r in out])
