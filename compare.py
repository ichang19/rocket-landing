"""Evaluate PID vs PPO on 1,000 randomized landings (identical seeds) in two scenarios; write results.json and plots."""
import json, sys, numpy as np
from stable_baselines3 import PPO
from evaluate import run, pid_policy_factory
from pid import PIDController

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
SCEN = {"standard": {}, "hard (gusts + 2x sensor noise)": dict(gust_std=0.8, noise_scale=2.0)}
pid = PIDController()
ctrls = {"PID": (pid_policy_factory(pid), pid.reset)}
for name, path in [("PPO (behavior-cloned init only)", "ppo_bc_only"), ("PPO (fine-tuned)", "ppo_rocket")]:
    m = PPO.load(path, device="cpu")
    ctrls[name] = ((lambda mm: (lambda o, e: mm.predict(o, deterministic=True)[0]))(m), None)
res = {}
for sc, kw in SCEN.items():
    res[sc] = {}
    for cn, (fn, rs) in ctrls.items():
        r = run(fn, n=N, reset_fn=rs, **kw)
        res[sc][cn] = {k: round(float(v), 3) for k, v in r.items()}
        print(f"{sc:34s} {cn:34s} {res[sc][cn]}", flush=True)
json.dump(res, open("results.json", "w"), indent=2)
