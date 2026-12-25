import numpy as np, sys
from env import RocketLandingEnv

def run(policy_fn, n=1000, seed=12345, reset_fn=None, **env_kw):
    env = RocketLandingEnv(seed=seed, **env_kw)
    succ, vy_f, x_f, fuel = [], [], [], []
    for i in range(n):
        obs, _ = env.reset(seed=seed + i)
        if reset_fn: reset_fn()
        done, thr_sum = False, 0.0
        while not done:
            a = policy_fn(obs, env)
            obs, r, term, trunc, info = env.step(a)
            thr_sum += (a[0] + 1) / 2
            done = term or trunc
        succ.append(info["success"])
        fin = info.get("final", env.true_state())
        vy_f.append(abs(fin[3])); x_f.append(abs(fin[0])); fuel.append(thr_sum)
    return dict(success_rate=100 * np.mean(succ), mean_abs_vy=float(np.mean(vy_f)),
                mean_abs_x=float(np.mean(x_f)), mean_fuel=float(np.mean(fuel)))

def pid_policy_factory(ctrl):
    import sim
    def f(obs, env):
        from env import OBS_SCALE
        est = obs * OBS_SCALE
        throttle, gimbal = ctrl.act(est)
        return np.array([throttle * 2 - 1, gimbal / sim.MAX_GIMBAL], dtype=np.float32)
    return f

if __name__ == "__main__":
    from pid import PIDController
    c = PIDController()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    print('standard', run(pid_policy_factory(c), n=n, reset_fn=c.reset))
    print('hard    ', run(pid_policy_factory(c), n=n, reset_fn=c.reset, gust_std=0.8, noise_scale=2.0))
