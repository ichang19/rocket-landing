"""PPO landing policy (Stable-Baselines3, CPU).

Plain PPO from scratch converged to hovering (a local optimum), so training is warm-started:
  1. behavior-clone the PID controller into the PPO actor (supervised, on PID rollouts),
  2. fine-tune with PPO on the 'hard' scenario (gusts + 2x sensor noise) so the policy can improve on the imitated behavior.
"""
import sys, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback
from env import RocketLandingEnv, OBS_SCALE
from pid import PIDController
import sim

HARD = dict(gust_std=0.8, noise_scale=2.0)
TRAIN = dict(HARD, train_mode=True)

def collect_pid_data(n_episodes=300, seed=777):
    env, pid = RocketLandingEnv(seed=seed, **TRAIN), PIDController()
    X, Y = [], []
    for i in range(n_episodes):
        o, _ = env.reset(seed=seed + i); pid.reset(); done = False
        while not done:
            th, g = pid.act(o * OBS_SCALE)
            a = np.array([th * 2 - 1, g / sim.MAX_GIMBAL], dtype=np.float32)
            X.append(o); Y.append(a)
            o, _, te, tr, _ = env.step(a); done = te or tr
    return torch.tensor(np.array(X)), torch.tensor(np.array(Y)).clamp(-1, 1)

def behavior_clone(model, epochs=60):
    X, Y = collect_pid_data()
    print("BC samples:", len(X), flush=True)
    opt = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(X)); tot = 0.0
        for i in range(0, len(X), 512):
            idx = perm[i:i + 512]
            mean = model.policy.get_distribution(X[idx]).distribution.mean
            loss = torch.nn.functional.mse_loss(mean, Y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        if ep % 10 == 0: print(f"BC epoch {ep} loss {tot / len(X):.5f}", flush=True)

if __name__ == "__main__":
    torch.set_num_threads(1)
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 600_000
    venv = make_vec_env(lambda: RocketLandingEnv(**TRAIN), n_envs=2, seed=0)
    model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=256, n_epochs=10, gamma=0.995, gae_lambda=0.95,
                learning_rate=1e-4, policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.5), seed=0, verbose=1, device="cpu")
    behavior_clone(model)
    model.save("ppo_bc_only")
    model.learn(total_timesteps=steps, callback=CheckpointCallback(100_000, "checkpoints", name_prefix="ppo"))
    model.save("ppo_rocket")
