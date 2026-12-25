"""Gymnasium environment: 2D rocket landing where the controller only sees the EKF estimate."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import sim

LAND_VY = 2.0      # max touchdown vertical speed (m/s)
LAND_VX = 1.5
LAND_TH = np.deg2rad(8.0)
LAND_OM = 0.5
PAD_HALF = 5.0     # landing pad half-width (m)
MAX_STEPS = 600

OBS_SCALE = np.array([20.0, 60.0, 10.0, 20.0, 0.5, 1.0])

class RocketLandingEnv(gym.Env):
    def __init__(self, wind_std=0.3, gust_std=0.0, noise_scale=1.0, train_mode=False, seed=None):
        super().__init__()
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(6,), dtype=np.float32)
        # action: [throttle in -1..1 -> 0..1, gimbal in -1..1 -> +-MAX_GIMBAL]
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.wind_std = wind_std
        self.train_mode = train_mode  # training only: start from a wider range of heights (curriculum)
        self.gust_std = gust_std      # per-step turbulence on top of the constant wind
        self.noise_scale = noise_scale  # multiplies all sensor noise
        self.rng = np.random.default_rng(seed)

    def true_state(self):
        return self.s.copy()

    def _obs(self):
        return np.clip(self.ekf.x / OBS_SCALE, -5, 5).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        r = self.rng
        self.s = np.array([
            r.uniform(-15, 15), (r.uniform(5, 60) if self.train_mode else r.uniform(45, 60)),
            r.uniform(-3, 3), r.uniform(-6, 0),
            r.uniform(-0.15, 0.15), r.uniform(-0.05, 0.05)])
        self.wind = r.normal(0.0, self.wind_std)
        z = sim.measure(self.s, r, self.noise_scale)
        est0 = np.array([z[0], z[1], 0.0, 0.0, z[2], z[3]])
        self.ekf = sim.EKF(est0, noise_scale=self.noise_scale)
        self.t = 0
        self.prev_shaping = self._shaping(self.ekf.x)
        return self._obs(), {}

    @staticmethod
    def _shaping(e):
        x, y, vx, vy, th, om = e
        v_des = -min(max(0.12 * y + 1.0, 1.0), 14.0)   # descent-rate profile: faster up high, slow near the ground
        return -(0.05 * abs(vy - v_des) + 0.02 * abs(x) + 0.1 * y + 0.1 * abs(vx) + 0.1 * abs(vy) + 1.0 * abs(th) + 0.2 * abs(om))

    def step(self, action):
        throttle = (float(action[0]) + 1.0) / 2.0
        gimbal = float(action[1]) * sim.MAX_GIMBAL
        gust = self.rng.normal(0.0, self.gust_std) if self.gust_std else 0.0
        self.s = sim.step_dynamics(self.s, throttle, gimbal, wind=self.wind + gust)
        self.ekf.predict(throttle, gimbal)
        self.ekf.update(sim.measure(self.s, self.rng, self.noise_scale))
        self.t += 1
        x, y, vx, vy, th, om = self.s
        shaping = self._shaping(self.ekf.x)
        reward = shaping - self.prev_shaping - 0.01 * throttle - 0.1   # small time cost: hovering must not beat landing
        self.prev_shaping = shaping
        terminated = truncated = False
        info = {"success": False}
        if y <= 0.0:
            terminated = True
            ok = (abs(vy) < LAND_VY and abs(vx) < LAND_VX and abs(th) < LAND_TH
                  and abs(om) < LAND_OM and abs(x) < PAD_HALF)
            info["success"] = bool(ok)
            reward += 100.0 if ok else -20.0 - 4.0 * (abs(vy) + abs(vx))   # softer touchdown = smaller penalty
            info.update(final=self.s.copy())
        elif abs(th) > 1.2 or abs(x) > 80 or y > 120:
            terminated = True
            reward -= 50.0
            info.update(final=self.s.copy())
        elif self.t >= MAX_STEPS:
            truncated = True
            reward -= 30.0   # ran out of time without landing
        return self._obs(), reward, terminated, truncated, info
