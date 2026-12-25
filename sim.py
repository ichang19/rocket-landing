"""2D rocket landing dynamics, noisy sensors, and an extended Kalman filter."""
import numpy as np

G = 9.81
MASS = 1.0            # normalized
INERTIA = 0.6         # kg m^2 (normalized)
ARM = 1.0             # distance engine -> center of mass (m)
MAX_THRUST = 2.0 * MASS * G   # thrust-to-weight 2.0 at full throttle
MAX_GIMBAL = np.deg2rad(15.0)
DT = 0.05

# State: [x, y, vx, vy, theta, omega]; theta = 0 is upright, positive tilts toward +x.
def step_dynamics(s, throttle, gimbal, dt=DT, wind=0.0):
    x, y, vx, vy, th, om = s
    throttle = np.clip(throttle, 0.0, 1.0)
    gimbal = np.clip(gimbal, -MAX_GIMBAL, MAX_GIMBAL)
    T = throttle * MAX_THRUST
    # thrust direction in world frame: body axis tilted by theta, engine gimbaled by 'gimbal'
    ax = (T * np.sin(th + gimbal)) / MASS + wind
    ay = (T * np.cos(th + gimbal)) / MASS - G
    # torque from gimbaled engine at the tail (lever arm ARM)
    alpha = -(T * np.sin(gimbal) * ARM) / INERTIA
    om_n = om + alpha * dt
    th_n = th + om_n * dt
    vx_n = vx + ax * dt
    vy_n = vy + ay * dt
    return np.array([x + vx_n * dt, y + vy_n * dt, vx_n, vy_n, th_n, om_n])

# Sensors: noisy position (GPS-like), altitude (radar-like), attitude and gyro.
SENSOR_STD = np.array([1.0, 0.5, 0.02, 0.01])   # x, y, theta, omega

def measure(s, rng, noise_scale=1.0):
    z = np.array([s[0], s[1], s[4], s[5]])
    return z + rng.normal(0.0, SENSOR_STD * noise_scale)

class EKF:
    """Extended Kalman filter. Predict with the nonlinear dynamics (known controls), update with 4 sensors."""
    H = np.zeros((4, 6))
    H[0, 0] = H[1, 1] = H[2, 4] = H[3, 5] = 1.0

    def __init__(self, s0_est, p0=None, noise_scale=1.0):
        self.x = np.array(s0_est, dtype=float)
        self.P = np.diag([4.0, 4.0, 4.0, 4.0, 0.05, 0.05]) if p0 is None else p0
        self.Q = np.diag([1e-3, 1e-3, 0.05, 0.05, 1e-4, 1e-3])
        self.R = np.diag((SENSOR_STD * noise_scale) ** 2)

    def _jacobian(self, s, throttle, gimbal, dt):
        th = s[4]
        T = np.clip(throttle, 0, 1) * MAX_THRUST
        g = np.clip(gimbal, -MAX_GIMBAL, MAX_GIMBAL)
        F = np.eye(6)
        F[0, 2] = dt; F[1, 3] = dt; F[4, 5] = dt
        F[2, 4] = (T * np.cos(th + g) / MASS) * dt
        F[3, 4] = (-T * np.sin(th + g) / MASS) * dt
        return F

    def predict(self, throttle, gimbal, dt=DT):
        F = self._jacobian(self.x, throttle, gimbal, dt)
        self.x = step_dynamics(self.x, throttle, gimbal, dt)
        self.P = F @ self.P @ F.T + self.Q

    def update(self, z):
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
