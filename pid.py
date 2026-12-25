"""PID/PD baseline landing controller acting on the EKF state estimate."""
import numpy as np
import sim

class PIDController:
    def __init__(self, kp_v=0.5, ki_v=0.02, kd_v=0.0, descent_gain=0.12, vmax=14.0, vtouch=1.0,
                 kx=0.05, kvx=0.15, kth=3.0, kom=2.2, max_tilt=0.35, taper_h=10.0):
        self.kp_v, self.ki_v, self.kd_v = kp_v, ki_v, kd_v
        self.descent_gain, self.vmax, self.vtouch = descent_gain, vmax, vtouch
        self.kx, self.kvx, self.kth, self.kom, self.max_tilt, self.taper_h = kx, kvx, kth, kom, max_tilt, taper_h
        self.int_v = 0.0

    def reset(self):
        self.int_v = 0.0

    def act(self, est, dt=sim.DT):
        x, y, vx, vy, th, om = est
        # vertical: PI on descent-rate error, gravity feedforward scaled by tilt
        v_des = -np.clip(self.descent_gain * max(y, 0.0) + self.vtouch, self.vtouch, self.vmax)
        e = v_des - vy
        self.int_v = np.clip(self.int_v + e * dt, -5, 5)
        hover = sim.MASS * sim.G / max(np.cos(th), 0.5)
        thrust = hover + sim.MASS * (self.kp_v * e + self.ki_v * self.int_v)
        throttle = np.clip(thrust / sim.MAX_THRUST, 0.0, 1.0)
        # lateral: outer loop -> desired tilt; inner loop PD on attitude -> gimbal
        taper = np.clip(y / self.taper_h, 0.0, 1.0)   # fade tilt command to upright near the ground
        th_des = taper * np.clip(-(self.kx * x + self.kvx * vx), -self.max_tilt, self.max_tilt)
        gimbal_cmd = -(self.kth * (th_des - th) - self.kom * om)   # negative torque convention
        gimbal = np.clip(gimbal_cmd, -sim.MAX_GIMBAL, sim.MAX_GIMBAL)
        return throttle, gimbal
