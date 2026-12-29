# 2D rocket landing: PID vs reinforcement learning

A simulated rocket that has to land upright on a pad using only noisy sensors. I compare a hand-tuned PID controller with a reinforcement-learning (PPO) controller on the same 1,000 random landings. **PID landed more often; PPO used about 30% less fuel and touched down more softly.**

![PID and PPO landing the same scenario side by side](docs/landing.gif)

*Same start, gusts and sensor noise for both. This is one example where both land; the success rates are below.*

**Full report:** [2D Rocket Landing with a Kalman Filter, PID and PPO](https://docs.google.com/document/d/1_pgxXbb-XuCqbmePYXVGKF6Z-S7hcltV59B_BxiiFlo/edit)

## How it works

```mermaid
flowchart LR
    sim[Rocket physics<br/>thrust, gimbal, gravity, wind] --> sens[Noisy sensors<br/>position, tilt, spin]
    sens --> ekf[Extended Kalman filter<br/>estimates speed too]
    ekf --> pid[PID]
    ekf --> ppo[PPO neural network]
    pid --> act[Throttle and<br/>engine angle]
    ppo --> act
    act --> sim
```

The sensors never measure speed, and neither controller sees the true state. Both work only from the Kalman filter's estimate.

## Results

1,000 random landings per scenario, with the same starts, wind and noise for every controller. The PID gains were tuned on different random seeds from the ones used here.

| | PID | PPO, copy of PID | PPO, fine-tuned |
|---|---|---|---|
| Success, standard | **99.7%** | 99.7% | 97.4% |
| Success, gusts and 2x sensor noise | **96.1%** | 96.0% | 90.2% |
| Fuel, standard / hard | 130 / 127 | 130 / 128 | **91 / 98** |
| Touchdown speed, standard / hard (m/s) | 1.56 / 1.65 | 1.66 / 1.70 | **1.22 / 1.19** |

![Failed landings, fuel and touchdown speed for each controller](docs/results.png)

A landing counts as a success within 5 m of the pad center, with vertical speed under 2 m/s, horizontal speed under 1.5 m/s, tilt under 8° and spin under 0.5 rad/s.

## What I learned

- **Finding the failure beat blind tuning.** The first PID landed 74%. Most of its failures were from touching down tilted, so I made it straighten up below 10 m and re-tuned it. That brought it to 99.7%.
- **PPO on its own learned to hover forever.** Early landing attempts nearly always crash, so never landing scored better. Changing the rewards didn't fix it. Starting from a copy of the PID did.
- **Fine-tuning changed the strategy.** PPO brakes with less fuel and lands softer, but has less margin when gusts hit.

## Limitations

- The PPO result is from one training run. Another run could differ by a few points.
- The rocket has constant mass, no air drag and an engine that responds instantly.

## Files

| File | What it does |
|---|---|
| `sim.py` | Physics, sensors and Kalman filter |
| `env.py` | Gymnasium environment: rewards and landing rules |
| `pid.py`, `tune.py` | PID controller and its gain search |
| `train_ppo.py` | Copies the PID, then fine-tunes with PPO |
| `compare.py`, `evaluate.py` | The 1,000-landing comparison, writes `results.json` |
| `record.py`, `make_gif.py`, `plots.py` | Replays, the GIF and the results figure |
| `ppo_rocket.zip`, `ppo_bc_only.zip` | Trained models |

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python compare.py 1000      # reproduce the results with the trained models
python plots.py             # redraw the figure
python make_gif.py          # redraw the GIF (needs ffmpeg)
python train_ppo.py 600000  # optional: retrain PPO
```

## Development note

Built with substantial help from an AI assistant (Claude) for the code and write-ups.
