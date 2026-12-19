# Self-Landing Rocket: Thrust Vector Control with PID and Reinforcement Learning, in 2D and 3D

[![tests](https://github.com/benbluestone18/Machine-learning-VS-PID-Rocket-Landing-Simulation/actions/workflows/tests.yml/badge.svg)](https://github.com/benbluestone18/Machine-learning-VS-PID-Rocket-Landing-Simulation/actions/workflows/tests.yml)

**Project website:** [watch PID and the AI pilot land the same rocket in 3D](https://benbluestone18.github.io/Machine-learning-VS-PID-Rocket-Landing-Simulation/), side by side, on real recorded landings.

The first time I watched SpaceX land a booster, I started thinking about how
more people are pushing to bring machine learning and neural networks into their
work. I wanted to see whether we could trust this technology with machines that
cost millions of dollars, where a failure could be catastrophic if the rocket
crashed in the wrong place. To find out, I designed a rocket in Fusion 360 and
built a physics-based simulation around it. Then I tested two "pilots" head to
head. One was a PID controller, built from hand-tuned rules that an engineer can
easily check and change quickly. The other was a neural network that learned by
trial and error over 3 million practice steps. My results show whether machine
learning can be trusted here, and whether it is worth the computing power to
train it instead of using a traditional PID controller.

Both pilots fly the same 400 randomized landings with wind, sensor noise and
engine error, first in 2D and then in full 3D with both gimbal axes (see
[The 3D version](#the-3d-version)).

<p align="center">
  <img src="results/ml_landing.gif" alt="The ML controller landing the rocket" width="640">
</p>

## Results at a glance

| Difficulty | Controller | Landings that succeeded | Touchdown speed (mean) | Fuel per landing |
|---|---|---|---|---|
| Standard | PID | **100%** (200/200) | **0.63 m/s** | 0.69 kg |
| Standard | ML (PPO) | **100%** (200/200) | 0.97 m/s | **0.56 kg** |
| Hard | PID | 80.5% (161/200) | 0.69 m/s | 0.80 kg |
| Hard | ML (PPO) | 79.5% (159/200) | 0.92 m/s | 0.64 kg |

- **Both controllers land every standard scenario.** On the hard scenarios
  (stronger wind, faster falls, bigger tilts), they are tied: a one landing
  difference out of 200 is within normal variation.
- **They make different trade-offs.** The ML controller uses about 19% less
  fuel but touches down harder; PID lands more gently and consistently. Both stay
  well under the 2 m/s safety limit. (The original PID was never tuned for fuel.
  Once it was, it matched the ML controller; see the experiment below.)
- **The ML controller never trained on the hard scenarios.** Its 79.5% there
  shows it can handle conditions it never practiced on.
- **Both can be retuned for a new priority, but not equally well.** When the
  goal moved to gentle landings, PID adapted in less time and kept its
  robustness, while the retrained ML controller's hard-scenario success fell from
  74% to 52.5%. See [The priority experiment](#the-priority-experiment).

<p align="center">
  <img src="results/comparison.png" alt="Success rates and touchdown speeds" width="800">
</p>

## The 3D version

The simulation was then upgraded to full 3D. The rocket can drift and tilt in
any direction, its orientation is tracked with quaternions, and the engine
gimbals on both axes of the Fusion design. The 3D PID runs its sideways and tilt
loops once for each horizontal direction. The 3D ML controllers were trained on
GitHub's servers with a reproducible workflow
([`train3d.yml`](.github/workflows/train3d.yml)), and every controller flew the
same 200 landings per tier.

<p align="center">
  <img src="results/pid3d_landing.gif" alt="The 3D PID controller landing the rocket" width="49%">
  <img src="results/ml_mixed3d_landing.gif" alt="The 3D ML controller landing the same scenario" width="49%">
</p>

| Difficulty | Controller | Landings that succeeded | Touchdown speed (mean) | Fuel per landing |
|---|---|---|---|---|
| Standard | PID | **100%** (200/200) | **0.63 m/s** | 0.68 kg |
| Standard | ML, standard practice | 98.0% (196/200) | 1.21 m/s | **0.52 kg** |
| Standard | ML, 30% hard practice | **100%** (200/200) | 1.11 m/s | 0.58 kg |
| Hard | PID | **74.5%** (149/200) | **0.69 m/s** | 0.80 kg |
| Hard | ML, standard practice | 56.0% (112/200) | 1.17 m/s | **0.61 kg** |
| Hard | ML, 30% hard practice | 70.5% (141/200) | 1.08 m/s | 0.67 kg |

- **3D is harder for both controllers.** PID still lands every standard
  landing, but its hard-tier success falls from 80.5% in 2D to 74.5%, mostly
  from tipping over (39 of its 51 failures), because it now has to correct tilt
  in two directions at once. The 3D scenarios use the same limits as 2D but are
  not identical, so this is a rough comparison.
- **Practising on hard landings helped the ML controller.** Trained like the 2D
  version, on standard landings only, it landed 56% of hard landings, and missing
  the pad was its main failure (40 times). With 30% of its practice on hard
  landings, it landed 70.5% of them, and still all of the standard ones.
  A second, independent training run (seed 1) showed the same pattern with a
  smaller gap: 60.0% vs. 69.0% on hard landings, again with no standard
  landings lost.
- **PID and the best ML controller are now close.** On the hard tier, 74.5% vs.
  70.5% (69.0% in the second run) is within normal variation. The trade-off
  from 2D also holds in 3D: in both runs every ML model used less fuel than PID
  on hard landings but touched down harder, about 1.5 to 1.9 times PID's speed.

Full results: [`results/comparison3d.md`](results/comparison3d.md) (the table above, training seed 0) and [`results/comparison3d_seed1.md`](results/comparison3d_seed1.md) (the second training run).

## How it works

### 1. The vehicle (CAD)

<img src="cad/exports/rocket_iso.png" alt="CAD model of the rocket" width="260" align="right">

The rocket is a 1.68 m, 150 mm diameter "hopper" with a propellant tank, four
landing legs and an engine on a **2-axis gimbal** (a pivoting mount that tilts
the engine up to ±8° in two directions). It is modeled in Fusion, and its mass properties are exported into the simulation.

<br clear="right">

### 2. The physics simulation

The simulation ([`rocket_sim/physics.py`](rocket_sim/physics.py)) models the
rocket in 2D with three **degrees of freedom**: sideways position, height and
tilt. Each step, it adds up the forces (gravity, engine thrust and air drag) and
the **torque** (twisting force) from the tilted engine, then moves the rocket
forward in time using the **Runge-Kutta (RK4)** method at 100 steps per second.

To make the problem realistic rather than ideal:

- **Fuel burns off.** The rocket gets lighter, and its center of mass moves as
  the 3 kg of propellant is used.
- **The engine has limits.** It cannot throttle below 40%, so a nearly empty
  rocket cannot hover and has to time its braking. The throttle and the gimbal
  also respond with a short delay instead of instantly.
- **The world is uncertain.** Every scenario has wind with random gusts, noisy
  sensors, and an engine that is up to ±5% (hard: ±10%) off its rated thrust.
  The controllers are not told the true values.

A landing **succeeds** only if, at touchdown, the rocket is falling slower than
2 m/s, moving sideways slower than 1 m/s, tilted less than 5°, rotating slower
than 10°/s, and within 2 m of the pad center. All limits are defined in one place,
[`rocket_sim/landing.py`](rocket_sim/landing.py).

### 3. Controller A: cascaded PID

A **PID controller** corrects an error using three terms: **P**roportional (how
big the error is now), **I**ntegral (error that has built up over time, such as
steady wind) and **D**erivative (how fast the error is changing, which prevents
overshooting). This one ([`rocket_sim/pid_controller.py`](rocket_sim/pid_controller.py))
is **cascaded**, meaning three loops feed into each other:

1. **Vertical:** height → target descent speed → throttle. It descends quickly
   when high and slows to under 1 m/s near the ground.
2. **Sideways:** distance from the pad → how far to lean the rocket.
3. **Attitude:** target lean vs. actual lean → gimbal angle.

### 4. Controller B: reinforcement learning (PPO)

The ML controller is a small **neural network** (two layers of 64 neurons) that
reads the same 8 sensor values as PID and outputs a throttle and a gimbal angle.
It was trained with **Proximal Policy Optimization (PPO)**, using
[Stable-Baselines3](https://stable-baselines3.readthedocs.io/), by flying
3 million simulated control steps.

Instead of being told *how* to fly, the agent is given a **reward function**,
a score that describes *what* a good landing is
([`rocket_sim/env.py`](rocket_sim/env.py)):

- points for progress toward a slow, upright descent over the pad,
- small costs for fuel burned and for time spent in the air,
- +100 for a successful landing, and a penalty for a crash that grows with how
  badly the limits were broken.

**Designing the reward was the hardest part.** The first version taught the
agent to **hover** until it ran out of fuel: since never touching down was
punished less than a crash, avoiding the ground looked "safer." Fixing it meant
making any touchdown score better than not landing, charging for time in the
air, and making the agent value the future more (raising the discount factor γ
from 0.99 to 0.999). After those changes, the agent went from 0% to over 95%
successful landings within one million training steps.

<p align="center">
  <img src="results/rl_training_progress.gif" alt="The same landing at different stages of training" width="800">
</p>

### 5. Fair testing

- **Same landings for everyone.** Every scenario comes from a random **seed**,
  so both controllers fly exactly the same 200 starts, wind gusts and sensor noise.
- **Test scenarios are kept separate.** Testing uses seeds from 10000 on. The
  ML agent trains on other random seeds, and PID was retuned only on a separate
  set of tuning seeds.
- **Nothing is removed for failing.** Before any flight, each scenario is checked
  with a physics calculation. Only scenarios that no controller could land (falling
  too fast to stop even at full thrust) would be skipped. None of the 400 test
  scenarios were.

## The priority experiment

In a real project, engineers decide what matters most, such as saving fuel or
protecting the vehicle with a gentle touchdown. This experiment asked: **when
that priority changes, how well does each controller adapt?**

- **PID** was retuned by changing its descent profile (how fast to fall at each
  height). Thirty combinations were tried on 100 separate tuning scenarios
  ([`tune_pid_profile.py`](scripts/tune_pid_profile.py)), and the most
  fuel-efficient and the softest versions that landed all 100 were kept.
- **ML** was retrained once with a new reward: fuel made 3× cheaper and a bonus
  of up to +60 for a gentle touchdown. Nothing else changed.
- All five controllers were then tested on **200 fresh scenarios per tier**
  that none of them had seen before.

| Controller | Standard success | Hard success | Touchdown speed | Fuel per landing |
|---|---|---|---|---|
| PID (original) | 100.0% | 75.0% | 0.63 m/s | 0.685 kg |
| PID tuned for fuel | 99.0% | 73.5% | 1.02 m/s | **0.554 kg** |
| PID tuned for soft | 98.5% | 72.0% | **0.18 m/s** | 0.651 kg |
| ML, fuel reward | 99.5% | 74.0% | 0.96 m/s | 0.559 kg |
| ML, soft reward | 97.0% | 52.5% | 0.24 m/s | 0.688 kg |

<p align="center">
  <img src="results/priority_experiment.png" alt="Fuel vs touchdown speed for each controller" width="640">
</p>

**What it shows:**

- **Both controllers adapted.** Changing only two reward weights moved the ML
  controller from 0.96 to 0.24 m/s touchdowns, without telling it *how* to land
  more gently. The reward really is where the engineering priorities live.
- **PID adapted as well or better, and more cheaply.** The soft PID landed
  more gently *and* used less fuel than the soft ML controller, and its fuel
  version matched the ML fuel version. Retuning PID took about 3 minutes; each
  ML retrain took 30 minutes.
- **The ML controller's change had a hidden cost.** The soft-reward agent's
  hard-tier success fell from 74% to 52.5%. Most of the extra failures (42) were
  the rocket climbing away: when it fell faster than anything it had practiced,
  it over-braked and shot back up. The PID versions kept their robustness
  because their structure (the three loops) did not change.
- **Caveats.** PID got a 30-setting search, while ML got a single training run,
  which favors PID. The hard-tier numbers also vary by about ±5% between seed
  sets (original PID: 80.5% in the main test, 75.0% here), so small gaps are not
  meaningful.

**Conclusion:** in this project, ML was not more adjustable than PID. ML's
strength is that you describe *what* you want and it finds a strategy on its
own. The price is that you cannot easily predict what else changes, so every
retrain needs to be tested again across the full range of conditions.

## Repository layout

```
├── cad/                       Fusion and exported CAD (STEP, STL, mass properties)
├── rocket_sim/                the simulation package
│   ├── vehicle.py             vehicle from CAD data + engine and fuel model
│   ├── physics.py             2D rigid-body dynamics, RK4 integration
│   ├── scenarios.py           random starts, wind, sensor noise, landability check
│   ├── landing.py             success and failure rules
│   ├── flight.py              runs one landing with any controller
│   ├── pid_controller.py      cascaded PID controller
│   ├── env.py                 Gymnasium environment and reward for RL
│   ├── live_view.py           live window for watching training
│   ├── visualize.py           plots and animations
│   ├── rotation3d.py          quaternion maths for 3D orientation
│   ├── physics3d.py           3D rigid-body dynamics with a two-axis gimbal
│   ├── pid3d.py               3D PID controller
│   ├── scenarios3d.py         random 3D starts and disturbances
│   ├── flight3d.py            runs one 3D landing, judges the touchdown
│   ├── env3d.py               3D environment and reward for RL
│   └── visualize3d.py         3D animations
├── scripts/                   command-line entry points (see below)
├── tests/                     automated tests (pytest)
├── models/                    trained ML controllers
├── results/                   figures, GIFs and result tables
└── docs/report.md             technical report
```

## Running it yourself

Requires **Python 3.11 or newer**.

```bash
git clone https://github.com/benbluestone18/Machine-learning-VS-PID-Rocket-Landing-Simulation.git
cd Machine-learning-VS-PID-Rocket-Landing-Simulation
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # run the tests
```

| Command | What it does |
|---|---|
| `python scripts/run_landing.py --controller pid` | fly one landing, save a plot and GIF to `results/` |
| `python scripts/run_landing.py --controller ml --seed 42` | same, with the ML controller and another scenario |
| `python scripts/evaluate.py` | the main 400-landing comparison |
| `python scripts/train_rl.py --watch` | train the ML controller and watch it learn live |
| `python scripts/make_progress_gif.py` | GIF of the same landing at several training stages |
| `python scripts/tune_pid_profile.py` | retune PID for fuel or soft landings (tuning seeds only) |
| `python scripts/priority_experiment.py` | the priority experiment on fresh scenarios |
| `python scripts/evaluate3d.py` | the 3D comparison (PID plus any trained 3D models in `models/`) |
| `python scripts/run_landing3d.py --controller ml-mixed` | fly one 3D landing and save a GIF |
| `python scripts/train_rl3d.py --hard-fraction 0.3` | train a 3D ML controller (slow; the GitHub workflow does this) |

## Limitations and next steps

- **Roll is not controlled.** In 3D, a single gimbaled engine cannot create
  the torque needed to stop the rocket spinning around its long axis. Nothing in
  the simulation makes it spin, but a real rocket would need small side
  thrusters for this.
- **Simulation only.** The model leaves out effects like fuel sloshing, engine
  start-up delay and leg bounce, so the results show how the controllers compare
  rather than how a real vehicle would perform.
- **Few training runs.** RL results vary between training runs. Each 2D ML
  result comes from one run, and each 3D ML result from two runs. A
  stronger study would train more and report the spread.
- **ML results vary slightly between computers.** The PID gives identical
  results everywhere, but tiny differences in how processors do the neural
  network's arithmetic can change a close landing. Re-running the 3D ML models
  on another computer changed up to 7 of 200 hard-tier results (about ±1.5%).
- **The two controllers fail on different scenarios.** On the hard tier, 38
  landings were saved by only one of the two controllers, which suggests a
  combined approach could beat both.

## Tools used

The code and calculations were written with the help of Claude (Anthropic's AI).
Tools: Python, NumPy, Matplotlib, Gymnasium, Stable-Baselines3 (PyTorch),
pytest and Autodesk Fusion.

## What I learned

Throughout this project, I learned how a testing environment for AI to train and be tested in is built, and how to write reward functions for PPO that guide the AI toward a successful mission. I also learned how machine learning compares to traditional feedback control.

I was surprised by how the AI reacted to some of the reward functions I tested. For example, it chose hovering as a "safer" option than landing. Instead of doing what I expected based on the objective, the AI decided it was better to purposely "fail" the test, because that resulted in a better score. This showed me how differently machines can approach a problem than humans do, and it makes me wonder what else AI will learn to cut corners on when given larger tasks and more autonomy in the world we live in. I also found that, unlike with PID, it is hard to tell why a machine learning controller takes certain actions, which leaves us guessing at its reasons instead of having a definite answer. This connects back to the problem of alignment as machines get smarter.

This project also challenged my original hypothesis that machine learning would be more able to adapt, because it can find its own path based on the reward function. When I changed the priority to soft landings, the retuned PID controller gave similar or better results and took minutes instead of a full retraining, while the AI's success on hard landings dropped from 74% to 52.5%. I think this matters because, while everyone rushes to build AI that uses large amounts of energy, there may be more efficient methods for problems we already understand well. I still believe AI will be far ahead on complex tasks where humans only know the final objective and the machine has to figure out the path. That is where AI is able to shine, and where compute power should be focused, rather than on areas where we already understand the path in the middle.

## License

[MIT](LICENSE)
