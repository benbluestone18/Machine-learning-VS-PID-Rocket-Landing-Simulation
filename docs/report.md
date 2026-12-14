# Technical Report: PID vs. Reinforcement Learning for a Thrust-Vectored Rocket Landing

## 1. Goal

Land a small rocket upright on a pad using only **thrust vector control**
(tilting the engine) and throttle, and compare two ways of designing the
controller:

- a hand-designed **cascaded PID controller**, and
- a **neural network trained by reinforcement learning (PPO)**.

Both are tested on the same randomized scenarios. The vehicle's mass properties
come from a CAD model, so the simulated rocket matches the designed one.

## 2. Vehicle

The vehicle is built by a Fusion script (`cad/fusion/BuildRocket/BuildRocket.py`)
with real materials (aluminum 6061 structure, steel engine and gimbal ring, ABS
nose cone). Fusion computes the mass properties, which are exported to
`cad/exports/vehicle_params.json`:

| Property | Value |
|---|---|
| Length (nozzle exit to nose tip) | 1.68 m |
| Body diameter | 150 mm |
| Dry mass | 9.10 kg |
| Center of mass (above nozzle exit) | 0.603 m |
| Pitch moment of inertia about the CoM | 1.77 kg·m² |
| Gimbal pivot (above nozzle exit) | 0.230 m |
| Gimbal range | ±8° on two axes |

The simulation adds an engine and propellant model on top of the CAD data:
240 N maximum thrust, 40% minimum throttle, a specific impulse of 200 s, and 3 kg
of propellant (density 800 kg/m³). The propellant is modeled as a solid cylinder
resting on the tank floor, so the total mass, the center of mass and the moment
of inertia all change as fuel burns (the parallel-axis theorem combines the dry
vehicle and the fuel). Full of fuel, the center of mass sits at 0.566 m; empty,
at 0.603 m.

Because the engine cannot throttle below 40% (96 N), a nearly empty rocket
(9.1 kg, weighing 89 N) **cannot hover**. It must time its final braking burn,
like a real booster landing, which makes the control problem much harder than
simply hovering down.

## 3. Simulation

The rocket is modeled in 2D as a rigid body with three degrees of freedom: sideways
position *x*, height *y* and tilt *θ*. The state also tracks the velocities and
the remaining fuel.

**Forces and torque.** With engine thrust *T*, gimbal angle *δ* and lever arm *L*
(the distance from the gimbal pivot up to the center of mass):

- Thrust acts along the engine axis, at angle θ + δ from vertical.
- The gimbaled thrust creates a torque of −*L*·*T*·sin(δ) about the center of mass.
- Drag is computed separately along the rocket's axis and across it, using the
  wind-relative velocity.
- Gravity is 9.81 m/s².

Newton's second law (*F* = *ma*) and its rotational version (*τ* = *Iα*) give the
accelerations, which are integrated with the 4th-order Runge-Kutta method at
100 Hz. The controllers run at 20 Hz, like a real flight computer, and each
command is held between updates.

**Actuator limits.** The throttle follows its command with a 0.15 s lag, and the
gimbal can turn at most 60°/s. Both limits are applied the same way to every
controller.

**Disturbances.** Each scenario draws its starting conditions, wind and engine
error from a seeded random generator:

| | Standard | Hard |
|---|---|---|
| Starting height | 30 to 60 m | 40 to 80 m |
| Falling speed | 5 to 15 m/s | 12 to 22 m/s |
| Sideways offset / drift | ±15 m / ±3 m/s | ±30 m / ±6 m/s |
| Starting tilt / tilt rate | ±10° / ±5°/s | ±20° / ±10°/s |
| Steady wind / gust size | ±4 m/s / 1.5 m/s | ±8 m/s / 3 m/s |
| Engine thrust error | ±5% | ±10% |

Gusts follow an Ornstein-Uhlenbeck process (a random walk that drifts back toward
zero), and every sensor reading has Gaussian noise added. Neither controller
knows the true wind or engine error.

**Landing rules.** A touchdown counts as a success only if the vertical speed is
under 2 m/s, the sideways speed is under 1 m/s, the tilt is under 5°, the tilt
rate is under 10°/s and the rocket is within 2 m of the pad center. A flight also
fails if it runs out of fuel, tilts past 60°, climbs 20 m above its starting
height, drifts 100 m sideways, or lasts longer than 60 s.

## 4. Controllers

### 4.1 Cascaded PID

Three loops feed into each other (`rocket_sim/pid_controller.py`):

1. **Vertical.** A target descent speed is set from the height above the ground:
   *v*ₜ = min(0.8 + 0.3·*h*, 7) m/s. A PI loop on the speed error gives the thrust
   needed, which is divided by cos(tilt) to make up for the lost vertical push
   when the rocket leans.
2. **Sideways.** A PID loop on the distance from the pad gives a wanted sideways
   acceleration, which becomes a target lean angle (limited to ±15°).
3. **Attitude.** A PD loop on the lean error gives a wanted angular acceleration.
   Multiplying by the moment of inertia gives the torque needed, and solving
   torque = −*L*·*T*·sin(δ) gives the gimbal angle.

Because the loops use the current mass, center of mass and inertia from the
vehicle model, the controller adapts as fuel burns.

### 4.2 Reinforcement learning (PPO)

The environment (`rocket_sim/env.py`) follows the Gymnasium interface.

- **Observation:** 8 noisy, scaled values: sideways position, height above the
  ground, both velocities, tilt, tilt rate, fuel fraction and current gimbal angle.
- **Action:** 2 values in [−1, 1], mapped onto the throttle range (40 to 100%)
  and the gimbal range (±8°).
- **Policy:** a multilayer perceptron with two hidden layers of 64 units.
- **Training:** PPO (Stable-Baselines3) for 3 million steps with 4 parallel
  environments. Settings: 2048 steps per rollout, batch size 512, 10 epochs,
  learning rate 3·10⁻⁴, γ = 0.999, GAE λ = 0.95, clip range 0.2. A training run
  takes about 30 minutes on 4 CPU cores.

**Reward.** Each step, the agent receives the change in a "potential" that
measures how close the rocket is to an ideal approach:

Φ = −(|*x*| + *h* + 2|*v*ₓ| + 3|*v*ᵧ − *v*ₜ(*h*)| + 20|θ| + 4|ω|)

where *v*ₜ(*h*) is the same target descent profile the PID controller uses. Rewarding
the *change* in Φ (potential-based shaping) pays for progress and takes the
same amount back for moving away, so it cannot be farmed. On top of this:

- −3 per kg of fuel burned, and −0.05 for every step spent in the air,
- +100 for a successful landing,
- for a failed touchdown: −10 minus 10 points per unit over each limit, capped at −100,
- −150 for never touching down (fuel ran out, the rocket tumbled, flew away, or timed out).

### 4.3 What went wrong first: the hovering agent

The first reward used γ = 0.99, gave −100 for never touching down, and could give
a hard crash an even larger penalty. A 300,000-step trial run got **worse** over
time: the average flight grew to 39 seconds, about four times a normal landing.
The agent had learned to **hover**. Since a crash could cost more than never
landing, staying in the air was the "safest" strategy it could find.

Two problems combined:

1. **The penalty order was wrong.** Fixed by making never landing (−150) worse
   than any touchdown (at most −100), and charging a small cost for time in the air.
2. **The agent was short-sighted.** With decisions at 20 Hz, γ = 0.99 discounts a
   reward 10 seconds away by 0.99²⁰⁰ ≈ 0.13, so the +100 for landing looked
   almost worthless from the top of the descent. Raising γ to 0.999 (0.999²⁰⁰ ≈ 0.82)
   fixed this.

After these changes, the share of successful training landings went from 0% to
about 97% within 750,000 steps, and reached 100% by the end of training.

## 5. Evaluation method

- **Seeds.** Every scenario is generated from an integer seed, so both
  controllers face exactly the same start, gusts and sensor noise.
- **Separate seed ranges.** The main comparison uses seeds from 10000 on. The RL
  agent trains on random seeds from 1,000,000 up. PID retuning (Section 7) uses
  seeds 30000 to 30099 only, and the priority experiment is tested on seeds from
  20000 on.
- **Landability check.** Before flying, each scenario is checked with a
  deliberately generous calculation (full thrust immediately, no lag, no tilt)
  of whether the fall can be stopped before touchdown. Scenarios that fail this
  check would be skipped, because no controller could land them. Scenarios are
  never removed because a controller failed them. In practice, none of the test
  scenarios failed the check; the tightest hard scenario still had 10.9 m to spare.
- **Training-rule note.** The main ML model was trained with an earlier version
  of the fly-away rule (150 m ceiling instead of 20 m above the start). All
  testing uses the current rules for both controllers.

## 6. Results

200 scenarios per tier, both controllers on the same seeds
(`results/comparison.md`):

| Tier | Controller | Success | Touchdown speed, mean / 95th percentile | Miss distance, mean | Fuel per landing | Main failure |
|---|---|---|---|---|---|---|
| Standard | PID | 100.0% (200/200) | 0.63 / 0.68 m/s | 0.34 m | 0.69 kg | none |
| Standard | ML (PPO) | 100.0% (200/200) | 0.97 / 1.08 m/s | 0.30 m | 0.56 kg | none |
| Hard | PID | 80.5% (161/200) | 0.69 / 0.97 m/s | 0.90 m | 0.80 kg | tipped over (28) |
| Hard | ML (PPO) | 79.5% (159/200) | 0.92 / 1.14 m/s | 1.11 m | 0.64 kg | tipped over (17) |

Observations:

- **Success rates are tied.** Both land all 200 standard scenarios, and the
  hard-tier gap is one landing. With 200 trials, a gap this small could come
  from chance alone.
- **Different trade-offs.** The ML controller uses 19% less fuel on the standard
  tier but touches down about 50% faster (still under half the 2 m/s limit).
  Its reward charged for fuel, and it learned to brake later and harder.
- **Generalization.** The ML agent only trained on standard-tier scenarios, yet
  matches PID on the hard tier.
- **Different failures.** On the hard tier, PID fails mostly by **tipping over**
  at touchdown (28 of 39). The ML controller's failures are more spread out:
  tipping over (17), missing the pad (14), too fast sideways (9), and losing
  control once. Only 21 scenarios defeated both controllers; 20 defeated only the
  ML controller and 18 only PID.

## 7. The priority experiment

**Question.** In engineering, the controller's priorities are a design
decision: fuel is limited, but a hard landing can damage the vehicle. When the
priority moves from saving fuel toward a gentle touchdown, how well does each
type of controller adapt?

**Protocol (fixed before any results were seen).**

- *PID:* the three descent-profile settings (touchdown speed, descent gain,
  maximum descent speed) were swept over a 5 × 3 × 2 grid on 100 tuning seeds
  (30000 to 30099). Among the settings that landed all 100, the lowest-fuel
  setting became "PID tuned for fuel" (touchdown speed 1.2 m/s, gain 0.3 s⁻¹,
  maximum 10 m/s) and the lowest-touchdown-speed setting became "PID tuned for soft"
  (0.4 m/s, 0.6 s⁻¹, 7 m/s). The full sweep is in `results/pid_tuning.csv`.
- *ML:* one new agent was trained with the "soft" reward priority: fuel cost
  lowered from 3 to 1 per kg, plus a bonus on successful landings of
  60 × (2 − *v*) / 2, where *v* is the touchdown speed in m/s. All other
  settings, including the training seed, matched the main model.
- *Test:* all five controllers flew the first 200 landable seeds from 20000 on,
  per tier. None of these seeds had been used for training, tuning or the main
  comparison.

**Results** (`results/priority_experiment.md`; speed and fuel are means over the
successful standard-tier landings):

| Controller | Standard success | Hard success | Touchdown speed | Fuel per landing |
|---|---|---|---|---|
| PID (original) | 100.0% | 75.0% | 0.63 m/s | 0.685 kg |
| PID tuned for fuel | 99.0% | 73.5% | 1.02 m/s | 0.554 kg |
| PID tuned for soft | 98.5% | 72.0% | 0.18 m/s | 0.651 kg |
| ML, fuel reward | 99.5% | 74.0% | 0.96 m/s | 0.559 kg |
| ML, soft reward | 97.0% | 52.5% | 0.24 m/s | 0.688 kg |

Hard-tier failures of the soft-reward ML agent: flew away 42, tipped over 18,
missed the pad 15, out of fuel 12, too fast sideways 8. For the fuel-reward
agent: tipped over 29, too fast sideways 12, missed the pad 11.

**Discussion.**

1. *Both designs can express a priority.* Changing two reward weights cut the ML
   agent's touchdown speed by 75% (0.96 → 0.24 m/s) at a 23% fuel cost, with no
   change to how the agent is built. This supports the idea that the reward function
   is where an engineer's priorities are written down.
2. *PID reached better trade-off points.* The soft PID beat the soft ML agent on
   both touchdown speed and fuel, and the two fuel-priority controllers
   finished within 1% of each other on fuel. The original PID was never tuned
   for fuel, which is why the main comparison made ML look more fuel-efficient
   than PID really is.
3. *Robustness was the real difference.* Retuning PID changed hard-tier
   success by at most 3 percentage points, because the loop structure that
   handles disturbances stayed the same. The soft ML agent lost 21.5 points.
   Its main new failure was climbing away: falling faster than any training
   scenario, it braked so hard that it rose more than 20 m. Behavior outside
   the training conditions is not directly controlled by the reward, so it can
   change in ways that are hard to predict.
4. *Cost of a change.* The PID sweep took about 3 minutes of computing time. Each
   ML training run took about 30 minutes, and only one was done for each priority.

**Caveats.** The comparison favors PID in tuning effort (30 settings vs. one
training run). Each ML result comes from a single training seed. Training the
soft agent on hard-tier scenarios as well would likely recover much of its
robustness, but that was not part of the protocol and was not tested. Hard-tier
success also varies by about ±5 percentage points between seed sets (the original
PID scored 80.5% on seeds 10000+ and 75.0% on seeds 20000+), so differences
smaller than that are not meaningful.

## 8. The 3D version

### 8.1 What changed

- **State.** 14 numbers: position and velocity in three directions, orientation
  as a quaternion, three body rotation rates, and fuel. Integrated with RK4 at
  100 Hz, as in 2D. Quaternions avoid the gimbal-lock problem of angle-based
  orientation.
- **Engine.** Two gimbal hinges, each limited to the same angle and speed as the
  2D engine. The thrust direction combines both hinge angles.
- **Vehicle.** The Fusion script now also exports roll inertia
  (0.162 kg·m², about 11 times smaller than pitch inertia). Touchdown is
  judged on all four legs.
- **Roll.** One gimbaled engine cannot create roll torque, so roll is not
  controlled. Spinning does not count as tipping over.
- **Scenarios.** Same ranges as 2D for each quantity, but every sideways value
  (start offset, drift, tilt, wind) gets a random direction.

### 8.2 Controllers

- **PID.** The 2D height loop is reused. The sideways and tilt loops run once
  for each horizontal axis, each driving one gimbal hinge.
- **PPO.** 18 observations and 3 actions (throttle and two gimbal angles), the
  same network size (64×64), settings and 3 million training steps as 2D.
  Training ran on GitHub Actions. Two practice mixes were compared:
  standard landings only (as in 2D), and 30% hard landings.

### 8.3 Results

200 scenarios per tier, all controllers on the same seeds
(`results/comparison3d.md`, training seed 0):

| Tier | Controller | Success | Touchdown speed, mean / 95th percentile | Miss distance, mean | Fuel per landing | Main failures |
|---|---|---|---|---|---|---|
| Standard | PID | 100.0% (200/200) | 0.63 / 0.68 m/s | 0.46 m | 0.68 kg | none |
| Standard | ML, standard practice | 98.0% (196/200) | 1.21 / 1.42 m/s | 0.65 m | 0.52 kg | missed the pad (2), too fast sideways (2) |
| Standard | ML, 30% hard practice | 100.0% (200/200) | 1.11 / 1.28 m/s | 0.65 m | 0.58 kg | none |
| Hard | PID | 74.5% (149/200) | 0.69 / 0.96 m/s | 1.00 m | 0.80 kg | tipped over (39), too fast sideways (11) |
| Hard | ML, standard practice | 56.0% (112/200) | 1.17 / 1.65 m/s | 2.02 m | 0.61 kg | missed the pad (40), tipped over (27) |
| Hard | ML, 30% hard practice | 70.5% (141/200) | 1.08 / 1.48 m/s | 1.55 m | 0.67 kg | tipped over (35), too fast sideways (11) |

A second, independent training run (seed 1) used the same settings and a
different random seed. The PID rows were identical, as they must be. The ML
rows (full table: `results/comparison3d_seed1.md`):

| Tier | Controller | Success | Touchdown speed (mean / 95th pct) | Miss distance | Fuel | Main failures |
|---|---|---|---|---|---|---|
| Standard | ML, standard practice | 98.5% (197/200) | 1.07 / 1.32 m/s | 0.56 m | 0.55 kg | missed the pad (3) |
| Standard | ML, 30% hard practice | 100.0% (200/200) | 1.33 / 1.56 m/s | 0.46 m | 0.54 kg | none |
| Hard | ML, standard practice | 60.0% (120/200) | 1.06 / 1.63 m/s | 1.91 m | 0.65 kg | tipped over (35), missed the pad (30) |
| Hard | ML, 30% hard practice | 69.0% (138/200) | 1.32 / 1.84 m/s | 1.34 m | 0.62 kg | tipped over (33), lost control (12) |

### 8.4 Findings

1. *3D costs PID some robustness.* Hard-tier success drops from 80.5% (2D) to
   74.5%, with tipping over as the main failure. The scenarios are not
   identical to 2D, so this is an approximate comparison.
2. *Practice data mattered more than anything else we changed.* The ML
   controller trained only on standard landings missed the pad 40 times on the
   hard tier: it had never practised covering the larger distances hard
   scenarios start from. Adding 30% hard practice raised hard-tier success from
   56.0% to 70.5% without losing any standard landings. With both models flying
   the same 200 landings, a 14.5-point gap is far larger than test noise.
   The seed 1 run agrees in direction with a smaller gap: 60.0% to 69.0%
   (9 points, about 2 standard errors on its own). Across both runs, hard
   practice landed 279 of 400 hard landings against 232 of 400, about 3.5
   standard errors apart. That figure treats the runs as separate samples,
   although they flew the same 200 scenarios, so it is a rough guide rather
   than a formal test. Touchdown speed did not follow a consistent pattern
   between the two models (softer for hard practice in seed 0, harder in
   seed 1), so no claim is made about it.
3. *The fuel-versus-softness trade-off is consistent.* As in 2D, every ML
   model in both runs used less fuel than PID on the hard tier (16% to 24%
   less) and touched down harder (1.5 to 1.9 times PID's speed), because their
   reward charges for fuel.

**Caveats.** The practice-mix finding rests on two training runs per
setup. The 30% hard-practice model is not like-for-like with the 2D ML
controller, which never practised hard landings. The standard-practice 3D model
is the like-for-like one.

## 9. Limitations

- Roll is not controlled in 3D: a single gimbaled engine cannot create roll
  torque, and nothing in the simulation makes the rocket spin.
- Unmodeled effects include propellant slosh, engine start-up transients,
  landing-leg compliance and ground effect.
- Each 2D RL result comes from a single training run, and each 3D result from
  two. RL performance varies between runs, so more seeds would be
  needed to report a reliable average.
- The PID results are identical on every computer, but the neural network's
  arithmetic differs very slightly between processors, and over a full flight
  that can change the result of a close landing. Re-running the published 3D ML
  models on a different computer changed 7 of the 200 hard-tier results for the
  30% hard-practice model (141 vs 144 landed) and 3 for the standard-practice
  model (112 vs 115). Standard-tier results did not change. The published
  numbers are the ones produced on GitHub's servers by the training workflow.
- The landability check only looks at vertical stopping distance. It does not
  prove that sideways corrections are possible, so it can only rule scenarios out,
  never prove they are easy.
