Each controller flew the same 200 seeded landings per tier (wind, sensor noise and engine thrust error included). Scenarios that physics rules out were skipped before flying: 0 in standard, 0 in hard.

| Tier | Controller | Success | Touchdown speed, mean / 95th pct (m/s) | Miss distance, mean (m) | Fuel per landing (kg) | Main failure |
|---|---|---|---|---|---|---|
| standard | PID | 100.0% (200/200) | 0.63 / 0.68 | 0.34 | 0.69 | none |
| standard | ML (PPO) | 100.0% (200/200) | 0.97 / 1.08 | 0.30 | 0.56 | none |
| hard | PID | 80.5% (161/200) | 0.69 / 0.97 | 0.90 | 0.80 | tipped over (28) |
| hard | ML (PPO) | 79.5% (159/200) | 0.92 / 1.14 | 1.11 | 0.64 | tipped over (17) |

Success limits: vertical < 2.0 m/s, sideways < 1.0 m/s, tilt < 5 deg, within 2.0 m of the pad.
