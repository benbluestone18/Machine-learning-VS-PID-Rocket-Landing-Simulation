The 3D PID controller flew 200 seeded 3D landings per tier (wind and gusts from any direction, sensor noise and engine thrust error included). Scenarios that physics rules out were skipped before flying: 0 in standard, 0 in hard.

| Tier | Controller | Success | Touchdown speed, mean / 95th pct (m/s) | Miss distance, mean (m) | Fuel per landing (kg) | Main failures |
|---|---|---|---|---|---|---|
| standard | PID 3D | 100.0% (200/200) | 0.63 / 0.68 | 0.46 | 0.68 | none |
| hard | PID 3D | 74.5% (149/200) | 0.69 / 0.96 | 1.00 | 0.80 | tipped over (39), too fast sideways (11) |

Success limits (same as 2D): vertical < 2.0 m/s, sideways < 1.0 m/s in any direction, tilt < 5 deg, within 2.0 m of the pad.
