Each 3D controller flew the same 200 seeded 3D landings per tier (wind and gusts from any direction, sensor noise and engine thrust error included). Scenarios that physics rules out were skipped before flying: 0 in standard, 0 in hard.

| Tier | Controller | Success | Touchdown speed, mean / 95th pct (m/s) | Miss distance, mean (m) | Fuel per landing (kg) | Main failures |
|---|---|---|---|---|---|---|
| standard | PID 3D | 100.0% (200/200) | 0.63 / 0.68 | 0.46 | 0.68 | none |
| standard | ML 3D, standard practice | 98.0% (196/200) | 1.21 / 1.42 | 0.65 | 0.52 | missed the pad (2), too fast sideways (2) |
| standard | ML 3D, 30% hard practice | 100.0% (200/200) | 1.11 / 1.28 | 0.65 | 0.58 | none |
| hard | PID 3D | 74.5% (149/200) | 0.69 / 0.96 | 1.00 | 0.80 | tipped over (39), too fast sideways (11) |
| hard | ML 3D, standard practice | 56.0% (112/200) | 1.17 / 1.65 | 2.02 | 0.61 | missed the pad (40), tipped over (27) |
| hard | ML 3D, 30% hard practice | 70.5% (141/200) | 1.08 / 1.48 | 1.55 | 0.67 | tipped over (35), too fast sideways (11) |

Success limits (same as 2D): vertical < 2.0 m/s, sideways < 1.0 m/s in any direction, tilt < 5 deg, within 2.0 m of the pad.
