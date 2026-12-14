Each 3D controller flew the same 200 seeded 3D landings per tier (wind and gusts from any direction, sensor noise and engine thrust error included). Scenarios that physics rules out were skipped before flying: 0 in standard, 0 in hard.

| Tier | Controller | Success | Touchdown speed, mean / 95th pct (m/s) | Miss distance, mean (m) | Fuel per landing (kg) | Main failures |
|---|---|---|---|---|---|---|
| standard | PID 3D | 100.0% (200/200) | 0.63 / 0.68 | 0.46 | 0.68 | none |
| standard | ML 3D, standard practice | 98.5% (197/200) | 1.07 / 1.32 | 0.56 | 0.55 | missed the pad (3) |
| standard | ML 3D, 30% hard practice | 100.0% (200/200) | 1.33 / 1.56 | 0.46 | 0.54 | none |
| hard | PID 3D | 74.5% (149/200) | 0.69 / 0.96 | 1.00 | 0.80 | tipped over (39), too fast sideways (11) |
| hard | ML 3D, standard practice | 60.0% (120/200) | 1.06 / 1.63 | 1.91 | 0.65 | tipped over (35), missed the pad (30) |
| hard | ML 3D, 30% hard practice | 69.0% (138/200) | 1.32 / 1.84 | 1.34 | 0.62 | tipped over (33), lost control (12) |

Success limits (same as 2D): vertical < 2.0 m/s, sideways < 1.0 m/s in any direction, tilt < 5 deg, within 2.0 m of the pad.
