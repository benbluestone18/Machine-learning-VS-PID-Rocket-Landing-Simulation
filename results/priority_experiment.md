Each controller flew the same 200 fresh scenarios per tier (seeds from 20000). Touchdown speed and fuel are averages over the standard-tier landings that succeeded.

| Controller | Standard success | Hard success | Touchdown speed (m/s) | Fuel per landing (kg) |
|---|---|---|---|---|
| PID (original) | 100.0% | 75.0% | 0.63 | 0.685 |
| PID tuned for fuel | 99.0% | 73.5% | 1.02 | 0.554 |
| PID tuned for soft | 98.5% | 72.0% | 0.18 | 0.651 |
| ML, fuel reward | 99.5% | 74.0% | 0.96 | 0.559 |
| ML, soft reward | 97.0% | 52.5% | 0.24 | 0.688 |
