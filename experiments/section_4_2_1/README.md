# §4.2.1 · Digital phase assignment, Figure 5

```bash
python experiments/section_4_2_1/figure5.py --output build/figure5
```

For each phase-gradient angle (0°, 22.5°, 45°, 67.5°, 90°), the CPU example compares input pixel assignment and micromirror-centre assignment on the same diamond DMD. Use a new output directory.

| File | Contents |
| --- | --- |
| `samples.csv` | The 175 original digital samples, including the absolute reference phases. Checked against `source-data/figure5_samples.csv`. |
| `first_frame.csv` | The 17 × 15 logical addresses in each column of Fig. 5, their native mirror-centre coordinates and the two assigned 8-bit grey levels. |
| `profiles.csv` | The 5 × 7 mirror subset at each angle. `s_over_T` is the physical centre projected onto the phase-gradient direction, divided by the fringe period. `target_grey` is the continuous first-frame sinusoid at that position. The last two columns give the assigned grey levels. |

The target is `127.5 + 110 sin(2πs/T)`, with `T = 6.4` native grid units. At 90°, the two assignments give the same grey level at every mirror.
