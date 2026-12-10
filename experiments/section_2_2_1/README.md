# §2.2.1 · Table 1 and the measurements behind Figure 3

Place the [measured experiment ZIP](../../README.md#measured-data) in `data/`. Run from the repository root.

```bash
python experiments/section_4_3_2/from_frames.py --data-root data/physical-experiments.zip --output build/measured
```

The [six-object workflow](../section_4_3_2/README.md) reconstructs both methods from the original camera frames. The gauge fits use the intersection of the two independently screened populations. Read the following files in `build/measured/table1/`.

| Output | Measurement |
| --- | --- |
| `table1.csv`, `table1_terraces.csv` | Gauge summary, per-terrace RMS and retained point counts at manuscript precision |
| `paper_comparison.json`, `metrics.json` | Cell-by-cell comparison with the printed table and the full-precision fits |
| `gauge_spans.csv` | Four Figure 3 annotations. The plane span is the range along its least-squares normal. The left sphere span is the separation between the minimum-zone shells. Units are mm. |
| `<gauge>_masks.npz` | Native pixel coordinates, component labels, independent screening masks and their intersection |
| `<gauge>_residuals.npz` | Signed least-squares residuals in mm for each camera pixel and method. Values outside the jointly retained mask are NaN. |

The original-frame workflow and the archived-cloud fit both reproduced the 53 printed numerical cells. The gauge masks matched the archived arrays pixel for pixel.

## Refit existing point clouds

To refit the archived SDK point clouds, pass the ZIP directly.

```bash
python experiments/section_2_2_1/table1.py --data-root data/physical-experiments.zip --output build/table1
```

To refit clouds produced by the public reconstruction, supply the extracted data directory and the fresh clouds.

```bash
python experiments/section_2_2_1/table1.py --data-root data/physical-experiments --clouds-root build/measured/clouds --output build/refit
```
