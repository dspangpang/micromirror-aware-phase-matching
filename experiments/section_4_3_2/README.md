# §4.3.2 · Measured reconstruction and evaluation regions

### Run the physical experiments from original camera frames

```bash
python experiments/section_4_3_2/from_frames.py --data-root data/physical-experiments.zip --output build/measured
```

The command accepts the ZIP or an extracted directory. It uses the two 24-frame camera sequences for each of six objects, the projected fringe patterns, the calibrated camera and projector geometry, the acquisition settings, native camera ROI masks and gauge labels. The ZIP reader verifies and extracts these inputs to a temporary directory. The public code computes the point clouds, common masks, gauge fits and relief-region counts.

| Output | Contents |
| --- | --- |
| `clouds/<scene>/` | Both camera-indexed XYZ clouds in metres, the joint validity mask and reconstruction counts |
| `table1/` | Both panels, full-precision fits, the new MAD screening masks and a comparison to the printed table |
| `table1/gauge_spans.csv`, `table1/<gauge>_residuals.npz` | Gauge spans and per-pixel signed residuals in mm |
| `relief-regions.csv` | Native-camera detail bounds and common pixel counts for the three reliefs |
| `physical-results.json` | Per-object counts and phase policy |

A complete replay of the released ZIP recovered the same native camera pixels and float32 depths as the archived SDK reconstructions for all twelve clouds. Five camera-space Y coordinates differed by at most 0.00047 µm. All three gauges’ newly computed common and independent screening masks matched the archived masks pixel for pixel.

### Reconstruct one object

```bash
python experiments/section_4_3_2/reconstruct.py StepGauge --phase-policy recorded --data-root data/physical-experiments --output build/step
```

`recorded` uses the black/white contrast threshold and boundary guard in the capture settings. For each weak Gray-code decision it takes the upper median of the reliable neighbours in the recorded search radius, tries the allowed integer period offsets, and accepts the lowest-residual candidate within the recorded tolerance. Neighbours can lie just outside the evaluation ROI. Both methods use the released calibration, triangulation and working-depth gate. XYZ is stored at the float32 metre precision of the paper’s PLY.

The single-object command retains its earlier `threshold` default for comparisons. This policy drops pixels below the phase-quality thresholds. The six-object command always selects `recorded`. Available objects are Plane, BallBar, StepGauge, ComplexObject, head and sun.

For Figure 7, the supplied evaluation ROI for each scene is `scenes/<scene>/mask.png` inside the ZIP. Its original white references are `gray_00001.bmp` in each method's capture sequence. The independently reconstructed joint mask is `clouds/<scene>/common.png` under the output directory. The separate calibration ZIP contains the 430 original frames, capture indices, settings and projector inputs for the ten calibration poses.

### Prepare the calibration views

Extract `physical-calibration.zip` under `data/` and run:

```bash
python experiments/section_4_3_2/prepare_calibration_views.py --data-root data/physical-calibration
```

This prepares 22 linear-decoder frames and 23 lookup-decoder frames per pose. Table 1 uses the camera and projector geometry supplied with the object captures.
