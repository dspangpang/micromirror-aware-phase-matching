# §2.1 · Model validation on a simulated plane

Figure 1 illustrates the coordinate mismatch. Figure 2 compares the depth difference between the nominal and centre-assigned reconstructions to Eq. (1). Methods §§4.1.1–4.1.2 and supplementary §S1 give the optical and geometric model. §4.3.1 specifies the measurement.

## Figure 2

Run from the repository root with Blender 4.5.3 LTS and an NVIDIA OptiX device. Put Blender on your PATH or select it with `--blender`. The [sweep settings](sweep.json) define the 912 × 1140 logical micromirror array and the simulated 7.56 µm pitch. The [baseline mapping](protocol/baseline/projector_mapping.json) describes the 1481 × 1482 carrier used inside Blender. The [plane model](models/Plane.obj), scene geometry, camera crop, sampling and frame order are included.

```bash
python experiments/section_2_1/run.py --output build/figure2
```

1. Generate both fringe assignments on the logical diamond array. Map mirror addresses to the carrier image and verify the projected texture bytes against the registered per-frame digests.
2. For Figure 2, project 8-bit patterns and render 24 optical settings with 2,048 Cycles samples per pixel. Blender uses the same plane, camera crop, seed 0 and two phase-gradient directions. Four further camera-blur settings operate on the baseline linear camera images. The six sweeps vary period, projector blur, fringe angle, camera blur, camera focal length and projector focal length.
3. Quantize the filtered camera intensity to 8, 10 and 12 bits or retain floating-point values. At 256 camera positions selected with seed 4107, demodulate both assignments on the common phase branch. Use Eq. (1) for the model prediction and independently triangulate the two reconstructed depths.
4. Read `points.csv` (28,672 records) and `rms.csv` (112 comparisons). The point table gives depths in mm and the summary table gives RMS in µm. `comparison.json` reports differences from the published source tables. Independent Cycles runs can differ at the last digits and at digitization boundaries.

For a shorter run, render the baseline once and evaluate its four additional camera-blur settings. This writes 20 RMS comparisons.

```bash
python experiments/section_2_1/run.py --case baseline --output build/figure2-baseline
```

To repeat the analysis on completed renders, use the same `--output` and case selection with `--reduce-only`.

## Floating-point baseline

The baseline discussed in §3 and specified in §4.3.1 uses floating-point intensities for both the projector and the camera. Run this experiment separately from the 8-bit projector sweep.

```bash
python experiments/section_2_1/float_baseline.py --output build/float-baseline
```

Blender renders both phase assignments at 128 samples per pixel. `points.csv` contains the per-position predictions and reconstructed depth differences in mm, and `rms.json` summarizes them. Compare the 256 positions with the [published floating-point reference](../../source-data/float_baseline_points.csv).

## Full-run comparison

In the 2026-12-10 run with Blender 4.5.3 LTS and RTX 3090 OptiX, all 759 projector inputs matched their recorded digests. Of the 759 new linear camera intensity arrays, 110 matched the archived arrays exactly. The maximum absolute intensity difference across all pixels was 1.401 × 10⁻⁶. Across the 112 RMS comparisons, the largest absolute changes from the published values were 0.04965 µm for Blender and 0.04205 µm for Eq. (1). Within this run, the absolute gap between the model and Blender RMS averaged 0.140 µm and reached 0.603 µm.
