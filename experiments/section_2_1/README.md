# §2.1 · Model validation on a simulated plane

## Figure 2

Run the commands from the repository root after [installation](../../README.md#installation-and-quick-start). Use a new directory for each output. To verify the supplied data and redraw the figure on the CPU, run

```bash
python source-data/verify.py
python experiments/section_2_1/plot.py --output build/figure2-plot
```

The plot uses Times New Roman when available and falls back to Liberation Serif. It exports PDF, PNG, SVG and the complete marker selection. The lines connect numerical predictions without smoothing. Squares show selected Blender reconstructions. Selection depends on position in the sweep and is identical for each camera precision. Shared baselines appear in several panels. All 112 distinct pairs enter the statistics, including points omitted for legibility.

### Render and evaluate all six sweeps

Use [Blender 4.5.3 LTS and NVIDIA OptiX](../BLENDER.md). Put Blender on PATH, set `BLENDER_BIN` or pass `--blender /path/to/blender`. The [settings](sweep.json) and [carrier mapping](protocol/baseline/projector_mapping.json) specify the 912 × 1140 DLP4500 array, its 7.56 µm mirror pitch and the plane geometry.

```bash
python experiments/section_2_1/run.py --output build/figure2 --workers 4
```

1. Evaluate both phase assignments on the logical micromirror array and map the floating-point intensities to the projector carrier. Each path uses two orthogonal four-step sequences and a white field. At 24 optical settings this gives 432 frames. Cycles uses 2,048 samples per pixel, seed 0, no adaptive sampling and no denoising. Four additional camera-blur settings reuse the baseline frames.
2. Both paths include Gaussian blur. After filtering, apply 8-, 10- or 12-bit camera quantization or retain floating-point values before demodulation. The model uses white-field intensities for scaling. Between rendered settings it uses the baseline white field, remapped when the camera focal length changes. Depth reconstructions never enter the model prediction.
3. Subtract the micromirror-centre reconstruction from the input-pixel reconstruction. Evaluate this depth difference and the Eq. (1) prediction over the same 30 mm × 30 mm region. Weight each camera pixel by its fractional contribution to the area, including partially covered edge pixels.
4. The six panels vary fringe period, phase-gradient orientation, projector blur, camera blur, projector focal length and camera focal length. The dense scan contains 3,594 distinct settings per camera precision. Only 28 settings per precision have paired Blender results. The common baseline counts once in each set of comparisons.

Projector inputs are linear floating-point EXR textures. The request field `capture.projector_image_format` controls the auxiliary PNG camera images. Evaluation reads `camera_000_float.exr` for every frame.

### Outputs and checks

| File | Interpretation |
| --- | --- |
| `paired_112.csv` | One row per setting and camera precision. The mean and maximum absolute differences between the two RMS values are 0.126 and 0.277 µm in the [reference data](../../source-data/figure2/). |
| `curves.csv` | Dense model samples in panel coordinates, including the repeated baseline. Blender fields are populated only at rendered or derived validation settings. `area_um` is the model ordinate. |
| `marker_selection.csv` | All 132 panel positions, with 112 displayed squares representing 92 distinct pairs. |
| `qa/roi`, `qa/pred`, `qa/obs` | Pixel coordinates, normalized area weights and signed depth-bias maps in µm. Reshape each map to the corresponding weight array. |
| `verification.json`, `reference.csv`, `numerical_checks.csv` | Aggregate statistics, independent checks at 256 positions per pair and higher-order quadrature checks. The 256 positions are used only for numerical verification. |
| `comparison.json` | Maximum absolute differences from the supplied paired results, evaluated after computing the new maps. Independent renders can vary slightly near quantizer thresholds. |

Use `--pairs-only` to skip the additional model samples and plotting. To replay existing linear frames without Blender, use `python experiments/section_2_1/run.py --captures build/figure2/captures --output build/figure2-replay`. The replay checks frame hashes, scene, calibration, texture digests and effective sampling. `--reduce-only` reuses the captures in the specified output and replaces its derived files.

## Floating-point baseline

```bash
python experiments/section_2_1/run.py --case baseline --output build/figure2-baseline
```

This renders 18 frames. The baseline and four camera-blur settings produce 20 rows in `paired_subset.csv`. The baseline with an unquantized camera gives model and reconstruction RMS values of 97.624 and 97.467 µm. The RMS of their pixelwise difference is 0.187 µm. The [baseline archive](../../source-data/figure2/baseline_float.npz) contains `u` and `v` pixel axes, normalized `weight`, `model_um` and `blender_um` arrays. Compute the pixelwise residual RMS as `sqrt(sum(weight * (model_um - blender_um)**2))`.
