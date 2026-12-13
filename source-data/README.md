# Reference values

Use these reference values to check results from the [section workflows](../experiments/README.md). The Figure 2 and Table 1 commands compute their results before reading the numerical references. The raw camera frames and masks are in the [measured experiment ZIP](../README.md#measured-data).

| Result | Files | Units or convention |
| --- | --- | --- |
| Fig. 2 | [Fig2_paired_camera_rms.csv](Fig2_paired_camera_rms.csv), [Fig2_paired_camera_points.csv](Fig2_paired_camera_points.csv) | RMS in µm, signed per-position depth bias in mm, zero-based camera coordinates |
| §3 · §4.3.1 floating-point baseline | [float_baseline_points.csv](float_baseline_points.csv) | 256 registered camera pixels, predicted and observed bias in mm |
| Fig. 3 and Table 1 | [main_gauge_results.csv](main_gauge_results.csv), [physical_gauge_comparison.csv](physical_gauge_comparison.csv) | Full-precision fits, point counts and reductions |
| Table 1 as printed | [table1.csv](table1.csv), [table1_terraces.csv](table1_terraces.csv) | Two panels at manuscript precision; RMS and form in mm |
| Fig. 5 | [figure5_samples.csv](figure5_samples.csv) | 175 digital samples, grey levels and phase references |
| Fig. 6 | [figure6_pixel.json](figure6_pixel.json) | Measured phase pair, local cell and positions in native projector units |
| Fig. S2 and supplementary §S3 | [S3_angle_pixel_counts.csv](S3_angle_pixel_counts.csv), [S3_lookup_entry_spans.csv](S3_lookup_entry_spans.csv) | Joint pixel count denominator; spans in native projector units |

## Numerical checks

With NumPy and Pillow installed, run `python source-data/verify.py` from the repository root. It checks all 27 data files against [SHA256SUMS](SHA256SUMS), recomputes the Figure 2 RMS comparisons and the floating-point baseline discrepancy, checks the gauge reductions and ball-bar masks, and sums the pixel classes in Figure S2. For an integrity check alone, run `cd source-data && sha256sum -c SHA256SUMS`. To repeat the experiments from the inputs, use the [section workflows](../experiments/README.md).

### Depth bias and optical model

- **Figure 2.** The [validation record](validation/Fig2_paired_camera_validation.json) documents 28 parameter settings and four camera precision levels. The projector uses 8-bit patterns for all 112 cases. Each row in the RMS table summarizes 256 signed depth differences. The absolute difference of the two RMS values and the RMS of paired differences are separate quantities.
- **Floating-point baseline (§§3 and 4.3.1).** The projector and camera both retain floating-point intensities. The [summary](validation/float_baseline_rms.csv) corresponds to the 256 rows in [float_baseline_points.csv](float_baseline_points.csv). The RMS of the pointwise differences is 0.336058 µm.
- **Supplementary Note S1.** [Support integrals](validation/S1_support_integrals.csv), [phase diagnostics](validation/S1_phase_checks.csv) and the [verification record](validation/S1_verification.json) document numerical checks of the model implementation. The [first-order depth sweep](validation/S2_first_order_depth_sweep.csv) compares linearized and full triangulation for unquantized patterns at 28 settings. Its [protocol](validation/S2_first_order_depth_sweep_provenance.json) describes the approximation and sampling. The S2 prefix on this pair of files is an experiment identifier.

### Measured objects

- **Figures 3 and 7 and Table 1.** The [gauge ROI protocol](validation/physical_gauge_roi_protocol.json) describes the measurement regions. [Fits before screening](validation/physical_fit.csv) and [screening statistics](validation/physical_gauge_screening.csv) give the starting populations and retained counts. The latter includes the pooled step gauge. The table uses the pixels retained by both methods. In these files, Typical denotes the conventional method.
- **Ball bar.** The [native label image](validation/physical_ballbar_roi_labels.png) encodes the left sphere as 0, the right sphere as 1 and the background as 255. In the [screening arrays](validation/physical_ballbar_screening.npz), each row of `pixels_xy` gives a zero-based camera position (x, y). The component labels and the three Boolean masks follow the same order. See the [verification record](validation/physical_ballbar_verification.json) for the fitted values on the shared selection. The fit and screening CSVs label the spheres 1 and 2, respectively.
- **Figures 4 and 7.** [Six-object counts](validation/physical-results.json) and [detail-region counts](validation/relief-regions.csv) correspond to the [measured reconstruction workflow](../experiments/section_4_3_2/README.md). The ring, face and sunflower are labelled ComplexObject, head and sun. Right and bottom bounds are exclusive.

### Supplementary Note S3

The [angle records](validation/S3_angle_pixel_provenance.json) document common inputs, sampling and tolerances for the eleven orientations in Figure S2. At each angle the two closer-method counts plus ties equal the common valid count.

The validation directory contains selected measurement and simulation records. Historical file references have been omitted where they point to internal working directories. Hashes inside run records identify the original inputs and products. Use [SHA256SUMS](SHA256SUMS) for the files distributed here.
