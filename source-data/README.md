# Reference values

Use these published values to check results from the [section workflows](../experiments/README.md). The Figure 2 and Table 1 commands compute their results before reading the numerical references. The raw camera frames and masks are in the [measured experiment ZIP](../README.md#measured-data).

| Result | Files | Units or convention |
| --- | --- | --- |
| Fig. 2 | [Fig2_paired_camera_rms.csv](Fig2_paired_camera_rms.csv), [Fig2_paired_camera_points.csv](Fig2_paired_camera_points.csv) | RMS in µm, signed per-position depth bias in mm, zero-based camera coordinates |
| §3 · §4.3.1 floating-point baseline | [float_baseline_points.csv](float_baseline_points.csv) | 256 registered camera pixels, predicted and observed bias in mm |
| Fig. 3 and Table 1 | [main_gauge_results.csv](main_gauge_results.csv), [physical_gauge_comparison.csv](physical_gauge_comparison.csv) | Full-precision fits, point counts and reductions |
| Table 1 as printed | [table1.csv](table1.csv), [table1_terraces.csv](table1_terraces.csv) | Two panels at manuscript precision; RMS and form in mm |
| Fig. 5 | [figure5_samples.csv](figure5_samples.csv) | 175 digital samples, grey levels and phase references |
| Fig. 6 | [figure6_pixel.json](figure6_pixel.json) | Measured phase pair, local cell and positions in native projector units |
| Fig. S2 and supplementary §S3 | [S3_angle_pixel_counts.csv](S3_angle_pixel_counts.csv), [S3_lookup_entry_spans.csv](S3_lookup_entry_spans.csv) | Joint pixel count denominator; spans in native projector units |
