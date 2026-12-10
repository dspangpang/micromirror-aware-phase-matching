# Reproduce the paper by section

The numbering follows manuscript revision `d176951`. Start from the repository root after [installation](../README.md#installation-and-quick-start). The Blender workflows generate their own camera frames. For all measured results, the [§4.3.2 workflow](section_4_3_2/README.md) takes the original images and masks from one [measured experiment ZIP](../README.md#measured-data).

## Results and discussion

| Section | Result | Input and entry point |
| --- | --- | --- |
| §2.1 | Fig. 1 · Geometry of phase-assignment mismatch | View the [geometry diagram](../assets/figure1.jpg) or inspect the [two coordinate assignments](../code/coordinates.py). |
| §2.1 | Fig. 2 · Predicted and reconstructed depth bias | Generate the projected patterns, render the plane in Blender and compute the six sweeps. [Figure 2 workflow](section_2_1/README.md#figure-2) |
| §2.2.1 | Table 1 and Fig. 3 · Gauge fits and residuals | Reconstruct from the measured frames and masks. Export both table panels, per-pixel residuals and the annotated plane and sphere spans. [Gauge workflow](section_2_2_1/README.md) |
| §2.2.2 | Fig. 4 · Ring, face and sunflower reliefs | Generate both reconstructions for each relief and count the jointly valid pixels in the three detail regions. [Relief results](section_2_2_2/README.md) |
| §3 · §4.3.1 | Floating-point baseline · Per-pixel check of Eq. (1) | Render floating-point fringes and compare the two depth estimates at 256 camera pixels. [Baseline command and outputs](section_2_1/README.md#floating-point-baseline) |

## Methods and supplementary material

| Section | Figure or method | Input and entry point |
| --- | --- | --- |
| §§4.1.1–4.1.2 · §4.3.1 · §S1 | Optical mixing, triangulation and plane validation | [Optical model](section_2_1/optical_model.py) · [depth-bias calculation](section_2_1/reduce.py) · [Figure 2 experiment](section_2_1/README.md) |
| §4.2.1 | Fig. 5 · Digital phase assignment | Compute the first-frame maps and physical-mirror profiles for five orientations on the CPU. [Figure 5 workflow](section_4_2_1/README.md) |
| §4.2.2 | Fig. 6 · Four-neighbour coordinate recovery | Use the 22.5° condition from §S3 to recompute the measured phases and the two coordinate estimates at the published pixel. [Figure 6 workflow](section_4_2_2/README.md) |
| §4.3.2 | Fig. 7 · Physical acquisition and evaluation regions | Use the supplied native camera ROIs and white reference frames. Recompute the two clouds, common validity mask and pixel counts for each object. [Raw-frame workflow](section_4_3_2/README.md) |
| §S2 | Fig. S1 · Candidate-cell selection | The schematic illustrates the [phase grouping](../code/decode/groups.py) and [cell search](../code/decode/search.py). |
| §S3 | Fig. S2 · Within-cell localization | Render the eleven angles and compare four-neighbour and lookup estimates on common valid pixels. [Angular sweep](section_s3/README.md) |

[Numerical reference tables](../source-data/README.md)
