# Reconstruction algorithms

If you use this code in your research, please cite [our paper (arXiv:2612.19703)](https://arxiv.org/abs/2612.19703). [BibTeX](../README.md#citation)

The paper's Python implementation follows one path from the projected pattern to a surface measurement. Experiment settings, masks and figure commands are listed in the [section index](../experiments/README.md).

| Stage | Implementation | Corresponding result |
| --- | --- | --- |
| Assign phase and generate fringes | [Mirror coordinates](coordinates.py) and [pattern generation](patterns.py) implement the nominal and micromirror-centre assignments. | [§4.2.1 · Fig. 5](../experiments/section_4_2_1/README.md) |
| Recover projector coordinates | [Phase decoding](decode/phase.py) extracts the measured phase pair. [Coordinate recovery](decode/recover.py) selects conventional FPP, lookup or [four-neighbour interpolation](decode/proposed.py). | [§4.2.2 · Fig. 6](../experiments/section_4_2_2/README.md), [§S3 · Fig. S2](../experiments/section_s3/README.md) |
| Reconstruct 3D points | [Calibration I/O](io_utils.py) and [triangulation](triangulation.py) map camera–projector correspondences to XYZ. The [measured-frame entry point](../experiments/section_4_3_2/reconstruct.py) applies the recorded capture settings. | [§4.3.2 · Physical reconstruction](../experiments/section_4_3_2/README.md) |
| Fit and compare gauges | [Paired gauge fitting](evaluation/paired_gauge.py) and the [Table 1 entry point](../experiments/section_2_2_1/table1.py) compare both methods on common camera pixels. | [§2.2.1 · Table 1 and Fig. 3](../experiments/section_2_2_1/README.md) |

The [depth-bias model and plane experiment](../experiments/section_2_1/README.md) use the [Blender simulator submodule](../experiments/BLENDER.md) for the optical comparison.

After [installation](../README.md#installation-and-quick-start), run `diamond-dmd --help` to see the available commands or `diamond-dmd decode --help` for decoder inputs and options.
