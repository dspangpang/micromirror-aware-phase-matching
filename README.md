# Micromirror-aware phase matching for projector-induced error correction in high-precision fringe projection profilometry

**English** · [简体中文](README.zh-CN.md)

Zhizhou Jia, Yu Zhang, Mengyang Ma, Yuetao Li, Shenzhen Lv, Qun Hao, and Shaohui Zhang

Assigning fringe phase on the input pixel grid can bias reconstructed depth when the physical micromirror centres lie on a different grid. We model how this mismatch propagates through triangulation and correct it using fringes designed at the mirror centres and four-neighbour phase matching.

If you use this code or the accompanying Blender/Cycles simulator in your research, please cite [our paper (arXiv:2612.19703)](https://arxiv.org/abs/2612.19703). [BibTeX](#citation)

![Figure 1. How the mismatch between input pixels and micromirror centres changes the projector ray used in triangulation](assets/figure1.jpg)

[Experiments by figure and table](experiments/README.md) · [Blender environment](experiments/BLENDER.md) · [Measured data](#measured-data) · [Numerical checks](source-data/README.md#numerical-checks)

## Installation and quick start

Clone the repository together with the pinned Blender simulator.

```bash
git clone --recurse-submodules https://github.com/dspangpang/micromirror-aware-phase-matching.git
cd micromirror-aware-phase-matching
```

In an existing Git checkout, run `git submodule update --init --recursive` from the repository root. The Figure 2 workflow uses the simulator in `blender-sim/`. Table 1 runs on the CPU with the measured experiment ZIP.

Run from the repository root on Linux with Python 3.10. Each example writes to a new output directory. The section commands produce the numerical data behind the figures and Table 1.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/requirements.txt -e ./code
python code/verify.py --output build/check
```

The CPU check prints `PASS` after verifying phase recovery, triangulation and plane fitting. The following CPU example generates the five fringe orientations in Figure 5.

```bash
python experiments/section_4_2_1/figure5.py --output build/figure5
```

The first-frame maps are in `first_frame.csv`. In `profiles.csv`, compare the target sinusoid with the two assigned grey levels at each physical mirror-centre position (`s_over_T`). The profiles use the same 35 mirrors at each of five angles. All three CSV files are written to `build/figure5/`.

## Reproduce the Figure 2 results

Use Blender 4.5.3 LTS with NVIDIA OptiX. Put `blender` on your PATH or set `BLENDER_BIN` to its executable. The scene, plane and pattern settings are included in the checkout.

```bash
python experiments/section_2_1/run.py --output build/figure2
```

The full run renders 432 linear camera frames at 2,048 samples per pixel with floating-point projection. It writes `build/figure2/Figure2.pdf`, the dense model samples in `curves.csv` and 112 full-area comparisons in `paired_112.csv`. To redraw the figure on the CPU from the published tables, run `python experiments/section_2_1/plot.py --output build/figure2-plot`. [Baseline, camera precision and verification](experiments/section_2_1/README.md)

## Reproduce Table 1

Create a `data/` directory at the repository root and place the [measured experiment ZIP](#measured-data) there. The command reads the original camera frames, calibration and supplied masks, reconstructs all six objects on the CPU, then fits the three gauges.

```bash
python experiments/section_4_3_2/from_frames.py --data-root data/physical-experiments.zip --output build/measured
```

The two panels are `build/measured/table1/table1.csv` and `table1_terraces.csv` in the same directory. The same run writes signed residuals and spans for Figure 3, camera-indexed point clouds and detail-region counts for Figure 4, and common validity masks for all six objects. The original evaluation ROIs for Figure 7 are provided in the ZIP. [Gauge fits and table checks](experiments/section_2_2_1/README.md) · [Six-object workflow and outputs](experiments/section_4_3_2/README.md)

## Measured data

| Archive | Use |
| --- | --- |
| <!-- drive:physical-experiments.zip -->[physical-experiments.zip](https://drive.google.com/file/d/1srB4acS0oFmwnTz8qEKItecvUP9wvYID/view?usp=drivesdk)<!-- /drive --> · 496 MB | Table 1 and Figures 3, 4 and 7. Contains 288 original camera frames, native ROI masks, gauge labels, calibrated geometry, projector inputs and capture settings. |
| <!-- drive:physical-calibration.zip -->[physical-calibration.zip](https://drive.google.com/file/d/1Tqv8qOyaHoJ_39gAohz2NbVRzDLcfHUW/view?usp=drivesdk)<!-- /drive --> · 1.33 GB | 430 original calibration frames from ten board poses, with frame order, acquisition settings and projector inputs. [Prepare the calibration views](experiments/section_4_3_2/README.md#prepare-the-calibration-views). |

[Archive SHA-256 checksums](experiments/archives.sha256)

## Repository layout

| Directory | Contents |
| --- | --- |
| [`code/`](code/README.md) | Shared Python algorithms for fringe generation, phase decoding, triangulation and gauge fitting |
| [`blender-sim/`](experiments/BLENDER.md) | Pinned public Blender/Cycles simulator and standalone example scenes |
| [`experiments/`](experiments/README.md) | Paper-specific settings and commands, grouped by section |
| [`source-data/`](source-data/README.md) | Numerical tables, validation records and a script to check the results |

The commands above read downloaded archives from `data/` and write new results to `build/`. The [Figure 1 overview](assets/figure1.jpg) and [reconstruction tests](tests/) are bundled with the code.

## Citation

```bibtex
@misc{jia2026micromirror,
  title         = {Micromirror-aware phase matching for projector-induced error correction in high-precision fringe projection profilometry},
  author        = {Jia, Zhizhou and Zhang, Yu and Ma, Mengyang and Li, Yuetao and
                   Lv, Shenzhen and Hao, Qun and Zhang, Shaohui},
  year          = {2026},
  eprint        = {2612.19703},
  archivePrefix = {arXiv},
  primaryClass  = {physics.optics},
  doi           = {10.48550/arXiv.2612.19703},
  url           = {https://arxiv.org/abs/2612.19703}
}
```
