# Blender environment for the paper

The [Figure 2 workflow](section_2_1/README.md) renders the simulated plane using the paper’s 912 × 1140 micromirror array and registered OptiX settings. [Supplementary §S3](section_s3/README.md) uses the same simulator to compare coordinate estimates across eleven angles.

If you use this simulation environment in your research, please cite [our paper (arXiv:2612.19703)](https://arxiv.org/abs/2612.19703). [BibTeX](../README.md#citation)

## Try the simulator on the CPU

After [installing the paper dependencies](../README.md#installation-and-quick-start), put Blender 4.5.3 LTS on your PATH or set `BLENDER_BIN`. From the root of the paper repository, render the bundled four-step sphere example.

```bash
python blender-sim/scripts/run_simulation.py --config blender-sim/examples/diamond/scene.json --output build/diamond-sphere
```

This example uses a 640 × 480 logical diamond array and a 512 × 512 camera. Open `build/diamond-sphere/render/` for the camera frames and exported calibration. To try a rectangular array, use the [orthogonal scene](https://github.com/dspangpang/dmd-structured-light-sim/blob/be5e5d4873f434c90e2661a797557c656ef04d34/examples/orthogonal/scene.json) and a new output directory. [Simulator manual](https://github.com/dspangpang/dmd-structured-light-sim/blob/be5e5d4873f434c90e2661a797557c656ef04d34/README.en.md)

## Simulator revision

The `blender-sim/` submodule pins [the public simulator at `be5e5d4`](https://github.com/dspangpang/dmd-structured-light-sim/tree/be5e5d4873f434c90e2661a797557c656ef04d34), including the paper’s camera and projector PSF defaults. From an existing checkout, use `git submodule update --init --recursive` to install the pinned version. The paper captures used Blender 4.5.3 LTS, Cycles and OptiX on an NVIDIA RTX 3090. See the [simulator license](https://github.com/dspangpang/dmd-structured-light-sim/blob/be5e5d4873f434c90e2661a797557c656ef04d34/LICENSE) and [third-party notices](https://github.com/dspangpang/dmd-structured-light-sim/blob/be5e5d4873f434c90e2661a797557c656ef04d34/THIRD_PARTY_NOTICES.md).
