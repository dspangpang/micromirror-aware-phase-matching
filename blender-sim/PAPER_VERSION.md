# Blender environment for the paper

The [Figure 2 workflow](../experiments/section_2_1/README.md) renders the simulated plane using the paper’s 912 × 1140 micromirror array and registered OptiX settings. [Supplementary §S3](../experiments/section_s3/README.md) uses the same simulator to compare coordinate estimates across eleven angles.

## Try the simulator on the CPU

After [installing the paper dependencies](../README.md#installation-and-quick-start), put Blender 4.5.3 LTS on your PATH or set `BLENDER_BIN`. From the root of the paper repository, render the bundled four-step sphere example.

```bash
python blender-sim/scripts/run_simulation.py --config blender-sim/examples/diamond/scene.json --output build/diamond-sphere
```

This example uses a 640 × 480 logical diamond array and a 512 × 512 camera. Open `build/diamond-sphere/render/` for the camera frames and exported calibration. To try a rectangular array, use the [orthogonal scene](examples/orthogonal/scene.json) and a new output directory. [Simulator manual](README.en.md)

## Simulator revision

This directory vendors the source of [the Blender simulator](https://github.com/dspangpang/blender-stereo-projector-sim) at revision `77a0e9cdc7c0ae42695cfbcf14dfa36ee8f499bc`, with the paper's runtime settings already applied. The patch SHA-256 is `22c39483b25a08f9f069cf34202343acad9063349e595bcc0c0b22c4608df94b`. The frozen captures used Blender 4.5.3 LTS, Cycles and OptiX on an NVIDIA RTX 3090. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
