"""Blender-only sampling adapter; rendering and projector PSF stay in the public simulator."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulator', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--sampling', type=Path, required=True)
    parser.add_argument('--sampling-output', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    import bpy
    sys.path.insert(0, str(args.simulator/'blender'))
    import stereo_with_projector_parented as entry
    settings = json.loads(args.sampling.read_text())
    original = entry.setup_render

    def setup(cfg):
        original(cfg)
        cycles = bpy.context.scene.cycles
        cycles.seed = settings['seed']
        cycles.use_animated_seed = settings['use_animated_seed']
        cycles.use_adaptive_sampling = settings['adaptive_sampling']
        actual = dict(seed=cycles.seed, use_animated_seed=cycles.use_animated_seed,
            adaptive_sampling=cycles.use_adaptive_sampling, samples=cycles.samples,
            device=cycles.device, blender_version=bpy.app.version_string,
            denoising=cycles.use_denoising,
            resolution=[bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y])
        args.sampling_output.write_text(json.dumps(actual, indent=2)+'\n')

    entry.setup_render = setup
    sys.argv = [sys.argv[0], '--', '--render-request', str(args.request)]
    entry.main()


if __name__ == '__main__':
    main()
