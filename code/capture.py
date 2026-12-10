"""Complementary-Gray sequence -> public Blender simulator -> ordered captures.

Collection is separate from decoding and triangulation. --prepare-only never
starts Blender. Scene parameters and every projected frame remain explicit.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
from PIL import Image
import io_utils


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


class RenderMemoryError(RuntimeError):
    """Only an explicitly diagnosed device-allocation failure permits CPU retry."""


def gpu_memory_mib():
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free',
            '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=10)
        return min(int(line.strip()) for line in result.stdout.splitlines() if line.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def collect(scene_path, manifest_path, output, *, simulator=None, blender_bin=None,
            calibration_dir=None, prepare_only=False, sampling=None, device='auto'):
    if device not in ('auto','GPU','CPU'):
        raise ValueError('Device must be auto, GPU or CPU')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Choose a new capture directory: {output}')
    requested = bool(json.loads(Path(scene_path).read_text())['render'].get('use_gpu', False))
    free = gpu_memory_mib() if requested and not prepare_only and device != 'CPU' else None
    use_gpu = requested and device != 'CPU' and (device == 'GPU' or prepare_only or (free is not None and free >= 8192))
    policy = dict(requested_device='GPU' if requested else 'CPU',
                  minimum_free_gpu_mib=8192, free_gpu_mib=free,
                  selected_device='GPU' if use_gpu else 'CPU',
                  reason='paired capture device pinned to '+device if device != 'auto' else
                         'requested GPU has sufficient free memory' if use_gpu else
                         'GPU memory unavailable or below threshold' if requested else 'CPU requested')
    kwargs = dict(simulator=simulator, blender_bin=blender_bin,
                  calibration_dir=calibration_dir, prepare_only=prepare_only, sampling=sampling)
    try:
        return _collect_once(scene_path, manifest_path, output, use_gpu=use_gpu,
                             device_policy=policy, **kwargs)
    except RenderMemoryError:
        if not use_gpu:
            raise
        # Move only this failed attempt; never overwrite or clear pre-existing data.
        backup = Path(tempfile.mkdtemp(prefix='.gpu-retry-', dir=output.parent))
        failed = backup/'failed_gpu_attempt'
        output.rename(failed)
        policy.update(selected_device='CPU', reason='GPU allocation failed; retry once on CPU',
                      failed_gpu_attempt='device_retry/failed_gpu_attempt')
        try:
            return _collect_once(scene_path, manifest_path, output, use_gpu=False,
                                 device_policy=policy, **kwargs)
        finally:
            if output.is_dir():
                (output/'device_retry').mkdir(exist_ok=True)
                failed.rename(output/'device_retry/failed_gpu_attempt')
                backup.rmdir()



def collect_pair(jobs, *, simulator=None, blender_bin=None, calibration_dir=None, sampling=None):
    """Capture both pattern designs on one device, including after GPU allocation failure.

    Each job is (scene, sequence, output). Completed captures are checked against
    their original inputs. Device replacements retain the old attempt until all
    dependent outputs are verified and the enclosing group releases its inputs.
    """
    from simulation import capture_info
    if len(jobs) != 2 or sampling is None:
        raise ValueError('A matched pair requires two sequences and explicit fixed sampling')
    jobs = [tuple(Path(x).resolve() for x in job) for job in jobs]
    if len({job[2] for job in jobs}) != 2:
        raise ValueError('Matched sequences need distinct output directories')
    states = []
    for scene, manifest, output in jobs:
        if output.exists():
            state, _, _, _ = capture_info(output)
            if state['source_scene_sha256'] != sha(scene) or state['sequence_sha256'] != sha(manifest):
                raise ValueError('Existing capture inputs disagree with this run')
            states.append(state)
        else:
            states.append(None)
    devices = [state['effective_sampling']['device'] if state else None for state in states]
    if all(states) and len(set(devices)) == 1:
        return states
    existing = {device for device in devices if device is not None}
    if len(existing) == 1:
        device = next(iter(existing))
    else:
        requested = all(json.loads(scene.read_text())['render'].get('use_gpu', False) for scene, _, _ in jobs)
        free = gpu_memory_mib() if requested else None
        device = 'GPU' if free is not None and free >= 8192 else 'CPU'
    kwargs = dict(simulator=simulator, blender_bin=blender_bin,
                  calibration_dir=calibration_dir, sampling=sampling)
    for _ in range(2):
        for index, (scene, manifest, output) in enumerate(jobs):
            state = states[index]
            if state is None or state['effective_sampling']['device'] != device:
                backup = None
                if state is not None:
                    backup = Path(tempfile.mkdtemp(prefix='.paired-device-', dir=output.parent))
                    output.rename(backup/'previous_capture')
                try:
                    state = collect(scene, manifest, output, device=device, **kwargs)
                    states[index] = state
                finally:
                    if backup is not None:
                        if output.is_dir():
                            retry = output/'device_retry'
                            retry.mkdir(exist_ok=True)
                            (backup/'previous_capture').rename(retry/('previous-'+sha(backup/'previous_capture/capture.json')[:16]))
                            backup.rmdir()
                        else:
                            (backup/'previous_capture').rename(output)
                            backup.rmdir()
            actual = state['effective_sampling']['device']
            if device == 'GPU' and actual == 'CPU':
                device = 'CPU'
                break
            if actual != device:
                raise ValueError('Effective render device disagrees with the matched pair')
        else:
            return states
    raise RuntimeError('Could not complete both sequences on the same render device')


def _collect_once(scene_path, manifest_path, output, *, simulator=None, blender_bin=None,
                  calibration_dir=None, prepare_only=False, sampling=None,
                  use_gpu=None, device_policy=None):
    scene_path, manifest_path, output = map(lambda p: Path(p).resolve(), (scene_path, manifest_path, output))
    if output.exists():
        raise FileExistsError(f'Choose a new capture directory: {output}')
    simulator = Path(simulator).resolve() if simulator else Path(__file__).resolve().parent.parent/'blender-sim'
    runner = simulator/'scripts/run_simulation.py'
    if not runner.is_file():
        raise FileNotFoundError('Public simulator missing; initialize blender-sim or pass --simulator')
    scene = copy.deepcopy(json.loads(scene_path.read_text()))
    if use_gpu is not None:
        scene['render']['use_gpu'] = use_gpu
    if sampling is not None:
        if (set(sampling) != {'seed','adaptive_sampling','use_animated_seed'}
                or type(sampling['seed']) is not int or not 0 <= sampling['seed'] < 2**31
                or any(type(sampling[k]) is not bool for k in ('adaptive_sampling','use_animated_seed'))):
            raise ValueError('Sampling requires an integer seed and explicit adaptive/animated-seed booleans')
    manifest = io_utils.read_manifest(manifest_path)
    if scene.get('schema') != 'dmd-sim.scene.v1':
        raise ValueError('Scene must use the public dmd-sim.scene.v1 schema')
    if scene['projector']['type'] != 'diamond' or manifest['coordinate_domain'] != 'diamond_dmd':
        raise ValueError('This capture adapter requires Diamond patterns and a Diamond projector')
    if scene['projector']['resolution'] != [manifest['width'], manifest['height']]:
        raise ValueError('Logical projector resolution must match sequence width/height')
    psf = scene.get('render', {}).get('projector_psf', {})
    if (psf.get('model') != 'gaussian' or psf.get('subsamples_per_pixel') != 32
            or psf.get('boundary') != 'constant' or psf.get('sigma_unit') not in ('carrier_pixel','source_pixel')
            or 'sigma_px' not in psf):
        raise ValueError('Declare Gaussian projector_psf, sigma_px, 32 subsamples, constant boundary and carrier/source_pixel units')
    files = []
    for frame in manifest['frames']:
        path = (manifest_path.parent/frame['file']).resolve()
        if 'sha256' not in frame or sha(path) != frame['sha256']:
            raise ValueError(f'Digital pattern fingerprint mismatch: {path}')
        with Image.open(path) as image:
            if image.mode != 'L' or image.size != tuple(scene['projector']['resolution']):
                raise ValueError(f'Expected a logical Mono8 frame: {path}')
        files.append(str(path))
    scene['patterns'] = dict(kind='files', files=files)
    if 'asset' in scene['target']:
        scene['target']['asset'] = str((scene_path.parent/scene['target']['asset']).resolve())
    for device in scene.get('visualization', {}).values():
        if isinstance(device, dict) and 'path' in device:
            device['path'] = str((scene_path.parent/device['path']).resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(schema='diamond-dmd.capture.v1', status='PREPARING',
        source_scene_sha256=sha(scene_path), sequence_sha256=sha(manifest_path),
        frame_count=len(files), projector_psf=psf, python=sys.version,
        adapter_sha256=sha(__file__), simulator_sources={}, device_policy=device_policy)
    if sampling is not None:
        receipt.update(sampling=sampling, sampling_adapter_sha256=sha(Path(__file__).with_name('blender_capture.py')))
    for path in [runner, *sorted((simulator/'src').glob('*.py')),
                 *sorted((simulator/'blender').glob('*.py'))]:
        receipt['simulator_sources'][str(path.relative_to(simulator))] = sha(path)
    fd, temporary = tempfile.mkstemp(prefix='.diamond-scene-', suffix='.json', dir=output.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(scene, stream, allow_nan=False)
        command = [sys.executable, str(runner), '--config', temporary, '--output', str(output)]
        if prepare_only or sampling is not None:
            command.append('--prepare-only')
        elif blender_bin:
            command += ['--blender-bin', str(blender_bin)]
        subprocess.run(command, check=True)
        if sampling is not None:
            write(output/'sampling.json', sampling)
        if not prepare_only and sampling is not None:
            blender = shutil.which(blender_bin or os.environ.get('BLENDER_BIN') or os.environ.get('BLENDER') or 'blender')
            if not blender:
                raise FileNotFoundError('Blender missing; pass --blender-bin or set BLENDER_BIN')
            log_path = output/'blender.log'
            with log_path.open('w') as log:
                result = subprocess.run([blender, '--background', '--factory-startup', '--python-exit-code', '1',
                    '--python', str(Path(__file__).with_name('blender_capture.py')), '--',
                    '--simulator', str(simulator), '--request', str(output/'inputs/render_request.json'),
                    '--sampling', str(output/'sampling.json'), '--sampling-output', str(output/'effective_sampling.json')],
                    stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                with log_path.open('rb') as log:
                    log.seek(max(0, log_path.stat().st_size-65536))
                    tail = log.read().decode(errors='replace').lower()
                if any(marker in tail for marker in ('out of memory', 'out of gpu memory', 'out of gpu and shared host memory',
                        'failed to allocate', 'cuda_error_out_of_memory', 'optix_error_memory_allocation_failure')):
                    raise RenderMemoryError(f'Blender allocation failed; see {log_path}')
                raise RuntimeError(f'Blender exited with status {result.returncode}; see {log_path}')
            manifests = list((output/'render').glob('*/render_manifest.json'))
            if len(manifests) != 1 or json.loads(manifests[0].read_text())['status'] != 'COMPLETE':
                raise ValueError('Public render did not produce one completed manifest')
            for records in json.loads(manifests[0].read_text())['artifacts'].values():
                if isinstance(records, list):
                    for record in records:
                        if isinstance(record, dict) and 'path' in record and 'sha256' in record:
                            if sha(manifests[0].parent/record['path']) != record['sha256']:
                                raise ValueError('Public render artifact fingerprint mismatch')
            actual = json.loads((output/'effective_sampling.json').read_text())
            if any(actual[k] != value for k,value in sampling.items()) or actual['samples'] != scene['render']['samples']:
                raise ValueError('Effective Blender sampling disagrees with the requested sampling')
            if actual['resolution'] != scene['camera']['resolution'] or actual['denoising'] != scene['render'].get('denoising',False):
                raise ValueError('Effective camera resolution or denoising disagrees with the scene')
            receipt['effective_sampling'] = actual
            write(output/'run.json', dict(schema='dmd-sim.run.v1', status='COMPLETE',
                render_manifest=manifests[0].relative_to(output).as_posix(), inputs='inputs/preparation_manifest.json'))
        if prepare_only:
            receipt['status'] = 'PREPARED'
        else:
            run = json.loads((output/'run.json').read_text())
            if run['status'] != 'COMPLETE':
                raise ValueError('Blender did not complete the acquisition')
            render_manifest = output/run['render_manifest']
            record = json.loads(render_manifest.read_text())
            if record['status'] != 'COMPLETE':
                raise ValueError('Render manifest is incomplete')
            render_root = render_manifest.parent
            names = []
            for index in range(len(files)):
                frame = render_root/f'proj_{index:05d}'/'camera_000.png'
                with Image.open(frame) as image:
                    if image.mode != 'L' or image.size != tuple(scene['camera']['resolution']):
                        raise ValueError(f'Expected a rendered Mono8 camera frame: {frame}')
                names.append(frame.relative_to(output).as_posix())
            write(output/'files.json', names)
            if calibration_dir is not None:
                destination = Path(calibration_dir).resolve()
                products = {'calibration.json': render_root/'calibration.json',
                            'projector_mapping.json': output/'inputs/dmd_mapping.json'}
                for name, source in products.items():
                    if (destination/name).exists() and (destination/name).read_bytes() != source.read_bytes():
                        raise ValueError('Capture geometry differs from the existing shared calibration')
                destination.mkdir(parents=True, exist_ok=True)
                for name, source in products.items():
                    if not (destination/name).exists():
                        (destination/name).write_bytes(source.read_bytes())
            receipt.update(status='COMPLETE', render_manifest=run['render_manifest'],
                           render_manifest_sha256=sha(render_manifest), files_sha256=sha(output/'files.json'))
        write(output/'capture.json', receipt)
        return receipt
    except Exception as error:
        if output.is_dir():
            receipt.update(status='FAILED', error=f'{type(error).__name__}: {error}')
            write(output/'capture.json', receipt)
        raise
    finally:
        Path(temporary).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--simulator', type=Path)
    parser.add_argument('--blender-bin')
    parser.add_argument('--calibration-dir', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--sampling', type=Path, help='Optional explicit Cycles seed/adaptive-sampling JSON')
    args = parser.parse_args()
    result = collect(args.scene, args.manifest, args.output, simulator=args.simulator,
        blender_bin=args.blender_bin, calibration_dir=args.calibration_dir, prepare_only=args.prepare_only,
        sampling=json.loads(args.sampling.read_text()) if args.sampling else None)
    print(json.dumps(dict(status=result['status'], frames=result['frame_count'])))


if __name__ == '__main__':
    main()
