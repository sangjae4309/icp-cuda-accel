"""Run a fixed one-update ICP size sweep locally or in a Slurm allocation."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('SCALABILITY_OUT', ROOT / 'scripts/result/scalability')).resolve()
PROFILE = os.environ.get('SCALABILITY_PROFILE', 'legacy')
DEVICE = os.environ.get('SCALABILITY_DEVICE', 'both')
SIZES = [2 ** power for power in range(10, 20)] + [1000000]
METHODS = [('gpu-brute-force', 'cuda-naive'), ('gpu-kd-tree', 'cuda-kd-tree'),
           ('gpu-voxel-grid', 'cuda-voxel-grid'), ('gpu-tiled', 'cuda-tiled'),
           ('cpu', None)]
if PROFILE in ('cpu-gpu-262k', 'tiled-262k'):
    SIZES = [2 ** power for power in range(10, 19)]
    METHODS = [
        (device + '-' + method, search)
        for device, search_names in (
            ('cpu', ('brute-force', 'kd-tree', 'voxel-grid')),
            ('gpu', ('cuda-naive', 'cuda-kd-tree', 'cuda-voxel-grid')),
        )
        for method, search in zip(('brute-force', 'kd-tree', 'voxel-grid'), search_names)
    ]
    if PROFILE == 'tiled-262k':
        METHODS = [('cpu-tiled', 'tiled'), ('gpu-tiled', 'cuda-tiled')]
elif PROFILE != 'legacy':
    raise ValueError('Unknown SCALABILITY_PROFILE: ' + PROFILE)
if DEVICE != 'both':
    if PROFILE == 'legacy' or DEVICE not in ('cpu', 'gpu'):
        raise ValueError('Invalid device selection: ' + DEVICE)
    METHODS = [(method, search) for method, search in METHODS
               if method.startswith(DEVICE)]
DEVICES = sorted({method[:3] for method, _ in METHODS})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_logged(command, path, env):
    started = time.monotonic()
    with path.open('w') as log:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{command} exited {result.returncode}; see {path}')
    return time.monotonic() - started


def main():
    job = os.environ.get('SLURM_JOB_ID') or f'local-{os.getpid()}'
    OUT.mkdir(parents=True, exist_ok=False)
    if PROFILE != 'legacy':
        with (OUT / 'hardware.log').open('w') as log:
            commands = [['hostname'], ['lscpu']]
            if 'gpu' in DEVICES:
                commands.extend([['nvidia-smi'], [os.environ.get('CUDACXX') or 'nvcc', '--version']])
            for command in commands:
                if shutil.which(command[0]):
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    inputs = OUT / 'inputs'
    inputs.mkdir()
    snapshot = OUT / 'source'
    snapshot.mkdir()
    for name in ['src_cpu', 'src_gpu', 'tests']:
        shutil.copytree(ROOT / name, snapshot / name)
    for name in ['CMakeLists.txt', 'Makefile', 'scripts/run_scalability.py']:
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    hashes = {str(p.relative_to(snapshot)): digest(p)
              for p in snapshot.rglob('*') if p.is_file()}
    frame_path = ROOT / 'data/000001.bin'
    frame = np.fromfile(str(frame_path), dtype='<f4').reshape(-1, 4)
    if not np.isfinite(frame[:, :3]).all():
        raise ValueError('Nonfinite frame coordinates')
    order = np.random.RandomState(5351).permutation(len(frame))
    manifest = {'job': job, 'sizes': SIZES,
                'frame': str(frame_path), 'frame_sha256': digest(frame_path),
                'frame_points': len(frame), 'seed': 5351,
                'source_translation_m': [0.01, 0, 0], 'iterations': 1,
                'scope': 'First-update host interval excluding setup and final evaluation',
                'cpu_repeats': 1, 'gpu_repeats': 3, 'profile': PROFILE,
                'methods': [method for method, _ in METHODS],
                'source_sha256': hashes, 'inputs': {}}
    for count in SIZES:
        target = frame[order[np.arange(count) % len(frame)]].copy()
        source = target.copy()
        source[:, 0] += np.float32(0.01)
        for label, cloud in [('source', source), ('target', target)]:
            path = inputs / f'{label}-{count}.bin'
            cloud.tofile(str(path))
            manifest['inputs'][path.name] = digest(path)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    env = dict(os.environ, RUN='0', ICP_BENCHMARK='1',
               ICP_ITERATIONS='1', ICP_FIXED_ITERATIONS='1', ICP_DUMP='0')
    if PROFILE != 'legacy':
        env.update(CPU_BUILD_DIR='build-cpu-scalability-' + manifest['job'],
                   GPU_BUILD_DIR='build-gpu-scalability-' + manifest['job'],
                   OMP_NUM_THREADS='1')
    for label in DEVICES:
        build_env = dict(env, BUILD_SYSTEM='direct') if label == 'gpu' else env
        run_logged(['bash', f'tests/run_{label}.sh'], OUT / f'build-{label}.log',
                   build_env)
        directory = env.get(label.upper() + '_BUILD_DIR', 'build-' + label)
        shutil.copy2(ROOT / directory / 'icp_run', OUT / f'icp-{label}')
    manifest['binaries'] = {label: digest(OUT / f'icp-{label}') for label in DEVICES}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    with (OUT / 'measurements.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['points', 'method', 'repeat',
            'loop_ms', 'process_seconds', 'pose', 'log'])
        writer.writeheader()
        for count in SIZES:
            for method, search in METHODS:
                device = 'cpu' if method.startswith('cpu') else 'gpu'
                repeats = manifest[device + '_repeats']
                command = [str(OUT / ('icp-' + device)),
                           str(inputs / f'source-{count}.bin'),
                           str(inputs / f'target-{count}.bin')]
                if search is not None:
                    command.append(search)
                for repeat in range(repeats):
                    log = OUT / f'{method}-{count}-{repeat}.log'
                    print(f'RUN {method} N={count} repeat={repeat}', flush=True)
                    elapsed = run_logged(command, log, env)
                    text = log.read_text()
                    if not re.search(r'^ICP_OK$', text, re.M) or 'iterations=1 ' not in text:
                        raise RuntimeError(f'Invalid result: {log}')
                    latency = float(re.search(r'^execution_time_ms=(\S+)', text, re.M)[1])
                    pose = text.split('T_target_source:\n')[1].strip().splitlines()[:4]
                    if not np.isfinite(np.fromstring(' '.join(pose), sep=' ')).all():
                        raise RuntimeError(f'Nonfinite pose: {log}')
                    writer.writerow(dict(points=count, method=method, repeat=repeat,
                        loop_ms=latency, process_seconds=elapsed,
                        pose=';'.join(pose), log=log.name))
                    stream.flush()
                    print(f'DONE {method} N={count} loop_ms={latency}', flush=True)
    (OUT / 'COMPLETE').write_text('All requested runs completed.\n')


if __name__ == '__main__':
    main()
