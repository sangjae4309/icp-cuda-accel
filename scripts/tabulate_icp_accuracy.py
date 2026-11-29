"""Table of full-call latency and GT-relative pose errors over adjacent pairs."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / os.environ.get('ICP_RESULTS_DIR', 'scripts/result/run-icp-table-20261129')
UPDATES = int(os.environ.get('ICP_UPDATES', '20'))
METHODS = [
    ('cpu', 'CPU'),
    ('gpu-brute-force', 'CUDA Brute Force'),
    ('gpu-tiled', 'CUDA tiled'),
    ('gpu-voxel-grid', 'CUDA voxel-grid'),
    ('gpu-kd-tree', 'CUDA KD-tree'),
]
POSE_KEYS = ['r{}{}'.format(i, j) for i in range(3) for j in range(3)]
POSE_KEYS += ['tx', 'ty', 'tz']


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read_ground_truth(provenance):
    poses = np.loadtxt(provenance['ground_truth_pose'], max_rows=11).reshape(-1, 3, 4)
    worlds = []
    for pose in poses:
        world = np.eye(4)
        world[:3] = pose
        worlds.append(world)
    lines = Path(provenance['calibration']).read_text().splitlines()
    values = next(line.split(':', 1)[1] for line in lines if line.startswith('Tr:'))
    transform = np.eye(4)
    transform[:3] = np.fromstring(values, sep=' ').reshape(3, 4)
    return worlds, transform


def pose_from_row(row):
    pose = np.eye(4)
    pose[:3, :3] = [[float(row['r{}{}'.format(i, j)]) for j in range(3)]
                   for i in range(3)]
    pose[:3, 3] = [float(row[key]) for key in ['tx', 'ty', 'tz']]
    return pose


def pose_errors(estimate, source, target, worlds, calibration):
    truth = (np.linalg.inv(calibration) @ np.linalg.inv(worlds[target])
             @ worlds[source] @ calibration)
    delta = np.linalg.inv(truth) @ estimate
    translation = float(np.linalg.norm(delta[:3, 3]))
    # Isolate rotation from the small nonorthogonality of rounded/float poses.
    u, _, vt = np.linalg.svd(delta[:3, :3])
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rotation = u @ vt
    sine = np.linalg.norm([rotation[2, 1] - rotation[1, 2],
                           rotation[0, 2] - rotation[2, 0],
                           rotation[1, 0] - rotation[0, 1]]) / 2
    cosine = np.clip((np.trace(rotation) - 1) / 2, -1, 1)
    angle = math.degrees(math.atan2(sine, cosine))
    raw_angle = math.degrees(math.acos(float(np.clip(
        (np.trace(delta[:3, :3]) - 1) / 2, -1, 1))))
    drift = float(np.linalg.norm(estimate[:3, :3].T @ estimate[:3, :3] - np.eye(3)))
    return dict(translation_error_m=translation, rotation_error_deg=angle,
                raw_trace_rotation_error_deg=raw_angle,
                rotation_orthogonality_frobenius=drift,
                T_est=estimate.tolist(), T_gt=truth.tolist())


def parse_gpu(log):
    source = target = current = None
    runs = []
    for line in log.read_text().splitlines():
        if line.startswith('gpu_pair_source='):
            source = int(Path(line.split('=', 1)[1]).stem)
        elif line.startswith('gpu_pair_target='):
            target = int(Path(line.split('=', 1)[1]).stem)
        elif line.startswith('iteration_results='):
            directory = line.split('=', 1)[1]
            method = next(key for key, _ in METHODS[1:]
                          if Path(directory).name.startswith(key + '-'))
            current = dict(method=method, source_frame=source,
                           target_frame=target, directory=directory)
            runs.append(current)
        elif current is not None:
            if line.startswith('ICP_'):
                current['status'] = line
            elif line.startswith('run_icp_time_ms='):
                current['total_latency_ms'] = float(line.split('=', 1)[1])
    return runs


def aggregate(key, label, runs):
    selected = [run for run in runs if run['method'] == key]
    translations = np.array([run['translation_error_m'] for run in selected])
    rotations = np.array([run['rotation_error_deg'] for run in selected])
    all_times = [value for run in selected for value in run['iteration_times_ms']]
    return dict(
        method=key, label=label, pairs=len(selected),
        total_latency_ms=float(np.mean([run['total_latency_ms'] for run in selected])),
        iteration_latency_ms=float(np.mean(all_times)),
        core_iterations_ms=float(np.mean([sum(run['iteration_times_ms']) for run in selected])),
        outside_core_ms=float(np.mean([run['total_latency_ms'] -
                                      sum(run['iteration_times_ms']) for run in selected])),
        translation_rmse_m=float(np.sqrt(np.mean(translations ** 2))),
        translation_mae_m=float(np.mean(np.abs(translations))),
        rotation_rmse_deg=float(np.sqrt(np.mean(rotations ** 2))),
        rotation_mae_deg=float(np.mean(np.abs(rotations))),
        min_updates=min(len(run['iteration_times_ms']) for run in selected),
        max_updates=max(len(run['iteration_times_ms']) for run in selected),
    )


def render_table(table):
    headers = ['Implementation', 'Pairs', 'Total latency\n(ms / pair)',
               'Core ICP: {} updates\n(ms / pair)'.format(UPDATES),
               'Outside core\n(ms / pair)', 'Translation\nRMSE (m)',
               'Translation\nMAE (m)', 'Rotation\nRMSE (deg)', 'Rotation\nMAE (deg)']
    rows = [[row['label'], str(row['pairs']), '{:.3f}'.format(row['total_latency_ms']),
             '{:.3f}'.format(row['core_iterations_ms']),
             '{:.3f}'.format(row['outside_core_ms']),
             '{:.6f}'.format(row['translation_rmse_m']),
             '{:.6f}'.format(row['translation_mae_m']),
             '{:.6f}'.format(row['rotation_rmse_deg']),
             '{:.6f}'.format(row['rotation_mae_deg'])] for row in table]
    fig, axis = plt.subplots(figsize=(19, 4.4), dpi=160)
    axis.axis('off')
    grid = axis.table(cellText=rows, colLabels=headers, cellLoc='center',
                      colWidths=[.16, .045, .12, .13, .105, .11, .11, .11, .11],
                      bbox=[0, .15, 1, .78])
    grid.auto_set_font_size(False)
    grid.set_fontsize(11)
    for (row, col), cell in grid.get_celld().items():
        cell.set_edgecolor('#b8c2cc')
        cell.set_linewidth(.6)
        if row == 0:
            cell.set_facecolor('#12344d')
            cell.set_text_props(color='white', weight='bold')
        else:
            cell.set_facecolor('#eef4f8' if row % 2 else 'white')
    axis.set_title('ICP latency and ground-truth pose accuracy',
                   loc='left', fontsize=17, weight='bold', pad=10)
    fig.text(.025, .115, '{} updates | CPU: 1 pair | CUDA: mean over 10 adjacent pairs'.format(UPDATES),
             fontsize=11)
    fig.text(.025, .07, 'Full runICP() calls; initialization and setup included. RMSE/MAE use GT-relative pose errors.',
             fontsize=10)
    hardware = ('CPU and CUDA host: EPYC 7763; GPU: A40' if (OUT / 'cpu.log').exists()
                else 'CUDA: A40 + EPYC 7763; CPU: EPYC 9534 (historical)')
    fig.text(.025, .025, hardware + ' | CPU double / CUDA float', fontsize=10)
    fig.subplots_adjust(left=.025, right=.98, top=.88, bottom=.16)
    fig.savefig(OUT / 'run_icp_times.png', bbox_inches='tight')
    fig.savefig(OUT / 'run_icp_times.pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    provenance = json.loads((OUT / 'provenance.json').read_text())
    for name, expected in provenance['input_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError('Input identity changed: ' + name)
    worlds, calibration = read_ground_truth(provenance)
    cpu_log = OUT / 'cpu.log'
    historical = not cpu_log.exists()
    if historical:
        cpu_json = ROOT / 'scripts/result/cpu-gpu-comparison/comparison.json'
        cpu = json.loads(cpu_json.read_text())['results']['cpu']
        cpu_csv = ROOT / cpu['result_directory'] / 'iterations.csv'
        cpu_provenance = json.loads((ROOT / 'scripts/result/cpu-gpu-comparison/provenance.json').read_text())
        expected = cpu_provenance['sha256'][str(cpu_csv.relative_to(ROOT))]
        if hashlib.sha256(cpu_csv.read_bytes()).hexdigest() != expected:
            raise ValueError('Historical CPU CSV changed')
        cpu_latency = cpu['execution_time_ms']
    else:
        lines = cpu_log.read_text().splitlines()
        if 'ICP_OK' not in lines:
            raise ValueError('CPU run has not completed successfully')
        directory = next(line.split('=', 1)[1] for line in lines
                         if line.startswith('iteration_results='))
        cpu_csv = ROOT / directory / 'iterations.csv'
        cpu_latency = float(next(line.split('=', 1)[1] for line in lines
                                if line.startswith('execution_time_ms=')))
    (OUT / 'cpu-iterations.csv').write_bytes(cpu_csv.read_bytes())
    cpu_rows = read_csv(cpu_csv)
    if len(cpu_rows) != UPDATES:
        raise ValueError('CPU iteration count differs from requested updates')
    runs = [dict(method='cpu', source_frame=1, target_frame=0,
                 iterations_csv='cpu-iterations.csv',
                 total_latency_ms=cpu_latency, historical=historical,
                 iteration_times_ms=[float(row['time_ms']) for row in cpu_rows],
                 status='ICP_OK', **pose_errors(pose_from_row(cpu_rows[-1]),
                                               1, 0, worlds, calibration))]
    gpu = parse_gpu(OUT / 'gpu.log')
    if len(gpu) != 40:
        raise ValueError('Expected four searches over ten pairs')
    for key, _ in METHODS[1:]:
        if sorted(run['source_frame'] for run in gpu if run['method'] == key) != list(range(1, 11)):
            raise ValueError('Missing/duplicate pair for ' + key)
    for run in gpu:
        if run.get('status') != 'ICP_OK':
            raise ValueError('Failed GPU run: ' + repr(run))
        path = ROOT / run['directory'] / 'iterations.csv'
        rows = read_csv(path)
        if len(rows) != UPDATES:
            raise ValueError('Invalid iteration count: ' + str(path))
        filename = '{}-{:02d}-{:02d}.csv'.format(
            run['method'], run['source_frame'], run['target_frame'])
        (OUT / filename).write_bytes(path.read_bytes())
        run['iterations_csv'] = filename
        run['iteration_times_ms'] = [float(row['time_ms']) for row in rows]
        run['historical'] = False
        run.update(pose_errors(pose_from_row(rows[-1]), run['source_frame'],
                               run['target_frame'], worlds, calibration))
    runs += gpu
    for run in runs:
        rows = read_csv(OUT / run['iterations_csv'])
        run['final_converged'] = bool(int(rows[-1]['converged']))
        run['first_converged_update'] = next((int(row['iteration']) for row in rows
                                              if int(row['converged'])), None)
    pose_deltas = {}
    for source in range(1, 11):
        pair_runs = [run for run in gpu if run['source_frame'] == source]
        baseline = read_csv(OUT / pair_runs[0]['iterations_csv'])
        maximum = 0
        for run in pair_runs:
            rows = read_csv(OUT / run['iterations_csv'])
            if len(rows) != len(baseline):
                raise ValueError('Searches stopped at different iterations')
            maximum = max(maximum, max(abs(float(a[key]) - float(b[key]))
                for a, b in zip(rows, baseline) for key in POSE_KEYS))
        pose_deltas[str(source)] = maximum
        if maximum != 0:
            raise ValueError('GPU trajectories differ at pair ' + str(source))
    table = [aggregate(key, label, runs) for key, label in METHODS]
    result = dict(
        table=table, runs=runs, gpu_trajectory_max_deltas=pose_deltas,
        definitions={
            'total_latency': 'Arithmetic mean of complete runICP wall time per pair, including setup/logging/cleanup.',
            'core_iterations': 'Mean across pairs of sum of all{} recorded complete host Steps1-5 update durations. Excludes logging between updates.'.format(UPDATES),
            'outside_core': 'Full runICP latency minus summed update durations: setup, index build/upload, log I/O, cleanup and CPU final evaluation.',
            'iteration_latency': 'Mean of all recorded full Steps1-5 update durations for that implementation.',
            'GT': 'inv(Tr) @ inv(W_target) @ W_source @ Tr; LiDAR coordinates.',
            'error': 'Delta = inv(T_gt) @ T_est. Translation error is norm(Delta.translation), in meters.',
            'rotation': 'Rotation angle of nearest proper SO(3) projection of Delta.rotation; degrees. Raw rotation drift retained per pair.',
            'RMSE': 'sqrt(mean(per_pair_error**2)) over the evaluated pairs.',
            'MAE': 'mean(abs(per_pair_error)) over the evaluated pairs; translation and rotation separate.',
        },
        limits=['CPU has one pair, so its RMSE equals MAE; GPU has ten different pairs.',
                'CPU double pose/statistics includes final evaluation; current GPU float has no final evaluation.',
                '{} updates, identity initialization, 1m cutoff; GT used only for evaluation.'.format(UPDATES),
                'CPU/GPU sample counts differ by user request. No equal-sample or equal-precision speedup claim.'],
    )
    (OUT / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    columns = ['label', 'pairs', 'total_latency_ms', 'core_iterations_ms',
               'outside_core_ms', 'iteration_latency_ms',
               'translation_rmse_m', 'translation_mae_m', 'rotation_rmse_deg',
               'rotation_mae_deg', 'min_updates', 'max_updates']
    with (OUT / 'run_icp_times.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore',
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    with (OUT / 'iteration_latency.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['iteration'] + [label + ' mean ms' for _, label in METHODS])
        for iteration in range(UPDATES):
            row = [iteration + 1]
            for key, _ in METHODS:
                values = [run['iteration_times_ms'][iteration] for run in runs
                          if run['method'] == key and len(run['iteration_times_ms']) > iteration]
                row.append(float(np.mean(values)) if values else '')
            writer.writerow(row)
    per_pair_columns = ['method', 'source_frame', 'target_frame', 'total_latency_ms',
                        'core_iterations_ms', 'outside_core_ms', 'iteration_mean_ms',
                        'updates', 'translation_error_m',
                        'rotation_error_deg', 'raw_trace_rotation_error_deg',
                        'rotation_orthogonality_frobenius', 'iterations_csv']
    with (OUT / 'per_pair_results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=per_pair_columns,
                                extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        for run in runs:
            entry = dict(run)
            entry['core_iterations_ms'] = sum(run['iteration_times_ms'])
            entry['outside_core_ms'] = run['total_latency_ms'] - entry['core_iterations_ms']
            entry['iteration_mean_ms'] = float(np.mean(run['iteration_times_ms']))
            entry['updates'] = len(run['iteration_times_ms'])
            writer.writerow(entry)
    render_table(table)
    for row in table:
        print(row)


if __name__ == '__main__':
    main()
