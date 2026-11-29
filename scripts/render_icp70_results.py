"""Render the fixed-70-update table and labeled, independently looping GIF.

Run after the CPU and CUDA runners finish. Inputs live in
scripts/result/icp70-ten-pairs-20261129; no registration is launched here.
"""
import hashlib
import json
from pathlib import Path

import tabulate_icp_accuracy as table
import compare_iteration_playback as playback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'scripts/result/icp70-ten-pairs-20261129'


def main():
    table.OUT = OUT
    table.UPDATES = 70
    table.main()
    results = json.loads((OUT / 'results.json').read_text())
    order = ['cpu', 'gpu-brute-force', 'gpu-tiled', 'gpu-kd-tree', 'gpu-voxel-grid']
    labels = ['CPU', 'CUDA Brute Force', 'CUDA tiled', 'CUDA KD-tree', 'CUDA voxel-grid']
    methods = []
    for key, label in zip(order, labels):
        run = next(run for run in results['runs']
                   if run['method'] == key and run['source_frame'] == 1)
        methods.append(dict(key=key, label=label,
                            precision='double' if key == 'cpu' else 'float',
                            iterations_csv=run['iterations_csv'],
                            run_icp_time_ms=run['total_latency_ms']))
    inputs = ['data/000001.bin', 'data/000000.bin']
    comparison = dict(
        source=inputs[0], target=inputs[1], methods=methods,
        input_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                      for name in inputs},
        comparison_limits=[
            'Representative animation: KITTI sequence00 frame1->0, exactly70 updates.',
            'CPU playback10x and CUDA playback0.1x use different time scales.',
            'The animation uses iteration compute times; the table includes full runICP calls.',
            'CPU double pose/statistics; CUDA float. Each CUDA panel loops independently.',
            '70 updates does not imply convergence. No pose interpolation.',
        ],
    )
    (OUT / 'comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    playback.OUT = OUT
    playback.main()


if __name__ == '__main__':
    main()
