"""Plot measured ICP scaling; never fill missing measurements."""
import csv
import json
import os
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('SCALABILITY_OUT', ROOT / 'scripts/result/scalability')).resolve()
METHODS = [('cpu', 'CPU brute force'), ('gpu-brute-force', 'GPU brute force'),
           ('gpu-kd-tree', 'GPU KD-tree'), ('gpu-voxel-grid', 'GPU voxel grid'),
           ('gpu-tiled', 'GPU tiled')]
SEARCH_NAMES = {'brute-force': 'Brute-force', 'kd-tree': 'KD-tree',
                'voxel-grid': 'Voxel-grid', 'tiled': 'Tiled'}
SEARCH_COLORS = {'brute-force': '#33639d', 'kd-tree': '#008774',
                 'voxel-grid': '#bf6016', 'tiled': '#823b9b'}


def main():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    selected = manifest.get('profile') in ('cpu-gpu-262k', 'tiled-262k')
    methods = METHODS
    profiles = [OUT]
    base = os.environ.get('SCALABILITY_BASE')
    if base:
        base = Path(base)
        baseline = json.loads((base / 'manifest.json').read_text())
        if any(manifest[key] != baseline[key] for key in (
                'inputs', 'sizes', 'iterations', 'cpu_repeats', 'gpu_repeats')):
            raise ValueError('Baseline workload differs from the tiled workload')
        profiles.insert(0, base)
        methods = baseline['methods'] + manifest['methods']
    elif selected:
        methods = manifest['methods']
    if selected:
        methods = [(key, key[:3].upper() + ' ' + SEARCH_NAMES[key[4:]])
                   for key in sorted(methods, key=lambda method: method[:3])]
    progress = '' if all((p / 'COMPLETE').exists() for p in profiles) else ' (partial results)'
    rows = []
    for profile in profiles:
        with (profile / 'measurements.csv').open() as stream:
            rows.extend(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(9, 6))
    curves = []
    summary = []
    for method, label in methods:
        points, values = [], []
        for count in manifest['sizes']:
            samples = [float(r['loop_ms']) for r in rows
                       if r['method'] == method and int(r['points']) == count]
            if samples:
                points.append(count)
                values.append(statistics.median(samples))
                summary.append([count, method, values[-1], len(samples)])
        style = {}
        if selected:
            style = dict(color=SEARCH_COLORS[method[4:]],
                         linestyle='-' if method.startswith('cpu') else '--')
        ax.plot(points, values, marker='o', markersize=4, label=label, **style)
        curves.append((points, values, label, style))
    ax.axvline(manifest['frame_points'], color='gray', linestyle=':', linewidth=1)
    ax.set_xscale('log')
    ticks = [n for n in [1024, 4096, 16384, 65536, 262144, 1000000]
             if n <= max(manifest['sizes'])]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{n:,}' for n in ticks])
    ax.set_yscale('log')
    ax.set_xlabel('Points in each cloud (source = target = N)')
    ax.set_ylabel('First ICP update, host interval (ms)')
    ax.set_title('ICP scalability · single KITTI frame' + progress)
    ax.grid(True, which='major', alpha=0.25)
    ax.legend()
    batch = ' Tiled measured in a separate job.' if base else ''
    caption = ('CPU: 1 run; GPU: median of 3. CPU double / GPU float.' + batch + '\n'
               f"Seeded subsets; above {manifest['frame_points']:,} points, entries repeat.")
    fig.text(0.5, 0.015, caption, ha='center', fontsize=9)
    fig.tight_layout(rect=[0, 0.065, 1, 1])
    for suffix in ['png', 'pdf']:
        fig.savefig(OUT / f'scalability-log.{suffix}', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 6))
    for points, values, label, style in curves:
        ax.plot(points, [v / 1000 for v in values], marker='o',
                markersize=4, label=label, **style)
    ax.set_xlabel('Points in each cloud')
    ax.set_ylabel('First ICP update, host interval (seconds)')
    ax.set_title('ICP scalability · single KITTI frame' + progress)
    ax.ticklabel_format(axis='x', style='plain')
    ax.grid(alpha=0.25)
    ax.legend(loc='upper left')
    zoom = ax.inset_axes([0.12, 0.28, 0.40, 0.30])
    for points, values, label, style in curves:
        small = [(n, v) for n, v in zip(points, values) if n <= 4096]
        zoom.plot([n for n, v in small], [v for n, v in small], marker='o',
                  markersize=3, **style)
    zoom.set_title('Small inputs', fontsize=10)
    zoom.set_ylabel('ms', fontsize=9)
    zoom.set_xticks([1024, 2048, 4096])
    zoom.tick_params(labelsize=8)
    zoom.grid(alpha=0.25)
    fig.text(0.5, 0.015, caption, ha='center', fontsize=9)
    fig.tight_layout(rect=[0, 0.065, 1, 1])
    for suffix in ['png', 'pdf']:
        fig.savefig(OUT / f'scalability.{suffix}', dpi=180)
    with (OUT / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['points', 'method', 'median_loop_ms', 'samples'])
        writer.writerows(summary)
    print(OUT / 'scalability.png')


if __name__ == '__main__':
    main()
