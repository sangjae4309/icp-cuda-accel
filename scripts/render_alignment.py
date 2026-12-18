"""Render sampled point-cloud alignment from ICP iteration logs."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROTATION_FIELDS = tuple(f'r{row}{column}' for row in range(3) for column in range(3))
TRANSLATION_FIELDS = ('tx', 'ty', 'tz')
GIF_TICK_MS = 20
GIF_MAX_DELAY_MS = 655350
FINAL_HOLD_MS = 1000


def sample_points(path, limit, bounds):
    size = path.stat().st_size
    if size == 0 or size % 16:
        raise ValueError(f'{path}: expected nonempty KITTI XYZI data (16 bytes per point)')
    xyz = np.fromfile(path, dtype='<f4').reshape(-1, 4)[:, :3]
    mask = np.isfinite(xyz).all(axis=1)
    if bounds is not None:
        lower, upper = bounds
        mask &= ((xyz >= lower) & (xyz <= upper)).all(axis=1)
    indices = np.flatnonzero(mask)
    if not indices.size:
        raise ValueError(f'{path}: no finite points in the selected region')
    if indices.size > limit:
        indices = np.sort(np.random.default_rng(0).choice(indices, limit, replace=False))
    return indices, xyz[indices].astype(np.float64)


def read_positions(path, source):
    positions = [source]
    elapsed_ms = [0.0]
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        required = ('iteration', 'time_ms') + ROTATION_FIELDS + TRANSLATION_FIELDS
        if not set(required).issubset(reader.fieldnames or ()):
            raise ValueError(f'{path}: missing iteration, time, or pose columns')
        for iteration, row in enumerate(reader, start=1):
            try:
                number = int(row['iteration'])
                time_ms = float(row['time_ms'])
                rotation = np.array([float(row[key]) for key in ROTATION_FIELDS]).reshape(3, 3)
                translation = np.array([float(row[key]) for key in TRANSLATION_FIELDS])
            except (TypeError, ValueError) as error:
                raise ValueError(f'{path}: incomplete or invalid row {reader.line_num}') from error
            if (number != iteration or not math.isfinite(time_ms) or time_ms < 0
                    or not np.isfinite(rotation).all() or not np.isfinite(translation).all()):
                raise ValueError(f'{path}: invalid iteration, time, or pose on row {reader.line_num}')
            positions.append(source @ rotation.T + translation)
            elapsed_ms.append(elapsed_ms[-1] + time_ms)
    if len(positions) == 1:
        raise ValueError(f'{path}: no pose updates recorded. Run ICP with ICP_BENCHMARK=0.')
    return np.stack(positions), elapsed_ms


def write_points(path, source_indices, positions, elapsed_ms, target_indices, target):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('cloud', 'iteration', 'elapsed_ms', 'point_index', 'x', 'y', 'z'))
        writer.writerows(('target', '', '', index, *xyz)
                         for index, xyz in zip(target_indices, target))
        for iteration, (time_ms, source) in enumerate(zip(elapsed_ms, positions)):
            writer.writerows(('source', iteration, time_ms, index, *xyz)
                             for index, xyz in zip(source_indices, source))


def render_gif(path, positions, target, elapsed_ms, speed):
    playback_ms = [time_ms / speed for time_ms in elapsed_ms]
    if not math.isfinite(playback_ms[-1]):
        raise ValueError('Playback time overflowed. Increase --speed.')
    ticks = [round(time_ms / GIF_TICK_MS) for time_ms in playback_ms]
    durations = [(end - start) * GIF_TICK_MS for start, end in zip(ticks, ticks[1:])]
    durations[0] = max(durations[0], GIF_TICK_MS)
    durations.append(FINAL_HOLD_MS)
    if max(durations) > GIF_MAX_DELAY_MS:
        raise ValueError('A frame exceeds the GIF delay limit. Increase --speed.')

    lower = np.minimum(positions.min(axis=(0, 1)), target.min(axis=0))
    upper = np.maximum(positions.max(axis=(0, 1)), target.max(axis=0))
    padding = np.maximum((upper - lower) * 0.04, 0.01)
    lower -= padding
    upper += padding

    fig = plt.figure(figsize=(7, 5), dpi=100)
    ax = fig.add_subplot(projection='3d')
    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
           zlim=(lower[2], upper[2]), xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)')
    ax.set_box_aspect(upper - lower)
    ax.scatter(*target.T, s=5, c='#0072B2', depthshade=False, label='Target')
    source_plot = ax.scatter(*positions[0].T, s=5, c='#D55E00',
                             depthshade=False, label='Source')
    ax.legend(loc='upper right')
    title = ax.set_title('')
    frames, delays = [], []
    try:
        for iteration, (source, duration) in enumerate(zip(positions, durations)):
            if duration == 0:
                continue
            source_plot.remove()
            source_plot = ax.scatter(*source.T, s=5, c='#D55E00', depthshade=False)
            title.set_text(f'Update {iteration}/{len(positions) - 1}  '
                           f'|  {elapsed_ms[iteration] / 1000:.3f} s elapsed')
            fig.canvas.draw()
            frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert('RGB')
            frames.append(frame)
            delays.append(duration)
        frames[0].save(path, save_all=True, append_images=frames[1:],
                       duration=delays, loop=0)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Original source KITTI .bin file')
    parser.add_argument('target', type=Path, help='Original target KITTI .bin file')
    parser.add_argument('iterations', type=Path, help='ICP iterations.csv')
    parser.add_argument('--output', type=Path, help='GIF path (default: alignment.gif beside the log)')
    parser.add_argument('--max-points', type=int, default=1000,
                        help='Maximum sampled points per cloud (default: 1000)')
    parser.add_argument('--speed', type=float, default=1.0,
                        help='Playback speed relative to recorded ICP time (default: 1)')
    parser.add_argument('--bounds', type=float, nargs=6,
                        metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX', 'ZMIN', 'ZMAX'),
                        help='Crop by original coordinates before sampling')
    args = parser.parse_args()
    if args.max_points <= 0:
        parser.error('--max-points must be positive')
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('--speed must be positive and finite')
    bounds = None
    if args.bounds is not None:
        bounds = np.array(args.bounds).reshape(3, 2).T
        if not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
            parser.error('--bounds requires finite, increasing limits for each axis')

    output = args.output or args.iterations.with_name('alignment.gif')
    if output.suffix.lower() != '.gif':
        parser.error('--output must end in .gif')
    point_log = output.with_name(f'{output.stem}-points.csv')
    try:
        source_indices, source = sample_points(args.source, args.max_points, bounds)
        target_indices, target = sample_points(args.target, args.max_points, bounds)
        positions, elapsed_ms = read_positions(args.iterations, source)
        output.parent.mkdir(parents=True, exist_ok=True)
        render_gif(output, positions, target, elapsed_ms, args.speed)
        write_points(point_log, source_indices, positions, elapsed_ms, target_indices, target)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(f'GIF: {output}')
    print(f'Sampled points: {point_log}')


if __name__ == '__main__':
    main()
