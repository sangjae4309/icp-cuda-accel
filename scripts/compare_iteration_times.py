"""Render recorded ICP poses on one common measured iteration-time clock."""
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from mpl_toolkits.mplot3d import proj3d
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'scripts/result/run-icp-comparison-20261128'
LOW = np.array([8., -8.5, -2.])
HIGH = LOW + 3.
PANEL_W, PANEL_H = 380, 250
FRAME_MS = 20
FONT_PATH = font_manager.findfont('DejaVu Sans')
TITLE_FONT = ImageFont.truetype(FONT_PATH, 23)
LABEL_FONT = ImageFont.truetype(FONT_PATH, 18)
SMALL_FONT = ImageFont.truetype(FONT_PATH, 16)


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def format_ms(value):
    return '{:.2f} s'.format(value / 1000) if value >= 1000 else '{:.2f} ms'.format(value)


def reconstruct(points, rows, precision):
    dtype = np.float32 if precision == 'float' else np.float64
    original = points.astype(dtype)
    positions = [points.astype(np.float32)]
    for row in rows:
        rotation = np.array([[row['r{}{}'.format(i, j)] for j in range(3)]
                             for i in range(3)], dtype=dtype)
        translation = np.array([row[key] for key in ['tx', 'ty', 'tz']], dtype=dtype)
        transformed = np.empty_like(points, dtype=np.float32)
        for axis in range(3):
            transformed[:, axis] = (
                rotation[axis, 0] * original[:, 0]
                + rotation[axis, 1] * original[:, 1]
                + rotation[axis, 2] * original[:, 2] + translation[axis])
        positions.append(transformed)
    return positions


def render_clouds(methods, source, target):
    fig = plt.figure(figsize=(4, 3), dpi=100)
    axis = fig.add_subplot(111, projection='3d')
    axis.scatter(target[:, 0], target[:, 1], target[:, 2], s=5,
                 c='#0072B2', alpha=.8, depthshade=False, linewidths=0)
    moving = axis.scatter(source[:, 0], source[:, 1], source[:, 2], s=5,
                          c='#D55E00', alpha=.8, depthshade=False, linewidths=0)
    axis.set(xlim=(LOW[0], HIGH[0]), ylim=(LOW[1], HIGH[1]),
             zlim=(LOW[2], HIGH[2]))
    axis.set_axis_off()
    axis.view_init(elev=23, azim=-65)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.canvas.draw()
    all_positions = np.vstack([target] + [xyz for method in methods
                                         for xyz in method['positions']])
    projected = proj3d.proj_transform(all_positions[:, 0], all_positions[:, 1],
                                    all_positions[:, 2], axis.get_proj())
    pixels = axis.transData.transform(np.column_stack(projected[:2]))
    left, bottom = pixels.min(axis=0)
    right, top = pixels.max(axis=0)
    width, height = fig.canvas.get_width_height()
    crop = (int(left) - 8, height - int(top) - 8,
            int(right) + 9, height - int(bottom) + 9)
    for method in methods:
        method['cloud_frames'] = []
        for xyz in method['positions']:
            moving._offsets3d = (xyz[:, 0], xyz[:, 1], xyz[:, 2])
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            cloud = Image.fromarray(rgba).convert('RGB').crop(crop)
            scale = min((PANEL_W - 12) / cloud.width,
                        (PANEL_H - 85) / cloud.height)
            cloud = cloud.resize((int(cloud.width * scale),
                                  int(cloud.height * scale)), Image.LANCZOS)
            method['cloud_frames'].append(cloud)
    plt.close(fig)


def compose(methods, indices, title, playback_text):
    columns = 3 if len(methods) == 5 else 2
    rows = int(math.ceil(len(methods) / columns))
    canvas = Image.new('RGB', (columns * PANEL_W, rows * PANEL_H + 84), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 8), title, font=TITLE_FONT, fill='black')
    draw.text((16, 40), playback_text, font=SMALL_FONT, fill='black')
    for slot, (method, index) in enumerate(zip(methods, indices)):
        x, y = (slot % columns) * PANEL_W, 84 + (slot // columns) * PANEL_H
        draw.text((x + 12, y + 6), method['label'], font=LABEL_FONT, fill='black')
        cloud = method['cloud_frames'][index]
        canvas.paste(cloud, (x + (PANEL_W - cloud.width) // 2, y + 34))
        count = len(method['rows'])
        completed = method['completion_ms'][index]
        text = 'Iteration {:02d}/{} | {}'.format(index, count, format_ms(completed))
        draw.text((x + 12, y + PANEL_H - 49), text, font=SMALL_FONT, fill='black')
        draw.rectangle((x + 12, y + PANEL_H - 20, x + PANEL_W - 12,
                        y + PANEL_H - 12), fill='#e5e7eb')
        if index:
            draw.rectangle((x + 12, y + PANEL_H - 20,
                            x + 12 + int((PANEL_W - 24) * index / count),
                            y + PANEL_H - 12), fill='#0072B2')
    if len(methods) == 5:
        x, y = 2 * PANEL_W + 12, PANEL_H + 94
        lines = ['Complete runICP() call']
        lines += ['{}: {}'.format(method['label'].replace(' (historical)', ''),
                                 format_ms(method['run_icp_time_ms']))
                  for method in methods]
        lines += ['', 'Blue: target | Orange: source',
                  'One shared clock, no pose interpolation.',
                  'CPU historical/double; GPU current/float.']
        for line in lines:
            draw.text((x, y), line, font=SMALL_FONT, fill='black')
            y += 23
    return canvas


def animate(methods, name, playback_seconds, title):
    maximum_ms = max(method['completion_ms'][-1] for method in methods)
    steps = int(math.ceil(playback_seconds * 1000 / FRAME_MS))
    speed = maximum_ms / (steps * FRAME_MS)
    playback = ('Playback {:.2f}x faster'.format(speed) if speed >= 1
                else 'Playback {:.2f}x slower'.format(1 / speed))
    playback += ' | Recorded iteration compute times | Same scale for every panel'
    initial = compose(methods, [0] * len(methods), title, playback)
    # Use one fixed palette to avoid per-frame color changes.
    palette = initial.convert('P', palette=Image.ADAPTIVE, colors=256)
    frames = [initial.quantize(palette=palette, dither=Image.NONE)]
    durations = [1000]
    states = [dict(playback_ms=0, completed_iterations=[0] * len(methods))]
    previous = tuple([0] * len(methods))
    for frame in range(steps + 1):
        measured_ms = (maximum_ms if frame == steps
                       else min(maximum_ms, frame * FRAME_MS * speed))
        indices = tuple(min(len(method['rows']),
                            int(np.searchsorted(method['completion_ms'],
                                                measured_ms, side='right') - 1))
                        for method in methods)
        if indices == previous:
            durations[-1] += FRAME_MS
            continue
        image = compose(methods, indices, title, playback)
        frames.append(image.quantize(palette=palette, dither=Image.NONE))
        durations.append(FRAME_MS)
        states.append(dict(playback_ms=frame * FRAME_MS,
                           measured_clock_ms=measured_ms,
                           completed_iterations=list(indices)))
        previous = indices
    assert all(index == len(method['rows'])
               for index, method in zip(previous, methods))
    durations[-1] += 1000
    path = OUT / name
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True, disposal=1)
    preview_indices = [min(len(method['rows']), int(np.searchsorted(
        method['completion_ms'], maximum_ms / 2, side='right') - 1))
        for method in methods]
    compose(methods, preview_indices, title, playback).save(
        OUT / name.replace('.gif', '-preview.png'))
    return dict(file=name, frame_count=len(frames), duration_ms=sum(durations),
                frame_durations_ms=durations, clock_speed=speed,
                sampled_playback_frame_ms=FRAME_MS,
                measured_clock_resolution_ms=FRAME_MS * speed,
                measured_iteration_span_ms=maximum_ms,
                initial_hold_ms=1000, final_hold_ms=1000,
                method_keys=[method['key'] for method in methods], states=states)


def plot_times(methods):
    fig, axis = plt.subplots(figsize=(10, 4.8), dpi=160)
    values = [method['run_icp_time_ms'] for method in methods]
    bars = axis.bar(range(len(methods)), values,
                    color=['#777777', '#0072B2', '#56B4E9', '#009E73', '#E69F00'])
    axis.set_yscale('log')
    axis.set_ylabel('Complete runICP() call (ms, log scale)')
    axis.set_xticks(range(len(methods)))
    axis.set_xticklabels([method['label'] for method in methods], fontsize=10)
    axis.set_title('Complete function call: historical CPU and current GPU')
    axis.set_ylim(min(values) / 2, max(values) * 4)
    for bar, value in zip(bars, values):
        axis.text(bar.get_x() + bar.get_width() / 2, value * 1.15,
                  format_ms(value), ha='center', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / 'run_icp_times.png')
    plt.close(fig)


def main():
    comparison = json.loads((OUT / 'comparison.json').read_text())
    for filename, expected in comparison['input_sha256'].items():
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != expected:
            raise ValueError('Animation input changed: ' + filename)
    source = np.fromfile(ROOT / comparison['source'], dtype='<f4').reshape(-1, 4)[:, :3]
    target = np.fromfile(ROOT / comparison['target'], dtype='<f4').reshape(-1, 4)[:, :3]
    source_indices = np.flatnonzero(np.all((source >= LOW) & (source <= HIGH), axis=1))
    target_indices = np.flatnonzero(np.all((target >= LOW) & (target <= HIGH), axis=1))
    source, target = source[source_indices], target[target_indices]
    methods = comparison['methods']
    csv_hashes = {}
    for method in methods:
        path = OUT / method['iterations_csv']
        method['rows'] = read_rows(path)
        method['positions'] = reconstruct(source, method['rows'], method['precision'])
        times = [float(row['time_ms']) for row in method['rows']]
        method['completion_ms'] = np.concatenate(([0.], np.cumsum(times)))
        csv_hashes[method['iterations_csv']] = hashlib.sha256(path.read_bytes()).hexdigest()
    render_clouds(methods, source, target)
    animations = [
        animate(methods, 'cpu-gpu-shared-clock.gif', 24,
                'CPU and GPU: recorded alignment progress'),
        animate(methods[1:], 'gpu-shared-clock.gif', 14,
                'GPU variants: recorded alignment progress'),
    ]
    plot_times(methods)
    metadata = dict(
        animations=animations, input_sha256=comparison['input_sha256'],
        iteration_csv_sha256=csv_hashes,
        source_points=len(source_indices), target_points=len(target_indices),
        bounds=[LOW.tolist(), HIGH.tolist()], fixed_camera=True,
        camera=dict(elevation=23, azimuth=-65), interpolation=False,
        source_selection='Fixed original-coordinate 3m window; same indices in all poses.',
        pose_reconstruction='CPU float64 arithmetic then float32 output; GPU float32.',
        timing='Per-iteration host Steps1-5 durations, not whole function call. '
               'All panels in each GIF share a single uniformly scaled clock. '
               'Updates are sampled at 20ms playback resolution; faster methods '
               'may finish between displayed frames. Initial/final holds decorative.',
        comparison_limits=comparison['comparison_limits'],
    )
    (OUT / 'animation.json').write_text(json.dumps(metadata, indent=2) + '\n')
    for item in animations:
        print(OUT / item['file'])


if __name__ == '__main__':
    main()
