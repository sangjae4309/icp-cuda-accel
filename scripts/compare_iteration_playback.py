"""CPU at 10x on the left; four independently looping CUDA panels at 0.1x."""
import hashlib
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from compare_iteration_times import (
    ROOT, OUT as DEFAULT_OUT, LOW, HIGH, FONT_PATH, read_rows, reconstruct, render_clouds,
)

CPU_SPEED = 10.0
CUDA_SPEED = 0.1
OUT = ROOT / os.environ.get('ICP_RESULTS_DIR', str(DEFAULT_OUT))
FRAME_MS = 100
END_HOLD_MS = 20
CPU_END_HOLD_MS = 1000
WIDTH, HEIGHT = 900, 390
CPU_WIDTH = 350
HEADER = 50
FONT = ImageFont.truetype(FONT_PATH, 21)
LABEL_FONT = ImageFont.truetype(FONT_PATH, 17)


def compose(methods, indices):
    canvas = Image.new('RGB', (WIDTH, HEIGHT), 'white')
    draw = ImageDraw.Draw(canvas)
    for text, center in [('CPU playback: 10x', CPU_WIDTH / 2),
                         ('CUDA playback: 0.1x', (CPU_WIDTH + WIDTH) / 2)]:
        width, height = draw.textsize(text, font=FONT)
        draw.text((int(center - width / 2), 12), text, fill='black', font=FONT)
    for slot, (method, index) in enumerate(zip(methods, indices)):
        if slot == 0:
            x, y, width, height = 0, HEADER, CPU_WIDTH, HEIGHT - HEADER
        else:
            column, row = (slot - 1) % 2, (slot - 1) // 2
            width, height = (WIDTH - CPU_WIDTH) // 2, (HEIGHT - HEADER) // 2
            x, y = CPU_WIDTH + column * width, HEADER + row * height
        label_height = 27 if slot else 0
        if slot:
            label = method['label']
            label_width, _ = draw.textsize(label, font=LABEL_FONT)
            draw.text((x + (width - label_width) // 2, y + height - 25),
                      label, fill='black', font=LABEL_FONT)
        cloud = method['cloud_frames'][index]
        scale = min((width - 18) / cloud.width, (height - label_height - 12) / cloud.height)
        cloud = cloud.resize((int(cloud.width * scale),
                              int(cloud.height * scale)), Image.LANCZOS)
        canvas.paste(cloud, (x + (width - cloud.width) // 2,
                             y + (height - label_height - cloud.height) // 2))
    return canvas


def choose_state(methods, playback_ms):
    indices, cycles = [], []
    for slot, method in enumerate(methods):
        completion = method['completion_ms']
        if slot == 0:
            measured_ms = min(completion[-1], playback_ms * CPU_SPEED)
            index = int(np.searchsorted(completion, measured_ms, side='right') - 1)
            cycles.append(0)
        else:
            active_ms = completion[-1] / CUDA_SPEED
            cycle_ms = active_ms + END_HOLD_MS
            cycle = int(playback_ms // cycle_ms)
            local_ms = playback_ms - cycle * cycle_ms
            if local_ms >= active_ms:
                index = len(method['rows'])
            else:
                index = int(np.searchsorted(completion, local_ms * CUDA_SPEED,
                                            side='right') - 1)
            cycles.append(cycle)
        indices.append(min(len(method['rows']), index))
    return tuple(indices), cycles


def main():
    data = json.loads((OUT / 'comparison.json').read_text())
    for name, expected in data['input_sha256'].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Point-cloud input changed: ' + name)
    source = np.fromfile(ROOT / data['source'], dtype='<f4').reshape(-1, 4)[:, :3]
    target = np.fromfile(ROOT / data['target'], dtype='<f4').reshape(-1, 4)[:, :3]
    source = source[np.all((source >= LOW) & (source <= HIGH), axis=1)]
    target = target[np.all((target >= LOW) & (target <= HIGH), axis=1)]
    methods = data['methods']
    hashes = {}
    for method in methods:
        path = OUT / method['iterations_csv']
        method['rows'] = read_rows(path)
        method['positions'] = reconstruct(source, method['rows'], method['precision'])
        method['completion_ms'] = np.concatenate(([0.], np.cumsum(
            [float(row['time_ms']) for row in method['rows']])))
        hashes[method['iterations_csv']] = hashlib.sha256(path.read_bytes()).hexdigest()
    render_clouds(methods, source, target)
    cpu_duration_ms = methods[0]['completion_ms'][-1] / CPU_SPEED
    steps = int(math.ceil((cpu_duration_ms + CPU_END_HOLD_MS) / FRAME_MS))
    states, durations = [], []
    for frame in range(steps):
        playback_ms = frame * FRAME_MS
        indices, cycles = choose_state(methods, playback_ms)
        if states and states[-1]['indices'] == list(indices):
            durations[-1] += FRAME_MS
        else:
            states.append(dict(playback_ms=playback_ms,
                               indices=list(indices), cuda_cycles=cycles[1:]))
            durations.append(FRAME_MS)
    initial = compose(methods, states[0]['indices'])
    palette = initial.convert('P', palette=Image.ADAPTIVE, colors=256)

    # Generate frame images lazily to avoid a second full animation in memory.
    def frames():
        for state in states[1:]:
            yield compose(methods, state['indices']).quantize(
                palette=palette, dither=Image.NONE)

    output = OUT / 'cpu-gpu-split-playback.gif'
    initial.quantize(palette=palette, dither=Image.NONE).save(
        output, save_all=True, append_images=frames(), duration=durations,
        loop=0, optimize=True, disposal=1)
    indices, _ = choose_state(methods, cpu_duration_ms / 2)
    compose(methods, indices).save(OUT / 'cpu-gpu-split-playback-preview.png')
    metadata = dict(
        file=output.name, layout='CPU left spanning both rows; CUDA right 2x2',
        cuda_order=['naive', 'tiled', 'KD-tree', 'voxel-grid'],
        cpu_playback_speed=CPU_SPEED, cuda_playback_speed=CUDA_SPEED,
        same_clock_comparison=False,
        on_image_text=['CPU playback: 10x', 'CUDA playback: 0.1x'] +
                      [method['label'] for method in methods[1:]],
        cuda_looping='Each CUDA panel restarts independently after its own run.',
        whole_gif_loop=0, cuda_final_pose_hold_ms=END_HOLD_MS,
        cpu_active_playback_ms=cpu_duration_ms,
        cpu_final_pose_hold_ms=CPU_END_HOLD_MS,
        frame_sampling_ms=FRAME_MS, frame_count=len(states),
        duration_ms=sum(durations), frame_durations_ms=durations, states=states,
        input_sha256=data['input_sha256'], iteration_csv_sha256=hashes,
        measured_iteration_sums_ms={method['key']:method['completion_ms'][-1]
                                    for method in methods},
        interpolation=False, registration_rerun=False,
        timing='Recorded iteration compute time, with different requested playback '
               'speeds; not a common-time performance comparison. Fast states '
               'may be skipped by GIF sampling (see frame_sampling_ms). Each CUDA cycle includes '
               'a 20ms final-pose display hold.',
        comparison_limits=data['comparison_limits'],
    )
    (OUT / 'split-playback.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(output)
    print('Frames:', len(states), '| duration ms:', sum(durations))


if __name__ == '__main__':
    main()
