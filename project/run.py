"""Run from the extracted project directory. See README.md."""
import argparse
import csv
import ctypes
import hashlib
import random
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
NAMES = ('blur', 'sharpen', 'edges')


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    y, x = np.ogrid[:2048, :2048]
    for i in range(100):
        ramp = (x + y + 17 * i) // 32
        stripes = ((x + 3 * i) // 32) % 2
        squares = ((x // 128 + (y + i) // 128) % 2)
        pixels = np.uint8((ramp + 40 * stripes + 70 * squares) % 256)
        Image.fromarray(pixels).save(directory / f'pattern_{i:03}.png')


def setup():
    lib = ctypes.CDLL(str(ROOT / 'filters.so'))
    function = lib.apply_filter
    pointer = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags='C_CONTIGUOUS')
    function.argtypes = [pointer, pointer] + [ctypes.c_int] * 4
    function.restype = None
    return function


def load(path):
    with Image.open(path) as image:
        return np.ascontiguousarray(image.convert('L'))


def benchmark(paths, repeats, passes):
    apply = setup()
    references = reference_images(paths, apply)
    rows = []
    rng = random.Random(21)
    for trial in range(1, repeats + 1):
        modes = [0, 1, 2, 4, 8]
        rng.shuffle(modes)
        for threads in modes:
            times = [0.0] * 3
            start = perf_counter()
            for path in paths:
                source = load(path)
                for kind in range(3):
                    output = source.copy()
                    tick = perf_counter()
                    for _ in range(passes):
                        apply(source, output, *source.shape[::-1], kind, threads)
                    times[kind] += perf_counter() - tick
                    digest = hashlib.sha256(output).digest()
                    if digest != references[path, kind]:
                        raise RuntimeError(f'Mismatch: {path}, {NAMES[kind]}')
            rows.append([trial, threads, len(paths), passes, *times, sum(times), perf_counter()-start])
            print(trial, threads, round(sum(times), 3), flush=True)
        with open('timings.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['trial','threads','images','passes','blur_s','sharpen_s','edges_s','filter_s','total_s'])
            writer.writerows(rows)

    # Reference hashes were prepared before entering the timed trials.


def reference_images(paths, apply):
    hashes = {}
    for path in paths:
        source = load(path)
        for kind in range(3):
            expected = source.copy()
            apply(source, expected, *source.shape[::-1], kind, 0)
            hashes[path, kind] = hashlib.sha256(expected).digest()
            for threads in (1, 2, 4, 8):
                actual = source.copy()
                apply(source, actual, *source.shape[::-1], kind, threads)
                if not np.array_equal(actual, expected):
                    raise RuntimeError(f'Pixel mismatch: {path}, {threads}')
    return hashes


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['generate','demo','benchmark'])
    parser.add_argument('path', type=Path)
    parser.add_argument('--passes', type=int, default=40)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.action == 'generate':
        generate(args.path)
    elif args.action == 'demo':
        source = load(args.path)
        apply = setup()
        dest = Path('samples')
        dest.mkdir(exist_ok=True)
        for kind, name in enumerate(NAMES):
            output = source.copy()
            apply(source, output, *source.shape[::-1], kind, 4)
            Image.fromarray(output).save(dest / f'{args.path.stem}_{name}.png')
    else:
        paths = sorted(args.path.glob('pattern_*.png'))
        if not paths or args.repeats < 1 or args.passes < 1:
            parser.error('Supply a dataset containing pattern_*.png and a positive repeat count.')
        benchmark(paths, args.repeats, args.passes)
