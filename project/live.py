"""Compare sequential filtering with 2, 4 and 8 OpenMP threads while the audience watches."""
from time import perf_counter
from pathlib import Path
from run import setup, load

apply = setup()
paths = sorted(Path('../dataset').glob('pattern_*.png'))
if len(paths) != 100:
    raise SystemExit('The live demo expects the 100 supplied images.')
for threads in (0, 2, 4, 8):
    label = 'Sequential' if threads == 0 else f'OpenMP with {threads} threads'
    print(f'{label}: processing 100 images, 40 passes, 3 filters...', flush=True)
    elapsed = 0.0
    for path in paths:
        source = load(path)
        for kind in range(3):
            output = source.copy()
            tick = perf_counter()
            for _ in range(40):
                apply(source, output, *source.shape[::-1], kind, threads)
            elapsed += perf_counter() - tick
    print(f'{label}: {elapsed:.3f} seconds of filtering.', flush=True)
    if threads == 0:
        baseline = elapsed
    else:
        print(f'Live speedup: {baseline / elapsed:.2f}x')

