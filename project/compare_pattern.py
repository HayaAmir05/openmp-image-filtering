from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from run import load, setup

root = Path(__file__).resolve().parent.parent
source = load(root / "dataset" / "pattern_000.png")
height, width = source.shape
apply_filter = setup()

# Each row shows the same area of the same image.
filters = ["Blur", "Sharpen", "Edge detection"]
board = Image.new("RGB", (900, 850), "white")
draw = ImageDraw.Draw(board)
font = ImageFont.truetype("DejaVuSans.ttf", 18)

for column, title in enumerate(["Original pattern", "Sequential result", "8-thread result"]):
    draw.text((column * 300 + 12, 10), title, fill="black", font=font)

for kind, name in enumerate(filters):
    sequential = source.copy()
    parallel = source.copy()

    apply_filter(source, sequential, width, height, kind, 0)
    apply_filter(source, parallel, width, height, kind, 8)

    different = np.count_nonzero(sequential != parallel)
    print(f"{name}: {different:,} different pixels out of {source.size:,}")

    top = 42 + kind * 265
    draw.text((12, top), f"{name} | Different pixels: {different:,}",
              fill="black", font=font)

    for column, pixels in enumerate([source, sequential, parallel]):
        crop = Image.fromarray(pixels).crop((0, 0, 256, 256))
        crop = crop.resize((225, 225), Image.Resampling.NEAREST)
        board.paste(crop, (column * 300 + 35, top + 30))

board.save(root / "Pattern_Comparison.png")
