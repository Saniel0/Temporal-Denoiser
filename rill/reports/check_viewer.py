"""Check the offline viewer and match every displayed crop to its painted PNG label."""

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def label(sheet, x, y, expected, inset):
    tile = sheet.crop((x, y, x + 98, y + 24))
    # Render only the expected text in memory with the same Pillow font used
    # by the evaluation scripts. The original renders stay untouched.
    canonical = Image.new("RGB", tile.size, "#142029")
    ImageDraw.Draw(canonical).text((inset, 5), expected, fill="white")
    if tile.tobytes() != canonical.tobytes():
        raise ValueError(f"{sheet.filename} at {x},{y} does not say {expected!r}")


def main():
    raw = subprocess.check_output(
        ["node", "rill/check_viewer.js", *sys.argv[1:]], text=True
    )
    records = json.loads(raw)
    files = {}
    for path, *crop in records:
        files.setdefault(path, []).append(crop)
    for file, items in files.items():
        with Image.open(Path("rill") / file) as sheet:
            for x, y, size, name, t in items:
                text = {"NRD ReLAX": "ReLAX", "DLSS RR": "RR"}.get(name, name.lower())
                if "/matched/" in file:
                    text = (
                        name
                        if name in ("NRD ReLAX", "DLSS RR")
                        else "Reference 128 spp"
                        if name == "Reference"
                        else "Rill " + name
                    )
                if Path(file).stem in (
                    "rings",
                    "wall_near",
                    "wall_middle",
                    "wall_far",
                    "wall_left",
                    "wall_right",
                    "native_rings",
                    "alley",
                    "trails",
                    "hold",
                    "pan",
                ):
                    offset = 5 if file.endswith("native_rings.png") else 11
                    label(sheet, 0, y + size // 2 - offset, text, 6)
                    label(sheet, x, 0, f"Frame {t}", 6)
                else:
                    label(sheet, x, y - 24, text, 8)
    print(
        f"Verified {len(records)} selections across {len(files)} sheets, both sides at 1x and 4x."
    )


if __name__ == "__main__":
    main()
