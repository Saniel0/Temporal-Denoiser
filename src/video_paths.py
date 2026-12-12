"""Repository-relative comparison folders used by generators and the viewer."""

from pathlib import Path

VIDEOS = Path("results/videos")
DAND = VIDEOS / "dand"
COMPACT = VIDEOS / "hybrid2ms01/memory_comparison"
RILL = VIDEOS / "rill_final"
DAND_SETS = {"standard": DAND, "hybrid": COMPACT}
