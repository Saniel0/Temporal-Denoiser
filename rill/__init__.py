"""Rill, a causal 1-spp Monte Carlo denoiser."""

# Keep earlier "python -m rill.<tool>" commands usable without a second copy
# of each script. Code in this checkout uses explicit subpackage paths.
from pathlib import Path

__path__.extend(
    str(Path(__file__).parent / folder)
    for folder in ("datasets", "studies", "reports", "training")
)
