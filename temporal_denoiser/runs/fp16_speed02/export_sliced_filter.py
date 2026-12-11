"""Export the experimental nine-tap implementation using the regular Stage 4 export CLI."""

from unittest.mock import patch

import torch.nn.functional as F

from temporal_denoiser.model import temporal_filter
from temporal_denoiser.scripts.export_stage4 import main as export_and_verify


def sliced_local_filter(rgb, logits):
    height, width = rgb.shape[-2:]
    padded = F.pad(rgb, (1, 1, 1, 1), mode="replicate")
    weights = logits.float().softmax(1)
    out = padded[:, :, :height, :width] * weights[:, :1]
    for tap in range(1, 9):
        y, x = divmod(tap, 3)
        neighbor = padded[:, :, y : y + height, x : x + width]
        out = out + neighbor * weights[:, tap : tap + 1]
    return out


if __name__ == "__main__":
    # Limit the substitution to this standalone exporter and its parity check.
    with patch.object(temporal_filter, "local_filter", sliced_local_filter):
        export_and_verify()
