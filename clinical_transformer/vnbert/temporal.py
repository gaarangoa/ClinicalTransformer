"""Optional relative times for repeated vnBERT observations."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class TimeEmbeddings(nn.Module):
    """Encode an observation time or the available endpoints of an interval.

    Each endpoint has a signed log offset and a presence flag. Missing endpoints
    contribute exactly zero, while an observation at the origin is present.
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.projection = nn.Linear(4, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)

    @staticmethod
    def _features(tokens, times):
        if times is None:
            empty = torch.zeros_like(tokens, dtype=torch.float32)
            return empty, empty
        if times.shape != tokens.shape:
            raise ValueError("Time tensors must match tokens [batch, length]")
        present = torch.isfinite(times) & tokens.ne(0)
        offset = times.float().masked_fill(~present, 0)
        return offset.sign() * torch.log1p(offset.abs()), present.float()

    def forward(self, tokens, times, end_times):
        features = torch.stack(
            (*self._features(tokens, times), *self._features(tokens, end_times)), dim=-1
        )
        return self.norm(self.projection(features.to(self.projection.weight.dtype)))


@dataclass
class TemporalCollator:
    """Pad ragged records while preserving aligned token, value and time arrays.

    Each item contains tokens and values before CLS or padding. Optional times
    and end_times use NaN for missing endpoints. A boolean mask on an item
    overrides random masking, allowing whole visits to be hidden together.
    Use mask_probability=0 for unmasked inference or supervised training.
    """

    mask_probability: float = 0.15

    def __post_init__(self):
        if not 0 <= self.mask_probability <= 1:
            raise ValueError("mask_probability must be in [0, 1]")

    @staticmethod
    def _vector(item, key, dtype, size):
        x = torch.as_tensor(item[key], dtype=dtype)
        if x.shape != (size,):
            raise ValueError(f"{key} must have one entry per token")
        return x

    def __call__(self, items):
        if not items:
            raise ValueError("Expected at least one record")
        rows = []
        for item in items:
            tokens = torch.as_tensor(item["tokens"], dtype=torch.long)
            if tokens.ndim != 1 or not tokens.numel() or (tokens < 3).any():
                raise ValueError("Expected a nonempty vector of feature IDs >= 3")
            n = tokens.numel()
            values = self._vector(item, "values", torch.float32, n)
            if not torch.isfinite(values).all() or (values == -10).any():
                raise ValueError("Use finite raw values, excluding the mask sentinel -10")
            row = {"tokens": nn.functional.pad(tokens, (1, 0), value=2)}
            for key in ("times", "end_times"):
                if key in item:
                    x = self._vector(item, key, torch.float32, n)
                    if x.isinf().any():
                        raise ValueError("Use NaN for unknown times")
                else:
                    x = torch.full_like(values, torch.nan)
                row[key] = nn.functional.pad(x, (1, 0), value=torch.nan)

            if "mask" in item:
                mask = self._vector(item, "mask", torch.bool, n)
            else:
                mask = torch.zeros_like(tokens, dtype=torch.bool)
                if self.mask_probability:
                    count = max(1, round(n * self.mask_probability))
                    mask[torch.randperm(n)[:count]] = True
            row["labels"] = nn.functional.pad(values, (1, 0), value=1.)
            row["values"] = nn.functional.pad(values.masked_fill(mask, -10.), (1, 0), value=1.)
            rows.append(row)

        padding = {"tokens": 0, "values": 0., "times": torch.nan, "end_times": torch.nan}
        if self.mask_probability or any("mask" in item for item in items):
            padding["labels"] = 0.
        return {
            key: pad_sequence([row[key] for row in rows], batch_first=True, padding_value=fill)
            for key, fill in padding.items()
        }
