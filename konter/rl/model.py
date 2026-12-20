from __future__ import annotations

import torch
import torch.nn as nn

from .features import INPUT_DIM


class QNet(nn.Module):
    """Q(s, a): expected final reward of the deal for the acting player's team."""

    def __init__(self, hidden: int = 512, layers: int = 4):
        super().__init__()
        dims = [INPUT_DIM] + [hidden] * layers
        mods = []
        for i in range(layers):
            mods += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        mods.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*mods)
        self.hidden = hidden
        self.layers = layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def save_checkpoint(path, model: QNet, extra: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "hidden": model.hidden,
                "layers": model.layers, **(extra or {})}, path)


def load_checkpoint(path, device="cpu") -> tuple[QNet, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = QNet(ck.get("hidden", 512), ck.get("layers", 4))
    sd = dict(ck["state_dict"])
    w = sd["net.0.weight"]
    if w.shape[1] < INPUT_DIM:
        # older network trained without the newer (appended) features: new inputs get zero
        # weights, so the extended network behaves exactly like the old one until retrained
        pad = torch.zeros(w.shape[0], INPUT_DIM - w.shape[1], dtype=w.dtype, device=w.device)
        sd["net.0.weight"] = torch.cat([w, pad], dim=1)
        ck["extended_from"] = int(w.shape[1])
    model.load_state_dict(sd)
    model.to(device).eval()
    return model, ck
