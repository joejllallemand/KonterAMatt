"""Re-export the trained networks for the browser version (run from the repository root after retraining):

  python web/export_nets.py
    checkpoints/best.pt + belief.pt               -> web/qnet.json, web/belief.json         (Medium, Einfach)
    checkpoints/expert.pt + belief_expert.pt      -> web/qnet_expert.json, belief_expert.json (Expert)
    checkpoints/expert_wide.pt + belief_expert.pt -> web/qnet_wide.json, belief_wide.json     (kept, not used)
  fp16 weights, base64.
"""
import base64, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from konter.rl.model import load_checkpoint
from konter.rl.belief import load_belief

OUT = os.path.dirname(os.path.abspath(__file__))


def dump(model, name):
    dims, parts = [], []
    for l in (m for m in model.net if isinstance(m, torch.nn.Linear)):
        w, b = l.weight.detach().float().numpy(), l.bias.detach().float().numpy()
        dims.append([w.shape[1], w.shape[0]])
        parts += [w.T.astype(np.float16).ravel(), b.astype(np.float16).ravel()]   # W stored as (in, out)
    raw = np.concatenate(parts).tobytes()
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump({"dims": dims, "fp16_base64": base64.b64encode(raw).decode()}, f)


dump(load_checkpoint("checkpoints/best.pt")[0], "qnet")
dump(load_belief("checkpoints/belief.pt"), "belief")
if os.path.exists("checkpoints/expert.pt"):
    dump(load_checkpoint("checkpoints/expert.pt")[0], "qnet_expert")
    dump(load_belief("checkpoints/belief_expert.pt"), "belief_expert")
if os.path.exists("checkpoints/expert_wide.pt"):
    dump(load_checkpoint("checkpoints/expert_wide.pt")[0], "qnet_wide")
    dump(load_belief("checkpoints/belief_expert.pt"), "belief_wide")
