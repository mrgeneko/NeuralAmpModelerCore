#!/usr/bin/env python3
"""Generate the knob-encoder (parametric schema_version 3) reference fixtures used by
tools/test/test_cond_encoder.cpp.

Each fixture is a small, synthetic, randomly initialised model exported by the PyTorch
training code itself (param_train.ParametricA2 / SlimmableParametricA2 with cond_hidden>0),
plus that PyTorch model's output on a synthetic input signal at a few knob settings. No
audio files or datasets are involved.

Run from a checkout of the parametric training code (the module providing param_train.py):

    PYTHONPATH=/path/to/parametric-nam python3 tools/gen_cond_encoder_fixtures.py

Fixture JSON layout:
    model     -- the exported .nam document (ParametricWaveNet or SlimmableContainer)
    lead_in   -- number of zero samples fed before `input` (>= the receptive field, so the
                 PyTorch zero-padded start and the C++ prewarmed history agree after it)
    input     -- the synthetic signal (float32 values)
    cases     -- [{knobs, outputs: [per-submodel raw head output for `input`],
                  pre: [per-submodel raw output at the last lead-in sample]}]
The C++ test applies the player's DC blocker to the reference itself (the PyTorch model
has none), seeded from `pre`.
"""
import json
import os
import sys

import numpy as np
import torch

import param_train as pt

LEAD_IN = 8192
N = 3000
SR = 48000
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test", "fixtures")


def perturb(model, seed):
    """Move every weight off its init so no path is a near-identity; make the encoder's
    contribution clearly non-trivial (default FiLM init gives the encoder columns std 0.1)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
            if "cond_enc" in name:
                p.mul_(3.0)


def synth_input(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(N) / SR
    x = (0.4 * np.sin(2 * np.pi * 110.0 * t) * np.linspace(0.2, 1.0, N)
         + 0.15 * rng.standard_normal(N))
    return x.astype(np.float32)


def run(model, x, knobs):
    full = np.concatenate([np.zeros(LEAD_IN, np.float32), x])
    with torch.no_grad():
        y = model(torch.from_numpy(full)[None, None, :], torch.tensor([knobs], dtype=torch.float32))
    y = y.squeeze().numpy().astype(np.float32)
    return y[LEAD_IN - 1], y[LEAD_IN:]


def encoder_matters(model, x, knobs):
    """Sanity: with the encoder's added features forced to zero the output must differ, or the
    fixture would not exercise the encoder at all."""
    full = torch.from_numpy(np.concatenate([np.zeros(LEAD_IN, np.float32), x]))[None, None, :]
    p = torch.tensor([knobs], dtype=torch.float32)
    with torch.no_grad():
        ref = model(full, p)
        orig = model.cond
        model.cond = lambda q: torch.cat([q, torch.zeros_like(orig(q)[:, q.shape[1]:])], dim=-1)
        try:
            ablated = model(full, p)
        finally:
            del model.cond
    return float((ref - ablated).abs().max())


def write(name, doc):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    with open(path, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    print(f"wrote {path} ({os.path.getsize(path) // 1024} KiB)", file=sys.stderr)


def to_list(a):
    return [float(v) for v in np.asarray(a, dtype=np.float32)]


def main():
    torch.set_num_threads(1)
    metadata = {"version": "0.7.0"}

    # 1) Single ParametricWaveNet: 3 channels (hand-unrolled fast path), 2 knobs, hidden 8.
    torch.manual_seed(0)
    m = pt.ParametricA2(3, 2, cond_hidden=8).eval()
    perturb(m, 100)
    cfg = {"param_names": ["Gain", "Tone"], "bounds": {"Gain": [0, 1], "Tone": [0, 1]}}
    nam = m.export_nam(cfg, metadata, SR)
    x = synth_input(1)
    cases = []
    for knobs in ([0.5, 0.5], [0.1, 0.9], [1.0, 0.0]):
        pre, out = run(m, x, knobs)
        print(f"single C=3 knobs={knobs}: encoder effect {encoder_matters(m, x, knobs):.4f}, "
              f"out rms {float(np.sqrt(np.mean(out ** 2))):.4f}", file=sys.stderr)
        cases.append({"knobs": knobs, "outputs": [to_list(out)], "pre": [float(pre)]})
    write("cond_encoder_single.json", {"model": nam, "lead_in": LEAD_IN, "input": to_list(x), "cases": cases})

    # 2) SlimmableContainer, widths 2 (generic-only width) and 4 (fast path), 3 knobs, hidden 6.
    torch.manual_seed(1)
    sm = pt.SlimmableParametricA2(num_params=3, widths=[2, 4], cond_hidden=6).eval()
    for i, sub in enumerate(sm.submodels):
        perturb(sub, 200 + i)
    cfg = {"param_names": ["Drive", "Bass", "Level"]}
    nam = sm.export_nam(cfg, metadata, SR)
    x = synth_input(2)
    cases = []
    for knobs in ([0.5, 0.5, 0.5], [0.8, 0.2, 0.6]):
        pres, outs = [], []
        for sub in sm.submodels:
            pre, out = run(sub, x, knobs)
            print(f"container C={sub.channels} knobs={knobs}: encoder effect "
                  f"{encoder_matters(sub, x, knobs):.4f}", file=sys.stderr)
            pres.append(float(pre))
            outs.append(to_list(out))
        cases.append({"knobs": knobs, "outputs": outs, "pre": pres})
    write("cond_encoder_container.json", {"model": nam, "lead_in": LEAD_IN, "input": to_list(x), "cases": cases})


if __name__ == "__main__":
    main()
