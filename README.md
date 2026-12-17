# NeuralAmpModelerCore (fork)

[![Build](https://github.com/mrgeneko/NeuralAmpModelerCore/actions/workflows/build.yml/badge.svg)](https://github.com/mrgeneko/NeuralAmpModelerCore/actions/workflows/build.yml)

Core C++ DSP library for NAM plugins.

This is a fork of [sdatkinson/NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore),
the reference implementation used by [NeuralAmpModelerPlugin](https://github.com/sdatkinson/NeuralAmpModelerPlugin).
It stays source-compatible with upstream for standard (non-parametric, non-slimmable) model loading and
playback — see [`Fork additions`](#fork-additions) below for what's new, and periodically merges upstream's
own commits to stay current.

## Fork additions

Everything below is additive: existing `.nam` files, existing upstream API calls, and stock NAM plugins
all continue to work unchanged.

* **Parametric (knob-controllable) models.** A `"ParametricWaveNet"` architecture whose FiLM conditioning
  responds to live knob values instead of being baked in at training time — `SetKnobValues()`/
  `GetNumParams()`/`GetParameterDefs()` on `nam::DSP` (default no-op bodies, so existing subclasses are
  unaffected). Knob changes are smoothed per-buffer (a one-pole filter) to avoid zipper noise. A hand-optimized
  fast path (`ParametricA2FastModel<Channels>`) exists alongside the generic path for channel widths 3–8,
  mirroring the non-parametric `A2FastModel` fast path this repo already had. See `NAM/wavenet/parametric_wavenet.h`
  and `NAM/standard/a2/model.h` (formerly `NAM/wavenet/a2_fast.h`).
* **LoRA-style knob conditioning — REMOVED.** A `film+lora` mode (an additive per-knob
  weight delta on `layer1x1`, `W_effective = W_base + A(cond)@B(cond)`) existed on both the
  generic and fast paths between `cc0a4a8` and this removal. It was withdrawn because it never
  paid off on shipped ESR: on the one device where both were trained, the FiLM-only bundle was
  the better model, and widening a tier lifts the same capacity ceiling with no schema bump and
  no minimum core version. `kMaxParametricSchemaVersion` went back to **1** (it is now 3, see below), and a
  `schema_version` 2 (`film+lora`) model is now **refused loudly** by
  `require_supported_parametric_model()` rather than loaded with its LoRA weights silently
  ignored. FiLM-only models — every model in use — are unaffected. See git history at
  `cc0a4a8`/`35456c9` if it ever needs reviving.
* **Knob-conditioning encoder (parametric `schema_version` 3).** A `film+cond` model puts a small MLP in
  front of every FiLM layer, `cond = [knobs, tanh(W2·silu(W1·knobs + b1) + b2)]`, so gamma/beta are no longer
  affine in knob position. Its weights lead the flat weight list; the shape is declared under
  `config.parametric.cond_encoder` (depth 2, SiLU/tanh, concat), and anything else is refused. The encoder runs at
  control rate — only when the smoothed knobs change — on both the generic and the fast path. See
  `NAM/wavenet/cond_encoder.h`.
* **Soft bounds (parametric `schema_version` 4).** `config.parametric.film_bound` `{gamma, beta}` softly caps the FiLM
  scale and shift (`gamma = 1 + G·tanh((raw−1)/G)`, `beta = B·tanh(raw/B)`), and the optional
  `config.parametric.activation_bound` `S` saturates the activation input (`S·tanh(z/S)`) after FiLM; the knob
  encoder is optional at this schema. Both paths play bounded models: the generic path applies the bounds once
  per buffer (the knob condition is constant across a block), and the fast path applies gamma/beta when FiLM is
  rebuilt and the activation bound in the NEON tiled engine's epilogue (aarch64, width ≥ 4; a model the build
  cannot honour takes the generic path, so a bound is never dropped). Schema 5 (output limiter) is refused. Schema 1
  and 3 models are unchanged.
* **Slimmable / multi-tier models.** `ContainerModel` holds several submodels at different capacities
  (e.g. a small/fast tier and a large/accurate tier) and switches between them at runtime via
  `SetSlimmableSize()`. Adds `GetAllowedSizes()` (the discrete sizes/channel-counts a host can pick between)
  and `PrewarmForRatio()` (lets a host stage — `Reset()` + prewarm — the next tier on a background thread
  before activating it, so the actual switch is a cheap atomic flip rather than blocking the audio thread).
  See `NAM/container.h`, `NAM/slimmable.h`.
* **Dual-payload `.nam` files.** A single `.nam` file can carry a standard baked snapshot at the top level
  (so any stock NAM plugin loads and plays it, ignoring unknown keys) plus the full parametric model nested
  under an `"embedded_parametric"` key (which a parametric-aware host reads instead, for live knobs). See
  `NAM/get_dsp.cpp`. Built by the training pipeline, not in this repo.
* **`render_parametric`**, a CLI tool for rendering a parametric `.nam` at a fixed set of knob values —
  useful for auditioning a specific tone or for regression-testing parametric models offline.

## Included Tools

This repo includes a few helpful tools.
For guidance on building them, have a look at the workflow provided in `.github/workflows/build.yml`.

* [`run_tests`](tools/CMakeLists.txt), which runs a suite of unit tests.
* [`loadmodel`](tools/CMakeLists.txt), which allows you to test loading a `.nam` file.
* [`benchmodel`](tools/CMakeLists.txt), which allows you to test how quickly a model runs in real time. _Note: For more granular profiling tools, check out the [`main-profiling`](https://github.com/sdatkinson/NeuralAmpModelerCore/tree/main-profiling) branch on upstream.
* [`render_parametric`](tools/render_parametric.cpp), which renders a parametric `.nam` file at a fixed knob setting (fork addition, see above).

## Sharp edges
This library uses [Eigen](http://eigen.tuxfamily.org) to do the linear algebra routines that its neural networks require. Since these models hold their parameters as eigen object members, there is a risk with certain compilers and compiler optimizations that their memory is not aligned properly. This can be worked around by providing two preprocessor macros: `EIGEN_MAX_ALIGN_BYTES 0` and `EIGEN_DONT_VECTORIZE`, though this will probably harm performance. See [Structs Having Eigen Members](http://eigen.tuxfamily.org/dox-3.2/group__TopicStructHavingEigenMembers.html) for more information. This is being tracked as [Issue 67](https://github.com/sdatkinson/NeuralAmpModelerCore/issues/67) on upstream.

## Sponsors

<div align="center">
  <img src="media/tone3000-logo.svg" alt="Tone3000 logo">
</div>

Development of version 0.4.0 of the original (upstream) library was generously supported by [TONE3000](https://tone3000.com).
**Thank you!**
