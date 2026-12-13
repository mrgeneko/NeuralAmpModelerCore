#pragma once

// ParametricWaveNet: a WaveNet variant conditioned on external knob values via FiLM.
//
// ARCHITECTURE OVERVIEW
// =====================
// The model always uses the A2 shape: one layer array of exactly 23 layers, with an
// arbitrary positive channel count read from config["layers"]. Channels 3 (nano) and
// 8 (standard) route through a hand-optimized fast path (a2_fast.h, ~17x faster on
// Apple Silicon); any other width (e.g. a new intermediate size) falls back to the
// generic Eigen-based construction here, which is topology-agnostic with respect to
// channel count. Structural differences from a standard A2 model:
//   1. Each layer has an active activation_pre_film FiLM module conditioned on knobs.
//   2. The head reads the SUM of every layer's post-activation -- the standard WaveNet
//      skip connections that NAM, nam_wavenet.metal, the static a2_fast path and every
//      stock plugin already compute. SKIP-ONLY: there is one head and no mode to choose.
//      Models must declare head_mode "skip"; a legacy residual/untagged model is REJECTED
//      on load (its weights would produce garbage under a skip head, silently).
//
// Per-layer computation:
//   audio → rechannel(1→C) → dilated_conv(C→C) ──┐
//   audio → input_mixin(1→C) ────────────────────── sum → FiLM(knobs) → leaky_relu → l1x1 → residual
//                                                         ↑
//                                                    knobs (6 floats, constant per buffer)
//
// TWO-CONDITION DESIGN
// ====================
// The upstream WaveNet architecture uses a single "condition" matrix for BOTH
// input_mixin (audio, 1×N) and all FiLM modules (knobs, num_params×N). Since
// these have different row counts, they cannot share a matrix. The solution:
//
//   _condition_output  (1 × N)          — audio; goes to input_mixin in each layer
//   _film_condition    (num_params × N) — knobs; goes to FiLM modules via _get_film_condition()
//
// WaveNet::process() calls _get_film_condition() and passes the result as the
// film_condition pointer to LayerArray::Process → Layer::Process → FiLM::Process_.
//
// WEIGHT LAYOUT (must match training code exactly)
// =================================================
// First, consumed by LayerArray::set_weights_ before the per-layer loop:
//   rechannel.weight  (C floats: 1→C linear projection, no bias)
//
// Per layer (23 layers total), weights are consumed in this order by Layer::set_weights_:
//   conv.weight  conv.bias  mixin.weight  l1x1.weight  l1x1.bias
//   film.net.weight  film.net.bias
//
// After all layers, consumed by LayerArray::set_weights_ and WaveNet::set_weights_:
//   head_rechannel.weight  head_rechannel.bias  head_scale
//
// No special weight loading code is needed — this layout matches the existing
// Layer::set_weights_ order (conv → mixin → l1x1 → activation_pre_film), mirroring
// param_train.py's _export_weight_block/_load_weight_block order.
//
// THREAD SAFETY
// =============
// SetKnobValues() is called from the UI/main thread; _process_condition() reads
// the knob values on the audio thread. Communication uses std::atomic<float> per
// knob with relaxed ordering — lock-free on all Apple Silicon targets. A torn read
// of a single float during a concurrent write produces at worst a one-buffer glitch.

#include "model.h"
#include "../model_config.h"
#include "a2_fast.h"
#include "cond_encoder.h"
#include "json.hpp"

#include <array>
#include <atomic>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace nam
{
namespace wavenet
{

/// \brief Per-knob metadata from the "parameters" array in the parametric JSON block.
struct ParametricParam
{
  std::string name;
  float min_val;
  float max_val;
  float default_val;
  // Number of discrete positions for a switch-style control, or 0/1 for continuous.
  // Mirrors DSPParamDef::steps (see dsp.h).
  int steps = 0;
};

// [Fork] BEGIN: parametric schema guard
//
// Parametric models are SKIP-ONLY. The head reads the SUM of every layer's post-activation
// -- the standard WaveNet skip connections that NAM, nam_wavenet.metal, the static a2_fast
// path and every stock plugin already compute. There is exactly one head; there is no mode
// to choose.
//
// The legacy "residual" head (head reads the final layer's residual) was a fork-only
// convention. It is GONE. But models carrying it still exist on disk, and residual weights
// run under a skip head produce garbage (corr ~0.3) with no error -- so we refuse to load
// them rather than play them.
//
// config["parametric"] must therefore declare:
//   "schema_version" : version of OUR parametric block (separate from the .nam's top-level
//                      "version", which is NAM's FILE-FORMAT version).
//   "head_mode"      : "skip". Anything else -- including ABSENT, which means a pre-tagging
//                      residual model -- is rejected.

/// \brief Highest config["parametric"]["schema_version"] this build understands.
///
/// 1 = FiLM-only. Schema 2 (the optional config["parametric"]["lora"] block) was supported
/// between cc0a4a8 and the LoRA removal; a schema_version 2 model now hits the fail-loud
/// check in require_supported_parametric_model() and is refused rather than silently
/// mis-parsed with its LoRA weights ignored.
/// 3 = FiLM fed by a knob-conditioning encoder (config["parametric"]["cond_encoder"], see
/// cond_encoder.h).
/// 4 = schema 3 plus soft bounds: config["parametric"]["film_bound"] {"gamma", "beta"} (FiLM
/// gamma/beta soft ceilings) and optional config["parametric"]["activation_bound"] S (h = S*tanh(h/S)
/// after FiLM). The cond_encoder is optional at this schema. The output limiter (schema 5) is refused.
constexpr int kMaxParametricSchemaVersion = 4;

/// \brief The schema that adds config["parametric"]["cond_encoder"].
constexpr int kParametricSchemaCondEncoder = 3;

/// \brief The schema that adds config["parametric"]["film_bound"] and ["activation_bound"].
constexpr int kParametricSchemaBounds = 4;

/// \brief Validate a parametric model is loadable: known schema, and a SKIP head.
///
/// Throws with an actionable message on a legacy/residual/untagged model, a schema newer
/// than we understand, the removed schema 2 (LoRA), or a schema-3 file whose cond_encoder
/// block is missing or declares a shape this build does not implement (and on a schema-1
/// file that carries one). We never guess: a misread model silently yields wrong audio.
/// \param config The "config" sub-object of a ParametricWaveNet model entry.
/// \return The knob encoder's hidden width (0 = no encoder, i.e. schema 1).
int require_supported_parametric_model(const nlohmann::json& config);

/// \brief [Fork, schema 4] The soft bounds a model declares: config["parametric"]["film_bound"] {"gamma", "beta"} and
/// ["activation_bound"]. 0 = off, which is what every earlier schema means.
struct ParametricBounds
{
  float gamma = 0.0f;
  float beta = 0.0f;
  float activation = 0.0f;
  bool any() const { return gamma != 0.0f || beta > 0.0f || activation > 0.0f; }
};

/// \brief Read the bounds from the "parametric" block. Throws on a malformed value.
ParametricBounds parse_parametric_bounds(const nlohmann::json& par);
// [Fork] END: parametric schema guard

/// \brief WaveNet conditioned on external knob values via per-layer FiLM modules.
class ParametricWaveNet : public WaveNet
{
public:
  /// Maximum knob count this implementation supports.
  static constexpr int kMaxParams = 16;

  /// \param in_channels        Always 1 (mono guitar input).
  /// \param layer_array_params One entry, A2-shaped: condition_size=1 (audio for input_mixin),
  ///                           film_condition_size=num_params (knob count for FiLM).
  /// \param head_scale         Scalar applied to the final head output.
  /// \param weights            Full weight vector consumed on construction.
  /// \param expected_sample_rate  Sample rate the model was trained at (-1 if unknown).
  /// \param num_params         Number of knobs (= condition_size from the parametric block).
  /// \param param_defs         Per-knob metadata (name/min/max/default).
  /// \param cond_encoder       [Fork] Knob encoder with its weights already loaded (schema 3),
  ///                           or a default (inactive) one. When active, `weights` must NOT
  ///                           contain the encoder's leading floats, and the layer array's
  ///                           film_condition_size must equal cond_encoder.cond_size().
  ParametricWaveNet(int in_channels, const std::vector<LayerArrayParams>& layer_array_params,
                    float head_scale, std::vector<float> weights, double expected_sample_rate,
                    int num_params, std::vector<ParametricParam> param_defs,
                    CondEncoder cond_encoder = CondEncoder());

  /// \brief Update knob values. May be called from any thread while process() runs.
  void SetKnobValues(const std::vector<float>& values) override;

  std::vector<DSPParamDef> GetParameterDefs() const override;
  int GetNumParams() const override { return _num_params; }

  // Public override so ContainerModel and prewarm() both go through the DC blocker.
  void process(NAM_SAMPLE** inputs, NAM_SAMPLE** outputs, int num_frames) override;

  // Recomputes DC blocker coefficient for the new sample rate and resets blocker state.
  // prewarm() called after Reset() naturally drives the blocker to steady state.
  void Reset(double sampleRate, int maxBufferSize) override;

  /// \brief [Fork, schema 4] Apply the FiLM gamma/beta soft bounds and the activation bound to every
  ///        layer (see config["parametric"]["film_bound"] / ["activation_bound"]). 0 = off.
  void ConfigureBounds(float gamma_bound, float beta_bound, float activation_bound)
  {
    _set_layer_bounds(gamma_bound, beta_bound, activation_bound);
  }

protected:
  // Returns 1 so that WaveNet::SetMaxBufferSize sizes _condition_input and _condition_output to 1×N.
  // _film_condition is resized separately in our SetMaxBufferSize override.
  int _get_condition_dim() const override { return 1; }

  // After WaveNet::SetMaxBufferSize (which sizes _condition_input/_condition_output to 1×N),
  // resize _film_condition to num_params×N.
  void SetMaxBufferSize(int maxBufferSize) override;

  // Step 1: call WaveNet::_process_condition to copy audio → _condition_output (for input_mixin).
  // Step 2: broadcast current knob values → _film_condition (for FiLM modules).
  void _process_condition(int num_frames) override;

  // Returns &_film_condition so WaveNet::process() passes knob values to every LayerArray::Process.
  const Eigen::MatrixXf* _get_film_condition() const override { return &_film_condition; }

private:
  int _num_params;
  std::vector<ParametricParam> _param_defs;

  // Knob condition matrix: _film_rows() rows × maxBufferSize columns.
  // Each column is identical — knobs are constant across all frames in a buffer.
  Eigen::MatrixXf _film_condition;

  // [Fork] Knob encoder (schema 3). Inactive for schema-1 models, whose path is unchanged.
  // _cond_vec holds the encoded cond for _enc_knobs (the smoothed knobs it was computed
  // from); the encoder re-runs only when the smoothed knobs change. Audio thread only.
  CondEncoder _cond_encoder;
  std::vector<float> _cond_vec;
  std::array<float, kMaxParams> _enc_knobs{};
  bool _enc_valid = false;
  int _film_rows() const { return _cond_encoder.active() ? _cond_encoder.cond_size() : _num_params; }

  // Atomic storage for knob values. UI thread writes, audio thread reads.
  std::array<std::atomic<float>, kMaxParams> _knob_atoms{};
  // [Fork] Per-buffer one-pole smoother — audio thread only, no atomic needed.
  std::array<float, kMaxParams> _knob_smoothed{};
  float _knob_smooth_coeff{0.3f}; // updated in Reset()

  // DC blocker state (first-order IIR high-pass, fc ≈ 20 Hz).
  // The FiLM shift terms produce a significant DC offset at any trained knob position
  // (~17 dBFS below clipping). This blocker removes it without affecting audible
  // guitar content. prewarm() calls process() via virtual dispatch, so the blocker
  // converges to steady state before real audio flows — no click on first buffer.
  float _dc_alpha = 0.99738f; // 1 - 2π·20/48000; recomputed in Reset()
  float _dc_x_prev = 0.0f;
  float _dc_y_prev = 0.0f;
};

/// \brief ModelConfig produced by create_parametric_config(), used by the registry to
///        defer construction until weights and sample rate are known.
struct ParametricWaveNetConfig : public ModelConfig
{
  int in_channels;
  std::vector<LayerArrayParams> layer_array_params;
  float head_scale;
  int num_params;
  std::vector<ParametricParam> param_defs;
  int cond_hidden = 0; // [Fork] knob encoder width (schema 3); 0 = none
  // [Fork, schema 4] Soft bounds; 0 = off (every model before schema 4).
  float film_gamma_bound = 0.0f;
  float film_beta_bound = 0.0f;
  float activation_bound = 0.0f;

  ParametricWaveNetConfig() = default;
  ParametricWaveNetConfig(ParametricWaveNetConfig&&) = default;
  ParametricWaveNetConfig& operator=(ParametricWaveNetConfig&&) = default;
  ParametricWaveNetConfig(const ParametricWaveNetConfig&) = delete;
  ParametricWaveNetConfig& operator=(const ParametricWaveNetConfig&) = delete;

  std::unique_ptr<DSP> create(std::vector<float> weights, double sampleRate) override;
};

/// \brief Factory registered under "ParametricWaveNet" in ConfigParserRegistry.
///
/// Called by SlimmableContainer (and any other dispatcher) when it encounters a
/// submodel with architecture == "ParametricWaveNet". Reads:
///   config["layers"]           — int, channel count (positive; 3/8 use a fast path)
///   config["head_scale"]       — float
///   config["parametric"]       — object:
///     ["condition_size"]       — int, number of knobs
///     ["parameters"]           — array of {name, min, max, default}  (keys "min"/"max")
std::unique_ptr<ModelConfig> create_parametric_config(const nlohmann::json& config, double sampleRate);

// [Fork] BEGIN: exposed for tests -- builds the generic (non-fast-path) model
// directly, so tests can numerically compare it against the fast path regardless of
// whether NAM_ENABLE_A2_FAST is defined. Same contract as create_parametric_config,
// minus the fast-path dispatch.
std::unique_ptr<ModelConfig> create_parametric_config_generic(const nlohmann::json& config, double sampleRate);
// [Fork] END

} // namespace wavenet
} // namespace nam
