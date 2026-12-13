#include "parametric_wavenet.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

#include "../registry.h"

namespace nam
{
namespace wavenet
{

// ParametricWaveNet ===========================================================

ParametricWaveNet::ParametricWaveNet(const int in_channels,
                                     const std::vector<LayerArrayParams>& layer_array_params,
                                     const float head_scale, std::vector<float> weights,
                                     const double expected_sample_rate, const int num_params,
                                     std::vector<ParametricParam> param_defs,
                                     CondEncoder cond_encoder)
: WaveNet(in_channels, layer_array_params, head_scale,
          /*with_head=*/false, /*head_params=*/std::nullopt,
          std::move(weights), /*condition_dsp=*/nullptr, expected_sample_rate)
, _num_params(num_params)
, _param_defs(std::move(param_defs))
, _cond_encoder(std::move(cond_encoder))
{
  // [Fork] Knob encoder (schema 3): its FiLM layers must be built cond_size() wide.
  if (_cond_encoder.active())
  {
    if (_cond_encoder.num_params() != num_params)
      throw std::runtime_error("ParametricWaveNet: cond_encoder knob count does not match condition_size");
    for (const auto& lap : layer_array_params)
      if (lap.film_condition_size != _cond_encoder.cond_size())
        throw std::runtime_error("ParametricWaveNet: film_condition_size does not match cond_encoder cond_size");
    _cond_vec.assign(static_cast<size_t>(_cond_encoder.cond_size()), 0.0f);
  }
  // [Fork] Every FiLM here is conditioned on the knob matrix, which _process_condition() fills with ONE value per
  // row across the block: tell the FiLMs so they skip the per-block constancy scan.
  _set_film_condition_is_constant(true);
  // Safe midpoint default: every knob starts at 0.5 so the model produces audio
  // immediately without a SetKnobValues() call from the host.
  for (int i = 0; i < _num_params && i < kMaxParams; ++i) {
    _knob_atoms[i].store(0.5f, std::memory_order_relaxed);
    _knob_smoothed[i] = 0.5f; // smoother starts at the same default — no initial transient
  }
}

void ParametricWaveNet::SetKnobValues(const std::vector<float>& values)
{
  const int n = std::min(static_cast<int>(values.size()), _num_params);
  for (int i = 0; i < n; ++i)
    _knob_atoms[i].store(values[i], std::memory_order_relaxed);
}

std::vector<DSPParamDef> ParametricWaveNet::GetParameterDefs() const
{
  std::vector<DSPParamDef> result;
  result.reserve(_param_defs.size());
  for (const auto& p : _param_defs)
    result.push_back({p.name, p.min_val, p.max_val, p.default_val, p.steps});
  return result;
}

void ParametricWaveNet::process(NAM_SAMPLE** inputs, NAM_SAMPLE** outputs, const int num_frames)
{
  WaveNet::process(inputs, outputs, num_frames);

  // The FiLM shift terms produce a significant DC offset at any trained knob position
  // (measured ~-17 dBFS from silence at default knobs=0.5). Remove it with a first-order
  // IIR high-pass (y[n] = x[n] - x[n-1] + α·y[n-1], fc≈20 Hz) without touching audible
  // guitar content (guitar fundamentals start at ~80 Hz).
  //
  // Because DSP::prewarm() calls this->process() via virtual dispatch, the blocker
  // converges to steady state during prewarm — there is no click on the first real buffer.
  NAM_SAMPLE* out = outputs[0];
  for (int i = 0; i < num_frames; ++i)
  {
    const float x = (float)out[i];
    const float y = x - _dc_x_prev + _dc_alpha * _dc_y_prev;
    _dc_x_prev = x;
    _dc_y_prev = y;
    out[i] = (NAM_SAMPLE)y;
  }
}

void ParametricWaveNet::Reset(const double sampleRate, const int maxBufferSize)
{
  // Reset the DC blocker BEFORE calling WaveNet::Reset().
  // WaveNet::Reset() calls prewarm() which calls this->process() via virtual dispatch.
  // If we reset the blocker state AFTER prewarm() runs, we discard the converged state
  // and the blocker starts cold on the first real audio buffer — producing a long
  // decaying-DC transient ("warbly" sound that takes several seconds to settle).
  constexpr float kPi = 3.14159265358979f;
  _dc_alpha = 1.0f - (2.0f * kPi * 20.0f / (float)sampleRate);
  _dc_x_prev = 0.0f;
  _dc_y_prev = 0.0f;
  // [Fork] Per-buffer smooth coeff: 1 - exp(-bufferSize / (sampleRate * smoothTime)).
  // 100ms (was 20ms): the FiLM shift term's DC offset is knob-position-dependent, so any
  // knob move produces a transient through the downstream DC blocker above -- slower
  // smoothing reduces that transient roughly proportionally, at the cost of knob lag.
  const float smoothTimeSamples = (float)sampleRate * 0.100f;
  _knob_smooth_coeff = 1.0f - std::exp(-(float)maxBufferSize / smoothTimeSamples);

  WaveNet::Reset(sampleRate, maxBufferSize); // prewarm() runs here; blocker converges
}

void ParametricWaveNet::SetMaxBufferSize(const int maxBufferSize)
{
  // Base class sizes _condition_input and _condition_output to 1×maxBufferSize
  // (because _get_condition_dim() returns 1).
  WaveNet::SetMaxBufferSize(maxBufferSize);
  // _film_condition is the knob condition: separate matrix, num_params rows
  // ([Fork] num_params + hidden rows when a knob encoder is present).
  _film_condition.resize(_film_rows(), maxBufferSize);
}

void ParametricWaveNet::_process_condition(const int num_frames)
{
  // Step 1: copy audio from _condition_input (1×N) → _condition_output (1×N).
  // _condition_output is what input_mixin reads in each layer — audio mixing unchanged.
  WaveNet::_process_condition(num_frames);

  // Step 2: broadcast the current (smoothed) knob values into _film_condition.
  // [Fork] One-pole smooth toward the atomic target each buffer to eliminate
  // zipper noise when UI sliders move. Audio thread only — no atomic on _knob_smoothed.
  if (!_cond_encoder.active())
  {
    for (int k = 0; k < _num_params; ++k)
    {
      float target = _knob_atoms[k].load(std::memory_order_relaxed);
      _knob_smoothed[k] += _knob_smooth_coeff * (target - _knob_smoothed[k]);
      _film_condition.row(k).head(num_frames).fill(_knob_smoothed[k]);
    }
    return;
  }

  // [Fork] Knob encoder (schema 3): same smoothing, then encode the SMOOTHED knobs -- at
  // control rate: only when they differ from the knobs the cached encoding came from (the
  // one-pole smoother reaches a fixed point, so a resting knob costs nothing).
  bool changed = !_enc_valid;
  for (int k = 0; k < _num_params; ++k)
  {
    float target = _knob_atoms[k].load(std::memory_order_relaxed);
    _knob_smoothed[k] += _knob_smooth_coeff * (target - _knob_smoothed[k]);
    if (_knob_smoothed[k] != _enc_knobs[k])
      changed = true;
  }
  if (changed)
  {
    _cond_encoder.encode(_knob_smoothed.data(), _cond_vec.data());
    for (int k = 0; k < _num_params; ++k)
      _enc_knobs[k] = _knob_smoothed[k];
    _enc_valid = true;
  }
  const int rows = _cond_encoder.cond_size();
  for (int r = 0; r < rows; ++r)
    _film_condition.row(r).head(num_frames).fill(_cond_vec[r]);
}

// ParametricWaveNetConfig =====================================================

std::unique_ptr<DSP> ParametricWaveNetConfig::create(std::vector<float> weights, const double sampleRate)
{
  // [Fork] Schema 3: the knob encoder's weights lead the flat list (control path first);
  // split them off before the WaveNet consumes the rest.
  CondEncoder enc;
  if (cond_hidden > 0)
  {
    enc = CondEncoder(num_params, cond_hidden);
    enc.take_weights_(weights);
  }
  // [Fork] Exact weight count for the A2 parametric topology, checked up front: WaveNet's own
  // loader catches a surplus but would read past the end of a SHORT list.
  if (layer_array_params.size() == 1)
  {
    const auto& lap = layer_array_params[0];
    const size_t C = static_cast<size_t>(lap.channels);
    const size_t D = static_cast<size_t>(lap.film_condition_size);
    size_t expected = C; // rechannel
    for (int k : lap.kernel_sizes)
      expected += static_cast<size_t>(k) * C * C + C + C + C * C + C + 2 * C * D + 2 * C;
    expected += static_cast<size_t>(lap.head_kernel_size) * C + 1 + 1; // head w+b, head_scale
    if (weights.size() != expected)
    {
      std::ostringstream ss;
      ss << "ParametricWaveNet: model has " << weights.size() + enc.weight_count() << " weights, expected "
         << expected + enc.weight_count();
      throw std::runtime_error(ss.str());
    }
  }
  auto model = std::make_unique<ParametricWaveNet>(
    in_channels, layer_array_params, head_scale, std::move(weights), sampleRate, num_params, param_defs,
    std::move(enc));
  // [Fork, schema 4] Bounds carry no weights; apply them to the freshly built layers.
  model->ConfigureBounds(film_gamma_bound, film_beta_bound, activation_bound);
  return model;
}

// Config parser ===============================================================

// [Fork] BEGIN: parametric schema guard (SKIP-ONLY)
//
// Declared in parametric_wavenet.h so the a2_fast fast path guards through this SAME
// function -- one source of truth for what we will and will not load.
namespace
{
[[noreturn]] void reject_cond_encoder(const std::string& why)
{
  throw std::runtime_error("ParametricWaveNet: schema_version 3 cond_encoder " + why
                           + " -- refusing to guess the knob encoder (that would silently produce wrong audio).");
}

// [Fork] Validate config["parametric"]["cond_encoder"] against the ONE shape schema 3 defines
// (see cond_encoder.h) and return its hidden width.
int parse_cond_encoder(const nlohmann::json& par)
{
  const auto it = par.find("cond_encoder");
  if (it == par.end() || !it->is_object())
    reject_cond_encoder("block is missing or not an object");
  const auto& ce = *it;
  auto int_field = [&](const char* key) -> int {
    const auto f = ce.find(key);
    if (f == ce.end() || !f->is_number_integer())
      reject_cond_encoder(std::string("'") + key + "' is missing or not an integer");
    return f->get<int>();
  };
  auto str_field = [&](const char* key, const char* want) {
    const auto f = ce.find(key);
    if (f == ce.end() || !f->is_string() || f->get<std::string>() != want)
      reject_cond_encoder(std::string("'") + key + "' must be \"" + want + "\"");
  };
  const int hidden = int_field("hidden");
  if (hidden <= 0 || hidden > CondEncoder::kMaxHidden)
    reject_cond_encoder("'hidden' " + std::to_string(hidden) + " is out of range [1, "
                        + std::to_string(CondEncoder::kMaxHidden) + "]");
  if (int_field("depth") != CondEncoder::kDepth)
    reject_cond_encoder("'depth' must be " + std::to_string(CondEncoder::kDepth));
  str_field("hidden_activation", "silu");
  str_field("output_activation", "tanh");
  str_field("output", "concat");
  const int num_params = par.value("condition_size", 0);
  if (int_field("cond_size") != num_params + hidden)
    reject_cond_encoder("'cond_size' must equal condition_size + hidden");
  return hidden;
}
} // namespace

int require_supported_parametric_model(const nlohmann::json& config)
{
  const auto& par = config.at("parametric");

  const int schema = par.value("schema_version", 0);
  if (schema > kMaxParametricSchemaVersion)
  {
    std::ostringstream ss;
    ss << "ParametricWaveNet: parametric schema_version " << schema
       << " is newer than this build supports (max " << kMaxParametricSchemaVersion
       << "). Update this fork's parser -- loading it anyway would silently produce wrong audio.";
    throw std::runtime_error(ss.str());
  }
  // [Fork] Schema 2 (LoRA) was removed; with the max now past it, refuse it explicitly.
  if (schema == 2 || par.contains("lora"))
    throw std::runtime_error("ParametricWaveNet: parametric schema_version 2 (LoRA) is no longer supported; "
                             "its LoRA weights would be ignored and the audio would be wrong. Re-export the model.");
  // The output limiter (schema 5) is never supported: it is refused at every schema.
  if (par.contains("output_limit"))
    throw std::runtime_error("ParametricWaveNet: config.parametric.output_limit (schema 5) is not supported "
                             "by this build. Re-export the model with the limiter off.");
  // Bounds are schema 4. A lower schema number must never carry them: an older build would ignore
  // them and play the model wrong without an error.
  if (schema < kParametricSchemaBounds)
    for (const char* key : {"film_bound", "activation_bound"})
      if (par.contains(key))
        throw std::runtime_error(std::string("ParametricWaveNet: config.parametric.") + key
                                 + " needs schema_version 4 (model declares " + std::to_string(schema) + ").");

  // Absent head_mode == a pre-tagging model, which is residual by definition.
  const std::string head_mode = par.value("head_mode", std::string("residual"));
  if (head_mode != "skip")
  {
    std::ostringstream ss;
    ss << "ParametricWaveNet: this model uses the legacy \"" << head_mode
       << "\" head and is no longer supported. Parametric models are skip-only; the "
          "residual head was removed. Its weights would produce garbage under a skip head, "
          "so it is rejected rather than played. Please retrain/re-download the model.";
    throw std::runtime_error(ss.str());
  }

  // [Fork] Knob encoder: present iff schema 3, and "type" (when declared) must agree.
  const std::string type = par.value("type", std::string());
  if (schema == kParametricSchemaCondEncoder)
  {
    if (!type.empty() && type != "film+cond")
      throw std::runtime_error("ParametricWaveNet: schema_version 3 model declares type \"" + type
                               + "\"; only \"film+cond\" is supported.");
    return parse_cond_encoder(par);
  }
  // [Fork, schema 4] Bounds, with the knob encoder optional. The declared type must agree with what
  // is present, and the limiter must not be mixed in.
  if (schema == kParametricSchemaBounds)
  {
    if (!type.empty() && type.find("+bound") == std::string::npos)
      throw std::runtime_error("ParametricWaveNet: schema_version 4 model declares type \"" + type
                               + "\" without \"+bound\".");
    if (type.find("+limit") != std::string::npos || type.find("+lora") != std::string::npos)
      throw std::runtime_error("ParametricWaveNet: schema_version 4 model declares type \"" + type
                               + "\"; the limiter and LoRA are not supported by this build.");
    const bool has_cond_type = type.find("+cond") != std::string::npos;
    if (has_cond_type != par.contains("cond_encoder"))
      throw std::runtime_error("ParametricWaveNet: schema_version 4 cond_encoder block and declared type \""
                               + type + "\" disagree; refusing a self-contradictory file.");
    return par.contains("cond_encoder") ? parse_cond_encoder(par) : 0;
  }
  if (par.contains("cond_encoder") || type.find("cond") != std::string::npos)
    throw std::runtime_error("ParametricWaveNet: model carries a cond_encoder but declares schema_version "
                             + std::to_string(schema) + " (needs 3); refusing a self-contradictory file.");
  return 0;
}
// [Fork] END: parametric schema guard

// [Fork, schema 4] Soft bounds read from config["parametric"]. Absent = 0 = off, which is what every
// earlier schema means. Values must be finite numbers; a malformed bound would silently change audio.
ParametricBounds parse_parametric_bounds(const nlohmann::json& par)
{
  auto number = [](const nlohmann::json& j, const char* what) -> float {
    if (!j.is_number())
      throw std::runtime_error(std::string("ParametricWaveNet: ") + what + " must be a number");
    const double v = j.get<double>();
    if (!std::isfinite(v))
      throw std::runtime_error(std::string("ParametricWaveNet: ") + what + " must be finite");
    return static_cast<float>(v);
  };
  ParametricBounds out;
  if (par.contains("film_bound"))
  {
    const auto& fb = par.at("film_bound");
    if (!fb.is_object())
      throw std::runtime_error("ParametricWaveNet: film_bound must be an object {\"gamma\", \"beta\"}");
    if (fb.contains("gamma"))
      out.gamma = number(fb.at("gamma"), "film_bound.gamma");
    if (fb.contains("beta"))
      out.beta = number(fb.at("beta"), "film_bound.beta");
  }
  if (par.contains("activation_bound"))
  {
    out.activation = number(par.at("activation_bound"), "activation_bound");
    if (out.activation < 0.0f)
      throw std::runtime_error("ParametricWaveNet: activation_bound must be >= 0 (0 = off)");
  }
  return out;
}

// [Fork] BEGIN: generic construction factored out of create_parametric_config so
// tests can build the reference (non-fast-path) model directly, independent of whether
// NAM_ENABLE_A2_FAST is defined -- mirrors how the non-parametric a2_fast tests call
// wavenet::parse_config_json() directly to get a reference WaveNet.
std::unique_ptr<ModelConfig> create_parametric_config_generic(const nlohmann::json& config, const double sampleRate)
{
  // --- Channel count ---
  // config["layers"] is an INTEGER (channel count), NOT a layer-array list. The training code named
  // this field "layers" (matching the WaveNet convention for the layer array list) but in
  // ParametricWaveNet it means channel width. Layer depth is always kNumLayers = 23, independent of
  // channel count. 3 and 8 take the fast path above; any other positive width falls through to the
  // generic Eigen-based construction below.
  if (!config.contains("layers") || !config["layers"].is_number_integer())
    throw std::runtime_error("ParametricWaveNet: config['layers'] must be an integer (channel count)");
  const int channels = config["layers"].get<int>();
  // [Fork] BEGIN: widened from "must be 3 or 8" to "must be positive" -- the
  // construction below never depended on a specific width, only the fast path above does.
  if (channels <= 0)
  {
    std::ostringstream ss;
    ss << "ParametricWaveNet: 'layers' (channel count) must be positive, got " << channels;
    throw std::runtime_error(ss.str());
  }
  // [Fork] END

  // --- Head scale ---
  if (!config.contains("head_scale"))
    throw std::runtime_error("ParametricWaveNet: missing 'head_scale'");
  const float head_scale = config["head_scale"].get<float>();

  // --- Parametric conditioning block ---
  if (!config.contains("parametric"))
    throw std::runtime_error("ParametricWaveNet: missing 'parametric' block");
  const auto& param_block = config["parametric"];

  // [Fork] Reject legacy/residual/untagged models and unknown schemas up front.
  // Returns the knob encoder width (schema 3), 0 otherwise.
  const int cond_hidden = require_supported_parametric_model(config);
  const ParametricBounds bounds = parse_parametric_bounds(param_block); // [Fork, schema 4]

  if (!param_block.contains("condition_size"))
    throw std::runtime_error("ParametricWaveNet: parametric block missing 'condition_size'");
  const int num_params = param_block["condition_size"].get<int>();
  if (num_params <= 0 || num_params > ParametricWaveNet::kMaxParams)
  {
    std::ostringstream ss;
    ss << "ParametricWaveNet: condition_size " << num_params
       << " out of range [1, " << ParametricWaveNet::kMaxParams << "]";
    throw std::runtime_error(ss.str());
  }


  std::vector<ParametricParam> param_defs;
  if (param_block.contains("parameters"))
  {
    // Guard the shape: iterating a JSON object (or an array of non-objects) yields VALUES, so
    // p.value("name", ...) below would throw a raw json type_error and crash the host on load.
    // Fail loudly with the same contract as the rest of this loader instead.
    const auto& params_json = param_block["parameters"];
    if (!params_json.is_array())
      throw std::runtime_error("ParametricWaveNet: 'parameters' must be a JSON array of objects");
    for (const auto& p : params_json)
    {
      if (!p.is_object())
        throw std::runtime_error("ParametricWaveNet: each 'parameters' entry must be a JSON object");
      ParametricParam pd;
      pd.name = p.value("name", "");
      pd.min_val = p.value("min", p.value("minimum", 0.0f));
      pd.max_val = p.value("max", p.value("maximum", 1.0f));
      pd.default_val = p.value("default", 0.5f);
      pd.steps = p.value("steps", 0);
      param_defs.push_back(std::move(pd));
    }
  }

  // --- Build A2-topology LayerArrayParams ---
  //
  // This produces the same 23-layer shape as a standard A2 model, except:
  //   condition_size      = 1           (audio; sizes input_mixin weight as [C, 1])
  //   film_condition_size = num_params  (knobs; sizes FiLM net weight as [2C, num_params])
  //   activation_pre_film = active      (FiLM applied after conv+mixin sum, before leaky_relu)
  //
  // All topology constants (kernel sizes, dilations, head kernel size, leaky slope) come from
  // a2_fast.h to ensure exact agreement with training and the standard A2 fast path.
  activations::ActivationConfig leaky;
  leaky.type = activations::ActivationType::LeakyReLU;
  leaky.negative_slope = a2_fast::kLeakySlope; // 0.01 — must match training

  std::vector<int> kernel_sizes(a2_fast::kKernelSizes.begin(), a2_fast::kKernelSizes.end());
  std::vector<int> dilations(a2_fast::kDilations.begin(), a2_fast::kDilations.end());
  std::vector<activations::ActivationConfig> activation_configs(a2_fast::kNumLayers, leaky);
  std::vector<GatingMode> gating_modes(a2_fast::kNumLayers, GatingMode::NONE);
  std::vector<activations::ActivationConfig> secondary_activations(a2_fast::kNumLayers,
                                                                    activations::ActivationConfig{});

  const Layer1x1Params layer1x1{true, 1};          // active, groups=1 (residual path)
  const Head1x1Params  head1x1{false, channels, 1}; // inactive (no per-layer head1x1 in A2)
  const _FiLMParams off{false, false};
  // This is the only active FiLM: applied to _z (conv+mixin sum) before leaky_relu, conditioned
  // on *film_condition (the knob values), not on condition (the audio). shift=true means the net
  // outputs both scale and shift (weight shape: [2*channels, num_params]).
  const _FiLMParams activation_pre_film{true, true, 1};

  LayerArrayParams lap(
    /*input_size=*/       1,
    /*condition_size=*/   1,                      // audio → input_mixin
    /*head_size=*/        1,                      // mono output
    /*head_dilation=*/    1,                      // A2 topology is fixed; no head dilation
    /*head_kernel_size=*/ a2_fast::kHeadKernelSize,
    /*channels=*/         channels,
    /*bottleneck=*/       channels,               // no bottleneck reduction in A2
    std::move(kernel_sizes),
    std::move(dilations),
    std::move(activation_configs),
    std::move(gating_modes),
    /*head_bias=*/        true,
    /*groups_input=*/     1,
    /*groups_input_mixin=*/ 1,
    layer1x1,
    head1x1,
    std::move(secondary_activations),
    off,                   // conv_pre_film
    off,                   // conv_post_film
    off,                   // input_mixin_pre_film
    off,                   // input_mixin_post_film
    activation_pre_film,   // THE FiLM: after conv+mixin, before activation; conditioned on knobs
    off,                   // activation_post_film
    off,                   // layer1x1_post_film
    off,                   // head1x1_post_film
    /*film_condition_size=*/ num_params + cond_hidden); // knob count (+ encoder width); FiLM condition_dim
    // Head input: the SUM of every layer's post-activation (standard WaveNet skip
    // connections). Skip-only -- LayerArray no longer carries a head-mode switch.

  auto pc = std::make_unique<ParametricWaveNetConfig>();
  pc->in_channels = 1;
  pc->layer_array_params.push_back(std::move(lap));
  pc->head_scale = head_scale;
  pc->num_params = num_params;
  pc->param_defs = std::move(param_defs);
  pc->cond_hidden = cond_hidden;
  pc->film_gamma_bound = bounds.gamma;
  pc->film_beta_bound = bounds.beta;
  pc->activation_bound = bounds.activation;
  return pc;
}
// [Fork] END: create_parametric_config_generic

// [Fork] BEGIN: create_parametric_config -- fast path, falling back to the generic
// construction above.
std::unique_ptr<ModelConfig> create_parametric_config(const nlohmann::json& config, const double sampleRate)
{
  // Fast path: ParametricA2FastModel replaces the generic Eigen WaveNet (~17x faster on
  // Apple Silicon). The hand-optimized fast-path kernels only cover a curated set of
  // channel widths (3, 4, 8); is_parametric_a2_shape() returns false for any other
  // channel count, and the generic path below handles it instead (slower, but
  // topology-agnostic -- nothing in it depends on a specific width).
#if defined(NAM_ENABLE_A2_FAST)
  {
    // [Fork] Skip-only: ParametricA2FastModel always accumulates _head_sum, so there
    // is nothing to dispatch on beyond the channel width.
    int fast_channels = 0, fast_num_params = 0;
    // [Fork, schema 4] The fast kernels implement no soft bounds, so a bounded model must take the
    // generic path. Playing it on the fast path would silently drop the bounds.
    // [Fork] The fast path applies the gamma/beta bounds when FiLM is rebuilt (control rate) and the
    // activation bound in the NEON tile epilogue (a2_tiled.h). A bounded model it cannot honour takes the
    // generic path, so a bound is never silently dropped.
    if (a2_fast::is_parametric_a2_shape(config, &fast_channels, &fast_num_params))
    {
      const ParametricBounds bounds = config.contains("parametric") ? parse_parametric_bounds(config["parametric"])
                                                                    : ParametricBounds{};
      if (!bounds.any() || a2_fast::parametric_bounds_supported(fast_channels, bounds.activation))
        return a2_fast::create_parametric_a2_fast_config(config, sampleRate);
    }
  }
#endif
  return create_parametric_config_generic(config, sampleRate);
}
// [Fork] END: create_parametric_config

// Auto-registration ===========================================================

namespace
{
// Registers "ParametricWaveNet" in ConfigParserRegistry at program startup.
// SlimmableContainer calls get_dsp(submodel_json) for each submodel in a .param_best.nam file;
// get_dsp dispatches to this factory when the submodel's architecture == "ParametricWaveNet".
static ConfigParserHelper _register_ParametricWaveNet("ParametricWaveNet", create_parametric_config);
} // namespace

} // namespace wavenet
} // namespace nam
