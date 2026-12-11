#pragma once

// [Fork] Knob-conditioning encoder for ParametricWaveNet (parametric schema_version 3).
//
// A schema-3 model puts a small MLP in front of every FiLM layer:
//
//   cond = [knobs, tanh(W2 * silu(W1 * knobs + b1) + b2)]          (concat, not replace)
//
// so each layer's gamma/beta is no longer affine in knob position. Every FiLM layer then
// consumes the (num_params + hidden)-wide `cond` vector instead of the raw knobs; nothing
// else in the network changes. The raw knobs stay as the first num_params entries of cond.
//
// The encoder depends ONLY on the knob values, so it is evaluated at control rate: once
// when the (smoothed) knob vector changes, never per sample. Callers cache the result.
//
// WEIGHT LAYOUT (matches the training exporter): the encoder's weights are the FIRST
// floats of the model's flat weight list, ahead of rechannel.weight:
//   W1 (hidden x num_params, row-major)  b1 (hidden)
//   W2 (hidden x hidden,     row-major)  b2 (hidden)
//
// Header-only on purpose: hosts that list NAM sources explicitly need no build change.

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace nam
{
namespace wavenet
{

class CondEncoder
{
public:
  /// Depth of the encoder MLP (Linear layers). Only this shape is defined by schema 3.
  static constexpr int kDepth = 2;
  /// Sanity bound on the hidden width; real exports use tens, not thousands.
  static constexpr int kMaxHidden = 1024;

  CondEncoder() = default;

  /// \param num_params Raw knob count.
  /// \param hidden     Encoder width; 0 = no encoder (cond == knobs).
  CondEncoder(const int num_params, const int hidden)
  : _num_params(num_params)
  , _hidden(hidden)
  {
    if (num_params <= 0)
      throw std::runtime_error("CondEncoder: num_params must be positive");
    if (hidden < 0 || hidden > kMaxHidden)
      throw std::runtime_error("CondEncoder: hidden " + std::to_string(hidden) + " out of range [0, "
                               + std::to_string(kMaxHidden) + "]");
    const size_t H = static_cast<size_t>(hidden);
    _w1.assign(H * static_cast<size_t>(num_params), 0.0f);
    _b1.assign(H, 0.0f);
    _w2.assign(H * H, 0.0f);
    _b2.assign(H, 0.0f);
    _h.assign(H, 0.0f);
  }

  bool active() const { return _hidden > 0; }
  int num_params() const { return _num_params; }
  int hidden() const { return _hidden; }
  /// Width of the vector every FiLM layer consumes.
  int cond_size() const { return _num_params + _hidden; }

  /// Number of leading floats of the model's weight list that belong to the encoder.
  size_t weight_count() const { return _w1.size() + _b1.size() + _w2.size() + _b2.size(); }

  /// Consume weight_count() floats from [it, end). Throws if the stream is too short.
  void set_weights_(std::vector<float>::const_iterator& it, const std::vector<float>::const_iterator end)
  {
    if (static_cast<size_t>(end - it) < weight_count())
      throw std::runtime_error("CondEncoder: weight stream exhausted");
    for (auto* v : {&_w1, &_b1, &_w2, &_b2})
      for (float& x : *v)
        x = *it++;
  }

  /// Split the encoder's weights off the FRONT of a model's flat weight list (load time only).
  void take_weights_(std::vector<float>& weights)
  {
    std::vector<float>::const_iterator it = weights.cbegin();
    set_weights_(it, weights.cend());
    weights.erase(weights.begin(), weights.begin() + static_cast<std::ptrdiff_t>(weight_count()));
  }

  /// cond[0 .. num_params) = knobs; cond[num_params ..) = encoder features.
  /// Real-time safe: no allocation, no locks. `cond` must hold cond_size() floats.
  void encode(const float* knobs, float* cond)
  {
    const int P = _num_params, H = _hidden;
    for (int j = 0; j < P; j++)
      cond[j] = knobs[j];
    if (H == 0)
      return;
    for (int i = 0; i < H; i++)
    {
      const float* w = &_w1[static_cast<size_t>(i) * P];
      float a = _b1[i];
      for (int j = 0; j < P; j++)
        a += w[j] * knobs[j];
      _h[i] = a / (1.0f + std::exp(-a)); // SiLU
    }
    for (int i = 0; i < H; i++)
    {
      const float* w = &_w2[static_cast<size_t>(i) * H];
      float a = _b2[i];
      for (int j = 0; j < H; j++)
        a += w[j] * _h[j];
      cond[P + i] = std::tanh(a);
    }
  }

private:
  int _num_params = 0;
  int _hidden = 0;
  std::vector<float> _w1, _b1, _w2, _b2;
  std::vector<float> _h; // hidden activations scratch, sized at construction
};

} // namespace wavenet
} // namespace nam
