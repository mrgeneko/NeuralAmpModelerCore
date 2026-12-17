#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <sstream>

#include "container.h"
#include "get_dsp.h"
#include "model_config.h"

namespace nam
{
namespace container
{

// =============================================================================
// ContainerModel
// =============================================================================

ContainerModel::ContainerModel(std::vector<Submodel> submodels, const double expected_sample_rate)
: DSP(1, 1, expected_sample_rate)
, _submodels(std::move(submodels))
{
  if (_submodels.empty())
    throw std::runtime_error("ContainerModel: no submodels provided");

  // Validate ordering and that final max_value covers 1.0
  for (size_t i = 1; i < _submodels.size(); ++i)
  {
    if (_submodels[i].max_value <= _submodels[i - 1].max_value)
      throw std::runtime_error("ContainerModel: submodels must be sorted by ascending max_value");
  }
  if (_submodels.back().max_value < 1.0)
    throw std::runtime_error("ContainerModel: last submodel max_value must be >= 1.0");

  // Validate all submodels have the same expected sample rate
  for (const auto& sm : _submodels)
  {
    double sr = sm.model->GetExpectedSampleRate();
    if (sr != expected_sample_rate && sr != NAM_UNKNOWN_EXPECTED_SAMPLE_RATE
        && expected_sample_rate != NAM_UNKNOWN_EXPECTED_SAMPLE_RATE)
    {
      std::stringstream ss;
      ss << "ContainerModel: submodel sample rate mismatch (expected " << expected_sample_rate << ", got " << sr << ")";
      throw std::runtime_error(ss.str());
    }
  }

  // Default to full size (last submodel)
  _active_index = _submodels.size() - 1;
}

void ContainerModel::process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames)
{
  const size_t active_index = _active_index.load(std::memory_order_acquire);
  _submodels[active_index].model->process(input, output, num_frames);
}

void ContainerModel::prewarm()
{
  const size_t active_index = _active_index.load(std::memory_order_acquire);
  _submodels[active_index].model->prewarm();
}

void ContainerModel::prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput)
{
  const size_t active_index = _active_index.load(std::memory_order_acquire);
  _submodels[active_index].model->prewarm(constantInput, constantOutput);
}

void ContainerModel::SetPrewarmOnReset(const bool prewarmOnReset)
{
  DSP::SetPrewarmOnReset(prewarmOnReset);
  for (auto& submodel : _submodels)
    submodel.model->SetPrewarmOnReset(prewarmOnReset);
}

void ContainerModel::Reset(const double sampleRate, const int maxBufferSize)
{
  std::lock_guard<std::mutex> lock(_slim_set_mutex);

  // Update this container's reset state without dispatching through DSP::Reset(),
  // which would prewarm the active child before the child receives these settings.
  mExternalSampleRate = sampleRate;
  mHaveExternalSampleRate = true;
  SetMaxBufferSize(maxBufferSize);

  const size_t active_index = _active_index.load(std::memory_order_acquire);
  _submodels[active_index].model->Reset(sampleRate, maxBufferSize);
}

// Shared by SetSlimmableSize() and PrewarmForRatio() -- identical computation upstream
// independently added under a different name (_get_index_for_slimmable_size); consolidated
// to one helper rather than keeping a duplicate.
size_t ContainerModel::_index_for_ratio(const double val) const
{
  size_t active_index = _submodels.size() - 1;
  for (size_t i = 0; i < _submodels.size(); ++i)
  {
    if (val < _submodels[i].max_value)
    {
      active_index = i;
      break;
    }
  }
  return active_index;
}

void ContainerModel::SetSlimmableSize(const double val)
{
  const size_t active_index = _index_for_ratio(val);

  // Fast path: no change to active model.
  if (active_index == _active_index.load(std::memory_order_acquire))
  {
    return;
  }

  // Plugin host can deliver param changes from both UI/controller and processor paths.
  // Serialize reset so only one thread can perform model activation at a time.
  std::lock_guard<std::mutex> lock(_slim_set_mutex);
  if (active_index == _active_index.load(std::memory_order_acquire))
  {
    return;
  }

  // [Fork] BEGIN: PrewarmForRatio() staging
  // If a background PrewarmForRatio(val) call already Reset()+prewarmed this exact
  // submodel, skip the redundant (and potentially real-time-deadline-busting) Reset()
  // here -- this call then reduces to a cheap atomic index flip. Otherwise fall back
  // to the original synchronous behavior (safe, just not real-time-safe, matching this
  // method's documented contract).
  if (_prewarmed_index.load(std::memory_order_acquire) != (int)active_index)
  {
    const double sr = mHaveExternalSampleRate ? mExternalSampleRate : mExpectedSampleRate;
    _submodels[active_index].model->Reset(sr, GetMaxBufferSize());
  }
  _prewarmed_index.store(-1, std::memory_order_relaxed);
  // [Fork] END

  // Finally set when we're ready:
  _active_index.store(active_index, std::memory_order_release);
}

// [Fork] BEGIN: PrewarmForRatio()
void ContainerModel::PrewarmForRatio(const double val)
{
  size_t target_index = _index_for_ratio(val);

  std::lock_guard<std::mutex> lock(_slim_set_mutex);
  if (target_index == _active_index.load(std::memory_order_acquire))
  {
    return; // already active; nothing to stage
  }

  const double sr = mHaveExternalSampleRate ? mExternalSampleRate : mExpectedSampleRate;
  _submodels[target_index].model->Reset(sr, GetMaxBufferSize());
  _prewarmed_index.store((int)target_index, std::memory_order_release);
}
// [Fork] END

std::vector<double> ContainerModel::GetSlimmableSizeBreakpoints() const
{
  std::vector<double> breakpoints;
  breakpoints.reserve(_submodels.size() - 1);

  for (size_t i = 0; i + 1 < _submodels.size(); ++i)
    breakpoints.push_back(_submodels[i].max_value);

  return breakpoints;
}

int ContainerModel::GetPrewarmSamples()
{
  const size_t active_index = _active_index.load(std::memory_order_acquire);

  return _submodels[active_index].model->GetPrewarmSamples();
}

// [Fork] BEGIN: GetAllowedSizes()
std::vector<int> ContainerModel::GetAllowedSizes() const
{
  std::vector<int> sizes;
  sizes.reserve(_submodels.size());
  for (const auto& sm : _submodels)
    sizes.push_back(sm.channels);
  return sizes;
}
// [Fork] END: GetAllowedSizes()

// [Fork] Knob API delegation -- parametric containers have uniform knob count across submodels.
void ContainerModel::SetKnobValues(const std::vector<float>& values)
{
  // Write to every submodel, not just the active one, so knob state is preserved
  // across SetSlimmableSize changes: the newly-active submodel is already primed.
  for (auto& sm : _submodels)
    sm.model->SetKnobValues(values);
}

int ContainerModel::GetNumParams() const
{
  return _submodels.empty() ? 0 : _submodels[0].model->GetNumParams();
}

std::vector<DSPParamDef> ContainerModel::GetParameterDefs() const
{
  return _submodels.empty() ? std::vector<DSPParamDef>{} : _submodels[0].model->GetParameterDefs();
}

// =============================================================================
// Config / factory
// =============================================================================

std::unique_ptr<DSP> ContainerConfig::create(std::vector<float> weights, double sampleRate)
{
  (void)weights; // Container has no top-level weights

  auto submodels_json = raw_config["submodels"];
  if (!submodels_json.is_array() || submodels_json.empty())
    throw std::runtime_error("SlimmableContainer: 'submodels' must be a non-empty array");

  std::vector<Submodel> submodels;
  submodels.reserve(submodels_json.size());

  for (const auto& entry : submodels_json)
  {
    double max_val = entry.at("max_value").get<double>();
    const auto& model_json = entry.at("model");

    // [Fork] BEGIN: representative channels extraction for GetAllowedSizes()
    // Extract a representative channel count for UI display (the model-size picker),
    // independent of the submodel's concrete DSP type. Two "layers" shapes exist:
    //  - ParametricWaveNet (spice-to-nam): "layers" is the channel count itself, a
    //    plain integer (e.g. 3 or 8); see spice-to-nam's README ".param.nam format".
    //  - Standard WaveNet: "layers" is an array of per-layer-group config objects,
    //    each with its own "channels" field; take the first group's, mirroring the
    //    Swift-side convention in NAMModelLibraryManager.inferChannelRange().
    // Falls back to 0 (unknown) if neither shape matches -- the UI degrades to a
    // generic label rather than failing.
    int channels = 0;
    if (model_json.contains("config") && model_json["config"].contains("layers"))
    {
      const auto& layers = model_json["config"]["layers"];
      if (layers.is_number_integer())
        channels = layers.get<int>();
      else if (layers.is_array() && !layers.empty() && layers[0].is_object()
               && layers[0].contains("channels") && layers[0]["channels"].is_number_integer())
        channels = layers[0]["channels"].get<int>();
    }
    // [Fork] END

    // Each submodel is a full NAM model spec (has architecture, config, weights, etc.)
    auto dsp = get_dsp(model_json);

    submodels.push_back({max_val, channels, std::move(dsp)}); // [Fork] added `channels`
  }

  return std::make_unique<ContainerModel>(std::move(submodels), sampleRate);
}

std::unique_ptr<ModelConfig> create_config(const nlohmann::json& config, double sampleRate)
{
  auto c = std::make_unique<ContainerConfig>();
  c->raw_config = config;
  c->sample_rate = sampleRate;
  return c;
}

// Auto-register
static ConfigParserHelper _register_SlimmableContainer("SlimmableContainer", create_config);

} // namespace container
} // namespace nam
