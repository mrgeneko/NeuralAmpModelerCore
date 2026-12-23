// [Fork] Parametric public API, textually included by model.cpp after is_a2_shape().
// [Fork] Public API for parametric fast path — called only from parametric_wavenet.cpp.
// ParametricWaveNet detector: config["layers"] is an integer (channel count), not an array.
// All ParametricWaveNet models currently use the A2 topology, so the only check beyond
// "channels in the supported fast-path set" is that a valid parametric block is present.
using wavenet::CondEncoder;
using wavenet::ParametricParam;
using wavenet::ParametricWaveNet;
using wavenet::require_supported_parametric_model;

bool is_parametric_a2_shape(const nlohmann::json& config, int* channels, int* num_params)
{
  auto layers_it = config.find("layers");
  if (layers_it == config.end() || !layers_it->is_number_integer())
    return false;
  const int ch = layers_it->get<int>();
  // [Fork] widened from "3 or 8" to also allow 4, 5, 6, 7; then 9
  if (ch != 3 && ch != 4 && ch != 5 && ch != 6 && ch != 7 && ch != 8 && ch != 9
  #if defined(NAM_A2_TILED)
      // [Fork] the frame-major tiled engine takes any width; these are the ones trained or planned
      && !(ch >= 10 && ch <= 16)
  #endif
  )
    return false;

  auto param_it = config.find("parametric");
  if (param_it == config.end() || !param_it->is_object())
    return false;
  const int np = param_it->value("condition_size", 0);
  if (np <= 0 || np > ParametricWaveNet::kMaxParams)
    return false;

  // [Fork] Repurposes the "type" field Python already writes into config["parametric"]
  // (param_train.py's export_nam): "film" (or absent, for every export before this field
  // existed) is the plain-FiLM shape. Anything else -- including the withdrawn "film+lora"
  // -- falls through to the generic path, which then refuses schema_version 2 outright via
  // require_supported_parametric_model(). Fails safe: an absent key defaults to "film", so
  // no pre-existing export is affected.
  // [Fork] "film+cond" (schema 3, knob encoder) is fast-path eligible too: the encoder only
  // widens the FiLM input, which _recompute_film() handles at control rate. Whether the
  // encoder block is actually valid is decided by require_supported_parametric_model().
  const std::string type = param_it->value("type", std::string("film"));
  if (type != "film" && type != "film+cond")
    return false;

  if (channels)
    *channels = ch;
  if (num_params)
    *num_params = np;
  return true;
}

std::unique_ptr<ModelConfig> create_parametric_a2_fast_config(const nlohmann::json& config,
                                                               double sampleRate)
{
  (void)sampleRate;
  int ch = 0, np = 0;
  if (!is_parametric_a2_shape(config, &ch, &np))
    throw std::runtime_error("create_parametric_a2_fast_config: config does not match parametric A2 shape");

  // Validate required fields (match the slow path's error contract).
  if (!config.contains("head_scale"))
    throw std::runtime_error("ParametricWaveNet: missing 'head_scale'");
  if (!config.contains("parametric"))
    throw std::runtime_error("ParametricWaveNet: missing 'parametric' block");

  const auto& param_block = config["parametric"];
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
      pd.name        = p.value("name", "");
      pd.min_val     = p.value("min", p.value("minimum", 0.0f));
      pd.max_val     = p.value("max", p.value("maximum", 1.0f));
      pd.default_val = p.value("default", 0.5f);
      pd.steps       = p.value("steps", 0);
      param_defs.push_back(std::move(pd));
    }
  }

  // [Fork] Reject legacy/residual/untagged models and unknown schemas (shared guard,
  // also used by the generic path). Skip-only: there is no head to select.
  const int cond_hidden = require_supported_parametric_model(config);

  auto out = std::make_unique<ParametricA2FastConfig>();
  out->channels   = ch;
  out->num_params = np;
  out->cond_hidden = cond_hidden;
  out->param_defs = std::move(param_defs);
  return out;
}

