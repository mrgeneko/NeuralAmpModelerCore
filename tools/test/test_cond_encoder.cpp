// [Fork] Tests for the knob-conditioning encoder (parametric schema_version 3).
//
// Reference fixtures (tools/test/fixtures/cond_encoder_*.json) are small synthetic models
// exported by the PyTorch training code, with that model's own output on a synthetic signal;
// regenerate them with tools/gen_cond_encoder_fixtures.py. Covered here:
//   1. The generic path, the fast path and the default dispatch all reproduce the PyTorch
//      output (single model and both tiers of a SlimmableContainer), at several knob
//      settings, on ONE instance per path -- so a knob change must re-run the encoder.
//   2. Real-time safety: process() with knob moves (which re-run the encoder) allocates nothing.
//   3. Rejections: schema 2/4/5, a schema-3 file lacking or contradicting cond_encoder, a
//      schema-1 file carrying one, and a weight list of the wrong length.

#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "NAM/container.h"
#include "NAM/get_dsp.h"
#include "NAM/model_config.h"
#include "NAM/wavenet/a2_fast.h"
#include "NAM/wavenet/cond_encoder.h"
#include "NAM/wavenet/parametric_wavenet.h"
#include "allocation_tracking.h"

namespace test_cond_encoder
{

static const char* kSingleFixture = "tools/test/fixtures/cond_encoder_single.json";
static const char* kContainerFixture = "tools/test/fixtures/cond_encoder_container.json";

static nlohmann::json load_fixture(const char* path)
{
  std::ifstream f(path);
  if (!f.is_open())
    throw std::runtime_error(std::string("cannot open fixture ") + path + " (run from the repo root)");
  nlohmann::json j;
  f >> j;
  return j;
}

static void process_blocks(nam::DSP& dsp, const std::vector<NAM_SAMPLE>& in, std::vector<NAM_SAMPLE>& out, int block)
{
  out.assign(in.size(), 0.0);
  for (size_t pos = 0; pos < in.size(); pos += block)
  {
    const int n = static_cast<int>(std::min<size_t>(block, in.size() - pos));
    NAM_SAMPLE* ip = const_cast<NAM_SAMPLE*>(in.data() + pos);
    NAM_SAMPLE* op = out.data() + pos;
    dsp.process(&ip, &op, n);
  }
}

// Drive the player the way a host does, then compare the tail against the PyTorch reference.
//  * Knob smoothing: set the knobs, then run 1-frame buffers (the per-buffer smoothing
//    coefficient comes from maxBufferSize, not num_frames) until the smoother has settled.
//  * Reset() then prewarms with silence at those knobs, so the history matches PyTorch's
//    zero-padded lead-in once `lead_in` silent samples have passed.
//  * DC blocker: PyTorch has none; apply the player's blocker to the reference, seeded at the
//    silence steady state (`pre`).
// Returns the max abs error, normalised by the reference RMS.
static double compare_case(nam::DSP& dsp, const nlohmann::json& fx, const nlohmann::json& c, size_t sub, int block)
{
  const double sr = 48000.0;
  const std::vector<float> knobs = c["knobs"].get<std::vector<float>>();
  dsp.SetKnobValues(knobs);
  dsp.Reset(sr, 4096);
  {
    NAM_SAMPLE z = 0.0, o = 0.0;
    NAM_SAMPLE* zp = &z;
    NAM_SAMPLE* op = &o;
    for (int i = 0; i < 200; i++)
      dsp.process(&zp, &op, 1);
  }
  dsp.Reset(sr, block);

  const int lead_in = fx["lead_in"].get<int>();
  const std::vector<float> x = fx["input"].get<std::vector<float>>();
  std::vector<NAM_SAMPLE> in(static_cast<size_t>(lead_in) + x.size(), 0.0);
  for (size_t i = 0; i < x.size(); i++)
    in[lead_in + i] = x[i];
  std::vector<NAM_SAMPLE> out;
  process_blocks(dsp, in, out, block);

  const std::vector<float> ref = c["outputs"][sub].get<std::vector<float>>();
  constexpr float kPi = 3.14159265358979f;
  const float alpha = 1.0f - (2.0f * kPi * 20.0f / static_cast<float>(sr));
  double xp = c["pre"][sub].get<double>(), yp = 0.0, max_err = 0.0, ss = 0.0;
  for (size_t i = 0; i < ref.size(); i++)
  {
    const double y = ref[i] - xp + alpha * yp;
    xp = ref[i];
    yp = y;
    ss += y * y;
    max_err = std::max(max_err, std::abs(static_cast<double>(out[lead_in + i]) - y));
  }
  const double rms = std::sqrt(ss / static_cast<double>(ref.size()));
  return max_err / std::max(rms, 1e-9);
}

static constexpr double kTol = 1e-4; // relative to reference RMS; float32 summation-order noise is ~1e-6

static void check_all_cases(nam::DSP& dsp, const nlohmann::json& fx, size_t sub, const std::string& label)
{
  for (int block : {64, 37})
    for (const auto& c : fx["cases"])
    {
      const double err = compare_case(dsp, fx, c, sub, block);
      std::cout << "    " << label << " block=" << block << " knobs=" << c["knobs"].dump()
                << " max|err|/rms=" << err << std::endl;
      if (!(err < kTol))
      {
        std::cerr << "FAIL: " << label << " diverges from the PyTorch reference (" << err << ")" << std::endl;
        assert(false);
      }
    }
}

static std::unique_ptr<nam::DSP> build(std::unique_ptr<nam::ModelConfig> cfg, const nlohmann::json& model)
{
  return cfg->create(model["weights"].get<std::vector<float>>(), 48000.0);
}

void test_single_generic_matches_pytorch()
{
  const auto fx = load_fixture(kSingleFixture);
  const auto& model = fx["model"];
  auto dsp = build(nam::wavenet::create_parametric_config_generic(model["config"], 48000.0), model);
  assert(dynamic_cast<nam::wavenet::ParametricWaveNet*>(dsp.get()) != nullptr);
  check_all_cases(*dsp, fx, 0, "generic C=3");
}

#if defined(NAM_ENABLE_A2_FAST)
void test_single_fast_matches_pytorch()
{
  const auto fx = load_fixture(kSingleFixture);
  const auto& model = fx["model"];
  int ch = 0, np = 0;
  assert(nam::wavenet::a2_fast::is_parametric_a2_shape(model["config"], &ch, &np));
  assert(ch == 3 && np == 2);
  auto dsp = build(nam::wavenet::a2_fast::create_parametric_a2_fast_config(model["config"], 48000.0), model);
  assert(dynamic_cast<nam::wavenet::ParametricWaveNet*>(dsp.get()) == nullptr);
  check_all_cases(*dsp, fx, 0, "fast C=3");
}
#endif

void test_single_default_dispatch_matches_pytorch()
{
  const auto fx = load_fixture(kSingleFixture);
  auto dsp = nam::get_dsp(fx["model"]);
  assert(dsp->GetNumParams() == 2);
#if defined(NAM_ENABLE_A2_FAST)
  // A schema-3 model must take the fast path, not silently fall back to the generic one.
  assert(dynamic_cast<nam::wavenet::ParametricWaveNet*>(dsp.get()) == nullptr);
#else
  assert(dynamic_cast<nam::wavenet::ParametricWaveNet*>(dsp.get()) != nullptr);
#endif
  check_all_cases(*dsp, fx, 0, "get_dsp C=3");
}

void test_container_both_tiers_match_pytorch()
{
  const auto fx = load_fixture(kContainerFixture);
  auto dsp = nam::get_dsp(fx["model"]);
  auto* container = dynamic_cast<nam::container::ContainerModel*>(dsp.get());
  assert(container != nullptr);
  assert(dsp->GetNumParams() == 3);
  const auto& subs = fx["model"]["config"]["submodels"];
  for (size_t s = 0; s < subs.size(); s++)
  {
    // Each submodel covers values below its max_value; pick a value inside its range.
    const double hi = subs[s]["max_value"].get<double>();
    const double lo = s == 0 ? 0.0 : subs[s - 1]["max_value"].get<double>();
    container->SetSlimmableSize(s + 1 == subs.size() ? hi : 0.5 * (lo + hi));
    check_all_cases(*dsp, fx, s, "container tier " + std::to_string(s) + " C="
                                   + std::to_string(subs[s]["model"]["config"]["layers"].get<int>()));
  }
}

// Knob moves re-run the encoder inside process(); none of that may allocate.
static void check_realtime_safe(nam::DSP& dsp, const std::string& label)
{
  const int max_buffer = 128;
  dsp.Reset(48000.0, max_buffer);
  std::vector<NAM_SAMPLE> in(max_buffer, 0.1), out(max_buffer, 0.0);
  NAM_SAMPLE* ip = in.data();
  NAM_SAMPLE* op = out.data();
  const std::vector<float> a(dsp.GetNumParams(), 0.2f), b(dsp.GetNumParams(), 0.9f);
  dsp.process(&ip, &op, max_buffer);
  allocation_tracking::run_allocation_test_no_allocations(
    nullptr,
    [&]() {
      for (int i = 0; i < 16; i++)
      {
        dsp.SetKnobValues((i & 4) ? a : b);
        dsp.process(&ip, &op, (i & 1) ? max_buffer : 17);
      }
    },
    nullptr, label.c_str());
  for (NAM_SAMPLE v : out)
    assert(std::isfinite(v));
}

void test_process_realtime_safe()
{
  const auto fx = load_fixture(kSingleFixture);
  const auto& model = fx["model"];
  auto generic = build(nam::wavenet::create_parametric_config_generic(model["config"], 48000.0), model);
  check_realtime_safe(*generic, "generic ParametricWaveNet (cond encoder) process");
#if defined(NAM_ENABLE_A2_FAST)
  auto fast = build(nam::wavenet::a2_fast::create_parametric_a2_fast_config(model["config"], 48000.0), model);
  check_realtime_safe(*fast, "ParametricA2FastModel (cond encoder) process");
#endif
}

// The encoder itself, against a hand computation: cond = [knobs, tanh(W2 silu(W1 k + b1) + b2)].
void test_encoder_math()
{
  nam::wavenet::CondEncoder enc(2, 2);
  assert(enc.weight_count() == 2 * 2 + 2 + 2 * 2 + 2);
  std::vector<float> w = {0.5f, -1.0f, 2.0f, 0.25f, 0.1f, -0.2f, // W1, b1
                          1.0f, -0.5f, 0.3f, 0.7f, 0.05f, -0.1f, // W2, b2
                          42.0f};                                  // first float of the rest
  enc.take_weights_(w);
  assert(w.size() == 1 && w[0] == 42.0f);
  const float k[2] = {0.3f, 0.8f};
  float cond[4];
  enc.encode(k, cond);
  auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
  const double h0 = silu(0.5 * 0.3 - 1.0 * 0.8 + 0.1), h1 = silu(2.0 * 0.3 + 0.25 * 0.8 - 0.2);
  const double e0 = std::tanh(1.0 * h0 - 0.5 * h1 + 0.05), e1 = std::tanh(0.3 * h0 + 0.7 * h1 - 0.1);
  assert(cond[0] == 0.3f && cond[1] == 0.8f);
  assert(std::abs(cond[2] - e0) < 1e-6 && std::abs(cond[3] - e1) < 1e-6);
}

// --- Rejections ---------------------------------------------------------------------------

static nlohmann::json single_config()
{
  return load_fixture(kSingleFixture)["model"]["config"];
}

static bool rejects_with(const nlohmann::json& cfg, const char* needle)
{
  auto try_one = [&](auto&& fn) {
    try
    {
      fn();
    }
    catch (const std::runtime_error& e)
    {
      if (needle == nullptr || std::string(e.what()).find(needle) != std::string::npos)
        return true;
      std::cerr << "rejected, but with an unexpected message: " << e.what() << std::endl;
      return false;
    }
    return false;
  };
  // Both the default dispatch (fast path when compiled in) and the generic path must refuse.
  return try_one([&] { nam::wavenet::create_parametric_config(cfg, 48000.0); })
         && try_one([&] { nam::wavenet::create_parametric_config_generic(cfg, 48000.0); });
}

void test_rejects_schema_2_lora()
{
  auto cfg = single_config();
  auto& par = cfg["parametric"];
  par["schema_version"] = 2;
  par["type"] = "film+lora";
  par.erase("cond_encoder");
  par["lora"] = {{"rank", 2}};
  assert(rejects_with(cfg, "LoRA"));
  // A stray lora block under schema 3 is refused too.
  auto cfg3 = single_config();
  cfg3["parametric"]["lora"] = {{"rank", 2}};
  assert(rejects_with(cfg3, "LoRA"));
}

// True when BOTH dispatch paths build the model without throwing.
static bool accepts(const nlohmann::json& cfg)
{
  try
  {
    nam::wavenet::create_parametric_config(cfg, 48000.0);
    nam::wavenet::create_parametric_config_generic(cfg, 48000.0);
    return true;
  }
  catch (const std::runtime_error& e)
  {
    std::cerr << "unexpectedly rejected: " << e.what() << std::endl;
    return false;
  }
}

// [Fork, schema 4] Bounds are accepted at schema 4. Schema 5 (the output limiter) is newer than this build.
void test_accepts_schema_4_bounds()
{
  auto cfg = single_config();
  cfg["parametric"]["schema_version"] = 4;
  cfg["parametric"]["type"] = "film+cond+bound";
  cfg["parametric"]["film_bound"] = {{"gamma", 4.0}, {"beta", 20.0}};
  cfg["parametric"]["activation_bound"] = 16.0;
  assert(accepts(cfg));
}

void test_rejects_schema_5_and_misplaced_bounds()
{
  // Schema 5 (the output limiter) is newer than this build.
  {
    auto cfg = single_config();
    cfg["parametric"]["schema_version"] = 5;
    cfg["parametric"]["type"] = "film+cond+bound+limit";
    cfg["parametric"]["film_bound"] = {{"gamma", 2.0}, {"beta", 1.0}};
    cfg["parametric"]["output_limit"] = {{"knee", 0.9}, {"ceiling", 1.2}};
    assert(rejects_with(cfg, "newer than this build supports"));
  }
  // Bounds smuggled under a schema-3 number are refused: an older number must not carry them.
  auto cfg = single_config();
  cfg["parametric"]["film_bound"] = {{"gamma", 2.0}, {"beta", 1.0}};
  assert(rejects_with(cfg, "film_bound"));
  auto cfg_act = single_config();
  cfg_act["parametric"]["activation_bound"] = 16.0;
  assert(rejects_with(cfg_act, "activation_bound"));
  // The output limiter is refused even at schema 4.
  auto cfg2 = single_config();
  cfg2["parametric"]["schema_version"] = 4;
  cfg2["parametric"]["type"] = "film+cond+bound";
  cfg2["parametric"]["output_limit"] = {{"knee", 0.9}, {"ceiling", 1.2}};
  assert(rejects_with(cfg2, "output_limit"));
}

void test_rejects_schema_3_without_or_contradicting_cond_encoder()
{
  {
    auto cfg = single_config();
    cfg["parametric"].erase("cond_encoder");
    assert(rejects_with(cfg, "cond_encoder"));
  }
  {
    auto cfg = single_config();
    cfg["parametric"]["cond_encoder"] = "yes";
    assert(rejects_with(cfg, "cond_encoder"));
  }
  struct Bad
  {
    const char* key;
    nlohmann::json value;
  };
  const std::vector<Bad> bad = {
    {"hidden", 0},          {"hidden", -3},           {"hidden", 8.5},
    {"hidden", 100000},     {"depth", 3},             {"depth", 1},
    {"hidden_activation", "relu"}, {"output_activation", "sigmoid"}, {"output", "replace"},
    {"cond_size", 8},       {"cond_size", 11},
  };
  for (const auto& b : bad)
  {
    auto cfg = single_config();
    cfg["parametric"]["cond_encoder"][b.key] = b.value;
    if (!rejects_with(cfg, "cond_encoder"))
    {
      std::cerr << "FAIL: cond_encoder." << b.key << "=" << b.value.dump() << " was accepted" << std::endl;
      assert(false);
    }
  }
  for (const char* key : {"hidden", "depth", "hidden_activation", "output_activation", "output", "cond_size"})
  {
    auto cfg = single_config();
    cfg["parametric"]["cond_encoder"].erase(key);
    assert(rejects_with(cfg, "cond_encoder"));
  }
  // "type" must agree with the encoder.
  auto cfg = single_config();
  cfg["parametric"]["type"] = "film";
  assert(rejects_with(cfg, "film+cond"));
}

void test_rejects_schema_1_with_cond_encoder()
{
  auto cfg = single_config();
  cfg["parametric"]["schema_version"] = 1;
  assert(rejects_with(cfg, "cond_encoder"));
  auto cfg2 = single_config();
  cfg2["parametric"]["schema_version"] = 1;
  cfg2["parametric"].erase("cond_encoder"); // type still says "+cond"
  assert(rejects_with(cfg2, "cond_encoder"));
}

// The encoder's weights lead the flat list. A model whose weight count is off (e.g. a
// schema-1-sized list handed to a schema-3 config) must throw, never play.
void test_rejects_wrong_weight_count()
{
  const auto fx = load_fixture(kSingleFixture);
  const auto& model = fx["model"];
  const auto weights = model["weights"].get<std::vector<float>>();
  const int enc_floats = 8 * 2 + 8 + 8 * 8 + 8; // hidden 8, 2 knobs
  for (int delta : {-enc_floats, -1, 1})
  {
    std::vector<float> w = weights;
    if (delta < 0)
      w.resize(w.size() + delta);
    else
      w.push_back(0.0f);
    auto throws = [&](std::unique_ptr<nam::ModelConfig> cfg) {
      try
      {
        cfg->create(w, 48000.0);
      }
      catch (const std::runtime_error&)
      {
        return true;
      }
      return false;
    };
    assert(throws(nam::wavenet::create_parametric_config_generic(model["config"], 48000.0)));
    assert(throws(nam::wavenet::create_parametric_config(model["config"], 48000.0)));
  }
}

} // namespace test_cond_encoder
