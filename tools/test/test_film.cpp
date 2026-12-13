// Tests for FiLM

#include <Eigen/Dense>
#include <cassert>
#include <cmath>
#include <vector>

#include "NAM/film.h"

namespace test_film
{
void test_set_max_buffer_size()
{
  const int condition_dim = 2;
  const int input_dim = 3;
  nam::FiLM film(condition_dim, input_dim, /*shift=*/true);

  const int maxBufferSize = 128;
  film.SetMaxBufferSize(maxBufferSize);

  const auto out = film.GetOutput();
  assert(out.rows() == input_dim);
  assert(out.cols() == maxBufferSize);
}

void test_process_bias_only()
{
  const int condition_dim = 2;
  const int input_dim = 3;
  nam::FiLM film(condition_dim, input_dim, /*shift=*/true);

  const int maxBufferSize = 64;
  film.SetMaxBufferSize(maxBufferSize);

  // Configure the internal Conv1x1 (condition_dim -> 2*input_dim) to have:
  // - all-zero weights
  // - fixed biases so that scale/shift are constants
  //
  // Layout for Conv1x1 weights when groups=1:
  // - matrix weights: (2*input_dim * condition_dim)
  // - bias: (2*input_dim)
  std::vector<float> weights;
  weights.resize((2 * input_dim) * condition_dim + (2 * input_dim), 0.0f);

  // biases: [scale(0..input_dim-1), shift(0..input_dim-1)]
  const float scale0 = 2.0f;
  const float scale1 = -1.0f;
  const float scale2 = 0.5f;
  const float shift0 = 10.0f;
  const float shift1 = -20.0f;
  const float shift2 = 3.0f;

  const int bias_offset = (2 * input_dim) * condition_dim;
  weights[bias_offset + 0] = scale0;
  weights[bias_offset + 1] = scale1;
  weights[bias_offset + 2] = scale2;
  weights[bias_offset + 3] = shift0;
  weights[bias_offset + 4] = shift1;
  weights[bias_offset + 5] = shift2;

  auto it = weights.begin();
  film.set_weights_(it);
  assert(it == weights.end());

  const int num_frames = 4;
  Eigen::MatrixXf input(input_dim, num_frames);
  // Make each channel distinct, and vary over frames.
  input << 1.0f, 2.0f, 3.0f, 4.0f, //
    -1.0f, -2.0f, -3.0f, -4.0f, //
    0.25f, 0.5f, 0.75f, 1.0f;

  Eigen::MatrixXf condition(condition_dim, num_frames);
  condition.setRandom(); // doesn't matter because weights are zero

  film.Process(input, condition, num_frames);
  const auto out = film.GetOutput().leftCols(num_frames);

  // Expected: output = input * scale + shift (elementwise)
  const float scales[3] = {scale0, scale1, scale2};
  const float shifts[3] = {shift0, shift1, shift2};
  for (int c = 0; c < input_dim; c++)
  {
    for (int t = 0; t < num_frames; t++)
    {
      const float expected = input(c, t) * scales[c] + shifts[c];
      assert(std::abs(out(c, t) - expected) < 1e-6f);
    }
  }
}

void test_process_scale_only()
{
  const int condition_dim = 2;
  const int input_dim = 3;
  nam::FiLM film(condition_dim, input_dim, /*shift=*/false);

  const int maxBufferSize = 64;
  film.SetMaxBufferSize(maxBufferSize);

  // Internal Conv1x1 is (condition_dim -> input_dim) in scale-only mode.
  // We'll use all-zero weights and biases that define the scale.
  std::vector<float> weights;
  weights.resize(input_dim * condition_dim + input_dim, 0.0f);

  const float scale0 = 2.0f;
  const float scale1 = -1.0f;
  const float scale2 = 0.5f;

  const int bias_offset = input_dim * condition_dim;
  weights[bias_offset + 0] = scale0;
  weights[bias_offset + 1] = scale1;
  weights[bias_offset + 2] = scale2;

  auto it = weights.begin();
  film.set_weights_(it);
  assert(it == weights.end());

  const int num_frames = 4;
  Eigen::MatrixXf input(input_dim, num_frames);
  input << 1.0f, 2.0f, 3.0f, 4.0f, //
    -1.0f, -2.0f, -3.0f, -4.0f, //
    0.25f, 0.5f, 0.75f, 1.0f;

  Eigen::MatrixXf condition(condition_dim, num_frames);
  condition.setRandom(); // doesn't matter because weights are zero

  film.Process(input, condition, num_frames);
  const auto out = film.GetOutput().leftCols(num_frames);

  const float scales[3] = {scale0, scale1, scale2};
  for (int c = 0; c < input_dim; c++)
  {
    for (int t = 0; t < num_frames; t++)
    {
      const float expected = input(c, t) * scales[c];
      assert(std::abs(out(c, t) - expected) < 1e-6f);
    }
  }
}

void test_process_inplace_with_shift()
{
  const int condition_dim = 2;
  const int input_dim = 3;
  nam::FiLM film(condition_dim, input_dim, /*shift=*/true);

  const int maxBufferSize = 64;
  film.SetMaxBufferSize(maxBufferSize);

  // Configure the internal Conv1x1 with zero weights and fixed biases
  std::vector<float> weights;
  weights.resize((2 * input_dim) * condition_dim + (2 * input_dim), 0.0f);

  const float scale0 = 2.0f;
  const float scale1 = -1.0f;
  const float scale2 = 0.5f;
  const float shift0 = 10.0f;
  const float shift1 = -20.0f;
  const float shift2 = 3.0f;

  const int bias_offset = (2 * input_dim) * condition_dim;
  weights[bias_offset + 0] = scale0;
  weights[bias_offset + 1] = scale1;
  weights[bias_offset + 2] = scale2;
  weights[bias_offset + 3] = shift0;
  weights[bias_offset + 4] = shift1;
  weights[bias_offset + 5] = shift2;

  auto it = weights.begin();
  film.set_weights_(it);
  assert(it == weights.end());

  const int num_frames = 4;
  Eigen::MatrixXf input(input_dim, num_frames);
  input << 1.0f, 2.0f, 3.0f, 4.0f, //
    -1.0f, -2.0f, -3.0f, -4.0f, //
    0.25f, 0.5f, 0.75f, 1.0f;

  // Keep a copy of the original input for comparison
  const Eigen::MatrixXf input_original = input;

  Eigen::MatrixXf condition(condition_dim, num_frames);
  condition.setRandom(); // doesn't matter because weights are zero

  // Test in-place processing
  film.Process_(input, condition, num_frames);

  // Verify that input was modified in-place
  // Expected: output = input * scale + shift (elementwise)
  const float scales[3] = {scale0, scale1, scale2};
  const float shifts[3] = {shift0, shift1, shift2};
  for (int c = 0; c < input_dim; c++)
  {
    for (int t = 0; t < num_frames; t++)
    {
      const float expected = input_original(c, t) * scales[c] + shifts[c];
      assert(std::abs(input(c, t) - expected) < 1e-6f);
    }
  }

  // Verify that Process_ produces the same result as Process
  Eigen::MatrixXf input_for_process = input_original;
  film.Process(input_for_process, condition, num_frames);
  const auto out = film.GetOutput().leftCols(num_frames);

  for (int c = 0; c < input_dim; c++)
  {
    for (int t = 0; t < num_frames; t++)
    {
      assert(std::abs(input(c, t) - out(c, t)) < 1e-6f);
    }
  }
}

void test_process_inplace_scale_only()
{
  const int condition_dim = 2;
  const int input_dim = 3;
  nam::FiLM film(condition_dim, input_dim, /*shift=*/false);

  const int maxBufferSize = 64;
  film.SetMaxBufferSize(maxBufferSize);

  // Internal Conv1x1 is (condition_dim -> input_dim) in scale-only mode.
  std::vector<float> weights;
  weights.resize(input_dim * condition_dim + input_dim, 0.0f);

  const float scale0 = 2.0f;
  const float scale1 = -1.0f;
  const float scale2 = 0.5f;

  const int bias_offset = input_dim * condition_dim;
  weights[bias_offset + 0] = scale0;
  weights[bias_offset + 1] = scale1;
  weights[bias_offset + 2] = scale2;

  auto it = weights.begin();
  film.set_weights_(it);
  assert(it == weights.end());

  const int num_frames = 4;
  Eigen::MatrixXf input(input_dim, num_frames);
  input << 1.0f, 2.0f, 3.0f, 4.0f, //
    -1.0f, -2.0f, -3.0f, -4.0f, //
    0.25f, 0.5f, 0.75f, 1.0f;

  // Keep a copy of the original input for comparison
  const Eigen::MatrixXf input_original = input;

  Eigen::MatrixXf condition(condition_dim, num_frames);
  condition.setRandom(); // doesn't matter because weights are zero

  // Test in-place processing
  film.Process_(input, condition, num_frames);

  // Verify that input was modified in-place
  const float scales[3] = {scale0, scale1, scale2};
  for (int c = 0; c < input_dim; c++)
  {
    for (int t = 0; t < num_frames; t++)
    {
      const float expected = input_original(c, t) * scales[c];
      assert(std::abs(input(c, t) - expected) < 1e-6f);
    }
  }

  // Verify that Process_ produces the same result as Process
  Eigen::MatrixXf input_for_process = input_original;
  film.Process(input_for_process, condition, num_frames);
  const auto out = film.GetOutput().leftCols(num_frames);

  for (int c = 0; c < input_dim; c++)
  {
    for (int t = 0; t < num_frames; t++)
    {
      assert(std::abs(input(c, t) - out(c, t)) < 1e-6f);
    }
  }
}

void test_process_inplace_partial_frames()
{
  // Test that only the first num_frames columns are modified when input has more columns
  const int condition_dim = 2;
  const int input_dim = 3;
  nam::FiLM film(condition_dim, input_dim, /*shift=*/true);

  const int maxBufferSize = 64;
  film.SetMaxBufferSize(maxBufferSize);

  // Configure the internal Conv1x1 with zero weights and fixed biases
  std::vector<float> weights;
  weights.resize((2 * input_dim) * condition_dim + (2 * input_dim), 0.0f);

  const float scale0 = 2.0f;
  const float scale1 = -1.0f;
  const float scale2 = 0.5f;
  const float shift0 = 10.0f;
  const float shift1 = -20.0f;
  const float shift2 = 3.0f;

  const int bias_offset = (2 * input_dim) * condition_dim;
  weights[bias_offset + 0] = scale0;
  weights[bias_offset + 1] = scale1;
  weights[bias_offset + 2] = scale2;
  weights[bias_offset + 3] = shift0;
  weights[bias_offset + 4] = shift1;
  weights[bias_offset + 5] = shift2;

  auto it = weights.begin();
  film.set_weights_(it);
  assert(it == weights.end());

  // Create input with more columns than num_frames
  const int total_cols = 8;
  const int num_frames = 4;
  Eigen::MatrixXf input(input_dim, total_cols);
  input << 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, //
    -1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f, -7.0f, -8.0f, //
    0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 1.75f, 2.0f;

  // Keep a copy of the original input
  const Eigen::MatrixXf input_original = input;

  Eigen::MatrixXf condition(condition_dim, num_frames);
  condition.setRandom();

  // Test in-place processing with only num_frames frames
  film.Process_(input, condition, num_frames);

  // Verify that only the first num_frames columns were modified
  const float scales[3] = {scale0, scale1, scale2};
  const float shifts[3] = {shift0, shift1, shift2};
  for (int c = 0; c < input_dim; c++)
  {
    // First num_frames should be modified
    for (int t = 0; t < num_frames; t++)
    {
      const float expected = input_original(c, t) * scales[c] + shifts[c];
      assert(std::abs(input(c, t) - expected) < 1e-6f);
    }
    // Remaining columns should be unchanged
    for (int t = num_frames; t < total_cols; t++)
    {
      assert(std::abs(input(c, t) - input_original(c, t)) < 1e-6f);
    }
  }
}

void test_process_with_groups()
{
  // Test FiLM with groups parameter
  // Using groups=2, condition_dim=4, input_dim=4
  // Internal Conv1x1: condition_dim=4 -> 2*input_dim=8 (with shift)
  // With groups=2:
  // - Group 0: processes condition[0:1] -> output[0:3] (out_per_group = 8/2 = 4)
  // - Group 1: processes condition[2:3] -> output[4:7]
  // Output layout: [scale[0:3], shift[0:3]]
  // So Group 0 produces: scale[0:1] and shift[0:1] (first 2 of each)
  //    Group 1 produces: scale[2:3] and shift[2:3] (last 2 of each)
  const int condition_dim = 4;
  const int input_dim = 4;
  const int groups = 2;
  const bool shift = true;
  nam::FiLM film(condition_dim, input_dim, shift, groups);

  const int maxBufferSize = 64;
  film.SetMaxBufferSize(maxBufferSize);

  // Weight layout for grouped Conv1x1:
  // For groups=2, out_channels=8, in_channels=4:
  // - out_per_group = 4, in_per_group = 2
  // - Group 0: weight[0:3, 0:1] = 4*2 = 8 weights
  // - Group 1: weight[4:7, 2:3] = 4*2 = 8 weights
  // - Bias: 8 values
  // Weight vector layout: [group0 weights (row-major), group1 weights (row-major), biases]
  std::vector<float> weights;
  weights.resize(8 * 2 + 8, 0.0f); // 2 groups * 8 weights + 8 biases

  // Set biases to create distinct scale/shift values
  // Output indices: [0:3] = scale[0:3], [4:7] = shift[0:3]
  const int bias_offset = 8 * 2;
  weights[bias_offset + 0] = 2.0f; // scale[0] (from group 0)
  weights[bias_offset + 1] = -1.0f; // scale[1] (from group 0)
  weights[bias_offset + 2] = 0.5f; // scale[2] (from group 1)
  weights[bias_offset + 3] = 3.0f; // scale[3] (from group 1)
  weights[bias_offset + 4] = 10.0f; // shift[0] (from group 0)
  weights[bias_offset + 5] = -20.0f; // shift[1] (from group 0)
  weights[bias_offset + 6] = 5.0f; // shift[2] (from group 1)
  weights[bias_offset + 7] = -15.0f; // shift[3] (from group 1)

  auto it = weights.begin();
  film.set_weights_(it);
  assert(it == weights.end());

  const int num_frames = 3;
  Eigen::MatrixXf input(input_dim, num_frames);
  // Make each channel distinct
  input << 1.0f, 2.0f, 3.0f, //
    2.0f, 4.0f, 6.0f, //
    3.0f, 6.0f, 9.0f, //
    4.0f, 8.0f, 12.0f;

  Eigen::MatrixXf condition(condition_dim, num_frames);
  condition.setRandom(); // doesn't matter because weights are zero

  film.Process(input, condition, num_frames);
  const auto out = film.GetOutput().leftCols(num_frames);

  // Expected: output = input * scale + shift (elementwise)
  const float scales[4] = {2.0f, -1.0f, 0.5f, 3.0f};
  const float shifts[4] = {10.0f, -20.0f, 5.0f, -15.0f};
  for (int c = 0; c < input_dim; c++)
  {
    for (int t = 0; t < num_frames; t++)
    {
      const float expected = input(c, t) * scales[c] + shifts[c];
      assert(std::abs(out(c, t) - expected) < 1e-6f);
    }
  }
}

void test_process_with_groups_scale_only()
{
  // Test FiLM with groups parameter in scale-only mode
  const int condition_dim = 4;
  const int input_dim = 4;
  const int groups = 2;
  const bool shift = false;
  nam::FiLM film(condition_dim, input_dim, shift, groups);

  const int maxBufferSize = 64;
  film.SetMaxBufferSize(maxBufferSize);

  // Internal Conv1x1: condition_dim=4 -> input_dim=4 (scale-only)
  // With groups=2:
  // - Group 0: condition[0:1] -> scale[0:1]
  // - Group 1: condition[2:3] -> scale[2:3]
  // Each group processes 2 input channels -> 2 output channels
  // Weight layout: [group0 weights (2x2), group1 weights (2x2), biases (4)]

  std::vector<float> weights;
  weights.resize((2 * 2) * 2 + 4, 0.0f); // 2 groups * (2 outputs * 2 inputs) + 4 biases

  // Set biases to create distinct scale values per group
  const int bias_offset = (2 * 2) * 2;
  weights[bias_offset + 0] = 2.0f; // scale[0]
  weights[bias_offset + 1] = -1.0f; // scale[1]
  weights[bias_offset + 2] = 0.5f; // scale[2]
  weights[bias_offset + 3] = 3.0f; // scale[3]

  auto it = weights.begin();
  film.set_weights_(it);
  assert(it == weights.end());

  const int num_frames = 2;
  Eigen::MatrixXf input(input_dim, num_frames);
  input << 1.0f, 2.0f, //
    2.0f, 4.0f, //
    3.0f, 6.0f, //
    4.0f, 8.0f;

  Eigen::MatrixXf condition(condition_dim, num_frames);
  condition.setRandom(); // doesn't matter because weights are zero

  film.Process(input, condition, num_frames);
  const auto out = film.GetOutput().leftCols(num_frames);

  // Expected: output = input * scale (elementwise)
  const float scales[4] = {2.0f, -1.0f, 0.5f, 3.0f};
  for (int c = 0; c < input_dim; c++)
  {
    for (int t = 0; t < num_frames; t++)
    {
      const float expected = input(c, t) * scales[c];
      assert(std::abs(out(c, t) - expected) < 1e-6f);
    }
  }
}

// [Fork] Bounded FiLM with a constant (knob-style) condition applies the gamma/beta bound to one
// cached column and broadcasts it. The result must equal the reference bound formula on every
// frame, and must follow changes of the condition, of the bounds, and an intervening block whose
// condition varies per frame (which overwrites the bounded buffer).
// [Fork] SetConditionIsConstant(true) skips the per-block constancy scan in release builds. Debug
// builds keep a guard that must reject a time-varying condition, and accept a constant one with
// output identical to the unflagged path. Release builds (NDEBUG) have no guard to test.
void test_constant_flag_guard()
{
#ifdef NDEBUG
  return; // the guard is compiled out in release builds
#else
  const int cond_dim = 3;
  const int D = 4;
  const int N = 16;
  std::vector<float> weights((2 * D) * cond_dim + 2 * D);
  for (size_t i = 0; i < weights.size(); i++)
    weights[i] = 0.4f * std::sin(0.7f * (float)i + 0.3f);
  Eigen::MatrixXf in(D, N);
  for (int c = 0; c < N; c++)
    for (int r = 0; r < D; r++)
      in(r, c) = 0.1f * (float)(r + 1) - 0.05f * (float)c;

  auto make = [&](bool flagged) {
    nam::FiLM f(cond_dim, D, /*shift=*/true);
    f.SetMaxBufferSize(N);
    auto it = weights.begin();
    f.set_weights_(it);
    f.SetConditionIsConstant(flagged);
    return f;
  };

  // A constant condition: flagged and unflagged paths must agree exactly.
  Eigen::MatrixXf constant(cond_dim, N);
  for (int c = 0; c < N; c++)
    for (int r = 0; r < cond_dim; r++)
      constant(r, c) = 0.2f * (float)(r + 1);
  nam::FiLM plain = make(false), flagged = make(true);
  plain.Process(in, constant, N);
  flagged.Process(in, constant, N);
  assert((plain.GetOutput().leftCols(N) - flagged.GetOutput().leftCols(N)).cwiseAbs().maxCoeff() == 0.0f);

  // A time-varying condition under the flag must throw, not produce audio silently.
  Eigen::MatrixXf varying = constant;
  varying(0, N - 1) += 0.5f;
  nam::FiLM bad = make(true);
  bool threw = false;
  try
  {
    bad.Process(in, varying, N);
  }
  catch (const std::logic_error&)
  {
    threw = true;
  }
  assert(threw && "a time-varying condition under SetConditionIsConstant(true) must be rejected");
#endif
}

void test_bounded_constant_condition_cache()
{
  const int cond_dim = 3;
  const int D = 4;
  const int N = 16;
  std::vector<float> weights((2 * D) * cond_dim + 2 * D);
  for (size_t i = 0; i < weights.size(); i++)
    weights[i] = 0.4f * std::sin(0.7f * (float)i + 0.3f);

  auto make = [&](float G, float B) {
    nam::FiLM f(cond_dim, D, /*shift=*/true);
    f.SetMaxBufferSize(N);
    auto it = weights.begin();
    f.set_weights_(it);
    f.SetBounds(G, B);
    return f;
  };
  auto run = [&](nam::FiLM& f, const Eigen::MatrixXf& in, const Eigen::MatrixXf& cond) {
    f.Process(in, cond, N);
    return Eigen::MatrixXf(f.GetOutput().leftCols(N));
  };

  Eigen::MatrixXf zeros = Eigen::MatrixXf::Zero(D, N), ones = Eigen::MatrixXf::Ones(D, N);
  Eigen::MatrixXf in(D, N);
  for (int c = 0; c < N; c++)
    for (int r = 0; r < D; r++)
      in(r, c) = 0.1f * (float)(r + 1) - 0.05f * (float)c;

  // Raw scale/shift for a condition, read from an UNBOUNDED film: out(in=0)=shift, out(in=1)-shift=scale.
  auto raw = [&](const Eigen::MatrixXf& cond) {
    nam::FiLM f = make(0.0f, 0.0f);
    Eigen::MatrixXf shift = run(f, zeros, cond);
    Eigen::MatrixXf scale = run(f, ones, cond) - shift;
    return std::make_pair(Eigen::VectorXf(scale.col(0)), Eigen::VectorXf(shift.col(0)));
  };
  auto expected = [&](const Eigen::MatrixXf& cond, float G, float B) {
    auto rs = raw(cond);
    Eigen::MatrixXf out(D, N);
    for (int r = 0; r < D; r++)
    {
      const float g = G > 0.0f ? 1.0f + G * std::tanh((rs.first(r) - 1.0f) / G) : rs.first(r);
      const float b = B > 0.0f ? B * std::tanh(rs.second(r) / B) : rs.second(r);
      for (int c = 0; c < N; c++)
        out(r, c) = in(r, c) * g + b;
    }
    return out;
  };
  auto constant_cond = [&](float a, float b, float c) {
    Eigen::MatrixXf m(cond_dim, N);
    for (int f = 0; f < N; f++)
      m.col(f) << a, b, c;
    return m;
  };
  auto close = [&](const Eigen::MatrixXf& a, const Eigen::MatrixXf& b) { return (a - b).cwiseAbs().maxCoeff() < 1e-5f; };

  nam::FiLM film = make(0.8f, 1.5f);
  const Eigen::MatrixXf c1 = constant_cond(0.2f, 0.9f, 0.5f);
  const Eigen::MatrixXf c2 = constant_cond(0.7f, 0.1f, 0.3f);
  assert(close(run(film, in, c1), expected(c1, 0.8f, 1.5f))); // first block: builds the cache
  assert(close(run(film, in, c1), expected(c1, 0.8f, 1.5f))); // second block: served from the cache
  assert(close(run(film, in, c2), expected(c2, 0.8f, 1.5f))); // condition changed

  Eigen::MatrixXf varying(cond_dim, N); // different condition on every frame
  for (int f = 0; f < N; f++)
    varying.col(f) << 0.05f * f, 1.0f - 0.04f * f, 0.5f;
  Eigen::MatrixXf got = run(film, in, varying);
  for (int f = 0; f < N; f++)
  {
    Eigen::MatrixXf one = constant_cond(varying(0, f), varying(1, f), varying(2, f));
    assert(std::abs(got(0, f) - expected(one, 0.8f, 1.5f)(0, f)) < 1e-5f);
    assert(std::abs(got(D - 1, f) - expected(one, 0.8f, 1.5f)(D - 1, f)) < 1e-5f);
  }
  assert(close(run(film, in, c2), expected(c2, 0.8f, 1.5f))); // cache rebuilt after the varying block

  film.SetBounds(0.3f, 0.4f); // bounds changed under an unchanged condition
  assert(close(run(film, in, c2), expected(c2, 0.3f, 0.4f)));
}
} // namespace test_film
