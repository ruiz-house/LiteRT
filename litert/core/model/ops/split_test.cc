// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "litert/core/model/ops/split.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model.h"
#include "litert/core/model/ops/test_util.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "tflite/schema/schema_generated.h"

namespace litert::internal {
namespace {

using ::testing::ElementsAre;

void SetSplitOptions(LiteRtOpT& op, int num_splits) {
  auto options = std::make_unique<tflite::SplitOptionsT>();
  options->num_splits = num_splits;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_SplitOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));
}

TEST(SplitOpTest, TwoSplits) {
  LiteRtOpT op;
  LiteRtTensorT axis_tensor;
  LiteRtTensorT input_tensor;
  op.Inputs() = {&axis_tensor, &input_tensor};

  std::vector<int32_t> axis_data = {0};
  SetWeightsFromUnownedBuffer(
      axis_tensor.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<uint8_t*>(axis_data.data()),
                                 axis_data.size() * sizeof(int32_t)));

  std::vector<Dims> input_shapes = {{}, {4, 2}};  // Axis scalar, Input
  std::vector<Dims> output_shapes(2);
  SetSplitOptions(op, 2);

  ASSERT_EQ(InferSplit(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  for (const auto& s : output_shapes) {
    EXPECT_THAT(s, ElementsAre(2, 2));
  }
}

TEST(SplitOpTest, TwoSplitsAxisOne) {
  LiteRtOpT op;
  LiteRtTensorT axis_tensor;
  LiteRtTensorT input_tensor;
  op.Inputs() = {&axis_tensor, &input_tensor};

  std::vector<int32_t> axis_data = {1};
  SetWeightsFromUnownedBuffer(
      axis_tensor.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<uint8_t*>(axis_data.data()),
                                 axis_data.size() * sizeof(int32_t)));

  std::vector<Dims> input_shapes = {{}, {4, 2}};
  std::vector<Dims> output_shapes(2);
  SetSplitOptions(op, 2);

  ASSERT_EQ(InferSplit(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  for (const auto& s : output_shapes) {
    EXPECT_THAT(s, ElementsAre(4, 1));
  }
}

TEST(SplitOpTest, NegativeAxis) {
  LiteRtOpT op;
  LiteRtTensorT axis_tensor;
  LiteRtTensorT input_tensor;
  op.Inputs() = {&axis_tensor, &input_tensor};

  std::vector<int32_t> axis_data = {-1};
  SetWeightsFromUnownedBuffer(
      axis_tensor.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<uint8_t*>(axis_data.data()),
                                 axis_data.size() * sizeof(int32_t)));

  std::vector<Dims> input_shapes = {{}, {4, 2}};
  std::vector<Dims> output_shapes(2);
  SetSplitOptions(op, 2);

  ASSERT_EQ(InferSplit(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  for (const auto& s : output_shapes) {
    EXPECT_THAT(s, ElementsAre(4, 1));
  }
}

struct SplitErrorCase {
  std::string test_name;
  bool omit_inputs;
  int num_splits;
  int32_t axis;
};

using SplitErrorTest = ::testing::TestWithParam<SplitErrorCase>;

TEST_P(SplitErrorTest, RejectsMissingInputsNonPositiveSplitsAndAxisUnderflow) {
  const auto& param = GetParam();
  std::vector<Dims> input_shapes = {{}, {4, 2}};
  std::vector<Dims> output_shapes(2);

  LiteRtOpT op;
  LiteRtTensorT axis_tensor;
  LiteRtTensorT input_tensor;
  if (!param.omit_inputs) {
    op.Inputs() = {&axis_tensor, &input_tensor};
    SetSplitOptions(op, param.num_splits);
    SetWeightsFromOwnedBuffer(
        axis_tensor.Weights(),
        OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&param.axis),
                                 sizeof(int32_t)));
  }

  EXPECT_EQ(InferSplit(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

INSTANTIATE_TEST_SUITE_P(
    SplitErrorTests, SplitErrorTest,
    ::testing::Values(
        SplitErrorCase{"MissingInputs", /*omit_inputs=*/true, 2, 0},
        SplitErrorCase{"NonPositiveSplits", /*omit_inputs=*/false, 0, 0},
        SplitErrorCase{"AxisUnderflow", /*omit_inputs=*/false, 2,
                       std::numeric_limits<int32_t>::min()}),
    [](const ::testing::TestParamInfo<SplitErrorCase>& info) {
      return info.param.test_name;
    });

TflOptions MakeSplitOptions(int32_t num_splits) {
  auto options = std::make_unique<tflite::SplitOptionsT>();
  options->num_splits = num_splits;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_SplitOptions;
  tfl_options.value = options.release();
  return tfl_options;
}

TflOptions MakeSplitVOptions(int32_t num_splits) {
  auto options = std::make_unique<tflite::SplitVOptionsT>();
  options->num_splits = num_splits;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_SplitVOptions;
  tfl_options.value = options.release();
  return tfl_options;
}

using TensorData = MockShapeInferenceContext::TensorData;
constexpr LiteRtElementType kF32 = kLiteRtElementTypeFloat32;
constexpr LiteRtElementType kI32 = kLiteRtElementTypeInt32;
constexpr LiteRtElementType kI64 = kLiteRtElementTypeInt64;

TEST(SplitOpTest, StatelessValidCases) {
  struct Case {
    const char* name;
    TensorData axis;
    Dims input_shape;
    std::vector<Dims> expected;
  };
  const std::vector<Case> cases = {
      {"Int64Axis",
       MakeTensorData<int64_t>({}, {1}, kI64),
       {4, 6},
       {{4, 3}, {4, 3}}},
      {"DynamicAxis", {{}, {}, kI32}, {4, 6}, {{-1, -1}, {-1, -1}}},
  };
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    MockShapeInferenceContext ctx(kLiteRtOpCodeTflSplit,
                                  {tc.axis, {tc.input_shape, {}, kF32}},
                                  MakeSplitOptions(2), /*num_outputs=*/2);
    InferenceResult result;
    ASSERT_EQ(InferSplit(ctx, result), kLiteRtStatusOk);
    EXPECT_EQ(result.output_shapes, tc.expected);
  }
}

TEST(SplitOpTest, StatelessRejectsInvalidInputs) {
  struct Case {
    const char* name;
    TensorData axis;
    Dims input_shape;
    size_t num_outputs = 2;
  };
  const std::vector<Case> cases = {
      {"NonDivisibleDim", MakeTensorData<int32_t>({}, {1}, kI32), {4, 5}},
      {"Int64AxisOverflow",
       MakeTensorData<int64_t>({}, {int64_t{1} << 33}, kI64),
       {4, 6}},
      {"Untyped8ByteOverflow",
       MakeTensorData<int64_t>({}, {int64_t{1} << 32}, kLiteRtElementTypeNone),
       {4, 6}},
      {"MultiElemAxis", MakeTensorData<int32_t>({2}, {0, 1}, kI32), {4, 6}},
      {"FloatAxis", {{}, {}, kF32}, {4, 6}},
      {"ScalarInput", {{}, {}, kI32}, {}},
      {"NegNonAxisDim", MakeTensorData<int32_t>({}, {1}, kI32), {-2, 6}},
      {"ZeroOutputs", MakeTensorData<int32_t>({}, {1}, kI32), {4, 6}, 0},
  };
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    MockShapeInferenceContext ctx(kLiteRtOpCodeTflSplit,
                                  {tc.axis, {tc.input_shape, {}, kF32}},
                                  MakeSplitOptions(2), tc.num_outputs);
    InferenceResult result;
    EXPECT_EQ(InferSplit(ctx, result), kLiteRtStatusErrorInvalidArgument);
  }
}

TEST(SplitVOpTest, ValidCases) {
  struct Case {
    const char* name;
    Dims input_shape;
    TensorData splits;
    TensorData axis;
    int32_t num_splits;
    std::vector<Dims> expected;
  };
  const std::vector<Case> cases = {
      {"StaticInt32",
       {2, 10, 4},
       MakeTensorData<int32_t>({3}, {2, 3, 5}, kI32),
       MakeTensorData<int32_t>({}, {1}, kI32),
       3,
       {{2, 2, 4}, {2, 3, 4}, {2, 5, 4}}},
      {"MinusOneAndNegAxisInt64",
       {2, 10},
       MakeTensorData<int64_t>({3}, {3, -1, 2}, kI64),
       MakeTensorData<int32_t>({}, {-1}, kI32),
       3,
       {{2, 3}, {2, 5}, {2, 2}}},
      {"DynamicSplitsPreservesOtherDims",
       {2, 10, 4},
       {{2}, {}, kI32},
       MakeTensorData<int32_t>({}, {1}, kI32),
       2,
       {{2, -1, 4}, {2, -1, 4}}},
  };
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    MockShapeInferenceContext ctx(
        kLiteRtOpCodeTflSplitV,
        {{tc.input_shape, {}, kF32}, tc.splits, tc.axis},
        MakeSplitVOptions(tc.num_splits), tc.num_splits);
    InferenceResult result;
    ASSERT_EQ(InferSplitV(ctx, result), kLiteRtStatusOk);
    EXPECT_EQ(result.output_shapes, tc.expected);
  }
}

TEST(SplitVOpTest, RejectsInvalidInputs) {
  struct Case {
    const char* name;
    Dims input_shape;
    TensorData splits;
    TensorData axis;
  };
  const std::vector<Case> cases = {
      {"MultipleMinusOne",
       {2, 10},
       MakeTensorData<int32_t>({2}, {-1, -1}, kI32),
       MakeTensorData<int32_t>({}, {1}, kI32)},
      {"SumMismatch",
       {2, 10},
       MakeTensorData<int32_t>({2}, {4, 5}, kI32),
       MakeTensorData<int32_t>({}, {1}, kI32)},
      {"SplitBelowMinusOne",
       {2, 10},
       MakeTensorData<int32_t>({2}, {-2, 12}, kI32),
       MakeTensorData<int32_t>({}, {1}, kI32)},
      {"DynamicFloatSplits",
       {2, 10},
       {{2}, {}, kF32},
       MakeTensorData<int32_t>({}, {1}, kI32)},
      {"ScalarInput", {}, {{2}, {}, kI32}, {{}, {}, kI32}},
      {"Int64AxisOverflow",
       {2, 10},
       MakeTensorData<int32_t>({2}, {4, 6}, kI32),
       MakeTensorData<int64_t>({}, {int64_t{1} << 33}, kI64)},
  };
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    MockShapeInferenceContext ctx(
        kLiteRtOpCodeTflSplitV,
        {{tc.input_shape, {}, kF32}, tc.splits, tc.axis}, MakeSplitVOptions(2),
        /*num_outputs=*/2);
    InferenceResult result;
    EXPECT_EQ(InferSplitV(ctx, result), kLiteRtStatusErrorInvalidArgument);
  }
}

}  // namespace
}  // namespace litert::internal
