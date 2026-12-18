// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/pass/sdpa_to_vlsdpa.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/opsets/opset13.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/core.hpp"
#include "ov_ops/vl_sdpa.hpp"

using namespace std;
using namespace ov;
using namespace ov::opset13;

namespace {
std::shared_ptr<ov::Model> build_model(const string& mask_name, element::Type key_type = element::f32) {
    auto q = std::make_shared<Parameter>(element::f32, PartialShape{-1, 8, 32}); /* L,H,S */
    auto k = std::make_shared<Parameter>(key_type, PartialShape{-1, 8, 32});
    auto v = std::make_shared<Parameter>(element::f32, PartialShape{-1, 8, 32});

    q->set_friendly_name("q");
    k->set_friendly_name("k");
    v->set_friendly_name("v");

    auto transpose_q = std::make_shared<Transpose>(q, Constant::create(element::i64, Shape{3}, {1, 0, 2}));
    auto transpose_k = std::make_shared<Transpose>(k, Constant::create(element::i64, Shape{3}, {1, 0, 2}));
    auto transpose_v = std::make_shared<Transpose>(v, Constant::create(element::i64, Shape{3}, {1, 0, 2}));
    transpose_q->set_friendly_name("transpose_q");
    transpose_k->set_friendly_name("transpose_k");
    transpose_v->set_friendly_name("transpose_v");

    auto mask = std::make_shared<Parameter>(element::f32, PartialShape{1, -1, -1});
    mask->set_friendly_name(mask_name);
    mask->get_output_tensor(0).set_names({mask_name});

    const auto casual = false;

    auto sdpa =
        std::make_shared<opset13::ScaledDotProductAttention>(transpose_q, transpose_k, transpose_v, mask, casual);
    sdpa->set_friendly_name("sdpa");

    auto transpose_o = std::make_shared<Transpose>(sdpa, Constant::create(element::i64, Shape{3}, {1, 0, 2}));
    transpose_o->set_friendly_name("transpose_o");

    return std::make_shared<ov::Model>(OutputVector{transpose_o}, ParameterVector{q, k, v, mask});
}

// Rank-4 batch-1 SDPA with an explicit scale: Transpose -> Unsqueeze(0) -> SDPA -> Squeeze(0) -> Transpose.
std::shared_ptr<ov::Model> build_batch1_model(const string& mask_name, float scale) {
    auto q = std::make_shared<Parameter>(element::f32, PartialShape{-1, 8, 32}); /* L,H,S */
    auto k = std::make_shared<Parameter>(element::f32, PartialShape{-1, 8, 32});
    auto v = std::make_shared<Parameter>(element::f32, PartialShape{-1, 8, 32});
    q->set_friendly_name("q");
    k->set_friendly_name("k");
    v->set_friendly_name("v");

    auto order = Constant::create(element::i64, Shape{3}, {1, 0, 2});
    auto axis = Constant::create(element::i64, Shape{1}, {0});
    auto unsqueeze_q = std::make_shared<Unsqueeze>(std::make_shared<Transpose>(q, order), axis);
    auto unsqueeze_k = std::make_shared<Unsqueeze>(std::make_shared<Transpose>(k, order), axis);
    auto unsqueeze_v = std::make_shared<Unsqueeze>(std::make_shared<Transpose>(v, order), axis);

    auto mask = std::make_shared<Parameter>(element::f32, PartialShape{1, -1, -1});
    mask->set_friendly_name(mask_name);
    mask->get_output_tensor(0).set_names({mask_name});

    auto sdpa = std::make_shared<opset13::ScaledDotProductAttention>(unsqueeze_q,
                                                                     unsqueeze_k,
                                                                     unsqueeze_v,
                                                                     mask,
                                                                     Constant::create(element::f32, Shape{}, {scale}),
                                                                     false);
    auto squeeze = std::make_shared<Squeeze>(sdpa, axis);
    auto transpose_o = std::make_shared<Transpose>(squeeze, order);
    transpose_o->set_friendly_name("transpose_o");

    return std::make_shared<ov::Model>(OutputVector{transpose_o}, ParameterVector{q, k, v, mask});
}

std::shared_ptr<ov::Model> build_target_model(const string& mask_name) {
    auto q = std::make_shared<Parameter>(element::f32, PartialShape{-1, 8, 32}); /* L,H,S */
    auto k = std::make_shared<Parameter>(element::f32, PartialShape{-1, 8, 32});
    auto v = std::make_shared<Parameter>(element::f32, PartialShape{-1, 8, 32});
    q->set_friendly_name("q");
    k->set_friendly_name("k");
    v->set_friendly_name("v");

    auto cuseq_mask = std::make_shared<Parameter>(element::i32, PartialShape{-1});
    cuseq_mask->set_friendly_name(mask_name);
    cuseq_mask->get_output_tensor(0).set_names({mask_name});

    const std::vector<int64_t> order{1, 0, 2};
    auto vlsdpa =
        std::make_shared<ov::op::internal::VLSDPA>(OutputVector{q, k, v, cuseq_mask}, order, order, order, order);
    vlsdpa->set_friendly_name("transpose_o");

    return std::make_shared<ov::Model>(OutputVector{vlsdpa}, ParameterVector{q, k, v, cuseq_mask});
}
};  // namespace

TEST_F(TransformationTestsF, SDPA2VLSDPAAttentionMaskTest) {
    disable_rt_info_check();
    {
        model = build_model("attention_mask");
        model->set_rt_info("QWenVL", "model_type_hint");  // request_vl_sdpa_transformations
        manager.register_pass<ov::pass::SDPAToVLSDPA>();
    }
    { model_ref = build_target_model("cu_seq_lens"); }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CmpValues::NAMES);
}

TEST_F(TransformationTestsF, SDPA2VLSDPAWindowAttentionMaskTest) {
    disable_rt_info_check();
    {
        model = build_model("window_attention_mask");
        model->set_rt_info("QWenVL", "model_type_hint");  // request_vl_sdpa_transformations
        manager.register_pass<ov::pass::SDPAToVLSDPA>();
    }
    { model_ref = build_target_model("cu_window_seqlens"); }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CmpValues::NAMES);
}

// VLSDPA takes its key in the query's type, so the rewrite must leave an SDPA with an integer key
// alone rather than produce a VLSDPA that reinterprets it.
TEST_F(TransformationTestsF, SDPA2VLSDPAQuantizedKeyIsNotConverted) {
    disable_rt_info_check();
    {
        model = build_model("attention_mask", element::i8);
        model->set_rt_info("QWenVL", "model_type_hint");
        manager.register_pass<ov::pass::SDPAToVLSDPA>();
    }
    { model_ref = build_model("attention_mask", element::i8); }
}

TEST_F(TransformationTestsF, SDPA2VLSDPABatch1DefaultScaleTest) {
    disable_rt_info_check();
    {
        model = build_batch1_model("attention_mask", 1.0f / std::sqrt(32.0f));
        model->set_rt_info("QWenVL", "model_type_hint");
        manager.register_pass<ov::pass::SDPAToVLSDPA>();
    }
    { model_ref = build_target_model("cu_seq_lens"); }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CmpValues::NAMES);
}

// VLSDPA only computes the default scale, so another explicit scale must not be dropped.
TEST_F(TransformationTestsF, SDPA2VLSDPABatch1CustomScaleIsNotConverted) {
    disable_rt_info_check();
    {
        model = build_batch1_model("attention_mask", 0.5f);
        model->set_rt_info("QWenVL", "model_type_hint");
        manager.register_pass<ov::pass::SDPAToVLSDPA>();
    }
    { model_ref = build_batch1_model("attention_mask", 0.5f); }
}
