// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/pass/sdpa_to_vlsdpa.hpp"

#include <array>
#include <cmath>
#include <string_view>
#include <utility>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/node_util.hpp"
#include "openvino/op/util/sdpa_util.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/vl_sdpa.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov::op;
using namespace ov::pass;

namespace {

bool is_const_axes_zero(const ov::Output<ov::Node>& axes) {
    auto c = ov::as_type_ptr<v0::Constant>(axes.get_node_shared_ptr());
    return c && ov::shape_size(c->get_shape()) == 1 && c->cast_vector<int64_t>().at(0) == 0;
}

// Matches a batch-1 rank-4 SDPA: q/k/v = Unsqueeze(rank-3, 0), explicit scale equal to the default
// 1/sqrt(head_dim), and the output consumed only by Squeeze(0). The mask is input 3 and must be `mask`.
bool match_batch1_sdpa(const v13::ScaledDotProductAttention& sdpa,
                       const ov::Node* mask,
                       ov::OutputVector& qkv,
                       ov::Node*& squeeze) {
    if (sdpa.get_input_size() != 5 || sdpa.input_value(3).get_node() != mask) {
        return false;
    }

    const auto& q_shape = sdpa.get_input_partial_shape(0);
    if (q_shape.rank() != 4 || q_shape[3].is_dynamic()) {
        return false;
    }
    auto scale = ov::as_type_ptr<v0::Constant>(sdpa.input_value(4).get_node_shared_ptr());
    if (!scale || ov::shape_size(scale->get_shape()) != 1) {
        return false;
    }
    const double default_scale = 1.0 / std::sqrt(static_cast<double>(q_shape[3].get_length()));
    // A 16-bit scale constant cannot hold the default value exactly.
    const double rel_tol = scale->get_element_type() == ov::element::f32 ||
                                   scale->get_element_type() == ov::element::f64
                               ? 1e-6
                               : 5e-3;
    if (std::abs(scale->cast_vector<double>().at(0) - default_scale) > rel_tol * default_scale) {
        return false;
    }

    qkv.clear();
    for (size_t i = 0; i < 3; ++i) {
        auto unsqueeze = ov::as_type_ptr<v0::Unsqueeze>(sdpa.input_value(i).get_node_shared_ptr());
        if (!unsqueeze || !is_const_axes_zero(unsqueeze->input_value(1)) ||
            unsqueeze->get_input_partial_shape(0).rank() != 3) {
            return false;
        }
        qkv.push_back(unsqueeze->input_value(0));
    }

    const auto targets = sdpa.get_output_target_inputs(0);
    if (targets.size() != 1) {
        return false;
    }
    squeeze = targets.begin()->get_node();
    return ov::is_type<v0::Squeeze>(squeeze) && squeeze->get_input_size() == 2 &&
           is_const_axes_zero(squeeze->input_value(1));
}

}  // namespace

SDPAToVLSDPA::SDPAToVLSDPA() = default;

bool SDPAToVLSDPA::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(SDPAToVLSDPA);

    // We rely on user (GENAI) to determine "attention_mask" input of model is
    // able to map to "cu_seqlens".
    if (!model->has_rt_info("model_type_hint"))
        return false;
    const std::string& model_type = model->get_rt_info<std::string>("model_type_hint");
    if (model_type != "QWenVL") {
        return false;
    }

    OPENVINO_ASSERT(ov::op::util::has_op_with_type<ov::op::v13::ScaledDotProductAttention>(model),
                    "No ScaledDotProductAttention operation observed in the graph, cannot perform "
                    "the SDPAToVLSDPA transformation.");
    if (transformation_callback(nullptr)) {  // verify plugin-specific determinations
        return false;
    }

    auto get_parameter = [=](const std::shared_ptr<ov::Model>& model,
                             const std::string& name) -> std::shared_ptr<v0::Parameter> {
        for (const auto& param : model->inputs()) {
            const auto& names = param.get_names();
            if (names.count(name)) {
                return ov::as_type_ptr<v0::Parameter>(param.get_node_shared_ptr());
            }
        }

        return nullptr;
    };

    // change "attention_mask" to "cu_seq_lens", and "window_attention_mask" to "cu_window_seqlens"
    constexpr std::array<std::pair<std::string_view, std::string_view>, 2> mask_2_seqlens_mapping = {
        {{"attention_mask", "cu_seq_lens"}, {"window_attention_mask", "cu_window_seqlens"}}};
    for (const auto& [old_name, new_name] : mask_2_seqlens_mapping) {
        if (auto attn_param = get_parameter(model, std::string(old_name))) {
            // all consumers should be SDPA
            bool consumers_are_sdpa = true;
            for (auto target : attn_param->get_output_target_inputs(0)) {
                if (auto sdpa = ov::as_type<v13::ScaledDotProductAttention>(target.get_node())) {
                    // when sdpa only has inputs q,k,v,attention_mask and is_causal==False,
                    // or is the batch-1 rank-4 form with the default explicit scale
                    ov::OutputVector qkv;
                    ov::Node* squeeze = nullptr;
                    const bool has_supported_inputs =
                        sdpa->get_input_size() == 4 ||
                        (sdpa->get_input_size() == 5 && match_batch1_sdpa(*sdpa, attn_param.get(), qkv, squeeze));
                    if (sdpa->get_causal() || !has_supported_inputs) {
                        consumers_are_sdpa = false;
                        break;
                    }
                    // VLSDPA takes its key and value in the query's type, while the SDPA op
                    // also admits an integer key or value.
                    if (ov::op::util::sdpa_has_integer_kv(*sdpa)) {
                        consumers_are_sdpa = false;
                        break;
                    }
                } else {
                    consumers_are_sdpa = false;
                    break;
                }
            }

            if (!consumers_are_sdpa)
                continue;

            auto cu_seqlens_param = std::make_shared<v0::Parameter>(element::i32, PartialShape{-1});
            // Optionally copy all names from old input except replaced name
            op::util::set_name(*cu_seqlens_param, new_name);
            model->replace_parameter(model->get_parameter_index(attn_param), cu_seqlens_param);

            for (auto target : cu_seqlens_param->get_output_target_inputs(0)) {
                auto sdpa = ov::as_type<v13::ScaledDotProductAttention>(target.get_node());
                OPENVINO_ASSERT(sdpa, "all consumers should be SDPA!");

                // The rank-4 form is bypassed: VLSDPA reads the rank-3 sources and replaces the Squeeze.
                ov::OutputVector new_args = sdpa->input_values();
                ov::Node* sdpa_out = sdpa;
                ov::Node* squeeze = nullptr;
                ov::OutputVector qkv;
                if (sdpa->get_input_size() == 5 && match_batch1_sdpa(*sdpa, cu_seqlens_param.get(), qkv, squeeze)) {
                    new_args = qkv;
                    sdpa_out = squeeze;
                }
                const auto sdpa_consumers = sdpa_out->get_output_target_inputs(0);

                // Try to fuse the {1,0,2} Transposes surrounding SDPA into the VLSDPA op
                // at op-creation time. Doing it here (rather than as a later plugin-side
                // matcher on `Transpose->VLSDPA->Transpose`) is race-free w.r.t. common
                // optimizations that may convert Transpose->Reshape when one of the
                // permuted dims degenerates to size 1 (e.g. num_head==1). Constraints
                // mirror `VLSDPA::validate_and_infer_types`: all four orders must be
                // equal and, when non-empty, equal to {1,0,2}.
                const std::vector<int64_t> expected_order{1, 0, 2};
                auto try_peel_input_transpose =
                    [&expected_order](ov::Output<ov::Node>& value) -> std::shared_ptr<v1::Transpose> {
                    auto transpose = ov::as_type_ptr<v1::Transpose>(value.get_node_shared_ptr());
                    if (!transpose)
                        return nullptr;
                    if (transpose->get_output_target_inputs(0).size() != 1)
                        return nullptr;
                    auto order_const = ov::as_type_ptr<v0::Constant>(transpose->input_value(1).get_node_shared_ptr());
                    if (!order_const || ov::shape_size(order_const->get_shape()) != expected_order.size())
                        return nullptr;
                    if (order_const->cast_vector<int64_t>() != expected_order)
                        return nullptr;
                    value = transpose->input_value(0);
                    return transpose;
                };

                ov::Output<ov::Node> q_in = new_args.at(0);
                ov::Output<ov::Node> k_in = new_args.at(1);
                ov::Output<ov::Node> v_in = new_args.at(2);
                auto tq = try_peel_input_transpose(q_in);
                auto tk = try_peel_input_transpose(k_in);
                auto tv = try_peel_input_transpose(v_in);

                std::shared_ptr<v1::Transpose> to;
                if (sdpa_consumers.size() == 1) {
                    auto candidate_out =
                        ov::as_type_ptr<v1::Transpose>(sdpa_consumers.begin()->get_node()->shared_from_this());
                    if (candidate_out) {
                        auto out_order_const =
                            ov::as_type_ptr<v0::Constant>(candidate_out->input_value(1).get_node_shared_ptr());
                        if (out_order_const && ov::shape_size(out_order_const->get_shape()) == expected_order.size() &&
                            out_order_const->cast_vector<int64_t>() == expected_order) {
                            to = candidate_out;
                        }
                    }
                }

                const bool fuse_transposes = tq && tk && tv && to;

                std::shared_ptr<op::internal::VLSDPA> vl_sdpa;
                if (fuse_transposes) {
                    OutputVector inputs{q_in, k_in, v_in, cu_seqlens_param};
                    vl_sdpa = std::make_shared<op::internal::VLSDPA>(inputs,
                                                                     expected_order,
                                                                     expected_order,
                                                                     expected_order,
                                                                     expected_order);
                    vl_sdpa->set_friendly_name(to->get_friendly_name());
                    ov::copy_runtime_info({tq, tk, tv, sdpa->shared_from_this(), to}, vl_sdpa);
                    ov::replace_node(to, vl_sdpa);
                } else {
                    OutputVector inputs{new_args.at(0), new_args.at(1), new_args.at(2), cu_seqlens_param};
                    vl_sdpa = std::make_shared<op::internal::VLSDPA>(inputs);
                    vl_sdpa->set_friendly_name(sdpa->get_friendly_name());
                    ov::copy_runtime_info(sdpa->shared_from_this(), vl_sdpa);

                    for (auto& consumer : sdpa_consumers)
                        consumer.replace_source_output(vl_sdpa);
                }
                if (sdpa_out != sdpa) {
                    ov::copy_runtime_info(sdpa_out->shared_from_this(), vl_sdpa);
                }
            }
        }
    }

    model->validate_nodes_and_infer_types();
    return true;
}
