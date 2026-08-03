// mznn — Model: a thin, C-facing wrapper around a Sequential tree.
// Provides the high-level operations the bindings and CLI need, plus
// flat parameter/gradient access (contiguous) that powers serialization,
// optimizers and the C API.
#pragma once

#include "sequential.hpp"
#include "linear.hpp"
#include "activations.hpp"
#include "dropout.hpp"
#include "loss.hpp"
#include "optim.hpp"
#include "serialize.hpp"
#include <memory>
#include <string>
#include <vector>

namespace mznn {

class Model {
public:
    Model() : seq_(std::make_shared<Sequential>()) {}
    explicit Model(std::shared_ptr<Sequential> seq) : seq_(std::move(seq)) {}

    Sequential& seq() { return *seq_; }
    std::shared_ptr<Sequential> seq_ptr() { return seq_; }

    // ---- building ----------------------------------------------------------
    void add_linear(size_t in, size_t out) { seq_->add_linear(in, out); }
    void add_activation(const std::string& kind) { seq_->add_activation(kind); }
    void add_dropout(double p) { seq_->add(std::make_shared<Dropout>(p)); }
    void add(std::shared_ptr<Module> m) { seq_->add(m); }
    size_t num_layers() const { return seq_->num_layers(); }
    size_t input_size()  const { return seq_->io_sizes().first; }
    size_t output_size() const { return seq_->io_sizes().second; }

    // ---- forward / backward ------------------------------------------------
    Tensor forward(const Tensor& input) { return seq_->forward(input); }
    Tensor backward(const Tensor& upstream_grad) { return seq_->backward(upstream_grad); }

    void train() { seq_->train(); }
    void eval()  { seq_->eval(); }
    bool is_training() { return seq_->is_training(); }

    std::vector<Parameter> parameters() { return seq_->parameters(); }
    void zero_grad() { seq_->zero_grad(); }

    // ---- serialization -----------------------------------------------------
    std::string to_json() const { return serialize(*seq_); }
    void from_json(const std::string& s) { seq_ = deserialize(s); }

    // ---- flat (contiguous) parameter/grad access ---------------------------
    // Returns a copy of all parameter values concatenated, in a fixed order.
    std::vector<double> flatten_parameters() const {
        std::vector<double> flat;
        // serialize order is layer order; use parameters() for a canonical order
        auto ps = const_cast<Model*>(this)->parameters();
        for (auto& p : ps) for (size_t i = 0; i < p.tensor->size(); ++i)
            flat.push_back(p.tensor->at(i));
        return flat;
    }
    std::vector<double> flatten_grads() const {
        std::vector<double> flat;
        auto ps = const_cast<Model*>(this)->parameters();
        for (auto& p : ps) {
            if (p.tensor->grad.size() == p.tensor->size())
                for (size_t i = 0; i < p.tensor->size(); ++i)
                    flat.push_back(p.tensor->grad[i]);
        }
        return flat;
    }
    std::vector<std::string> parameter_names() const {
        std::vector<std::string> names;
        auto ps = const_cast<Model*>(this)->parameters();
        for (auto& p : ps) names.push_back(p.name);
        return names;
    }
    std::vector<std::pair<size_t, size_t>> parameter_shapes() const {
        std::vector<std::pair<size_t, size_t>> shapes;
        auto ps = const_cast<Model*>(this)->parameters();
        for (auto& p : ps) shapes.push_back({p.tensor->rows(), p.tensor->cols()});
        return shapes;
    }

private:
    std::shared_ptr<Sequential> seq_;
};

} // namespace mznn
