// mznn — Linear layer (nn.Linear analog)
// y = x W^T + b   (PyTorch convention: weight is [out, in], bias is [out])
//
// Stores weight and bias as shared Parameters. backward() accumulates dW and
// db and returns the upstream gradient pushed to the input.
#pragma once

#include "module.hpp"
#include <memory>
#include <random>

namespace mznn {

class Linear : public Module {
public:
    Linear(size_t in_features, size_t out_features, bool bias = true, unsigned seed = 1234)
        : in_(in_features), out_(out_features), rng_(seed) {
        weight_ = std::make_shared<Tensor>(out_features, in_features, true);
        register_parameter("weight", weight_);
        if (bias) {
            bias_ = std::make_shared<Tensor>(out_features, 1, true);
            register_parameter("bias", bias_);
        }
        reset_parameters();
    }

    void reset_parameters(double /*gain*/ = 1.0) {
        double bound = std::sqrt(2.0 / in_);  // He-style scale by fan-in
        weight_->normal_fill(0.0, bound, rng_);
        if (bias_) bias_->fill(0.0);
    }

    size_t in_features()  const { return in_; }
    size_t out_features() const { return out_; }

    Tensor forward(const Tensor& input) override {
        input_ = input;
        // out = input * W^T + b  =>  (batch x out)
        z_ = input.matmul(weight_->transposed());
        if (bias_)
            for (size_t r = 0; r < z_.rows(); ++r)
                for (size_t c = 0; c < z_.cols(); ++c)
                    z_(r, c) += bias_->at(c);
        return z_;
    }

    Tensor backward(const Tensor& upstream_grad) override {
        if (weight_->grad.size() != weight_->size()) weight_->zero_grad();
        if (bias_ && bias_->grad.size() != bias_->size()) bias_->zero_grad();

        // dW = upstream^T (out x batch) * input (batch x in)  =>  (out x in)
        Tensor dW = upstream_grad.transposed().matmul(input_);
        for (size_t i = 0; i < dW.size(); ++i) weight_->grad[i] += dW.at(i);

        if (bias_)
            for (size_t c = 0; c < out_; ++c) {
                double s = 0.0;
                for (size_t r = 0; r < upstream_grad.rows(); ++r) s += upstream_grad(r, c);
                bias_->grad[c] += s;
            }

        return upstream_grad.matmul(*weight_); // grad_input = upstream * W
    }

private:
    size_t in_, out_;
    std::mt19937 rng_;
    std::shared_ptr<Tensor> weight_, bias_;
    Tensor input_, z_;
};

} // namespace mznn
