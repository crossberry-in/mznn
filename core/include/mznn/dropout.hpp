// mznn — Dropout layer (nn.Dropout analog)
// Inverted dropout: during train() it keeps units with probability p and
// scales by 1/p (so eval() forward is identical to train-time expectation).
// During eval() it is the identity.
#pragma once

#include "module.hpp"
#include <random>

namespace mznn {

class Dropout : public Module {
public:
    explicit Dropout(double p = 0.5, unsigned seed = 1234)
        : p_(p), rng_(seed) {}

    void set_p(double p) { p_ = p; }
    double p() const { return p_; }

    Tensor forward(const Tensor& input) override {
        mask_ = Tensor(input.rows(), input.cols(), true);
        out_ = input;
        if (training_ && p_ > 0.0) {
            std::bernoulli_distribution keep(1.0 - p_);
            double scale = 1.0 / (1.0 - p_);
            for (size_t i = 0; i < input.size(); ++i) {
                double m = keep(rng_) ? 1.0 : 0.0;
                mask_.at(i) = m;
                out_.at(i) = input.at(i) * m * scale;
            }
        } else {
            for (size_t i = 0; i < input.size(); ++i) mask_.at(i) = 1.0;
        }
        return out_;
    }

    Tensor backward(const Tensor& upstream_grad) override {
        Tensor g(upstream_grad.rows(), upstream_grad.cols(), true);
        double scale = (training_ && p_ > 0.0) ? (1.0 / (1.0 - p_)) : 1.0;
        for (size_t i = 0; i < upstream_grad.size(); ++i)
            g.at(i) = upstream_grad.at(i) * mask_.at(i) * scale;
        return g;
    }

private:
    double p_;
    std::mt19937 rng_;
    Tensor mask_, out_;
};

} // namespace mznn
