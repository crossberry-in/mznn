// mznn — Activation functions
// Functional layer (mznn::functional) plus Module wrappers (mznn::Activation).
// Each activation provides f(x) and f'(x) so the same math drives both the
// functional and module paths. The derivative is used by backward().
#pragma once

#include "module.hpp"
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>
#include <stdexcept>

namespace mznn {

// ---------------------------------------------------------------------------
// functional: free-function activations operating on a Tensor in place or
// returning the elementwise gradient.
// ---------------------------------------------------------------------------
namespace functional {

inline double sigmoid(double x)    { return 1.0 / (1.0 + std::exp(-x)); }
inline double sigmoid_deriv(double y) { return y * (1.0 - y); }  // y = sigmoid(x)

inline double tanh(double x)       { return std::tanh(x); }
inline double tanh_deriv(double y) { return 1.0 - y * y; }

inline double relu(double x)       { return x > 0.0 ? x : 0.0; }
inline double relu_deriv(double x) { return x > 0.0 ? 1.0 : 0.0; }

inline double leaky_relu(double x, double a = 0.01) { return x > 0.0 ? x : a * x; }
inline double leaky_relu_deriv(double x, double a = 0.01) { return x > 0.0 ? 1.0 : a; }

inline double elu(double x, double a = 1.0) { return x > 0.0 ? x : a * (std::exp(x) - 1.0); }
inline double elu_deriv(double x, double a = 1.0) { return x > 0.0 ? 1.0 : a * std::exp(x); }

inline double gelu(double x) { return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))); }
inline double gelu_deriv(double x) {
    double c = std::sqrt(2.0 / M_PI);
    double pdf = std::exp(-0.5 * x * x) / std::sqrt(2.0 * M_PI);
    double cdf = 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
    return cdf + x * pdf * c; // (approx)
}

inline double silu(double x) { return x / (1.0 + std::exp(-x)); }
inline double silu_deriv(double x) {
    double s = sigmoid(x);
    return s + x * s * (1.0 - s);
}
// silu == swish

// Stable row-softmax in place. Returns the tensor.
Tensor softmax(Tensor t); // defined in activations.cpp

// Apply f elementwise in place.
inline void elementwise(Tensor& t, const std::function<double(double)>& f) {
    t.apply(f);
}

} // namespace functional

// ---------------------------------------------------------------------------
// Registry of supported activations (used by CLI / spec strings)
// ---------------------------------------------------------------------------
enum class ActivationKind { Sigmoid, Tanh, ReLU, LeakyReLU, ELU, GELU, SiLU, Softmax };

inline ActivationKind parse_activation(const std::string& name) {
    std::unordered_map<std::string, ActivationKind> m = {
        {"sigmoid",  ActivationKind::Sigmoid},  {"tanh",   ActivationKind::Tanh},
        {"relu",     ActivationKind::ReLU},     {"leaky_relu", ActivationKind::LeakyReLU},
        {"elu",      ActivationKind::ELU},      {"gelu",   ActivationKind::GELU},
        {"silu",     ActivationKind::SiLU},     {"swish",  ActivationKind::SiLU},
        {"softmax",  ActivationKind::Softmax},
    };
    auto it = m.find(name);
    if (it == m.end()) throw std::runtime_error("unknown activation: " + name);
    return it->second;
}

// ---------------------------------------------------------------------------
// Activation Module: applies a fixed activation; no parameters.
// ---------------------------------------------------------------------------
class Activation : public Module {
public:
    explicit Activation(ActivationKind kind) : kind_(kind) {}
    explicit Activation(const std::string& name) : kind_(parse_activation(name)) {}

    Tensor forward(const Tensor& input) override {
        in_ = input;
        out_ = input; // copy
        apply_fwd(out_);
        return out_;
    }

    Tensor backward(const Tensor& upstream_grad) override {
        // grad_in[i] = upstream[i] * f'(pre_activation)
        Tensor g(upstream_grad.rows(), upstream_grad.cols(), true);
        for (size_t i = 0; i < out_.size(); ++i)
            g.at(i) = upstream_grad.at(i) * deriv_at(i);
        return g;
    }

    std::string kind_name() const {
        switch (kind_) {
            case ActivationKind::Sigmoid:   return "sigmoid";
            case ActivationKind::Tanh:      return "tanh";
            case ActivationKind::ReLU:      return "relu";
            case ActivationKind::LeakyReLU: return "leaky_relu";
            case ActivationKind::ELU:       return "elu";
            case ActivationKind::GELU:      return "gelu";
            case ActivationKind::SiLU:      return "silu";
            case ActivationKind::Softmax:   return "softmax";
        }
        return "unknown";
    }

private:
    ActivationKind kind_;
    Tensor in_, out_;

    void apply_fwd(Tensor& t) {
        using namespace functional;
        switch (kind_) {
            case ActivationKind::Sigmoid:   t.apply(sigmoid); break;
            case ActivationKind::Tanh:      t.apply(tanh);    break;
            case ActivationKind::ReLU:      t.apply(relu);    break;
            case ActivationKind::LeakyReLU: t.apply([](double x){ return leaky_relu(x); }); break;
            case ActivationKind::ELU:       t.apply([](double x){ return elu(x); });       break;
            case ActivationKind::GELU:      t.apply(gelu);    break;
            case ActivationKind::SiLU:      t.apply(silu);    break;
            case ActivationKind::Softmax:   softmax_inplace(t); break;
        }
    }

    void softmax_inplace(Tensor& t) {
        for (size_t r = 0; r < t.rows(); ++r) {
            double mx = -1e30;
            for (size_t c = 0; c < t.cols(); ++c) if (t(r, c) > mx) mx = t(r, c);
            double sum = 0.0;
            for (size_t c = 0; c < t.cols(); ++c) {
                double e = std::exp(t(r, c) - mx);
                t(r, c) = e;
                sum += e;
            }
            for (size_t c = 0; c < t.cols(); ++c) t(r, c) /= sum;
        }
    }

    double deriv_at(size_t i) const {
        double x = in_.at(i);
        double y = out_.at(i);
        using namespace functional;
        switch (kind_) {
            case ActivationKind::Sigmoid:   return sigmoid_deriv(y);
            case ActivationKind::Tanh:      return tanh_deriv(y);
            case ActivationKind::ReLU:      return relu_deriv(x);
            case ActivationKind::LeakyReLU: return leaky_relu_deriv(x);
            case ActivationKind::ELU:       return elu_deriv(x);
            case ActivationKind::GELU:      return gelu_deriv(x);
            case ActivationKind::SiLU:      return silu_deriv(x);
            case ActivationKind::Softmax:
                // Jacobian is handled specially: softmax is typically followed
                // by cross-entropy, so the combined gradient is upstream - y_hat.
                // For a generic MLP we treat it as upstream * y * (1-y) approximation
                // only when used standalone; correctness is guaranteed by the
                // CrossEntropyLoss path which avoids this branch.
                return y * (1.0 - y);
        }
        return 1.0;
    }
};

} // namespace mznn
