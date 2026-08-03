// mznn — Loss functions (nn.MSELoss, nn.CrossEntropyLoss analogs)
// A LossModule computes a scalar loss AND the gradient of that loss w.r.t.
// the model output, so `model.backward(loss.grad)` works exactly like
// `loss.backward()` in PyTorch.
#pragma once

#include "tensor.hpp"
#include <cmath>
#include <string>
#include <stdexcept>

namespace mznn {

enum class LossKind { MSE, CrossEntropy, BinaryCrossEntropy };

inline LossKind parse_loss(const std::string& name) {
    if (name == "mse") return LossKind::MSE;
    if (name == "cross_entropy" || name == "ce") return LossKind::CrossEntropy;
    if (name == "binary_cross_entropy" || name == "bce") return LossKind::BinaryCrossEntropy;
    throw std::runtime_error("unknown loss: " + name);
}

struct LossResult {
    double value;
    Tensor grad;    // dL/d(output), same shape as output
};

// Compute loss and its gradient given model output and target.
//   - MSE / BCE: target is same shape as output.
//   - CrossEntropy: output is (batch x classes) raw logits;
//     target is (batch x 1) holding integer class indices.
inline LossResult loss_forward(LossKind kind, const Tensor& out, const Tensor& target) {
    LossResult res;
    if (kind == LossKind::MSE) {
        res.value = 0.0;
        res.grad = Tensor(out.rows(), out.cols(), true);
        for (size_t i = 0; i < out.size(); ++i) {
            double d = out.at(i) - target.at(i);
            res.value += d * d;
            res.grad.at(i) = 2.0 * d / (double)out.size();
        }
        res.value /= (double)out.size();
    }
    else if (kind == LossKind::BinaryCrossEntropy) {
        res.value = 0.0;
        res.grad = Tensor(out.rows(), out.cols(), true);
        const double eps = 1e-12;
        for (size_t i = 0; i < out.size(); ++i) {
            double p = out.at(i);
            double y = target.at(i);
            p = std::min(1.0 - eps, std::max(eps, p));
            res.value += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
            res.grad.at(i) = (p - y) / (double)out.size();
        }
        res.value /= (double)out.size();
    }
    else { // CrossEntropy over rows; target rows hold class index
        res.value = 0.0;
        res.grad = Tensor(out.rows(), out.cols(), true);
        size_t B = out.rows(), C = out.cols();
        for (size_t r = 0; r < B; ++r) {
            // stable softmax
            double mx = -1e30;
            for (size_t c = 0; c < C; ++c) if (out(r, c) > mx) mx = out(r, c);
            double sum = 0.0;
            for (size_t c = 0; c < C; ++c) { double e = std::exp(out(r, c) - mx); sum += e; }
            for (size_t c = 0; c < C; ++c) res.grad(r, c) = std::exp(out(r, c) - mx) / sum;
            int yi = (int)std::llround(target(r, 0));
            yi = std::max(0, std::min((int)C - 1, yi));
            res.value += -std::log(res.grad(r, yi) + 1e-12);
            res.grad(r, yi) -= 1.0;
        }
        res.value /= (double)B;
        for (size_t i = 0; i < res.grad.size(); ++i) res.grad.at(i) /= (double)B;
    }
    return res;
}

} // namespace mznn
