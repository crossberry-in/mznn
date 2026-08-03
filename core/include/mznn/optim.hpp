// mznn — Optimizers (torch.optim analogs)
// Optimizers are separate from the model. They take a list of Parameters and,
// each step, update the parameter tensors in place using the gradients that
// backward() wrote into parameter.grad. State (moments, velocity, t) lives
// here, one aligned slot per parameter.
//
// Supported: SGD, SGD+Momentum, Adam, AdamW.
#pragma once

#include "module.hpp"
#include "tensor.hpp"
#include <vector>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace mznn {

class Optimizer {
public:
    explicit Optimizer(std::vector<Parameter> params, double lr)
        : params_(std::move(params)), lr_(lr) {}
    virtual ~Optimizer() = default;

    virtual void step() = 0;

    void zero_grad() {
        for (auto& p : params_) p.tensor->zero_grad();
    }
    void set_lr(double lr) { lr_ = lr; }
    double lr() const { return lr_; }

protected:
    std::vector<Parameter> params_;
    double lr_;
};

// ---------------------------------------------------------------------------
class SGD : public Optimizer {
public:
    SGD(std::vector<Parameter> params, double lr, double momentum = 0.0,
        double weight_decay = 0.0)
        : Optimizer(std::move(params), lr), momentum_(momentum), wd_(weight_decay) {
        for (auto& p : params_)
            velocity_.push_back(std::make_shared<Tensor>(p.tensor->rows(), p.tensor->cols(), true));
    }
    void step() override {
        for (size_t i = 0; i < params_.size(); ++i) {
            auto& p = params_[i].tensor;
            if (p->grad.size() != p->size()) p->zero_grad();
            for (size_t j = 0; j < p->size(); ++j) {
                double g = p->grad[j] + wd_ * p->at(j);
                if (momentum_ > 0.0) {
                    velocity_[i]->at(j) = momentum_ * velocity_[i]->at(j) + g;
                    p->at(j) -= lr_ * velocity_[i]->at(j);
                } else {
                    p->at(j) -= lr_ * g;
                }
            }
        }
    }
private:
    double momentum_, wd_;
    std::vector<std::shared_ptr<Tensor>> velocity_;
};

// ---------------------------------------------------------------------------
class Adam : public Optimizer {
public:
    Adam(std::vector<Parameter> params, double lr, double beta1 = 0.9,
         double beta2 = 0.999, double eps = 1e-8, double weight_decay = 0.0)
        : Optimizer(std::move(params), lr), beta1_(beta1), beta2_(beta2),
          eps_(eps), wd_(weight_decay) {
        for (auto& p : params_) {
            m_.push_back(std::make_shared<Tensor>(p.tensor->rows(), p.tensor->cols(), true));
            v_.push_back(std::make_shared<Tensor>(p.tensor->rows(), p.tensor->cols(), true));
        }
    }
    void step() override {
        ++t_;
        double bc1 = 1.0 - std::pow(beta1_, t_);
        double bc2 = 1.0 - std::pow(beta2_, t_);
        for (size_t i = 0; i < params_.size(); ++i) {
            auto& p = params_[i].tensor;
            if (p->grad.size() != p->size()) p->zero_grad();
            for (size_t j = 0; j < p->size(); ++j) {
                double g = p->grad[j];
                if (wd_ > 0.0) g += wd_ * p->at(j);   // coupled decay (classic Adam)
                m_[i]->at(j) = beta1_ * m_[i]->at(j) + (1.0 - beta1_) * g;
                v_[i]->at(j) = beta2_ * v_[i]->at(j) + (1.0 - beta2_) * g * g;
                double mh = m_[i]->at(j) / bc1;
                double vh = v_[i]->at(j) / bc2;
                p->at(j) -= lr_ * mh / (std::sqrt(vh) + eps_);
            }
        }
    }
protected:
    double beta1_, beta2_, eps_, wd_;
    std::vector<std::shared_ptr<Tensor>> m_, v_;
    unsigned long long t_ = 0;
};

// ---------------------------------------------------------------------------
// AdamW: decoupled weight decay (Loshchilov & Hutter 2019).
class AdamW : public Adam {
public:
    AdamW(std::vector<Parameter> params, double lr, double beta1 = 0.9,
          double beta2 = 0.999, double eps = 1e-8, double weight_decay = 1e-2)
        : Adam(std::move(params), lr, beta1, beta2, eps, weight_decay) {}
    void step() override {
        ++t_;
        double bc1 = 1.0 - std::pow(beta1_, t_);
        double bc2 = 1.0 - std::pow(beta2_, t_);
        for (size_t i = 0; i < params_.size(); ++i) {
            auto& p = params_[i].tensor;
            if (p->grad.size() != p->size()) p->zero_grad();
            for (size_t j = 0; j < p->size(); ++j) {
                double g = p->grad[j];
                p->at(j) -= lr_ * wd_ * p->at(j);              // decoupled decay
                m_[i]->at(j) = beta1_ * m_[i]->at(j) + (1.0 - beta1_) * g;
                v_[i]->at(j) = beta2_ * v_[i]->at(j) + (1.0 - beta2_) * g * g;
                double mh = m_[i]->at(j) / bc1;
                double vh = v_[i]->at(j) / bc2;
                p->at(j) -= lr_ * mh / (std::sqrt(vh) + eps_);
            }
        }
    }
};

} // namespace mznn
