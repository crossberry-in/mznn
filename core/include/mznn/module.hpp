// mznn — Module base class (nn.Module analog)
// A Module is any differentiable building block with a forward pass, a
// backward pass, a list of (named) parameter Tensors, and optional
// sub-modules. It is the foundation of the whole engine.
//
// The design intentionally mirrors PyTorch's nn.Module:
//   - forward(input) -> output
//   - backward(upstream_grad) -> grad wrt input  (chain rule)
//   - parameters() yields Tensors with .grad filled by backward()
//   - train() / eval() toggle behaviour (dropout)
//
// Parameters are held by shared_ptr so that a Module, its optimizer and the
// serialization layer all observe and mutate the SAME underlying tensor.
#pragma once

#include "tensor.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace mznn {

class Module;

using ModulePtr = std::shared_ptr<Module>;

struct Parameter {
    std::string name;
    std::shared_ptr<Tensor> tensor;
};

class Module {
public:
    Module() = default;
    virtual ~Module() = default;

    // ---- core interface ----------------------------------------------------
    virtual Tensor forward(const Tensor& input) = 0;
    virtual Tensor backward(const Tensor& upstream_grad) = 0;

    // ---- mode --------------------------------------------------------------
    virtual void train()  { set_mode(true); }
    virtual void eval()   { set_mode(false); }
    bool is_training() const { return training_; }

    // ---- parameters --------------------------------------------------------
    virtual void collect_parameters(std::vector<Parameter>& out,
                                    const std::string& prefix = "") {
        for (auto& p : params_) out.push_back(Parameter{prefix + p.name, p.tensor});
        for (auto& kv : modules_) kv.second->collect_parameters(out, prefix + kv.first + ".");
    }
    std::vector<Parameter> parameters() {
        std::vector<Parameter> out;
        collect_parameters(out);
        return out;
    }
    void zero_grad() {
        for (auto& p : params_) p.tensor->zero_grad();
        for (auto& kv : modules_) kv.second->zero_grad();
    }

    void register_parameter(const std::string& name, std::shared_ptr<Tensor> t) {
        params_.push_back(Parameter{name, t});
    }
    void register_module(const std::string& name, ModulePtr m) {
        modules_[name] = m;
    }
    std::vector<ModulePtr> children() const {
        std::vector<ModulePtr> out;
        for (auto& kv : modules_) out.push_back(kv.second);
        return out;
    }

protected:
    void set_mode(bool tr) {
        training_ = tr;
        for (auto& kv : modules_) kv.second->set_mode(tr);
    }

    bool training_ = true;
    std::vector<Parameter> params_;
    std::unordered_map<std::string, ModulePtr> modules_;
};

} // namespace mznn
