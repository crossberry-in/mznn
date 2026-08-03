// mznn — Sequential container (nn.Sequential analog)
// Chains Modules: forward applies them in order, backward applies them in
// reverse. Parameter collection is delegated to Module::collect_parameters.
#pragma once

#include "module.hpp"
#include "linear.hpp"
#include "activations.hpp"
#include <memory>
#include <vector>
#include <stdexcept>

namespace mznn {

class Sequential : public Module {
public:
    void add(ModulePtr m) {
        layers_.push_back(m);
        register_module(std::to_string(layers_.size() - 1), m);
    }

    template <typename Mod, typename... Args>
    Mod* add(Args&&... args) {
        auto m = std::make_shared<Mod>(std::forward<Args>(args)...);
        add(m);
        return m.get();
    }

    // Convenience: append a Linear then an Activation by kind/string.
    Linear* add_linear(size_t in, size_t out) {
        return add<Linear>(in, out);
    }
    Activation* add_activation(const std::string& name) {
        return add<Activation>(name);
    }

    size_t num_layers() const { return layers_.size(); }
    ModulePtr operator[](size_t i) const { return layers_.at(i); }

    // Input features = first Linear's in_features; output features = last
    // Linear's out_features (activations/dropout don't change the feature dim).
    std::pair<size_t, size_t> io_sizes() const {
        size_t in = 0, out = 0;
        for (auto& m : layers_) {
            if (auto lin = std::dynamic_pointer_cast<Linear>(m)) {
                if (in == 0) in = lin->in_features();
                out = lin->out_features();
            }
        }
        return {in, out};
    }

    Tensor forward(const Tensor& input) override {
        Tensor x = input;
        for (auto& m : layers_) x = m->forward(x);
        return x;
    }

    Tensor backward(const Tensor& upstream_grad) override {
        Tensor g = upstream_grad;
        for (auto it = layers_.rbegin(); it != layers_.rend(); ++it)
            g = (*it)->backward(g);
        return g;
    }

private:
    std::vector<ModulePtr> layers_;
};

} // namespace mznn
