// mznn — C API implementation (the bridge every binding talks to).
#include "mznn/c_api.h"
#include "mznn/model.hpp"
#include "mznn/optim.hpp"
#include "mznn/loss.hpp"
#include <cstdlib>
#include <cstring>
#include <string>

using namespace mznn;

// thread-local error buffer
static thread_local std::string g_error;

static void set_error(const std::string& s) { g_error = s; }
const char* mznn_last_error(void) { return g_error.c_str(); }

extern "C" {

// ---- library ---------------------------------------------------------------
const char* mznn_version(void) { return "2.1.0"; }
void mznn_free(void* ptr) { std::free(ptr); }

// ---- model lifecycle ---------------------------------------------------------
mznn_model* mznn_model_new(void) {
    return reinterpret_cast<mznn_model*>(new Model());
}
void mznn_model_free(mznn_model* m) {
    delete reinterpret_cast<Model*>(m);
}

// ---- building -----------------------------------------------------------------
void mznn_model_add_linear(mznn_model* m, int in, int out) {
    reinterpret_cast<Model*>(m)->add_linear((size_t)in, (size_t)out);
}
void mznn_model_add_activation(mznn_model* m, const char* kind) {
    reinterpret_cast<Model*>(m)->add_activation(kind);
}
void mznn_model_add_dropout(mznn_model* m, double p) {
    reinterpret_cast<Model*>(m)->add_dropout(p);
}
int mznn_model_num_layers(mznn_model* m) {
    return (int)reinterpret_cast<Model*>(m)->num_layers();
}
int mznn_model_input_size(mznn_model* m) {
    auto io = reinterpret_cast<Model*>(m)->seq().io_sizes();
    return (int)io.first;
}
int mznn_model_output_size(mznn_model* m) {
    auto io = reinterpret_cast<Model*>(m)->seq().io_sizes();
    return (int)io.second;
}

// ---- mode --------------------------------------------------------------------
void mznn_model_train(mznn_model* m) { reinterpret_cast<Model*>(m)->train(); }
void mznn_model_eval(mznn_model* m)  { reinterpret_cast<Model*>(m)->eval(); }
int mznn_model_is_training(mznn_model* m) {
    return reinterpret_cast<Model*>(m)->is_training() ? 1 : 0;
}

// ---- forward / backward --------------------------------------------------------
int mznn_model_forward(mznn_model* m, const double* input,
                       int batch, int in_cols, double* out) {
    try {
        Tensor in((size_t)batch, (size_t)in_cols, false);
        std::memcpy(in.data(), input, in.size() * sizeof(double));
        Tensor o = reinterpret_cast<Model*>(m)->forward(in);
        std::memcpy(out, o.data(), o.size() * sizeof(double));
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}
int mznn_model_backward(mznn_model* m, const double* upstream_grad,
                        int batch, int out_cols) {
    try {
        Tensor g((size_t)batch, (size_t)out_cols, false);
        std::memcpy(g.data(), upstream_grad, g.size() * sizeof(double));
        reinterpret_cast<Model*>(m)->backward(g);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

// ---- parameters --------------------------------------------------------------
int mznn_model_num_params(mznn_model* m) {
    auto flat = reinterpret_cast<Model*>(m)->flatten_parameters();
    return (int)flat.size();
}
int mznn_model_get_params(mznn_model* m, double* out) {
    auto flat = reinterpret_cast<Model*>(m)->flatten_parameters();
    std::memcpy(out, flat.data(), flat.size() * sizeof(double));
    return (int)flat.size();
}
int mznn_model_set_params(mznn_model* m, const double* in) {
    auto flat = reinterpret_cast<Model*>(m)->flatten_parameters();
    // iterate the parameter tensors directly (shared_ptr) and write in order
    auto ps = reinterpret_cast<Model*>(m)->parameters();
    size_t k = 0;
    for (auto& p : ps)
        for (size_t i = 0; i < p.tensor->size(); ++i, ++k)
            p.tensor->at(i) = in[k];
    return (int)flat.size();
}
int mznn_model_num_grads(mznn_model* m) {
    auto flat = reinterpret_cast<Model*>(m)->flatten_grads();
    return (int)flat.size();
}
int mznn_model_get_grads(mznn_model* m, double* out) {
    auto flat = reinterpret_cast<Model*>(m)->flatten_grads();
    std::memcpy(out, flat.data(), flat.size() * sizeof(double));
    return (int)flat.size();
}
int mznn_model_zero_grad(mznn_model* m) {
    reinterpret_cast<Model*>(m)->zero_grad();
    return 0;
}

// ---- serialization --------------------------------------------------------------
char* mznn_model_to_json(mznn_model* m) {
    try {
        std::string s = reinterpret_cast<Model*>(m)->to_json();
        char* buf = (char*)std::malloc(s.size() + 1);
        std::memcpy(buf, s.c_str(), s.size() + 1);
        return buf;
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}
int mznn_model_from_json(mznn_model* m, const char* json) {
    try {
        reinterpret_cast<Model*>(m)->from_json(json);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

// ---- loss -----------------------------------------------------------------------
int mznn_loss(const char* kind, const double* out, int orows, int ocols,
              const double* target, int trows, int tcols,
              double* loss_value, double* grad) {
    try {
        Tensor o((size_t)orows, (size_t)ocols, false);
        std::memcpy(o.data(), out, o.size() * sizeof(double));
        Tensor t((size_t)trows, (size_t)tcols, false);
        std::memcpy(t.data(), target, t.size() * sizeof(double));
        LossResult r = loss_forward(parse_loss(kind), o, t);
        *loss_value = r.value;
        std::memcpy(grad, r.grad.data(), r.grad.size() * sizeof(double));
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

// ---- optimizers -----------------------------------------------------------------
mznn_optimizer* mznn_optim_new(mznn_model* m, const char* name,
                               double lr, double momentum,
                               double beta1, double beta2, double eps,
                               double weight_decay) {
    try {
        auto params = reinterpret_cast<Model*>(m)->parameters();
        std::string n = name;
        Optimizer* opt = nullptr;
        if (n == "sgd") {
            opt = new SGD(std::move(params), lr, 0.0, weight_decay);
        } else if (n == "sgd_momentum") {
            opt = new SGD(std::move(params), lr, momentum, weight_decay);
        } else if (n == "adam") {
            opt = new Adam(std::move(params), lr, beta1, beta2, eps, weight_decay);
        } else if (n == "adamw") {
            opt = new AdamW(std::move(params), lr, beta1, beta2, eps, weight_decay);
        } else {
            set_error("unknown optimizer: " + n);
            return nullptr;
        }
        return reinterpret_cast<mznn_optimizer*>(opt);
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}
void mznn_optim_free(mznn_optimizer* o) { delete reinterpret_cast<Optimizer*>(o); }
void mznn_optim_step(mznn_optimizer* o) { reinterpret_cast<Optimizer*>(o)->step(); }
void mznn_optim_zero_grad(mznn_optimizer* o) {
    reinterpret_cast<Optimizer*>(o)->zero_grad();
}
void mznn_optim_set_lr(mznn_optimizer* o, double lr) {
    reinterpret_cast<Optimizer*>(o)->set_lr(lr);
}
double mznn_optim_lr(mznn_optimizer* o) {
    return reinterpret_cast<Optimizer*>(o)->lr();
}

} // extern "C"
