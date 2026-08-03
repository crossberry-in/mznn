// mznn — Stable C API
// This is the single interface through which every language binding
// (Python, Julia, JavaScript, Mozhi) talks to the C++ engine. The API is
// deliberately small and uses only C types so it can be consumed via
// ctypes/FFI without any C++ awareness.
//
// Convention:
//   - Flat buffers are row-major doubles.
//   - Functions that return char* / double* return memory that must be
//     released with mznn_free().
//   - On failure, functions set a thread-local error string retrievable via
//     mznn_last_error() and typically return -1 / NULL.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/* opaque handles */
typedef struct mznn_model_t     mznn_model;
typedef struct mznn_optimizer_t mznn_optimizer;

/* ---- library ------------------------------------------------------------ */
const char* mznn_version(void);
const char* mznn_last_error(void);
void        mznn_free(void* ptr);

/* ---- model lifecycle ----------------------------------------------------- */
mznn_model* mznn_model_new(void);
void        mznn_model_free(mznn_model* m);

/* ---- building ------------------------------------------------------------ */
void mznn_model_add_linear(mznn_model* m, int in, int out);
void mznn_model_add_activation(mznn_model* m, const char* kind);
void mznn_model_add_dropout(mznn_model* m, double p);
int  mznn_model_num_layers(mznn_model* m);
int  mznn_model_input_size(mznn_model* m);
int  mznn_model_output_size(mznn_model* m);

/* ---- mode ---------------------------------------------------------------- */
void mznn_model_train(mznn_model* m);
void mznn_model_eval(mznn_model* m);
int  mznn_model_is_training(mznn_model* m);

/* ---- forward / backward -------------------------------------------------- */
/* forward: input is [batch x in_cols]. Writes batch*out_cols doubles into
   `out`. Caller must allocate out with batch * mznn_model_output_size(). */
int mznn_model_forward(mznn_model* m, const double* input,
                       int batch, int in_cols, double* out);
/* backward: upstream_grad is [batch x out_cols]. Fills param grads. */
int mznn_model_backward(mznn_model* m, const double* upstream_grad,
                        int batch, int out_cols);

/* ---- parameters ---------------------------------------------------------- */
int mznn_model_num_params(mznn_model* m);
/* Fill `out` (size = num_params) with parameter values; returns count. */
int mznn_model_get_params(mznn_model* m, double* out);
int mznn_model_set_params(mznn_model* m, const double* in);
int mznn_model_num_grads(mznn_model* m);
int mznn_model_get_grads(mznn_model* m, double* out);
int mznn_model_zero_grad(mznn_model* m);

/* ---- serialization ------------------------------------------------------- */
/* Returns a malloc'd JSON string (free with mznn_free). NULL on error. */
char* mznn_model_to_json(mznn_model* m);
int   mznn_model_from_json(mznn_model* m, const char* json);

/* ---- loss ---------------------------------------------------------------- */
/* Computes scalar loss and its gradient w.r.t. `out`.
   `kind`: "mse" | "cross_entropy" | "binary_cross_entropy".
   `grad` must be pre-allocated to orows*ocols doubles. */
int mznn_loss(const char* kind, const double* out, int orows, int ocols,
              const double* target, int trows, int tcols,
              double* loss_value, double* grad);

/* ---- optimizers ---------------------------------------------------------- */
/* name: "sgd" | "sgd_momentum" | "adam" | "adamw".
   Unused hyperparameters may be passed as 0. */
mznn_optimizer* mznn_optim_new(mznn_model* m, const char* name,
                               double lr, double momentum,
                               double beta1, double beta2, double eps,
                               double weight_decay);
void mznn_optim_free(mznn_optimizer* o);
void mznn_optim_step(mznn_optimizer* o);
void mznn_optim_zero_grad(mznn_optimizer* o);
void mznn_optim_set_lr(mznn_optimizer* o, double lr);
double mznn_optim_lr(mznn_optimizer* o);

#ifdef __cplusplus
}
#endif
