# mznn — Julia binding (PyTorch-like).
#
# This is a *thin FFI binding*: every call goes to the shared C++ engine
# (libmznn.so) via Julia's native `ccall`. No neural network logic is
# reimplemented here. The API mirrors the Python/JS frontends.
#
#   using .mznn
#   model = mznn.Sequential([mznn.Linear(2,8), mznn.Tanh(), mznn.Linear(8,1)])
#   loss  = mznn.MSELoss()
#   opt   = mznn.Adam(mznn.parameters(model), lr=0.02)
#   for epoch in 1:2000
#       pred = mznn.forward(model, X)
#       l    = loss(pred, y)
#       mznn.zero_grad!(opt)
#       mznn.backward!(model, mznn.grad(l))
#       mznn.step!(opt)
#   end
module mznn

using Libdl

const LIB = if haskey(ENV, "MZNN_LIB")
    ENV["MZNN_LIB"]
else
    joinpath(@__DIR__, "..", "core", "build", "libmznn.so")
end

# ------------------------------------------------------------------ C API
c(model, f, rt, argt) = ccall((f, LIB), rt, argt, model)

model_new()        = ccall((:mznn_model_new, LIB), Ptr{Cvoid}, ())
model_free(m)      = ccall((:mznn_model_free, LIB), Cvoid, (Ptr{Cvoid},), m)
add_linear(m, i, o)= ccall((:mznn_model_add_linear, LIB), Cvoid, (Ptr{Cvoid}, Cint, Cint), m, i, o)
add_act(m, kind)   = ccall((:mznn_model_add_activation, LIB), Cvoid, (Ptr{Cvoid}, Cstring), m, kind)
add_drop(m, p)     = ccall((:mznn_model_add_dropout, LIB), Cvoid, (Ptr{Cvoid}, Cdouble), m, p)
model_train(m)     = ccall((:mznn_model_train, LIB), Cvoid, (Ptr{Cvoid},), m)
model_eval(m)      = ccall((:mznn_model_eval, LIB), Cvoid, (Ptr{Cvoid},), m)
output_size(m)     = ccall((:mznn_model_output_size, LIB), Cint, (Ptr{Cvoid},), m)
input_size(m)      = ccall((:mznn_model_input_size, LIB), Cint, (Ptr{Cvoid},), m)
num_params(m)      = ccall((:mznn_model_num_params, LIB), Cint, (Ptr{Cvoid},), m)
num_grads(m)       = ccall((:mznn_model_num_grads, LIB), Cint, (Ptr{Cvoid},), m)
zero_grad(m)       = ccall((:mznn_model_zero_grad, LIB), Cint, (Ptr{Cvoid},), m)

function model_forward(m, x::Matrix{Float64})
    batch, in_cols = size(x)
    oc = output_size(m)
    out = zeros(Float64, batch, oc)
    rc = ccall((:mznn_model_forward, LIB), Cint,
               (Ptr{Cvoid}, Ptr{Cdouble}, Cint, Cint, Ptr{Cdouble}),
               m, x, batch, in_cols, out)
    rc < 0 && error("mznn forward failed")
    return out
end

function model_backward(m, g::Matrix{Float64})
    batch, oc = size(g)
    rc = ccall((:mznn_model_backward, LIB), Cint,
               (Ptr{Cvoid}, Ptr{Cdouble}, Cint, Cint), m, g, batch, oc)
    rc < 0 && error("mznn backward failed")
end

function get_params(m)
    n = num_params(m)
    buf = zeros(Float64, n)
    ccall((:mznn_model_get_params, LIB), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), m, buf)
    return buf
end
function set_params(m, vals::Vector{Float64})
    ccall((:mznn_model_set_params, LIB), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), m, vals)
end
function get_grads(m)
    n = num_grads(m)
    buf = zeros(Float64, n)
    ccall((:mznn_model_get_grads, LIB), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), m, buf)
    return buf
end

function compute_loss(kind, out::Matrix{Float64}, tgt::Matrix{Float64})
    or, oc = size(out)
    tr, tc = size(tgt)
    val = zeros(Float64, 1)
    grad = zeros(Float64, or, oc)
    rc = ccall((:mznn_loss, LIB), Cint,
               (Cstring, Ptr{Cdouble}, Cint, Cint, Ptr{Cdouble}, Cint, Cint, Ptr{Cdouble}, Ptr{Cdouble}),
               kind, out, or, oc, tgt, tr, tc, val, grad)
    rc < 0 && error("mznn loss failed")
    return val[1], grad
end

function optim_new(m, name, lr, momentum, beta1, beta2, eps, wd)
    ccall((:mznn_optim_new, LIB), Ptr{Cvoid},
          (Ptr{Cvoid}, Cstring, Cdouble, Cdouble, Cdouble, Cdouble, Cdouble, Cdouble),
          m, name, lr, momentum, beta1, beta2, eps, wd)
end
optim_step(o)    = ccall((:mznn_optim_step, LIB), Cvoid, (Ptr{Cvoid},), o)
optim_zero(o)    = ccall((:mznn_optim_zero_grad, LIB), Cvoid, (Ptr{Cvoid},), o)
optim_free(o)    = ccall((:mznn_optim_free, LIB), Cvoid, (Ptr{Cvoid},), o)

function to_json(m)
    s = ccall((:mznn_model_to_json, LIB), Cstring, (Ptr{Cvoid},), m)
    s == C_NULL && error("mznn to_json failed")
    return unsafe_string(s)
end
function from_json!(m, js::String)
    rc = ccall((:mznn_model_from_json, LIB), Cint, (Ptr{Cvoid}, Cstring), m, js)
    rc < 0 && error("mznn from_json failed")
end

# ------------------------------------------------------------------ types
mutable struct Linear
    in_features::Int
    out_features::Int
    has_bias::Bool
end
Linear(i::Integer, o::Integer, b::Bool=true) = Linear(Int(i), Int(o), b)

mutable struct Activation
    name::String
end
struct ReLU end
struct Tanh end
struct Sigmoid end
struct LeakyReLU end
struct GELU end
struct SiLU end
struct Softmax end
act_name(::ReLU)= "relu"; act_name(::Tanh)= "tanh"; act_name(::Sigmoid)= "sigmoid"
act_name(::LeakyReLU)= "leaky_relu"; act_name(::GELU)= "gelu"; act_name(::SiLU)= "silu"
act_name(::Softmax)= "softmax"

mutable struct Dropout
    p::Float64
end

mutable struct Sequential
    _layers::Vector{Any}
    _c::Union{Ptr{Cvoid}, Nothing}
    function Sequential(layers::Vector)
        s = new(layers, nothing)
        return s
    end
end

mutable struct Loss
    value::Float64
    grad::Matrix{Float64}
    model::Any
end

mutable struct _Criterion
    kind::String
end

mutable struct Optimizer
    _c::Union{Ptr{Cvoid}, Nothing}
    lr::Float64
end

# ------------------------------------------------------------------ build
function _ensure!(s::Sequential)
    s._c === nothing || return s._c
    m = model_new()
    for l in s._layers
        if l isa Linear
            add_linear(m, l.in_features, l.out_features)
        elseif l isa Activation
            add_act(m, l.name)
        elseif l isa ReLU || l isa Tanh || l isa Sigmoid || l isa LeakyReLU ||
               l isa GELU || l isa SiLU || l isa Softmax
            add_act(m, act_name(l))
        elseif l isa Dropout
            add_drop(m, l.p)
        else
            error("mznn: unsupported layer")
        end
    end
    model_train(m)
    s._c = m
    return m
end

function parameters(s::Sequential)
    _ensure!(s)
    return s
end

function forward(s::Sequential, x::AbstractMatrix)
    x = Matrix{Float64}(x)
    m = _ensure!(s)
    out = model_forward(m, x)
    return out
end

function backward!(s::Sequential, g::AbstractMatrix)
    m = _ensure!(s)
    model_backward(m, Matrix{Float64}(g))
end

function zero_grad!(s::Sequential)
    s._c === nothing || zero_grad(s._c)
end

train!(s::Sequential) = (s._c === nothing || model_train(s._c); s)
eval!(s::Sequential)  = (s._c === nothing || model_eval(s._c); s)

# ------------------------------------------------------------------ loss
(c::_Criterion)(out::AbstractMatrix, tgt::AbstractMatrix) = begin
    val, g = compute_loss(c.kind, Matrix{Float64}(out), Matrix{Float64}(tgt))
    Loss(val, g, nothing)
end
MSELoss() = _Criterion("mse")
CrossEntropyLoss() = _Criterion("cross_entropy")
BCELoss() = _Criterion("binary_cross_entropy")

loss_value(l::Loss) = l.value
grad(l::Loss) = l.grad

# ------------------------------------------------------------------ optim
function Adam(params, lr=0.001; betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    m = _ensure!(params)
    o = optim_new(m, "adam", Float64(lr), 0.0, betas[1], betas[2], eps, weight_decay)
    Optimizer(o, Float64(lr))
end
function SGD(params, lr=0.01; momentum=0.0, weight_decay=0.0)
    m = _ensure!(params)
    name = momentum > 0 ? "sgd_momentum" : "sgd"
    o = optim_new(m, name, Float64(lr), Float64(momentum), 0.9, 0.999, 1e-8, weight_decay)
    Optimizer(o, Float64(lr))
end
function AdamW(params, lr=0.001; betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    m = _ensure!(params)
    o = optim_new(m, "adamw", Float64(lr), 0.0, betas[1], betas[2], eps, weight_decay)
    Optimizer(o, Float64(lr))
end
step!(o::Optimizer) = optim_step(o._c)
zero_grad!(o::Optimizer) = optim_zero(o._c)

# ------------------------------------------------------------------ io
function save(s::Sequential, path::String)
    open(path, "w") do f
        write(f, to_json(_ensure!(s)))
    end
end
function load!(s::Sequential, path::String)
    from_json!(_ensure!(s), read(path, String))
    return s
end

export Sequential, Linear, ReLU, Tanh, Sigmoid, LeakyReLU, GELU, SiLU, Softmax,
       Dropout, MSELoss, CrossEntropyLoss, BCELoss, Adam, SGD, AdamW,
       forward, backward!, step!, zero_grad!, train!, eval!, parameters,
       save, load!, loss_value, grad

end # module
