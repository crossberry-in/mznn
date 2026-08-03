# mznn — Julia example (PyTorch-like API, driven by the C++ engine via ccall).
include(joinpath(@__DIR__, "..", "mznn.jl"))
using .mznn

X = [0.0 0.0; 0.0 1.0; 1.0 0.0; 1.0 1.0]'        # (4 x 2)
y = [0.0 1.0 1.0 0.0]'                            # (4 x 1)

model = mznn.Sequential([mznn.Linear(2, 8), mznn.Tanh(), mznn.Linear(8, 1)])
lossfn = mznn.MSELoss()
opt = mznn.Adam(mznn.parameters(model), lr=0.02)

mznn.train!(model)
for epoch in 1:2000
    pred = mznn.forward(model, X)
    l = lossfn(pred, y)
    mznn.zero_grad!(opt)
    mznn.backward!(model, mznn.grad(l))
    mznn.step!(opt)
end

mznn.eval!(model)
out = mznn.forward(model, X)
println("XOR predictions: ", round.(out, digits=3))
acc = count(out[i, 1] > 0.5 ? y[i, 1] == 1 : y[i, 1] == 0 for i in 1:4)
println("accuracy: ", acc, "/4")
