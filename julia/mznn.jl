# ============================================================
# mznn.jl — Mozhi Neural Network (Julia Implementation)
# Feedforward MLP with backpropagation, no external deps
# ============================================================

module mznn

# ============================================================
# Activation Functions
# ============================================================

function sigmoid(x::Float64)
    if x < -500; x = -500.0 end
    if x > 500; x = 500.0 end
    return 1.0 / (1.0 + exp(-x))
end

function sigmoid_deriv(x::Float64)
    s = sigmoid(x)
    return s * (1.0 - s)
end

function relu(x::Float64)
    return x > 0 ? x : 0.0
end

function relu_deriv(x::Float64)
    return x > 0 ? 1.0 : 0.0
end

function softmax(xs::Vector{Float64})
    mx = maximum(xs)
    exps = [exp(x - mx) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]
end

# ============================================================
# Neural Network Type
# ============================================================

mutable struct NeuralNetwork
    layers::Vector{Int}
    weights::Vector{Matrix{Float64}}
    biases::Vector{Vector{Float64}}
    activation::String
    learning_rate::Float64
    z_values::Vector{Vector{Float64}}
    a_values::Vector{Vector{Float64}}
end

function NeuralNetwork(layers::Vector{Int}; activation="sigmoid", lr=0.01)
    weights = Matrix{Float64}[]
    biases = Vector{Float64}[]
    
    for i in 1:(length(layers)-1)
        limit = sqrt(2.0 / layers[i])
        w = randn(layers[i], layers[i+1]) * limit
        b = zeros(layers[i+1])
        push!(weights, w)
        push!(biases, b)
    end
    
    return NeuralNetwork(layers, weights, biases, activation, lr, Float64[], Float64[])
end

function activate(nn::NeuralNetwork, x::Float64)
    if nn.activation == "sigmoid"; return sigmoid(x) end
    if nn.activation == "relu"; return relu(x) end
    if nn.activation == "tanh"; return tanh(x) end
    return sigmoid(x)
end

function activate_deriv(nn::NeuralNetwork, x::Float64)
    if nn.activation == "sigmoid"; return sigmoid_deriv(x) end
    if nn.activation == "relu"; return relu_deriv(x) end
    if nn.activation == "tanh"; return 1.0 - tanh(x)^2 end
    return sigmoid_deriv(x)
end

# ============================================================
# Forward Pass
# ============================================================

function forward(nn::NeuralNetwork, input::Vector{Float64})
    empty!(nn.z_values)
    empty!(nn.a_values)
    push!(nn.a_values, copy(input))
    
    a = copy(input)
    for i in 1:length(nn.weights)
        z = nn.weights[i]' * a .+ nn.biases[i]
        push!(nn.z_values, copy(z))
        a = [activate(nn, zi) for zi in z]
        push!(nn.a_values, copy(a))
    end
    return a
end

# ============================================================
# Backward Pass
# ============================================================

function backward!(nn::NeuralNetwork, input::Vector{Float64}, target::Vector{Float64})
    output = forward(nn, input)
    n_layers = length(nn.weights)
    
    # Output layer delta
    deltas = [Vector{Float64}() for _ in 1:n_layers]
    for j in 1:length(output)
        error = output[j] - target[j]
        deltas[n_layers] = push!(deltas[n_layers], error * activate_deriv(nn, nn.z_values[n_layers][j]))
    end
    
    # Hidden layers
    for i in (n_layers-1):-1:1
        for j in 1:nn.layers[i+1]
            error = 0.0
            for k in 1:nn.layers[i+2]
                error += deltas[i+1][k] * nn.weights[i+1][j, k]
            end
            push!(deltas[i], error * activate_deriv(nn, nn.z_values[i][j]))
        end
    end
    
    # Update weights and biases
    for i in 1:n_layers
        for j in 1:nn.layers[i+1]
            for k in 1:nn.layers[i]
                nn.weights[i][k, j] -= nn.learning_rate * deltas[i][j] * nn.a_values[i][k]
            end
            nn.biases[i][j] -= nn.learning_rate * deltas[i][j]
        end
    end
end

# ============================================================
# Train
# ============================================================

function train!(nn::NeuralNetwork, X::Vector{Vector{Float64}}, y::Vector{Vector{Float64}}, epochs::Int; verbose=true)
    n = length(X)
    for epoch in 0:(epochs-1)
        total_loss = 0.0
        correct = 0
        
        order = shuffle(1:n)
        for idx in order
            backward!(nn, X[idx], y[idx])
            pred = forward(nn, X[idx])
            for j in 1:length(pred)
                total_loss += (pred[j] - y[idx][j])^2
            end
            if length(pred) == 1
                p = pred[1] >= 0.5 ? 1 : 0
                t = y[idx][1] >= 0.5 ? 1 : 0
                if p == t; correct += 1 end
            end
        end
        
        total_loss /= n
        acc = correct / n
        
        if verbose && (epoch % max(1, epochs ÷ 10) == 0 || epoch == epochs - 1)
            println("Epoch $epoch/$epochs — loss: $(round(total_loss, digits=6)) — acc: $(round(acc, digits=4))")
        end
    end
end

# ============================================================
# Predict
# ============================================================

function predict(nn::NeuralNetwork, input::Vector{Float64})
    return forward(nn, input)
end

# ============================================================
# XOR Demo
# ============================================================

function run_demo()
    println("=== mznn: XOR Demo (Julia) ===")
    
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    y = [[0.0], [1.0], [1.0], [0.0]]
    
    nn = NeuralNetwork([2, 4, 1], activation="tanh", lr=0.5)
    println("Layers: [2, 4, 1], Activation: tanh, LR: 0.5")
    println()
    println("Training...")
    
    train!(nn, X, y, 2000, verbose=true)
    
    println()
    println("Results:")
    for i in 1:length(X)
        pred = predict(nn, X[i])
        println("  $(X[i]) -> $(round(pred[1], digits=4)) (expected $(y[i][1]))")
    end
end

end # module

# Run demo if executed directly
if abspath(PROGRAM_FILE) == @__FILE__
    mznn.run_demo()
end
