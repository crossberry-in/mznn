// mznn — C++ core self-test
// Verifies forward shapes, XOR training end-to-end, gradient flow, and
// JSON round-tripping. Run via `make test`.
#include "mznn/model.hpp"
#include "mznn/loss.hpp"
#include "mznn/optim.hpp"
#include "mznn/serialize.hpp"
#include <iostream>
#include <cassert>
#include <cmath>

using namespace mznn;

static int failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cout << "FAIL: " << msg << "\n"; ++failures; } } while(0)

Tensor xor_input(int row) {
    Tensor x(1, 2, true);
    x(0,0) = (row & 2) ? 1.0 : 0.0;
    x(0,1) = (row & 1) ? 1.0 : 0.0;
    return x;
}
double xor_target(int row) {
    int a = (row & 2) ? 1 : 0, b = (row & 1) ? 1 : 0;
    return (a != b) ? 1.0 : 0.0;
}

int main() {
    // --- shapes ---
    Model m;
    m.add_linear(2, 8);
    m.add_activation("tanh");
    m.add_linear(8, 1);
    CHECK(m.input_size() == 2, "input size");
    CHECK(m.output_size() == 1, "output size");
    Tensor in(4, 2, true);
    Tensor out = m.forward(in);
    CHECK(out.rows() == 4 && out.cols() == 1, "forward shape");

    // --- train XOR with Adam ---
    m.train();
    auto params = m.parameters();
    CHECK(params.size() == 4, "param count (2x weight+bias)");
    Adam opt(m.parameters(), 0.02);
    Tensor X(4, 2, true);
    X(0,0)=0; X(0,1)=0; X(1,0)=0; X(1,1)=1; X(2,0)=1; X(2,1)=0; X(3,0)=1; X(3,1)=1;
    Tensor y(4, 1, true);
    y(0,0)=0; y(1,0)=1; y(2,0)=1; y(3,0)=0;

    double last_loss = 1e9;
    for (int ep = 0; ep < 2000; ++ep) {
        auto pred = m.forward(X);
        auto r = loss_forward(LossKind::MSE, pred, y);
        last_loss = r.value;
        m.zero_grad();
        m.backward(r.grad);
        opt.step();
    }
    std::cout << "XOR final loss = " << last_loss << "\n";
    CHECK(last_loss < 0.01, "XOR loss converged");

    // predictions round to correct class
    m.eval();
    auto pred = m.forward(X);
    int correct = 0;
    for (int i = 0; i < 4; ++i) correct += ((pred(i,0) > 0.5) == (y(i,0) > 0.5));
    CHECK(correct == 4, "XOR accuracy 4/4");

    // --- gradient check: numerical gradient vs backprop for a tiny net ---
    Model g;
    g.add_linear(2, 3);
    g.add_activation("relu");
    g.add_linear(3, 1);
    g.eval();
    Tensor xi(2, 2, true);
    xi(0,0)=0.3; xi(0,1)=-0.5; xi(1,0)=1.0; xi(1,1)=0.7;
    Tensor yt(2, 1, true); yt(0,0)=0.6; yt(1,0)=-0.2;

    auto r0 = loss_forward(LossKind::MSE, g.forward(xi), yt);
    g.zero_grad();
    g.backward(r0.grad);
    auto ana = g.flatten_grads();

    auto params_g = g.parameters();
    std::vector<double> p0;
    for (auto& p : params_g) for (size_t i=0;i<p.tensor->size();++i) p0.push_back(p.tensor->at(i));
    const double h = 1e-5;
    std::vector<double> num(ana.size());
    size_t k = 0;
    for (auto& p : params_g) {
        for (size_t i = 0; i < p.tensor->size(); ++i, ++k) {
            double orig = p.tensor->at(i);
            p.tensor->at(i) = orig + h;
            double lp = loss_forward(LossKind::MSE, g.forward(xi), yt).value;
            p.tensor->at(i) = orig - h;
            double lm = loss_forward(LossKind::MSE, g.forward(xi), yt).value;
            num[k] = (lp - lm) / (2.0 * h);
            p.tensor->at(i) = orig;
        }
    }
    double maxerr = 0.0;
    for (size_t i = 0; i < ana.size(); ++i) maxerr = std::max(maxerr, std::fabs(ana[i]-num[i]));
    std::cout << "max gradient error = " << maxerr << "\n";
    CHECK(maxerr < 1e-5, "gradient check passes");

    // --- JSON round trip ---
    std::string json = g.to_json();
    std::cout << "json length = " << json.size() << "\n";
    Model g2;
    g2.from_json(json);
    auto a1 = g.flatten_parameters(), a2 = g2.flatten_parameters();
    CHECK(a1 == a2, "params preserved across serialization");
    auto r1 = loss_forward(LossKind::MSE, g.forward(xi), yt);
    auto r2 = loss_forward(LossKind::MSE, g2.forward(xi), yt);
    CHECK(std::fabs(r1.value - r2.value) < 1e-9, "loaded model matches forward");

    if (failures == 0) { std::cout << "ALL CORE TESTS PASSED\n"; return 0; }
    std::cout << failures << " CORE TEST(S) FAILED\n";
    return 1;
}
