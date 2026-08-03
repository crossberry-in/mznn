// mznn — Command-line interface + line-JSON serve bridge.
//
// Modes:
//   mznn --version                print core version
//   mznn --info                   print architecture info
//   mznn --demo                   train XOR and report accuracy
//   mznn --train data.csv EPOCHS  train an MLP on a CSV (last col = target)
//   mznn --predict model.json ROW...   predict with a saved model
//   mznn --serve                  read line-delimited JSON commands (bindings)
//
// --serve is the text protocol through which languages without native FFI
// (Mozhi, and a portable fallback for others) talk to the single engine.
#include "mznn/model.hpp"
#include "mznn/loss.hpp"
#include "mznn/optim.hpp"
#include "mznn/serialize.hpp"
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <fstream>
#include <cmath>

using namespace mznn;

static const char* MZNN_VERSION = "2.1.0";

static std::string tensor_to_json(const Tensor& t) {
    std::ostringstream os;
    os << "[";
    for (size_t r = 0; r < t.rows(); ++r) {
        if (r) os << ",";
        os << "[";
        for (size_t c = 0; c < t.cols(); ++c) {
            if (c) os << ",";
            os << d2s(t(r, c));
        }
        os << "]";
    }
    os << "]";
    return os.str();
}

static void run_demo() {
    Model m;
    m.add_linear(2, 8);
    m.add_activation("tanh");
    m.add_linear(8, 1);
    Tensor X(4, 2, true), y(4, 1, true);
    X(0,0)=0;X(0,1)=0; X(1,0)=0;X(1,1)=1; X(2,0)=1;X(2,1)=0; X(3,0)=1;X(3,1)=1;
    y(0,0)=0;y(1,0)=1; y(2,0)=1;y(3,0)=0;
    Adam opt(m.parameters(), 0.02);
    m.train();
    double loss = 1.0;
    for (int ep = 0; ep < 3000; ++ep) {
        auto pred = m.forward(X);
        auto r = loss_forward(LossKind::MSE, pred, y);
        loss = r.value;
        m.zero_grad();
        m.backward(r.grad);
        opt.step();
    }
    m.eval();
    auto pred = m.forward(X);
    int acc = 0;
    for (int i = 0; i < 4; ++i) acc += ((pred(i,0) > 0.5) == (y(i,0) > 0.5));
    std::cout << "XOR demo: loss=" << loss << " accuracy=" << acc << "/4\n";
}

// --------------------------- serve protocol --------------------------------
static void serve() {
    std::string line;
    std::shared_ptr<Model> model;
    std::shared_ptr<Optimizer> opt;

    auto respond = [](const std::string& s) { std::cout << s << "\n" << std::flush; };

    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        Json cmd = parse_json(line);
        std::string op = cmd.get_str("cmd");

        try {
            if (op == "exit") { respond("{\"ok\":true}"); break; }

            else if (op == "create") {
                model = std::make_shared<Model>();
                opt = nullptr;
                respond("{\"ok\":true}");
            }
            else if (op == "add_linear") {
                model->add_linear((size_t)cmd.get_num("in"), (size_t)cmd.get_num("out"));
                respond("{\"ok\":true}");
            }
            else if (op == "add_activation") {
                model->add_activation(cmd.get_str("kind"));
                respond("{\"ok\":true}");
            }
            else if (op == "add_dropout") {
                model->add_dropout(cmd.get_num("p"));
                respond("{\"ok\":true}");
            }
            else if (op == "train") { model->train(); respond("{\"ok\":true}"); }
            else if (op == "eval")  { model->eval();  respond("{\"ok\":true}"); }
            else if (op == "forward") {
                auto* inp = cmd.get_arr("input");
                int rows = (int)cmd.get_num("batch"), cols = (int)cmd.get_num("cols");
                Tensor x(rows, cols, true);
                for (int r = 0; r < rows; ++r) {
                    auto row = (*inp)[r].arr;
                    for (int c = 0; c < cols; ++c) x(r, c) = row[c].num;
                }
                Tensor o = model->forward(x);
                respond("{\"ok\":true,\"out\":" + tensor_to_json(o) + "}");
            }
            else if (op == "loss") {
                auto* o = cmd.get_arr("output"); auto* t = cmd.get_arr("target");
                int rows = (int)cmd.get_num("batch"), cols = (int)cmd.get_num("cols");
                Tensor out(rows, cols, true), tgt(rows, cols, true);
                for (int r = 0; r < rows; ++r) {
                    for (int c = 0; c < cols; ++c) {
                        out(r, c) = (*o)[r].arr[c].num;
                        tgt(r, c) = (*t)[r].arr[c].num;
                    }
                }
                auto r = loss_forward(parse_loss(cmd.get_str("kind")), out, tgt);
                // stash gradient for backward
                respond("{\"ok\":true,\"loss\":" + d2s(r.value) + ",\"grad\":" + tensor_to_json(r.grad) + "}");
            }
            else if (op == "backward") {
                auto* g = cmd.get_arr("grad");
                int rows = (int)cmd.get_num("batch"), cols = (int)cmd.get_num("cols");
                Tensor gr(rows, cols, true);
                for (int r = 0; r < rows; ++r)
                    for (int c = 0; c < cols; ++c) gr(r, c) = (*g)[r].arr[c].num;
                model->backward(gr);
                respond("{\"ok\":true}");
            }
            else if (op == "optimizer") {
                std::string name = cmd.get_str("name");
                double lr = cmd.get_num("lr", 0.01);
                auto params = model->parameters();
                if (name == "sgd") opt = std::make_shared<SGD>(std::move(params), lr, 0.0, 0.0);
                else if (name == "sgd_momentum") opt = std::make_shared<SGD>(std::move(params), lr, cmd.get_num("momentum", 0.9), 0.0);
                else if (name == "adam") opt = std::make_shared<Adam>(std::move(params), lr, cmd.get_num("beta1",0.9), cmd.get_num("beta2",0.999), cmd.get_num("eps",1e-8), 0.0);
                else if (name == "adamw") opt = std::make_shared<AdamW>(std::move(params), lr, cmd.get_num("beta1",0.9), cmd.get_num("beta2",0.999), cmd.get_num("eps",1e-8), cmd.get_num("weight_decay",1e-2));
                else throw std::runtime_error("unknown optimizer: " + name);
                respond("{\"ok\":true}");
            }
            else if (op == "step") { opt->step(); respond("{\"ok\":true}"); }
            else if (op == "zero_grad") { opt->zero_grad(); respond("{\"ok\":true}"); }
            else if (op == "params") {
                auto ps = model->parameters();
                std::ostringstream os;
                os << "{\"ok\":true,\"params\":[";
                bool f = true;
                for (auto& p : ps)
                    for (size_t i = 0; i < p.tensor->size(); ++i) {
                        if (!f) os << ","; f = false;
                        os << d2s(p.tensor->at(i));
                    }
                os << "]}";
                respond(os.str());
            }
            else if (op == "to_json") {
                respond("{\"ok\":true,\"json\":" + json_escape(model->to_json()) + "}");
            }
            else if (op == "from_json") {
                model->from_json(cmd.get_str("json"));
                respond("{\"ok\":true}");
            }
            else {
                respond("{\"ok\":false,\"error\":\"unknown cmd\"}");
            }
        } catch (const std::exception& e) {
            respond("{\"ok\":false,\"error\":" + json_escape(e.what()) + "}");
        }
    }
}

static std::vector<std::vector<double>> read_csv(const std::string& path) {
    std::ifstream f(path);
    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::vector<double> row;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) row.push_back(std::atof(cell.c_str()));
        rows.push_back(row);
    }
    return rows;
}

static void run_train(const std::string& csv, int epochs, const std::string& arch,
                      const std::string& act, const std::string& optim_name) {
    auto data = read_csv(csv);
    size_t in = data[0].size() - 1;
    Tensor X(data.size(), in, true), y(data.size(), 1, true);
    for (size_t r = 0; r < data.size(); ++r) {
        for (size_t c = 0; c < in; ++c) X(r, c) = data[r][c];
        y(r, 0) = data[r][in];
    }
    Model m;
    // arch like "8,4" (hidden sizes), output 1
    int prev = (int)in;
    std::stringstream ss(arch);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        int h = std::atoi(tok.c_str());
        m.add_linear(prev, h);
        m.add_activation(act);
        prev = h;
    }
    m.add_linear(prev, 1);
    std::shared_ptr<Optimizer> opt;
    auto params = m.parameters();
    if (optim_name == "adam") opt = std::make_shared<Adam>(std::move(params), 0.01);
    else opt = std::make_shared<SGD>(std::move(params), 0.05, 0.9, 0.0);
    m.train();
    for (int ep = 0; ep < epochs; ++ep) {
        auto pred = m.forward(X);
        auto r = loss_forward(LossKind::MSE, pred, y);
        m.zero_grad(); m.backward(r.grad); opt->step();
        if (ep % 100 == 0) std::cout << "epoch " << ep << " loss " << r.value << "\n";
    }
    std::cout << "trained. json: " << m.to_json() << "\n";
}

static void run_predict(const std::string& model_json, const std::vector<double>& input) {
    auto m = deserialize(model_json);
    Tensor x(1, input.size(), true);
    for (size_t i = 0; i < input.size(); ++i) x(0, i) = input[i];
    auto o = m->forward(x);
    std::cout << tensor_to_json(o) << "\n";
}

int main(int argc, char** argv) {
    std::string flag = argc > 1 ? argv[1] : "--info";
    if (flag == "--version") { std::cout << MZNN_VERSION << "\n"; return 0; }
    if (flag == "--info") {
        std::cout << "mznn " << MZNN_VERSION << "\n"
                  << "single-engine C++ core\n"
                  << "activations: sigmoid tanh relu leaky_relu elu gelu silu swish softmax\n"
                  << "optimizers: sgd sgd_momentum adam adamw\n"
                  << "losses: mse cross_entropy binary_cross_entropy\n"
                  << "model format: mznn json v2\n";
        return 0;
    }
    if (flag == "--demo") { run_demo(); return 0; }
    if (flag == "--serve") { serve(); return 0; }
    if (flag == "--train") {
        std::string csv = argc > 2 ? argv[2] : "examples/data.csv";
        int epochs = argc > 3 ? std::atoi(argv[3]) : 2000;
        std::string arch = argc > 4 ? argv[4] : "8";
        std::string act = argc > 5 ? argv[5] : "tanh";
        std::string oname = argc > 6 ? argv[6] : "adam";
        run_train(csv, epochs, arch, act, oname);
        return 0;
    }
    if (flag == "--predict") {
        std::string model_json = argc > 2 ? argv[2] : "";
        std::vector<double> input;
        for (int i = 3; i < argc; ++i) input.push_back(std::atof(argv[i]));
        run_predict(model_json, input);
        return 0;
    }
    std::cout << "usage: mznn --version|--info|--demo|--serve|--train file.csv EPOCHS [arch] [act] [optim]|--predict model.json x1 x2 ...\n";
    return 0;
}
