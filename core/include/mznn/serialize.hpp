// mznn — Versioned cross-language model serialization
//
// Format (a plain, versioned JSON that any language can parse/write):
//   {
//     "format": "mznn",
//     "version": 2,
//     "layers": [
//       {"type":"linear", "in":2, "out":8, "weight":[...], "bias":[...]},
//       {"type":"activation", "kind":"tanh"},
//       ...
//     ]
//   }
//
// This file contains a tiny self-contained JSON writer/parser (no external
// dependency) plus functions to dump a Sequential to JSON and load it back.
#pragma once

#include "sequential.hpp"
#include "linear.hpp"
#include "activations.hpp"
#include <sstream>
#include <string>
#include <memory>
#include <iomanip>

namespace mznn {

// ---------------------------------------------------------------------------
// Minimal JSON helpers
// ---------------------------------------------------------------------------
inline std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

// Pretty-print a double (shortest round-trip, no trailing zeros).
inline std::string d2s(double v) {
    if (v == 0.0) v = 0.0;
    std::ostringstream oss;
    oss << std::setprecision(17) << v;
    std::string s = oss.str();
    // strip trailing zeros but keep at least one digit after '.'
    if (s.find('.') != std::string::npos) {
        while (s.back() == '0') s.pop_back();
        if (s.back() == '.') s.pop_back();
    }
    return s;
}

// ---------------------------------------------------------------------------
// Writer: Sequential -> JSON string
// ---------------------------------------------------------------------------
inline std::string serialize(const Sequential& model) {
    std::ostringstream os;
    os << "{\"format\":\"mznn\",\"version\":2,\"layers\":[";
    bool first = true;
    for (size_t i = 0; i < model.num_layers(); ++i) {
        ModulePtr m = model[i];
        if (!first) os << ",";
        first = false;

        if (auto lin = std::dynamic_pointer_cast<Linear>(m)) {
            os << "{\"type\":\"linear\",\"in\":" << lin->in_features()
               << ",\"out\":" << lin->out_features() << ",\"weight\":[";
            auto W = lin->parameters();
            // parameters() order is registration order: bias then weight
            // -> find by name
            std::shared_ptr<Tensor> weight, bias;
            for (auto& p : W) {
                if (p.name == "weight") weight = p.tensor;
                else if (p.name == "bias") bias = p.tensor;
            }
            if (weight) {
                for (size_t j = 0; j < weight->size(); ++j) {
                    if (j) os << ",";
                    os << d2s(weight->at(j));
                }
            }
            os << "]";
            os << ",\"bias\":[";
            if (bias) {
                for (size_t j = 0; j < bias->size(); ++j) {
                    if (j) os << ",";
                    os << d2s(bias->at(j));
                }
            }
            os << "]}";
        }
        else if (auto act = std::dynamic_pointer_cast<Activation>(m)) {
            os << "{\"type\":\"activation\",\"kind\":\"" << act->kind_name() << "\"}";
        }
        else {
            os << "{\"type\":\"unknown\"}";
        }
    }
    os << "]}";
    return os.str();
}

// ---------------------------------------------------------------------------
// Parser: a tiny JSON value parser sufficient for our format.
// ---------------------------------------------------------------------------
class Json {
public:
    enum Type { Nul, Bool, Num, Str, Arr, Obj };
    Type type = Nul;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    const Json* find(const std::string& key) const {
        for (auto& kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    double get_num(const std::string& key, double dflt = 0.0) const {
        auto* p = find(key); return (p && p->type == Num) ? p->num : dflt;
    }
    std::string get_str(const std::string& key, const std::string& dflt = "") const {
        auto* p = find(key); return (p && p->type == Str) ? p->str : dflt;
    }
    const std::vector<Json>* get_arr(const std::string& key) const {
        auto* p = find(key); return (p && p->type == Arr) ? &p->arr : nullptr;
    }
};

inline Json parse_json(const std::string& s) {
    size_t i = 0;
    auto skip_ws = [&]() { while (i < s.size() && (s[i]==' '||s[i]=='\n'||s[i]=='\t'||s[i]=='\r')) ++i; };
    std::function<Json()> value = [&]() -> Json {
        skip_ws();
        Json j;
        if (i >= s.size()) return j;
        char c = s[i];
        if (c == '{') {
            j.type = Json::Obj; ++i; skip_ws();
            if (i < s.size() && s[i] == '}') { ++i; return j; }
            while (true) {
                skip_ws();
                // key
                std::string key;
                if (s[i] == '"') { ++i; while (s[i] != '"') { key += s[i]; ++i; } ++i; }
                skip_ws(); if (s[i] == ':') ++i;
                auto v = value();
                j.obj.push_back({key, v});
                skip_ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; break; }
                break;
            }
            return j;
        }
        else if (c == '[') {
            j.type = Json::Arr; ++i; skip_ws();
            if (i < s.size() && s[i] == ']') { ++i; return j; }
            while (true) {
                j.arr.push_back(value());
                skip_ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; break; }
                break;
            }
            return j;
        }
        else if (c == '"') {
            j.type = Json::Str; ++i;
            while (i < s.size() && s[i] != '"') {
                if (s[i] == '\\' && i + 1 < s.size()) { ++i; j.str += s[i]; }
                else j.str += s[i];
                ++i;
            }
            if (i < s.size()) ++i;
            return j;
        }
        else if (c == 't') { j.type = Json::Bool; j.b = true; i += 4; return j; }
        else if (c == 'f') { j.type = Json::Bool; j.b = false; i += 5; return j; }
        else if (c == 'n') { j.type = Json::Nul; i += 4; return j; }
        else { // number
            size_t start = i;
            if (i < s.size() && (s[i]=='-'||s[i]=='+')) ++i;
            while (i < s.size() && (std::isdigit(s[i])||s[i]=='.'||s[i]=='e'||s[i]=='E'||s[i]=='-'||s[i]=='+')) ++i;
            j.type = Json::Num;
            j.num = std::atof(s.substr(start, i-start).c_str());
            return j;
        }
    };
    return value();
}

// ---------------------------------------------------------------------------
// Deserialize: JSON string -> Sequential (rebuilds the architecture + weights)
// ---------------------------------------------------------------------------
inline std::shared_ptr<Sequential> deserialize(const std::string& json_str) {
    Json root = parse_json(json_str);
    auto model = std::make_shared<Sequential>();
    const auto* layers = root.get_arr("layers");
    if (!layers) throw std::runtime_error("mznn: invalid model JSON (no layers)");
    for (auto& lj : *layers) {
        std::string type = lj.get_str("type");
        if (type == "linear") {
            size_t in = (size_t)lj.get_num("in");
            size_t out = (size_t)lj.get_num("out");
            auto lin = std::make_shared<Linear>(in, out);
            const auto* w = lj.get_arr("weight");
            const auto* b = lj.get_arr("bias");
            auto params = lin->parameters();
            if (w) {
                size_t wj = 0;
                for (auto& p : params) if (p.name == "weight") {
                    for (size_t k = 0; k < p.tensor->size() && wj < w->size(); ++k, ++wj)
                        p.tensor->at(k) = w->at(wj).num;
                }
            }
            if (b) {
                size_t bj = 0;
                for (auto& p : params) if (p.name == "bias") {
                    for (size_t k = 0; k < p.tensor->size() && bj < b->size(); ++k, ++bj)
                        p.tensor->at(k) = b->at(bj).num;
                }
            }
            model->add(lin);
        }
        else if (type == "activation") {
            model->add(std::make_shared<Activation>(lj.get_str("kind")));
        }
        else throw std::runtime_error("mznn: unknown layer type: " + type);
    }
    return model;
}

} // namespace mznn
