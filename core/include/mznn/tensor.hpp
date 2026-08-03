// mznn — Tensor (Matrix) foundation
// A simple row-major 2D matrix with shape, used as the unit of computation.
// Also holds an optional `grad` buffer so it can double as an nn.Parameter.
//
// Part of the mznn single-engine C++ core.
#pragma once

#include <vector>
#include <cstddef>
#include <string>
#include <stdexcept>
#include <cmath>
#include <random>
#include <iostream>
#include <functional>

namespace mznn {

// ---------------------------------------------------------------------------
// Tensor : a 2D matrix (batch x features) stored row-major.
// ---------------------------------------------------------------------------
class Tensor {
public:
    // Empty / placeholder
    Tensor() : rows_(0), cols_(0) {}

    // Allocate a rows x cols matrix, optionally zero-initialized.
    Tensor(size_t rows, size_t cols, bool zero_init = true)
        : rows_(rows), cols_(cols), data_(rows * cols, zero_init ? 0.0 : 0.0) {}

    // Wrap existing data (copies).
    Tensor(size_t rows, size_t cols, const std::vector<double>& data)
        : rows_(rows), cols_(cols), data_(data) {
        if (data.size() != rows * cols)
            throw std::runtime_error("Tensor: data size does not match shape");
    }

    // ---- accessors ---------------------------------------------------------
    size_t rows() const { return rows_; }
    size_t cols() const { return cols_; }
    size_t size() const { return data_.size(); }
    bool   empty() const { return data_.empty(); }

    double&       operator()(size_t r, size_t c)       { return data_[r * cols_ + c]; }
    double        operator()(size_t r, size_t c) const { return data_[r * cols_ + c]; }
    double&       at(size_t i)       { return data_[i]; }
    double        at(size_t i) const { return data_[i]; }
    double*       data()       { return data_.data(); }
    const double* data() const { return data_.data(); }
    std::vector<double>& vec()       { return data_; }
    const std::vector<double>& vec() const { return data_; }

    // Reshape in place (must keep same element count).
    void reshape(size_t rows, size_t cols) {
        if (rows * cols != size())
            throw std::runtime_error("Tensor::reshape size mismatch");
        rows_ = rows; cols_ = cols;
    }

    // ---- grad support (used for parameters) -------------------------------
    std::vector<double> grad;   // same shape as data when used as a Parameter
    void zero_grad() { grad.assign(size(), 0.0); }
    bool has_grad() const { return grad.size() == size(); }

    // ---- initialization ----------------------------------------------------
    // Fill with values from a normal distribution (Box-Muller), scaled by `scale`.
    void normal_fill(double mean, double scale, std::mt19937& rng) {
        std::normal_distribution<double> dist(mean, scale);
        for (auto& v : data_) v = dist(rng);
    }
    void fill(double v) { for (auto& x : data_) x = v; }

    // ---- arithmetic helpers ------------------------------------------------
    Tensor matmul(const Tensor& other) const {
        if (cols_ != other.rows_)
            throw std::runtime_error("matmul: inner dims mismatch");
        Tensor out(rows_, other.cols_, true);
        for (size_t i = 0; i < rows_; ++i)
            for (size_t j = 0; j < other.cols_; ++j) {
                double s = 0.0;
                for (size_t k = 0; k < cols_; ++k)
                    s += data_[i * cols_ + k] * other.data_[k * other.cols_ + j];
                out.data_[i * other.cols_ + j] = s;
            }
        return out;
    }

    Tensor transposed() const {
        Tensor out(cols_, rows_, true);
        for (size_t r = 0; r < rows_; ++r)
            for (size_t c = 0; c < cols_; ++c)
                out.data_[c * rows_ + r] = data_[r * cols_ + c];
        return out;
    }

    // Elementwise apply of a function (in place).
    void apply(const std::function<double(double)>& f) {
        for (auto& v : data_) v = f(v);
    }

    double sum() const {
        double s = 0.0;
        for (auto v : data_) s += v;
        return s;
    }

    double max_abs() const {
        double m = 0.0;
        for (auto v : data_) if (std::fabs(v) > m) m = std::fabs(v);
        return m;
    }

    std::string shape_str() const {
        return "[" + std::to_string(rows_) + ", " + std::to_string(cols_) + "]";
    }

    void print(const std::string& name = "") const {
        if (!name.empty()) std::cout << name << " " << shape_str() << "\n";
        for (size_t r = 0; r < rows_; ++r) {
            for (size_t c = 0; c < cols_; ++c)
                std::cout << data_[r * cols_ + c] << " ";
            std::cout << "\n";
        }
    }

private:
    size_t rows_ = 0, cols_ = 0;
    std::vector<double> data_;
};

} // namespace mznn
