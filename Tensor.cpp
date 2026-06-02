#include "Tensor.hpp"
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <sstream>
#include <stdexcept>

Tensor::Tensor() : size(0) {}

// 1D Constructor
Tensor::Tensor(int size, bool fillZeros) : size(size) {
    shape = { size };
    if (fillZeros) {
        tensorData.assign(size, 0.0f);
    }
    else {
        tensorData.resize(size, 0.0f);
    }
}

// 2D Constructor (Batched Support)
Tensor::Tensor(int rows, int cols, bool fillZeros) {
    shape = { rows, cols };
    size = rows * cols;
    if (fillZeros) {
        tensorData.assign(size, 0.0f);
    }
    else {
        tensorData.resize(size, 0.0f);
    }
}

// 1D accessor
float& Tensor::at(int i) {
    if (i < 0 || i >= static_cast<int>(tensorData.size())) {
        std::cerr << "Tensor: Index " << i << " out of bounds\n";
        std::exit(EXIT_FAILURE);
    }
    return tensorData[i];
}

const float& Tensor::at(int i) const {
    if (i < 0 || i >= static_cast<int>(tensorData.size())) {
        throw std::out_of_range("Index out of bound");
    }
    return tensorData[i];
}

// 2D Accessor mapping (row, col) to flat memory
float& Tensor::at(int r, int c) {
    int index = r * cols() + c;
    if (r < 0 || r >= rows() || c < 0 || c >= cols()) {
        std::cerr << "Tensor 2D: Index (" << r << "," << c << ") out of bounds\n";
        std::exit(EXIT_FAILURE);
    }
    return tensorData[index];
}

const float& Tensor::at(int r, int c) const {
    int index = r * cols() + c;
    if (r < 0 || r >= rows() || c < 0 || c >= cols()) {
        throw std::out_of_range("Tensor 2D: Index out of bounds");
    }
    return tensorData[index];
}

void Tensor::fill(float val) {
    tensorData.assign(size, val);
}

void Tensor::append(float value) {
    tensorData.push_back(value);
    size = static_cast<int>(tensorData.size());
    if (shape.size() <= 1) {
        shape = { size };
    }
}

int Tensor::tensorDim() const {
    return static_cast<int>(tensorData.size());
}

std::string Tensor::tensorToString() {
    tensorStr = "";
    for (float val : tensorData) {
        tensorStr += std::to_string(val) + ", ";
    }
    if (!tensorStr.empty()) tensorStr.erase(tensorStr.size() - 2, 2);

    return tensorStr;
}

void Tensor::print() {
    std::cout << "Tensor content: [" << tensorToString() << "]\n";
}

Tensor Tensor::generateRandomValues(int size) {
    Tensor randomWeights(size, false);

    for (int i = 0; i < size; i++) {
        float w = static_cast<float>(rand()) / RAND_MAX;
        randomWeights.tensorData[i] = w;
    }

    return randomWeights;
}

void Tensor::inputRandomValues() {
    for (size_t i = 0; i < tensorData.size(); i++) {
        tensorData[i] = static_cast<float>(rand()) / RAND_MAX;
    }
}

void Tensor::addTensor(Tensor* tensor) {
    tensorData.reserve(tensorData.size() + tensor->tensorData.size());
    for (const float& value : tensor->tensorData) {
        tensorData.push_back(value);
    }
    size = static_cast<int>(tensorData.size());
}

void Tensor::addTensor(Tensor tensor) {
    tensorData.reserve(tensorData.size() + tensor.tensorData.size());
    for (const float& value : tensor.tensorData) {
        tensorData.push_back(value);
    }
    size = static_cast<int>(tensorData.size());
}

float Tensor::mseLoss(const Tensor& input, const Tensor& target) {
    Tensor::checkTensorSizes(input, target);
    float loss = 0;
    for (int i = 0; i < input.tensorDim(); i++) {
        float error = input.at(i) - target.at(i);
        loss += error * error;
    }

    if (input.tensorDim() != 0) {
        loss /= input.tensorDim();
    }

    return loss;
}

Tensor Tensor::mseLossGrad(const Tensor& input, const Tensor& target) {
    Tensor::checkTensorSizes(input, target);
    Tensor delta(input.tensorDim(), false);

    int n_t = input.tensorDim();
    if (n_t == 0) {
        n_t = 1;
    }

    for (int i = 0; i < input.tensorDim(); i++) {
        delta.at(i) = 2.0f * (input.at(i) - target.at(i)) / n_t;
    }

    return delta;
}

void Tensor::checkTensorSizes(const Tensor& tensor1, const Tensor& tensor2) {
    if (tensor1.tensorDim() != tensor2.tensorDim()) {
        std::stringstream error;
        error << "Tensor size mismatch " << tensor1.tensorDim() << " and " << tensor2.tensorDim() << "\n";
        std::cerr << error.str() << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

float Tensor::dot(const Tensor& A, const Tensor& B) {
    int n = A.tensorDim();
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += A.at(i) * B.at(i);
    }
    return sum;
}

Tensor Tensor::matmul(const Tensor& A, const Tensor& B) {
    if (A.dims() == 2 && B.dims() == 1) {
        if (A.cols() != B.tensorDim()) {
            std::cerr << "MatMul Error: Inner dimensions must match.\n";
            std::exit(EXIT_FAILURE);
        }

        int b_size = A.rows();
        int features = A.cols();
        Tensor result(b_size, true);

        for (int b = 0; b < b_size; ++b) {
            float sum = 0.0f;
            for (int f = 0; f < features; ++f) {
                sum += A.at(b, f) * B.at(f);
            }
            result.at(b) = sum;
        }
        return result;
    }

    throw std::invalid_argument("Unsupported tensor layouts for multiplication.");
}