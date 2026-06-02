#ifndef TENSOR_HPP
#define TENSOR_HPP

#include <vector>
#include <iostream>
#include <sstream>
#include <random>

class Tensor {
private:
    int size = 0;
    std::vector<float> tensorData;
    std::vector<int> shape;
    std::string tensorStr  = "";

public:
    Tensor();
    Tensor(int size, bool fillZeros = true);
    Tensor(int rows, int cols, bool fillZeros = true);

    ~Tensor() = default;

    int dims() const { return shape.size(); }
    int rows() const { return (shape.size() > 0) ? shape[0] : 0; }
    int cols() const { return (shape.size() > 1) ? shape[1] : 1; }

    // Accessors
    float& at(int i);                                     // 1D access
    const float& at(int i) const;
    float& at(int r, int c);                              // 2D access
    const float& at(int r, int c) const;

    void fill(float value);

    void append(float value);
    void addTensor(Tensor* tensor);
    void addTensor(Tensor tensor);

    int tensorDim() const;

    void inputRandomValues();
    static Tensor generateRandomValues(int size);

    std::string tensorToString();
    void print();

    static void checkTensorSizes(const Tensor& tensor1, const Tensor& tensor2);

    static float mseLoss(const Tensor& input, const Tensor& target);
    static Tensor mseLossGrad(const Tensor& input, const Tensor& target);

    static float dot(const Tensor& A, const Tensor& B);
    static Tensor matmul(const Tensor& A, const Tensor& B);

};

#endif // TENSOR_HPP