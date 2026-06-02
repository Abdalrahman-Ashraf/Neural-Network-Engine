#ifndef NEURON_HPP
#define NEURON_HPP

#include "Tensor.hpp"
#include <vector>
#include <stdexcept>
#include <cmath>

enum class ActivationType {
    SIGMOID,
    TANH,
    RELU,
    LINEAR
};

class Neuron {
private:
    int neuronNum;
    Tensor weights;
    float bias;
    Tensor nodeValue;
    ActivationType activationFn;

    Tensor activation(const Tensor& x);
    Tensor activationDerivative(const Tensor& activated_x);

public:
    ~Neuron();
    Neuron(Tensor weights, float bias, std::string activation_str);

    Tensor forward(const Tensor& inputs);
    Tensor backward(const Tensor& input, const Tensor& delta, float learning_rate);

    void setWeights(const Tensor& newWeights);
    void setBias(float newBias);

    Tensor* getWeights();

    int numOfWeights();

};
#endif // NEURON_HPP