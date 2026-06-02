#ifndef NEURAL_LAYER_HPP
#define NEURAL_LAYER_HPP

#include "Tensor.hpp"
#include "Neuron.hpp"
#include <vector>

class NeuralLayer {
public:
    NeuralLayer(int inputSize, int outputSize, std::string activation_str = "linear");
    ~NeuralLayer();

    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& input, const Tensor& delta, float learning_rate);

    int layerSize();

private:
    int inputSize;
    int outputSize;

    std::vector<Neuron*> neurons;
};

#endif // NEURAL_LAYER_HPP
