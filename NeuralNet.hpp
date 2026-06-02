#ifndef NEURALNET_HPP
#define NEURALNET_HPP

#include "NeuralLayer.hpp"
#include <vector>

class NeuralNet {
public:
    NeuralNet(std::vector<NeuralLayer*> layers);
    ~NeuralNet();

    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& initialDelta, float learning_rate);

    int numOfLayers();

private:
    std::vector<NeuralLayer*> layers;
    std::vector<Tensor> layerInputs;
};

#endif // NEURALNET_HPP