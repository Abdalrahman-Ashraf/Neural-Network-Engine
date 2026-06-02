#include "NeuralNet.hpp"
#include <iostream>
#include <stdexcept>

NeuralNet::NeuralNet(std::vector<NeuralLayer*> layers) : layers(layers) {}

NeuralNet::~NeuralNet() {
    for (NeuralLayer* layer : layers) {
        delete layer;
    }
}

Tensor NeuralNet::forward(const Tensor& input) {
    try {
        layerInputs.clear();
        layerInputs.push_back(input);

        Tensor current = input;
        for (NeuralLayer* layer : layers) {
            current = layer->forward(current);
            layerInputs.push_back(current);
        }

        return current;
    }
    catch (const std::exception& e) {
        std::cerr << "Error during Forward Pass: " << e.what() << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

Tensor NeuralNet::backward(const Tensor& initialDelta, float learning_rate) {
    try {
        Tensor currentDelta = initialDelta;

        for (int i = static_cast<int>(layers.size()) - 1; i >= 0; i--) {
            currentDelta = layers[i]->backward(layerInputs[i], currentDelta, learning_rate);
        }

        return currentDelta;
    }
    catch (const std::exception& e) {
        std::cerr << "Error during Backward Pass: " << e.what() << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

int NeuralNet::numOfLayers() {
    return static_cast<int>(layers.size());
}