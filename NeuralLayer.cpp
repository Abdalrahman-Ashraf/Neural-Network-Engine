#include "NeuralLayer.hpp"

NeuralLayer::NeuralLayer(int inputSize, int outputSize, std::string activation_str)
    : inputSize(inputSize), outputSize(outputSize) {
    float bias = 0.0f;
    for (int i = 0; i < outputSize; i++) {
        Tensor randWeights = Tensor::generateRandomValues(inputSize);

        // Xavier/He initialization heuristic scaling
        float scale = std::sqrt(1.0f / inputSize);
        for (int w = 0; w < randWeights.tensorDim(); w++) {
            randWeights.at(w) *= scale;
        }

        Neuron* newNeuron = new Neuron(randWeights, bias, activation_str);
        neurons.push_back(newNeuron);
    }
}

NeuralLayer::~NeuralLayer() {
    for (Neuron* neuron : neurons) {
        delete neuron;
    }
}

Tensor NeuralLayer::forward(const Tensor& input) {
    if (input.dims() == 1) {
        // Output shape layout: 1D Tensor of size [outputSize]
        Tensor layer_output(outputSize, false);
        
        for (int i = 0; i < outputSize; i++) {
            Tensor neuron_out = neurons[i]->forward(input);
            layer_output.at(i) = neuron_out.at(0);
        }
        return layer_output;
    } 
    else {
        // Output shape layout: 2D Tensor of size [batch_size, outputSize]
        int batch_size = input.rows();
        Tensor layer_output(batch_size, outputSize, false);
        
        for (int i = 0; i < outputSize; i++) {
            Tensor neuron_out = neurons[i]->forward(input);
            for (int b = 0; b < batch_size; b++) {
                layer_output.at(b, i) = neuron_out.at(b);
            }
        }
        return layer_output;
    }
}

Tensor NeuralLayer::backward(const Tensor& input, const Tensor& delta, float learning_rate) {
    if (input.dims() == 1) {
        // 1D Input
        Tensor grad_input(inputSize, true);

        for (int i = 0; i < outputSize; i++) {
            Tensor single_delta(1, false);
            single_delta.at(0) = delta.at(i);

            Tensor grad_from_node = neurons[i]->backward(input, single_delta, learning_rate);

            for (int j = 0; j < inputSize; j++) {
                grad_input.at(j) += grad_from_node.at(j);
            }
        }
        return grad_input;
    }
    else {
		// 2D Input (Batched)
        int batch_size = input.rows();
        Tensor grad_input(batch_size, inputSize, true);

        for (int i = 0; i < outputSize; i++) {
            Tensor column_delta(batch_size, false);
            for (int b = 0; b < batch_size; b++) {
                column_delta.at(b) = delta.at(b, i);
            }
            Tensor grad_from_node = neurons[i]->backward(input, column_delta, learning_rate);
            for (int b = 0; b < batch_size; b++) {
                for (int j = 0; j < inputSize; j++) {
                    grad_input.at(b, j) += grad_from_node.at(b, j);
                }
            }
        }
        return grad_input;
    }
}

int NeuralLayer::layerSize() {
    return static_cast<int>(neurons.size());
}
