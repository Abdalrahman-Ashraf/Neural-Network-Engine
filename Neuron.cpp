#include "Neuron.hpp"

Neuron::Neuron(Tensor weights, float bias, std::string activation_str)
    : weights(weights), bias(bias) {
    if (activation_str == "sigmoid") activationFn = ActivationType::SIGMOID;
    else if (activation_str == "tanh") activationFn = ActivationType::TANH;
    else if (activation_str == "relu") activationFn = ActivationType::RELU;
    else if (activation_str == "linear") activationFn = ActivationType::LINEAR;
    else throw std::invalid_argument("Unsupported activation '" + activation_str + "'");
}

Neuron::~Neuron() {}

void Neuron::setWeights(const Tensor& newWeights) { weights = newWeights; }

void Neuron::setBias(float newBias) { bias = newBias; }

Tensor* Neuron::getWeights() { return &weights; }

int Neuron::numOfWeights() { return weights.tensorDim(); }

Tensor Neuron::forward(const Tensor& inputs) {
    if (inputs.dims() == 1) {
        float sum = Tensor::dot(weights, inputs) + bias;

        Tensor total(1, false);
        total.at(0) = sum;
        nodeValue = activation(total);
    }
    else {
        // input @ self.weights + self.bias
        // inputs is [BatchSize x Features], weights is 1D [Features]
        // Tensor::matmul returns a 1D Tensor of size [BatchSize]
        Tensor total = Tensor::matmul(inputs, weights);

        for (int b = 0; b < total.tensorDim(); b++) {
            total.at(b) += bias;
        }
        nodeValue = activation(total);
    }
    return nodeValue;
}

Tensor Neuron::backward(const Tensor& input, const Tensor& delta, float learning_rate) {
    Tensor act_deriv = activationDerivative(nodeValue);
    Tensor grad_activation(delta.tensorDim(), false);
    for (int i = 0; i < delta.tensorDim(); i++) {
        grad_activation.at(i) = delta.at(i) * act_deriv.at(i);
    }

    if (input.dims() == 1) {
        Tensor grad_weights(weights.tensorDim(), false);
        Tensor grad_input(input.tensorDim(), false);

        for (int i = 0; i < weights.tensorDim(); i++) {
            grad_weights.at(i) = grad_activation.at(0) * input.at(i);
            grad_input.at(i) = grad_activation.at(0) * weights.at(i);
        }

        for (int i = 0; i < weights.tensorDim(); i++) {
            weights.at(i) -= learning_rate * grad_weights.at(i);
        }
        bias -= learning_rate * grad_activation.at(0);

        return grad_input;
    }
    else {
        int batch_size = input.rows();
        int num_features = weights.tensorDim();

        Tensor grad_weights(num_features, true);
        Tensor grad_input(batch_size, num_features, false);

        // grad_weights = grad_activation.T @ input / input.shape[0]
        for (int b = 0; b < batch_size; b++) {
            for (int f = 0; f < num_features; f++) {
                grad_weights.at(f) += grad_activation.at(b) * input.at(b, f);
                grad_input.at(b, f) = grad_activation.at(b) * weights.at(f);
            }
        }

        for (int f = 0; f < num_features; f++) {
            grad_weights.at(f) /= batch_size;
            weights.at(f) -= learning_rate * grad_weights.at(f);
        }

        // Output layout must match 2D input dimensions: [BatchSize x InputFeatures]
        float grad_bias_sum = 0.0f;
        for (int b = 0; b < batch_size; b++) {
            grad_bias_sum += grad_activation.at(b);
        }
        bias -= learning_rate * (grad_bias_sum / batch_size);

        return grad_input;
    }
}

Tensor Neuron::activation(const Tensor& x) {
    Tensor result(x.tensorDim(), false);
    for (int i = 0; i < x.tensorDim(); i++) {
        float val = x.at(i);
        switch (activationFn) {
        case ActivationType::SIGMOID: result.at(i) = 1.0f / (1.0f + std::exp(-val)); break;
        case ActivationType::TANH:    result.at(i) = std::tanh(val); break;
        case ActivationType::RELU:    result.at(i) = val > 0.0f ? val : 0.0f; break;
        case ActivationType::LINEAR:  result.at(i) = val; break;
        }
    }
    return result;
}

Tensor Neuron::activationDerivative(const Tensor& activated_x) {
    Tensor result(activated_x.tensorDim(), false);
    for (int i = 0; i < activated_x.tensorDim(); i++) {
        float act_val = activated_x.at(i);
        switch (activationFn) {
        case ActivationType::SIGMOID: result.at(i) = act_val * (1.0f - act_val); break;
        case ActivationType::TANH:    result.at(i) = 1.0f - (act_val * act_val); break;
        case ActivationType::RELU:    result.at(i) = act_val > 0.0f ? 1.0f : 0.0f; break;
        case ActivationType::LINEAR:  result.at(i) = 1.0f; break;
        }
    }
    return result;
}
