#ifndef NEURALFUNCTION_HPP
#define NEURALFUNCTION_HPP

#include <vector>
#include <iostream>
#include <sstream>

enum NeuralFnType {
    linear,
    sine,
    cosine,
    tan,
    arcsine,
    arccosine,
    arctan
};

enum NeuralFnOps {
    add,
    subtract,
    multiply,
    divide
};

struct NeuralFn {
    NeuralFnType function = linear;
    float* x = nullptr;
};

class NeuralActivationFn {
public:
    NeuralActivationFn(NeuralFn neuralFn);
    ~NeuralActivationFn();

    void addFn(NeuralFn neuralFn);
    void subFn(NeuralFn neuralFn);
    void mulFn(NeuralFn neuralFn);
    void divFn(NeuralFn neuralFn);

private:
    std::vector<NeuralFn> fnVector;
    std::vector<NeuralFnOps> opVector;
};

class NeuralFunction {
public:
    NeuralFunction(NeuralActivationFn neuralFn);
    ~NeuralFunction();


};

#endif // NEURALFUNCTION_HPP