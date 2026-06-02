# Dynamic Neural Network Engine (C++20)

A lightweight, high-performance neural network engine built from scratch in C++20. This engine features a completely dynamic architecture supporting an arbitrary number of layers and customizable hidden neuron counts per layer. It includes custom implementations of a dynamic multidimensional Tensor library, an adaptive learning rate scheduler, a mini-batching data loader, and optimized matrix math primitives.

---

## 🛠️ Core Architecture Components

The engine is modularly designed around four standalone modules, engineered to mimic production deep learning framework behaviors without external dependencies.

* **`Tensor` Class:** A contiguous, heap-allocated flat memory array supporting dynamic 1D/2D shapes, custom indexing mappings (`at(r, c)`), matrix multiplication wrappers (`matmul`), and vectorized `mseLoss` / `mseLossGrad` operators.
* **`NeuralNet` & `NeuralLayer`:** Manages heap-allocated layers, weight matrix initializations, forward passes (supporting `ReLU` and `Sigmoid` activations), and backpropagation pathways.
* **`DataLoader`:** A robust parsing module that handles CSV streams, scales target metrics dynamically via a `MinMaxScaler`, and handles automatic one-hot encoding extraction for categorical string variables.
* **`SNN_Scheduler`:** An optimized, adaptive learning rate scheduler tracking non-trivial relative loss fluctuations using custom threshold parameters (`lossThreshold`, `strideFactor`, `lrDecayA`) to dynamically protect gradients against plateau constraints.

---

## 📊 Verification Case: Galton Dataset Optimization

To verify the matrix multiplication and backward pass stability of the engine under mini-batched Stochastic Gradient Descent (SGD), the architecture was tested using the classic **Galton Dataset** to predict a child's height based on parental physical traits and gender assignment.

### Pipeline Configuration
* **Input Features ($X$):** 3 Features (`midparentHeight`, and a 2-column One-Hot encoded matrix for `gender`).
* **Target Vector ($Y$):** 1 Continuous Target (`childHeight`).
* **Data Pipeline:** Continuous values scaled on a $[0.0, 1.0]$ range via an initial `fitTransformMinMax` mapping step.
* **Network Layout:** `3 Inputs` $\rightarrow$ `16 Hidden (ReLU)` $\rightarrow$ `16 Hidden (ReLU)` $\rightarrow$ `1 Output (Sigmoid)`.
* **Hyperparameters:**
    * **Epochs:** 20
    * **Initial Learning Rate:** 0.04
    * **Batch Size:** 16

### 📈 Convergence Performance Logs

```text
Galton.csv loaded successfully. 

X shape features size: 3 | Rows: 934
Y shape features size: 1

Epoch 1/20 Batch 1/59 - Loss: 0.186831
Epoch 1/20 Batch 2/59 - Loss: 0.155925
Epoch 1/20 Batch 3/59 - Loss: 0.126428
Epoch 1/20 Batch 4/59 - Loss: 0.156416
Epoch 1/20 Batch 5/59 - Loss: 0.124600
...
Epoch 20/20 Batch 20/59 - Loss: 0.013279
Epoch 20/20 Batch 40/59 - Loss: 0.010741

==================================================
FINAL ACCURACY & PREDICTION EVALUATION
==================================================
Mean Absolute Error: 1.42
Accuracy: 87.41%
