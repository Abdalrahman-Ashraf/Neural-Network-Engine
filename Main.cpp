#include "Tensor.hpp"
#include "NeuralNet.hpp"
#include "Scheduler.hpp"
#include "DataLoader.hpp"
#include <iostream>
#include <vector>
#include <cstdio>
#include <direct.h>
#include <numeric>
#include <algorithm>
#include <random> 

int main() {
    std::string csvPath = "Galton.csv";

    FILE* file = nullptr;
    errno_t err = fopen_s(&file, csvPath.c_str(), "r");

    if (err != 0 || file == nullptr) {
        std::cerr << "CRITICAL ERROR: Could not open or find '" << csvPath << "'!\n";
        return 1;
    }

    fclose(file);
    std::cout << csvPath << " loaded successfully. \n\n";

    Tensor X_norm;
    Tensor y_norm;

    std::vector<int> features = { 3, 6 };    // midparentHeight, gender
    std::vector<int> targets = { 7 };        // childHeight
    std::vector<int> categorical = { 6 };

    DataLoader::loadCSV(csvPath, features, targets, categorical, true, X_norm, y_norm);

    // Apply scaling
    DataLoader::fitTransformMinMax(X_norm);
    DataLoader::fitTransformMinMax(y_norm);

    std::cout << "X shape features size: " << X_norm.cols() << " | Rows: " << X_norm.rows() << "\n";
    std::cout << "Y shape features size: " << y_norm.cols() << "\n\n";

    // Network Architecture
    NeuralLayer* input_layer = new NeuralLayer(X_norm.cols(), 16, "relu");
    NeuralLayer* hidden_layer1 = new NeuralLayer(16, 16, "relu");
    NeuralLayer* output_layer = new NeuralLayer(16, y_norm.cols(), "sigmoid");

    std::vector<NeuralLayer*> layers = { input_layer, hidden_layer1, output_layer };
    NeuralNet net(layers);

    int epochs = 20;
    float learning_rate = 0.04f;
    int batch_size = 16;
    int print_freq = 20;
    int num_samples = X_norm.rows();

    SNN_Scheduler_Config config;
    config.lr = learning_rate;
    SNN_Scheduler scheduler(config);

    std::random_device rd;
    std::mt19937 g(rd());

    std::vector<int> indices(num_samples);
    std::iota(indices.begin(), indices.end(), 0);

    int total_batches = (num_samples + batch_size - 1) / batch_size;

    for (int epoch = 0; epoch < epochs; epoch++) {
        std::shuffle(indices.begin(), indices.end(), g);

		float best_batch_loss = FLT_MAX;
        float epoch_loss_accumulator = 0.0f;
        for (int j = 0; j < num_samples; j += batch_size) {
            int current_batch_size = std::min(batch_size, num_samples - j);

            Tensor input_batch(current_batch_size, X_norm.cols());
            Tensor target_batch(current_batch_size, y_norm.cols());

            for (int b = 0; b < current_batch_size; b++) {
                int shuffled_row_idx = indices[j + b];

                for (int col = 0; col < X_norm.cols(); col++) {
                    input_batch.at(b, col) = X_norm.at(shuffled_row_idx, col);
                }
                for (int col = 0; col < y_norm.cols(); col++) {
                    target_batch.at(b, col) = y_norm.at(shuffled_row_idx, col);
                }
            }

            Tensor output = net.forward(input_batch);
            float loss = Tensor::mseLoss(output, target_batch);
            Tensor delta = Tensor::mseLossGrad(output, target_batch);

            net.backward(delta, scheduler.getLearningRate());
            epoch_loss_accumulator += loss;

            if(loss < best_batch_loss) {
                best_batch_loss = loss;
			}

            int batch_num = (j / batch_size) + 1;
            if (batch_num % print_freq == 0 || (epoch == 0 && batch_num < 10)) {
                std::cout << "Epoch " << (epoch + 1) << "/" << epochs
                    << " Batch " << batch_num << "/" << total_batches
                    << " - Loss: " << best_batch_loss << "\n";
                best_batch_loss = FLT_MAX;
            }
        }

        float average_epoch_loss = epoch_loss_accumulator / total_batches;
        scheduler.step(average_epoch_loss);
    }


    return 0;
}