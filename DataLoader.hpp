#ifndef DATALOADER_HPP
#define DATALOADER_HPP

#include "Tensor.hpp"
#include <string>
#include <vector>

class DataLoader {
public:
    /**
     * @brief Parses a CSV file into generalized Feature and Target matrices.
     * * @param filepath The system path to the target CSV.
     * @param featureIndices Column indices (0-indexed) to extract as inputs (X).
     * @param targetIndices Column indices (0-indexed) to extract as labels (Y).
     * @param categoricalIndices Column indices that contain text/strings requiring One-Hot Encoding.
     * @param hasHeader Set to true to skip the first metadata row of the file.
     * @param X Output Tensor populated with features [Rows x ComputedFeatures].
     * @param Y Output Tensor populated with targets [Rows x ComputedTargets].
     */
    static void loadCSV(const std::string& filepath,
        const std::vector<int>& featureIndices,
        const std::vector<int>& targetIndices,
        const std::vector<int>& categoricalIndices,
        bool hasHeader,
        Tensor& X,
        Tensor& Y);

    /**
     * @brief Normalizes a 2D Tensor column by column to a range of [0.0, 1.0].
     * * @param matrix The 2D Tensor instance to transform in-place.
     */
    static void fitTransformMinMax(Tensor& matrix);
};

#endif // DATALOADER_HPP