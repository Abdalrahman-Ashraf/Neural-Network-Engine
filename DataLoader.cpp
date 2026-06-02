#include "DataLoader.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <map>

void DataLoader::loadCSV(const std::string& filepath,
    const std::vector<int>& featureIndices,
    const std::vector<int>& targetIndices,
    const std::vector<int>& categoricalIndices,
    bool hasHeader,
    Tensor& X,
    Tensor& Y) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file at: " << filepath << std::endl;
        std::exit(EXIT_FAILURE);
    }

    std::string line;
    if (hasHeader && !std::getline(file, line)) {
        std::cerr << "Error: Empty CSV or missing header layout." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    std::map<int, std::map<std::string, int>> stringMaps;
    std::map<int, int> categoricalUniqueCounts;

    // Helper to check if a specific column needs one-hot processing
    auto isCategorical = [&](int colIndex) {
        return std::find(categoricalIndices.begin(), categoricalIndices.end(), colIndex) != categoricalIndices.end();
        };

    std::vector<std::vector<std::string>> parsedRows;

    // ead the text and discover categorical classes
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string cell;
        std::vector<std::string> rowTokens;

        while (std::getline(ss, cell, ',')) {
            if (!cell.empty() && cell.back() == '\r') cell.pop_back();
            rowTokens.push_back(cell);
        }

        if (rowTokens.empty()) continue;
        parsedRows.push_back(rowTokens);

        // Track and map unique string categories
        for (int catIdx : categoricalIndices) {
            if (catIdx < rowTokens.size()) {
                const std::string& label = rowTokens[catIdx];
                if (stringMaps[catIdx].find(label) == stringMaps[catIdx].end()) {
                    int assignedOffset = stringMaps[catIdx].size();
                    stringMaps[catIdx][label] = assignedOffset;
                }
            }
        }
    }

    int totalRows = static_cast<int>(parsedRows.size());
    if (totalRows == 0) {
        std::cerr << "Error: No valid string lines parsed out of the target file." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    // Compute explicit output matrix dimensions
    int finalFeatureCols = 0;
    for (int idx : featureIndices) {
        if (isCategorical(idx)) {
            finalFeatureCols += stringMaps[idx].size();
        }
        else {
            finalFeatureCols += 1;
        }
    }

    int finalTargetCols = 0;
    for (int idx : targetIndices) {
        if (isCategorical(idx)) {
            finalTargetCols += stringMaps[idx].size();
        }
        else {
            finalTargetCols += 1;
        }
    }

    X = Tensor(totalRows, finalFeatureCols, true);
    Y = Tensor(totalRows, finalTargetCols, true);

    // Populate the allocated matrices
    for (int r = 0; r < totalRows; r++) {
        const auto& tokens = parsedRows[r];

        // Process Features (X)
        int currentXCol = 0;
        for (int idx : featureIndices) {
            if (idx >= tokens.size()) continue;

            if (isCategorical(idx)) {
                int activeOffset = stringMaps[idx][tokens[idx]];
                X.at(r, currentXCol + activeOffset) = 1.0f;
                currentXCol += stringMaps[idx].size();
            }
            else {
                X.at(r, currentXCol) = std::stof(tokens[idx]);
                currentXCol++;
            }
        }

        // Process Targets (Y)
        int currentYCol = 0;
        for (int idx : targetIndices) {
            if (idx >= tokens.size()) continue;

            if (isCategorical(idx)) {
                int activeOffset = stringMaps[idx][tokens[idx]];
                Y.at(r, currentYCol + activeOffset) = 1.0f;
                currentYCol += stringMaps[idx].size();
            }
            else {
                Y.at(r, currentYCol) = std::stof(tokens[idx]);
                currentYCol++;
            }
        }
    }
}

void DataLoader::fitTransformMinMax(Tensor& matrix) {
    int rows = matrix.rows();
    int cols = matrix.cols();

    for (int c = 0; c < cols; c++) {
        float min_val = matrix.at(0, c);
        float max_val = matrix.at(0, c);

        for (int r = 1; r < rows; r++) {
            float val = matrix.at(r, c);
            if (val < min_val) min_val = val;
            if (val > max_val) max_val = val;
        }

        float range = max_val - min_val;
        if (range > 0.0f) {
            for (int r = 0; r < rows; r++) {
                matrix.at(r, c) = (matrix.at(r, c) - min_val) / range;
            }
        }
        else if (max_val != 0.0f && min_val == max_val) {
            // Safe execution catch for uniform non-zero sparse channels
        }
        else {
            for (int r = 0; r < rows; r++) matrix.at(r, c) = 0.0f;
        }
    }
}