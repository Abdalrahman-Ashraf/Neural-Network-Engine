#include "Scheduler.hpp"
#include <cmath>
#include <cfloat>
#include <iostream>

SNN_Scheduler::SNN_Scheduler(const SNN_Scheduler_Config config) {
    this->lr = config.lr;
    this->lrMin = config.lrMin;
    this->lrMax = config.lrMax;
    this->factor = config.factor;
    this->factorMin = factor * config.lrDecayB;
    this->patience = config.patience;
    this->lossThreshold = config.lossThreshold;
    this->gradThreshold = config.gradThreshold;
    this->lrDecayA = config.lrDecayA;
    this->lrDecayB = config.lrDecayB;
    this->strideFactor = config.strideFactor;
    this->bestLoss = FLT_MAX;
    this->wait = 0;
}

SNN_Scheduler::SNN_Scheduler() {}

SNN_Scheduler::~SNN_Scheduler() {}

float SNN_Scheduler::getLearningRate() {
    return lr;
}

float SNN_Scheduler::step(float currentLoss) {
    if (bestLoss == FLT_MAX) {
        bestLoss = currentLoss;
        wait = 0;
        return lr;
    }

    if (currentLoss < bestLoss) {
        bestLoss = currentLoss;
        wait = 0;
    }
    else {
        wait++;
    }

    if (wait >= patience) {
        if (factor > lrDecayB)  factor = lrDecayB;
        if (factor < factorMin) factor = factorMin;

        lr = lr * factor;
        lr = clamp(lr, lrMin, lrMax);
        wait = 0;
    }

    return lr;
}

float SNN_Scheduler::clamp(float value, float minVal, float maxVal) {
    if (value < minVal) return minVal;
    if (value > maxVal) return maxVal;
    return value;
}

bool SNN_Scheduler::isGradientExploding(float currentLoss) {
    if (currentLoss > bestLoss * gradThreshold) {
        return true;
    }
    return false;
}