#ifndef SCHEDULER_HPP
#define SCHEDULER_HPP

#include <iostream>
#include <cfloat>

struct SNN_Scheduler_Config {
    float lr;
    float lrMin = 1e-10;
    float lrMax = 1e2;
    float lossThreshold = 1e5f;
    float lrDecayA = 0.99f;
    float lrDecayB = 0.999f;
    float gradThreshold = 3.0f;
    float factor = 0.8f;
    float strideFactor = 0.0001f;
    int patience = 1;
};

class SNN_Scheduler {
public:
    SNN_Scheduler(const SNN_Scheduler_Config config);
    SNN_Scheduler();
	~SNN_Scheduler();

    float step(float current_loss);

    float getLearningRate();

    bool isGradientExploding(float currentLoss);

private:
    float lr;
    float lrMin;
    float lrMax;
    float lossThreshold;
    float lrDecayA;
    float lrDecayB;
    float strideFactor;
    float gradThreshold;
    float factor;
    float factorMin;
    int patience;
    float bestLoss;
    int wait;
    
    float clamp(float value, float minVal, float maxVal);
};

#endif // SCHEDULER_HPP
