#pragma once
#include <math.h>
#include "audio_model.h"

void runModel(const float* features, float* probabilities) {
  float input[18];
  float hidden1[32];
  float hidden2[16];

  for (int i = 0; i < 18; ++i) {
    input[i] = (features[i] - MODEL_MEAN[i]) / MODEL_SCALE[i];
  }

  for (int j = 0; j < 32; ++j) {
    float sum = MODEL_B0[j];
    for (int i = 0; i < 18; ++i) sum += input[i] * MODEL_W0[i][j];
    hidden1[j] = fmaxf(0.0f, sum);
  }

  for (int j = 0; j < 16; ++j) {
    float sum = MODEL_B1[j];
    for (int i = 0; i < 32; ++i) sum += hidden1[i] * MODEL_W1[i][j];
    hidden2[j] = fmaxf(0.0f, sum);
  }

  for (int j = 0; j < 4; ++j) {
    float sum = MODEL_B2[j];
    for (int i = 0; i < 16; ++i) sum += hidden2[i] * MODEL_W2[i][j];
    probabilities[j] = sum;
  }

  float maximum = probabilities[0];
  for (int j = 1; j < 4; ++j) maximum = fmaxf(maximum, probabilities[j]);

  float total = 0.0f;
  for (int j = 0; j < 4; ++j) {
    probabilities[j] = expf(probabilities[j] - maximum);
    total += probabilities[j];
  }
  for (int j = 0; j < 4; ++j) probabilities[j] /= total;
}

int topClass(const float* probabilities) {
  int best = 0;
  for (int j = 1; j < 4; ++j) {
    if (probabilities[j] > probabilities[best]) best = j;
  }
  return best;
}

