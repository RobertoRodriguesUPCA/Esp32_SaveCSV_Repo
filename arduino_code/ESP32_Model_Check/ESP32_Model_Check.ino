#include <Arduino.h>
#include <math.h>
#include "audio_model.h"

void runModel(const float* features, float* probabilities) {
  float input[18];
  float hidden1[32];
  float hidden2[16];

  // Apply the same normalization used in Python.
  for (int i = 0; i < 18; ++i) {
    input[i] = (features[i] - MODEL_MEAN[i]) / MODEL_SCALE[i];
  }

  // First hidden layer: 18 -> 32, ReLU.
  for (int j = 0; j < 32; ++j) {
    float sum = MODEL_B0[j];
    for (int i = 0; i < 18; ++i) {
      sum += input[i] * MODEL_W0[i][j];
    }
    hidden1[j] = fmaxf(0.0f, sum);
  }

  // Second hidden layer: 32 -> 16, ReLU.
  for (int j = 0; j < 16; ++j) {
    float sum = MODEL_B1[j];
    for (int i = 0; i < 32; ++i) {
      sum += hidden1[i] * MODEL_W1[i][j];
    }
    hidden2[j] = fmaxf(0.0f, sum);
  }

  // Output layer: 16 -> 4.
  for (int j = 0; j < 4; ++j) {
    float sum = MODEL_B2[j];
    for (int i = 0; i < 16; ++i) {
      sum += hidden2[i] * MODEL_W2[i][j];
    }
    probabilities[j] = sum;
  }

  // Numerically stable softmax.
  float maximum = probabilities[0];
  for (int j = 1; j < 4; ++j) {
    maximum = fmaxf(maximum, probabilities[j]);
  }

  float total = 0.0f;
  for (int j = 0; j < 4; ++j) {
    probabilities[j] = expf(probabilities[j] - maximum);
    total += probabilities[j];
  }

  for (int j = 0; j < 4; ++j) {
    probabilities[j] /= total;
  }
}

int topClass(const float* probabilities) {
  int best = 0;
  for (int j = 1; j < 4; ++j) {
    if (probabilities[j] > probabilities[best]) best = j;
  }
  return best;
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\nESP32 model self-test");

  bool allPassed = true;

  for (int test = 0; test < 4; ++test) {
    float probabilities[4];

    const uint32_t started = micros();
    runModel(MODEL_TEST_FEATURES[test], probabilities);
    const uint32_t elapsed = micros() - started;

    const int predicted = topClass(probabilities);
    const int expected = topClass(MODEL_TEST_PROBABILITIES[test]);

    float maximumError = 0.0f;
    bool passed = predicted == expected;

    for (int j = 0; j < 4; ++j) {
      const float error = fabsf(
        probabilities[j] - MODEL_TEST_PROBABILITIES[test][j]
      );

      if (!isfinite(probabilities[j]) || error > 0.0001f) {
        passed = false;
      }
      maximumError = fmaxf(maximumError, error);
    }

    allPassed = allPassed && passed;

    Serial.printf(
      "Test %d | expected=%s | predicted=%s | "
      "max_error=%.8f | %lu us | %s\n",
      test + 1,
      MODEL_CLASS_NAMES[expected],
      MODEL_CLASS_NAMES[predicted],
      maximumError,
      (unsigned long)elapsed,
      passed ? "PASS" : "FAIL"
    );
  }

  Serial.println(
    allPassed ? "ALL TESTS PASSED" : "SELF-TEST FAILED"
  );
}

void loop() {
  delay(1000);
}