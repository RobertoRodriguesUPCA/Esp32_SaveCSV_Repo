#include <Arduino.h>
#include <math.h>
#include "audio_features.h"
#include "audio_model.h"
#include "model_inference.h"
#include "reference_audio.h"

void setup() {
  Serial.begin(115200);
  delay(1500);
  AudioFeatures::begin();
  Serial.println("\nESP32 PCM -> features -> model self-test");
  bool allPassed = true;

  for (int test = 0; test < REFERENCE_COUNT; ++test) {
    float features[18];
    float probabilities[4];
    uint32_t started = micros();
    AudioFeatures::extract(REFERENCE_PCM[test], features);
    const uint32_t featureTime = micros() - started;
    started = micros();
    runModel(features, probabilities);
    const uint32_t modelTime = micros() - started;

    bool passed = true;
    float maximumScaledError = 0.0f;
    float maximumProbabilityError = 0.0f;
    for (int i = 0; i < 18; ++i) {
      const float expected = REFERENCE_FEATURES[test][i];
      const float error = fabsf(features[i] - expected);
      const float scaledError = error / MODEL_SCALE[i];
      const float tolerance = fmaxf(0.00001f, 0.001f * fabsf(expected));
      maximumScaledError = fmaxf(maximumScaledError, scaledError);
      if (!isfinite(features[i]) || error > tolerance || scaledError > 0.001f) {
        passed = false;
        Serial.printf("  FEATURE FAIL %s | Python=%.9g ESP32=%.9g\n",
                      AudioFeatures::NAMES[i], expected, features[i]);
      }
    }
    for (int j = 0; j < 4; ++j) {
      const float error = fabsf(probabilities[j] - REFERENCE_PROBABILITIES[test][j]);
      maximumProbabilityError = fmaxf(maximumProbabilityError, error);
      if (!isfinite(probabilities[j]) || error > 0.0001f) passed = false;
    }
    const int predicted = topClass(probabilities);
    const int expected = topClass(REFERENCE_PROBABILITIES[test]);
    if (predicted != expected) passed = false;
    allPassed = allPassed && passed;
    Serial.printf("Test %d [%s] | expected=%s predicted=%s | %s\n",
                  test + 1, REFERENCE_NAMES[test], MODEL_CLASS_NAMES[expected],
                  MODEL_CLASS_NAMES[predicted], passed ? "PASS" : "FAIL");
    Serial.printf("  max_scaled_feature_error=%.7f max_probability_error=%.7f\n",
                  maximumScaledError, maximumProbabilityError);
    Serial.printf("  features=%lu us model=%lu us\n",
                  (unsigned long)featureTime, (unsigned long)modelTime);
  }
  Serial.println(allPassed ? "ALL FEATURE TESTS PASSED" : "FEATURE SELF-TEST FAILED");
}

void loop() {
  delay(1000);
}
