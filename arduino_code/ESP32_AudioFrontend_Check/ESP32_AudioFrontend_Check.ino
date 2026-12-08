#include <Arduino.h>
#include <math.h>

#include "audio_frontend.h"
#include "audio_reference_cases.h"
#include "audio_frontend_reference.h"

constexpr int kInputCount =
    kAudioMelBands * kAudioFrameCount;

static_assert(
    kInputCount == kAudioReferenceInputElements,
    "Input dimensions differ."
);
static_assert(
    kAudioFrontendReferenceCases == kAudioReferenceCount,
    "Reference case counts differ."
);
static_assert(
    kAudioFrontendReferenceSamples == kAudioWindowSamples,
    "PCM window lengths differ."
);

AudioFrontend frontend;

float calculated_logmel[kInputCount];
float calculated_scaled[kInputCount];
int8_t calculated_int8[kInputCount];

void runAudioCheck() {
  int total_changed = 0;
  int maximum_int8_difference = 0;
  float maximum_logmel_difference = 0.0f;
  float maximum_scaled_difference = 0.0f;

  Serial.println("\nPCM to log-mel reference check");

  for (int case_id = 0;
       case_id < kAudioReferenceCount;
       ++case_id) {

    const int16_t* pcm =
        g_audio_reference_pcm
        + case_id * kAudioWindowSamples;

    const uint32_t started = micros();

    const bool success = frontend.process(
        pcm,
        calculated_logmel,
        calculated_scaled,
        calculated_int8
    );

    const uint32_t elapsed = micros() - started;

    if (!success) {
      Serial.println("ERROR: Audio processing failed.");
      return;
    }

    float logmel_difference = 0.0f;
    float scaled_difference = 0.0f;
    int changed = 0;
    int int8_difference = 0;

    for (int i = 0; i < kInputCount; ++i) {
      const int reference_index =
          case_id * kInputCount + i;

      logmel_difference = fmaxf(
          logmel_difference,
          fabsf(
              calculated_logmel[i]
              - g_audio_reference_logmel[reference_index]
          )
      );

      scaled_difference = fmaxf(
          scaled_difference,
          fabsf(
              calculated_scaled[i]
              - g_audio_reference_scaled[reference_index]
          )
      );

      int difference =
          static_cast<int>(calculated_int8[i])
          - static_cast<int>(
              g_audio_reference_inputs[reference_index]
          );

      if (difference < 0) difference = -difference;
      if (difference > 0) ++changed;
      if (difference > int8_difference) {
        int8_difference = difference;
      }
    }

    total_changed += changed;

    maximum_logmel_difference = fmaxf(
        maximum_logmel_difference, logmel_difference
    );
    maximum_scaled_difference = fmaxf(
        maximum_scaled_difference, scaled_difference
    );

    if (int8_difference > maximum_int8_difference) {
      maximum_int8_difference = int8_difference;
    }

    Serial.printf(
        "Case %d | class=%s | frontend=%lu us\n",
        case_id + 1,
        g_audio_class_names[
            g_audio_reference_labels[case_id]
        ],
        static_cast<unsigned long>(elapsed)
    );

    Serial.printf(
        "  max_logmel_diff=%.6f dB | "
        "max_scaled_diff=%.7f\n",
        logmel_difference,
        scaled_difference
    );

    Serial.printf(
        "  changed_int8=%d/%d | max_int8_diff=%d\n",
        changed, kInputCount, int8_difference
    );
  }

  Serial.printf(
      "Changed int8 inputs: %d/%d\n",
      total_changed,
      kAudioReferenceCount * kInputCount
  );
  Serial.printf(
      "Maximum int8 difference: %d\n",
      maximum_int8_difference
  );
  Serial.printf(
      "Maximum log-mel difference: %.6f dB\n",
      maximum_logmel_difference
  );
  Serial.printf(
      "Maximum normalized difference: %.7f\n",
      maximum_scaled_difference
  );

  Serial.println("Send r to repeat.");
}

void setup() {
  Serial.begin(115200);
  delay(3000);

  const esp_err_t status = frontend.begin();

  if (status != ESP_OK) {
    Serial.printf(
        "ERROR: FFT initialization failed: %d\n",
        static_cast<int>(status)
    );

    while (true) delay(1000);
  }

  runAudioCheck();
}

void loop() {
  if (Serial.available()) {
    const char command =
        static_cast<char>(Serial.read());

    if (command == 'r' || command == 'R') {
      runAudioCheck();
    }
  }

  delay(5);
}