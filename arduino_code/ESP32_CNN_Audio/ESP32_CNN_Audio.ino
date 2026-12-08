#include <Arduino.h>
#include <math.h>
#include <string.h>

#include "audio_frontend.h"
#include "audio_cnn_esp32_model_data.h"
#include "audio_reference_cases.h"
#include "audio_frontend_reference.h"

// TensorFlow Lite Micro supplied with Arduino-ESP32.
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Connect EloquentTinyML to the board's runtime.
#define ELOQUENT_TFLM

using tflite::Model;
using tflite::MicroInterpreter;
using tflite::MicroMutableOpResolver;

namespace eloq {
namespace tf {

template<uint8_t numOps>
MicroInterpreter* newInterpreter(
    MicroMutableOpResolver<numOps>* resolver,
    const Model* model,
    uint8_t* arena,
    size_t arenaSize
) {
  return new MicroInterpreter(
      model, *resolver, arena, arenaSize
  );
}

}
}

#include <eloquent_tinyml.h>

constexpr uint8_t kOperationCount = 8;
constexpr size_t kArenaSize = 16 * 1024;

constexpr int kInputCount =
    kAudioMelBands * kAudioFrameCount;

constexpr uint32_t kHopBudgetUs =
    (1000000UL * kAudioWindowHop) / kAudioSampleRate;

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

Eloquent::TF::Sequential<kOperationCount, kArenaSize> tf;
AudioFrontend frontend;

float calculated_logmel[kInputCount];
float calculated_scaled[kInputCount];
int8_t input_values[kInputCount];

void stopWithError(const char* message) {
  Serial.println(message);

  while (true) {
    delay(1000);
  }
}

int absoluteDifference(int first, int second) {
  const int difference = first - second;
  return difference < 0 ? -difference : difference;
}

void runReferenceCases() {
  int matched_classes = 0;
  int total_changed_inputs = 0;
  int maximum_input_difference = 0;
  int maximum_output_difference = 0;
  int cases_over_budget = 0;

  uint32_t maximum_total_us = 0;
  uint32_t sum_total_us = 0;

  Serial.println("\nPCM to CNN reference check");

  Serial.printf(
      "Model bytes: %u\n",
      static_cast<unsigned>(g_audio_cnn_model_data_len)
  );
  Serial.printf(
      "Tensor arena reserved: %u bytes\n",
      static_cast<unsigned>(kArenaSize)
  );
  Serial.printf(
      "Tensor arena used: %u bytes\n",
      static_cast<unsigned>(
          tf.interpreter->arena_used_bytes()
      )
  );
  Serial.printf(
      "Free heap: %u bytes\n",
      static_cast<unsigned>(ESP.getFreeHeap())
  );
  Serial.printf(
      "Window hop budget: %lu us\n",
      static_cast<unsigned long>(kHopBudgetUs)
  );

  for (int case_id = 0;
       case_id < kAudioReferenceCount;
       ++case_id) {

    const int16_t* pcm =
        g_audio_reference_pcm
        + case_id * kAudioWindowSamples;

    // Measure processing and inference together.
    const uint32_t started = micros();

    const bool audio_ok = frontend.process(
        pcm,
        calculated_logmel,
        calculated_scaled,
        input_values
    );

    const uint32_t audio_finished = micros();

    if (!audio_ok) {
      Serial.println("ERROR: Audio processing failed.");
      return;
    }

    const bool model_ok =
        tf.predict(input_values).isOk();

    const uint32_t finished = micros();

    if (!model_ok) {
      Serial.println(tf.exception.toString());
      return;
    }

    const uint32_t frontend_us =
        audio_finished - started;
    const uint32_t model_us =
        finished - audio_finished;
    const uint32_t total_us =
        finished - started;

    // Comparisons and serial output are outside the timing.
    const int expected_class =
        g_audio_reference_predictions[case_id];
    const int predicted_class = tf.classification;
    const bool matches =
        predicted_class == expected_class;

    if (matches) {
      ++matched_classes;
    }

    int changed_inputs = 0;
    int case_input_difference = 0;
    int case_output_difference = 0;

    for (int i = 0; i < kInputCount; ++i) {
      const int reference_index =
          case_id * kInputCount + i;

      const int difference = absoluteDifference(
          input_values[i],
          g_audio_reference_inputs[reference_index]
      );

      if (difference > 0) {
        ++changed_inputs;
      }
      if (difference > case_input_difference) {
        case_input_difference = difference;
      }
    }

    for (int i = 0;
         i < kAudioReferenceOutputElements;
         ++i) {

      const int reference_index =
          case_id * kAudioReferenceOutputElements + i;

      const int difference = absoluteDifference(
          tf.out->data.int8[i],
          g_audio_reference_outputs[reference_index]
      );

      if (difference > case_output_difference) {
        case_output_difference = difference;
      }
    }

    total_changed_inputs += changed_inputs;

    if (case_input_difference > maximum_input_difference) {
      maximum_input_difference = case_input_difference;
    }
    if (case_output_difference > maximum_output_difference) {
      maximum_output_difference = case_output_difference;
    }
    if (total_us > maximum_total_us) {
      maximum_total_us = total_us;
    }
    if (total_us > kHopBudgetUs) {
      ++cases_over_budget;
    }

    sum_total_us += total_us;

    const int32_t margin_us =
        static_cast<int32_t>(kHopBudgetUs)
        - static_cast<int32_t>(total_us);

    Serial.printf(
        "Case %d | PC=%s | ESP32=%s | match=%s\n",
        case_id + 1,
        g_audio_class_names[expected_class],
        g_audio_class_names[predicted_class],
        matches ? "yes" : "no"
    );
    Serial.printf(
        "  frontend=%lu us | model=%lu us | "
        "total=%lu us | margin=%ld us\n",
        static_cast<unsigned long>(frontend_us),
        static_cast<unsigned long>(model_us),
        static_cast<unsigned long>(total_us),
        static_cast<long>(margin_us)
    );
    Serial.printf(
        "  changed_inputs=%d/%d | "
        "max_input_diff=%d | max_output_diff=%d\n",
        changed_inputs,
        kInputCount,
        case_input_difference,
        case_output_difference
    );
  }

  Serial.printf(
      "Matched classes: %d/%d\n",
      matched_classes,
      kAudioReferenceCount
  );
  Serial.printf(
      "Changed int8 inputs: %d/%d\n",
      total_changed_inputs,
      kAudioReferenceCount * kInputCount
  );
  Serial.printf(
      "Maximum int8 input difference: %d\n",
      maximum_input_difference
  );
  Serial.printf(
      "Maximum int8 output difference: %d\n",
      maximum_output_difference
  );
  Serial.printf(
      "Average pipeline time: %.3f ms\n",
      static_cast<double>(sum_total_us)
          / kAudioReferenceCount / 1000.0
  );
  Serial.printf(
      "Maximum pipeline time: %lu us\n",
      static_cast<unsigned long>(maximum_total_us)
  );
  Serial.printf(
      "Cases over hop budget: %d/%d\n",
      cases_over_budget,
      kAudioReferenceCount
  );

  Serial.println("Send r to repeat.");
}

void setup() {
  Serial.begin(115200);
  delay(3000);

  if (frontend.begin() != ESP_OK) {
    stopWithError("ERROR: FFT initialization failed.");
  }

  tf.setNumInputs(kInputCount);
  tf.setNumOutputs(kAudioReferenceOutputElements);

  const bool registered =
      tf.resolver.AddConv2D() == kTfLiteOk &&
      tf.resolver.AddMaxPool2D() == kTfLiteOk &&
      tf.resolver.AddShape() == kTfLiteOk &&
      tf.resolver.AddStridedSlice() == kTfLiteOk &&
      tf.resolver.AddPack() == kTfLiteOk &&
      tf.resolver.AddReshape() == kTfLiteOk &&
      tf.resolver.AddFullyConnected() == kTfLiteOk &&
      tf.resolver.AddSoftmax() == kTfLiteOk;

  if (!registered) {
    stopWithError("ERROR: Operation registration failed.");
  }

  if (!tf.begin(g_audio_cnn_model_data).isOk()) {
    Serial.println(tf.exception.toString());
    stopWithError("ERROR: Model initialization failed.");
  }

  if (tf.in->type != kTfLiteInt8 ||
      tf.out->type != kTfLiteInt8 ||
      tf.in->bytes != sizeof(input_values) ||
      tf.out->bytes !=
          static_cast<size_t>(kAudioReferenceOutputElements)) {

    stopWithError(
        "ERROR: Unexpected input/output types or sizes."
    );
  }

  if (tf.in->params.zero_point != kAudioInputZeroPoint ||
      tf.out->params.zero_point != kAudioOutputZeroPoint ||
      fabsf(tf.in->params.scale - kAudioInputScale) > 1e-8f ||
      fabsf(tf.out->params.scale - kAudioOutputScale) > 1e-8f) {

    stopWithError(
        "ERROR: Model and audio header quantization differ."
    );
  }

  runReferenceCases();
}

void loop() {
  if (Serial.available()) {
    const char command =
        static_cast<char>(Serial.read());

    if (command == 'r' || command == 'R') {
      runReferenceCases();
    }
  }

  delay(5);
}