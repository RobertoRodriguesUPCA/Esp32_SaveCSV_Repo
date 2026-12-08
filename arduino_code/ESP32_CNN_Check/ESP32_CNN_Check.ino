#include <Arduino.h>
#include <math.h>
#include <string.h>

#include "audio_cnn_esp32_model_data.h"
#include "audio_frontend_config.h"
#include "audio_reference_cases.h"

// TensorFlow Lite Micro supplied with Arduino-ESP32.
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Connect EloquentTinyML to the runtime supplied with the board.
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
constexpr size_t kArenaSize = 96 * 1024;

Eloquent::TF::Sequential<kOperationCount, kArenaSize> tf;

int8_t input_values[kAudioReferenceInputElements];

void stopWithError(const char* message) {
  Serial.println(message);

  while (true) {
    delay(1000);
  }
}

void runReferenceCases() {
  int matched_classes = 0;
  int maximum_output_difference = 0;

  Serial.println("\nCNN reference check");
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

  for (int case_id = 0;
       case_id < kAudioReferenceCount;
       ++case_id) {

    memcpy(
        input_values,
        g_audio_reference_inputs
            + case_id * kAudioReferenceInputElements,
        sizeof(input_values)
    );

    if (!tf.predict(input_values).isOk()) {
      Serial.println(tf.exception.toString());
      return;
    }

    const int expected_class =
        g_audio_reference_predictions[case_id];

    const int predicted_class = tf.classification;
    const bool matches = predicted_class == expected_class;

    if (matches) {
      ++matched_classes;
    }

    int case_difference = 0;

    for (int i = 0;
         i < kAudioReferenceOutputElements;
         ++i) {

      int difference =
          static_cast<int>(tf.out->data.int8[i])
          - static_cast<int>(
              g_audio_reference_outputs[
                  case_id * kAudioReferenceOutputElements + i
              ]
          );

      if (difference < 0) {
        difference = -difference;
      }

      if (difference > case_difference) {
        case_difference = difference;
      }
    }

    if (case_difference > maximum_output_difference) {
      maximum_output_difference = case_difference;
    }

    Serial.printf(
        "Case %d | PC=%s | ESP32=%s | match=%s | "
        "max_output_diff=%d | benchmark=%lu us\n",
        case_id + 1,
        g_audio_class_names[expected_class],
        g_audio_class_names[predicted_class],
        matches ? "yes" : "no",
        case_difference,
        static_cast<unsigned long>(
            tf.benchmark.microseconds()
        )
    );
  }

  Serial.printf(
      "Matched classes: %d/%d\n",
      matched_classes,
      kAudioReferenceCount
  );
  Serial.printf(
      "Maximum int8 output difference: %d\n",
      maximum_output_difference
  );
  Serial.println("Send r to repeat.");
}

void setup() {
  Serial.begin(115200);
  delay(3000);

  tf.setNumInputs(kAudioReferenceInputElements);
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