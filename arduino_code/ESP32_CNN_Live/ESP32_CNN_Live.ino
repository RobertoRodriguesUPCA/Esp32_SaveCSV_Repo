#include <Arduino.h>
#include <ESP_I2S.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "audio_frontend.h"
#include "audio_cnn_esp32_model_data.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Use EloquentTinyML with the runtime supplied with Arduino-ESP32.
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

constexpr int kSckPin = 26;
constexpr int kWsPin = 25;
constexpr int kSdPin = 33;

constexpr uint8_t kOperationCount = 8;
constexpr size_t kArenaSize = 16 * 1024;

constexpr int kInputCount =
    kAudioMelBands * kAudioFrameCount;

constexpr uint32_t kHopBudgetUs =
    (1000000UL * kAudioWindowHop) / kAudioSampleRate;

constexpr int kWarmupBlocks =
    (kAudioSampleRate + kAudioWindowHop - 1)
    / kAudioWindowHop;

static_assert(
    kAudioWindowSamples == 2 * kAudioWindowHop,
    "This window builder expects 50 percent overlap."
);

Eloquent::TF::Sequential<kOperationCount, kArenaSize> tf;
AudioFrontend frontend;
I2SClass microphone;

// Two 32-bit slots, matching the dataset acquisition.
int32_t raw_frames[kAudioWindowHop][2];

int16_t pcm_window[kAudioWindowSamples];
float calculated_logmel[kInputCount];
float calculated_scaled[kInputCount];
int8_t input_values[kInputCount];

size_t filled_samples = 0;

volatile uint32_t rx_overflows = 0;

uint32_t processed_windows = 0;
uint32_t slow_windows = 0;
uint32_t maximum_processing_us = 0;

int last_printed_class = -1;
uint32_t last_report_ms = 0;

void stopWithError(const char* message) {
  Serial.println(message);

  while (true) {
    delay(1000);
  }
}

// Called from the I2S interrupt: no printing or processing here.
bool IRAM_ATTR onReceiveOverflow(
    i2s_chan_handle_t channel,
    i2s_event_data_t* event,
    void* context
) {
  rx_overflows = rx_overflows + 1;
  return false;
}

void readRawBlock() {
  const size_t received = microphone.readBytes(
      reinterpret_cast<char*>(raw_frames),
      sizeof(raw_frames)
  );

  if (received != sizeof(raw_frames)) {
    Serial.printf(
        "I2S bytes received: %u; expected: %u\n",
        static_cast<unsigned>(received),
        static_cast<unsigned>(sizeof(raw_frames))
    );

    stopWithError("ERROR: Incomplete I2S read.");
  }

  if (rx_overflows != 0) {
    stopWithError(
        "ERROR: I2S receive overflow. Audio continuity was lost."
    );
  }
}

void initializeModel() {
  tf.setNumInputs(kInputCount);
  tf.setNumOutputs(kAudioClassCount);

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
      tf.out->bytes != static_cast<size_t>(kAudioClassCount)) {

    stopWithError(
        "ERROR: Unexpected input/output types or sizes."
    );
  }

  if (tf.in->params.zero_point != kAudioInputZeroPoint ||
      tf.out->params.zero_point != kAudioOutputZeroPoint ||
      fabsf(tf.in->params.scale - kAudioInputScale) > 1e-8f ||
      fabsf(tf.out->params.scale - kAudioOutputScale) > 1e-8f) {

    stopWithError(
        "ERROR: Model and frontend quantization differ."
    );
  }
}

void initializeMicrophone() {
  microphone.setPins(kSckPin, kWsPin, -1, kSdPin);
  microphone.setTimeout(500);

  if (!microphone.begin(
          I2S_MODE_STD,
          kAudioSampleRate,
          I2S_DATA_BIT_WIDTH_32BIT,
          I2S_SLOT_MODE_STEREO
      )) {
    stopWithError("ERROR: I2S initialization failed.");
  }

  // Register callbacks while the channel is disabled.
  const i2s_chan_handle_t channel = microphone.rxChan();

  if (i2s_channel_disable(channel) != ESP_OK) {
    stopWithError("ERROR: Could not disable I2S.");
  }

  i2s_event_callbacks_t callbacks = {};
  callbacks.on_recv_q_ovf = onReceiveOverflow;

  if (i2s_channel_register_event_callback(
          channel, &callbacks, nullptr
      ) != ESP_OK) {
    stopWithError("ERROR: I2S callback registration failed.");
  }

  if (i2s_channel_enable(channel) != ESP_OK) {
    stopWithError("ERROR: Could not enable I2S.");
  }

  // Drain approximately one second during microphone startup.
  for (int block = 0; block < kWarmupBlocks; ++block) {
    readRawBlock();
  }

  filled_samples = 0;
}

void reportPrediction(
    int predicted_class,
    float score,
    float rms,
    uint32_t processing_us
) {
  const uint32_t now = millis();

  if (predicted_class == last_printed_class &&
      now - last_report_ms < 1000) {
    return;
  }

  char line[160];

  const int length = snprintf(
      line,
      sizeof(line),
      "n=%lu class=%s score=%.3f rms=%.5f "
      "ms=%.2f max=%.2f slow=%lu ovf=%lu\n",
      static_cast<unsigned long>(processed_windows),
      g_audio_class_names[predicted_class],
      score,
      rms,
      processing_us / 1000.0,
      maximum_processing_us / 1000.0,
      static_cast<unsigned long>(slow_windows),
      static_cast<unsigned long>(rx_overflows)
  );

  // Skip a message rather than wait for space in the serial buffer.
  if (length > 0 &&
      length < static_cast<int>(sizeof(line)) &&
      Serial.availableForWrite() >= length) {

    Serial.write(
        reinterpret_cast<const uint8_t*>(line),
        static_cast<size_t>(length)
    );

    last_printed_class = predicted_class;
    last_report_ms = now;
  }
}

void setup() {
  Serial.begin(115200);
  delay(3000);

  if (frontend.begin() != ESP_OK) {
    stopWithError("ERROR: FFT initialization failed.");
  }

  initializeModel();

  Serial.println("\nLive audio classification");
  Serial.printf(
      "Sample rate: %d Hz | window: %d | hop: %d\n",
      kAudioSampleRate,
      kAudioWindowSamples,
      kAudioWindowHop
  );
  Serial.printf(
      "Tensor arena reserved: %u; used: %u bytes\n",
      static_cast<unsigned>(kArenaSize),
      static_cast<unsigned>(
          tf.interpreter->arena_used_bytes()
      )
  );
  Serial.println("Starting microphone...");

  initializeMicrophone();

  Serial.println("Listening...");
}

void loop() {
  // DMA keeps receiving audio while the CPU processes each window.
  readRawBlock();

  const uint32_t started = micros();

  if (filled_samples == kAudioWindowSamples) {
    memmove(
        pcm_window,
        pcm_window + kAudioWindowHop,
        (kAudioWindowSamples - kAudioWindowHop)
            * sizeof(pcm_window[0])
    );

    filled_samples -= kAudioWindowHop;
  }

  for (int i = 0; i < kAudioWindowHop; ++i) {
    // Same conversion used when acquiring the dataset.
    pcm_window[filled_samples + i] =
        static_cast<int16_t>(raw_frames[i][0] >> 16);
  }

  filled_samples += kAudioWindowHop;

  if (filled_samples < kAudioWindowSamples) {
    return;
  }

  if (!frontend.process(
          pcm_window,
          calculated_logmel,
          calculated_scaled,
          input_values
      )) {
    stopWithError("ERROR: Audio processing failed.");
  }

  if (!tf.predict(input_values).isOk()) {
    Serial.println(tf.exception.toString());
    stopWithError("ERROR: Model inference failed.");
  }

  const int predicted_class = tf.classification;

  const float score =
      (static_cast<int>(tf.out->data.int8[predicted_class])
       - kAudioOutputZeroPoint)
      * kAudioOutputScale;

  float square_sum = 0.0f;

  for (int i = 0; i < kAudioWindowSamples; ++i) {
    const float sample =
        static_cast<float>(pcm_window[i])
        / kAudioPcmDivisor;

    square_sum += sample * sample;
  }

  const float rms =
      sqrtf(square_sum / kAudioWindowSamples);

  const uint32_t processing_us = micros() - started;

  ++processed_windows;

  if (processing_us > maximum_processing_us) {
    maximum_processing_us = processing_us;
  }

  if (processing_us > kHopBudgetUs) {
    ++slow_windows;
  }

  if (rx_overflows != 0) {
    stopWithError(
        "ERROR: I2S receive overflow. Audio continuity was lost."
    );
  }

  reportPrediction(
      predicted_class, score, rms, processing_us
  );
}