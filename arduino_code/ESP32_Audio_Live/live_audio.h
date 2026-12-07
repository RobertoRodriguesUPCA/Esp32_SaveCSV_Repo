#pragma once
#include <Arduino.h>
#include <ESP_I2S.h>
#include <esp_heap_caps.h>
#include <math.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "audio_features.h"
#include "audio_model.h"
#include "model_inference.h"

// Continuous acquisition and inference use separate tasks and owned buffers.
// No confidence threshold, smoothing or event counting is applied in this version.
namespace LiveAudio {
constexpr int kBclkPin = 26;
constexpr int kWsPin = 25;
constexpr int kDataPin = 33;
constexpr int kSampleRate = 16000;
constexpr int kWindowSize = 8000;
constexpr int kWindowHop = 4000;
constexpr int kReadFrames = 256;
constexpr int kPoolSize = 3;
constexpr int kWarmupSamples = 2 * kSampleRate;
static_assert(MODEL_INPUTS == 18 && MODEL_OUTPUTS == 4, "Unexpected model shape");
static_assert(AudioFeatures::WINDOW_SIZE == kWindowSize, "Window size mismatch");
static_assert(AudioFeatures::SAMPLE_RATE == kSampleRate, "Sample rate mismatch");

struct AudioWindow {
  int16_t pcm[kWindowSize];
  uint32_t sequence;
  uint32_t endedAtMs;
};

struct StreamStats {
  uint32_t dmaOverruns;
  uint32_t readErrors;
  uint32_t skippedWindows;
  int lastReadError;
  bool warmedUp;
};

static I2SClass microphone;
static i2s_chan_handle_t receiveChannel = nullptr;
static QueueHandle_t freeWindows = nullptr;
static QueueHandle_t readyWindows = nullptr;
// Keep large audio buffers out of the classic ESP32's limited static DRAM.
// Allocate once at startup, in internal byte-addressable RAM (no PSRAM needed).
static AudioWindow* pool[kPoolSize] = {};
static int16_t* ring = nullptr;
static int32_t inputFrames[kReadFrames][2];
static portMUX_TYPE statsMux = portMUX_INITIALIZER_UNLOCKED;
static StreamStats stats = {};

inline StreamStats snapshotStats() {
  portENTER_CRITICAL(&statsMux);
  const StreamStats copy = stats;
  portEXIT_CRITICAL(&statsMux);
  return copy;
}

static bool IRAM_ATTR onReceiveOverflow(i2s_chan_handle_t,
                                       i2s_event_data_t*, void*) {
  portENTER_CRITICAL_ISR(&statsMux);
  ++stats.dmaOverruns;
  portEXIT_CRITICAL_ISR(&statsMux);
  return false;
}

inline void countSkippedWindow() {
  portENTER_CRITICAL(&statsMux);
  ++stats.skippedWindows;
  portEXIT_CRITICAL(&statsMux);
}

inline void publishWindow(int writePosition, uint32_t sequence) {
  AudioWindow* destination = nullptr;
  if (xQueueReceive(freeWindows, &destination, 0) != pdTRUE) {
    countSkippedWindow();
    return;
  }
  // The next write position is the oldest sample of the completed window.
  const int firstPart = kWindowSize - writePosition;
  memcpy(destination->pcm, ring + writePosition, firstPart * sizeof(int16_t));
  memcpy(destination->pcm + firstPart, ring, writePosition * sizeof(int16_t));
  destination->sequence = sequence;
  destination->endedAtMs = millis();
  if (xQueueSend(readyWindows, &destination, 0) != pdTRUE) {
    countSkippedWindow();
    xQueueSend(freeWindows, &destination, 0);
  }
}

static void captureTask(void*) {
  int writePosition = 0;
  int samplesUntilWindow = kWindowSize;
  int warmupRemaining = kWarmupSamples;
  uint32_t sequence = 0;
  uint32_t seenOverruns = snapshotStats().dmaOverruns;

  for (;;) {
    size_t bytesRead = 0;
    const esp_err_t error = i2s_channel_read(
        receiveChannel, inputFrames, sizeof(inputFrames), &bytesRead, 1000);
    const uint32_t currentOverruns = snapshotStats().dmaOverruns;
    const bool readFailed = error != ESP_OK || bytesRead != sizeof(inputFrames);
    if (readFailed || currentOverruns != seenOverruns) {
      if (readFailed) {
        portENTER_CRITICAL(&statsMux);
        ++stats.readErrors;
        stats.lastReadError = error == ESP_OK ? ESP_FAIL : error;
        portEXIT_CRITICAL(&statsMux);
      }
      // Refill a complete window after any gap; never join across a known gap.
      writePosition = 0;
      samplesUntilWindow = kWindowSize;
      seenOverruns = currentOverruns;
      if (readFailed) vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    for (int frame = 0; frame < kReadFrames; ++frame) {
      if (warmupRemaining > 0) {
        --warmupRemaining;
        if (warmupRemaining == 0) {
          portENTER_CRITICAL(&statsMux);
          stats.warmedUp = true;
          portEXIT_CRITICAL(&statsMux);
        }
        continue;
      }
      // Same conversion as the recording firmware: left 32-bit slot -> PCM16.
      ring[writePosition] = static_cast<int16_t>(inputFrames[frame][0] >> 16);
      if (++writePosition == kWindowSize) writePosition = 0;
      if (--samplesUntilWindow == 0) {
        publishWindow(writePosition, ++sequence);
        samplesUntilWindow = kWindowHop;
      }
    }
  }
}

inline void fatal(const char* message, int error = ESP_FAIL) {
  Serial.printf("ERROR: %s (%s)\n", message, esp_err_to_name(error));
  for (;;) delay(1000);
}

inline void begin() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\nESP32 live audio classifier");
  Serial.println("16 kHz | window=500 ms | hop=250 ms | raw model predictions");
  Serial.println("INMP441: SCK=26 WS=25 SD=33 L/R=GND VDD=3V3");
  AudioFeatures::begin();
  const uint32_t audioCaps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
  Serial.printf("Internal heap before audio buffers: %lu bytes; largest block: %lu\n",
                (unsigned long)heap_caps_get_free_size(audioCaps),
                (unsigned long)heap_caps_get_largest_free_block(audioCaps));
  ring = static_cast<int16_t*>(heap_caps_malloc(kWindowSize * sizeof(int16_t), audioCaps));
  if (!ring) fatal("Cannot allocate audio ring buffer");
  for (int i = 0; i < kPoolSize; ++i) {
    pool[i] = static_cast<AudioWindow*>(heap_caps_malloc(sizeof(AudioWindow), audioCaps));
    if (!pool[i]) fatal("Cannot allocate audio window buffer");
  }
  freeWindows = xQueueCreate(kPoolSize, sizeof(AudioWindow*));
  readyWindows = xQueueCreate(kPoolSize, sizeof(AudioWindow*));
  if (!freeWindows || !readyWindows) fatal("Cannot allocate window queues");
  for (int i = 0; i < kPoolSize; ++i) {
    AudioWindow* window = pool[i];
    if (xQueueSend(freeWindows, &window, 0) != pdTRUE) fatal("Cannot initialize window pool");
  }

  microphone.setPins(kBclkPin, kWsPin, -1, kDataPin);
  if (!microphone.begin(I2S_MODE_STD, kSampleRate,
                        I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO)) {
    fatal("Cannot initialize I2S", microphone.lastError());
  }
  receiveChannel = microphone.rxChan();
  // Callbacks must be registered with the I2S channel stopped.
  esp_err_t error = i2s_channel_disable(receiveChannel);
  if (error != ESP_OK) fatal("Cannot stop I2S for callback registration", error);
  i2s_event_callbacks_t callbacks = {};
  callbacks.on_recv_q_ovf = onReceiveOverflow;
  error = i2s_channel_register_event_callback(receiveChannel, &callbacks, nullptr);
  if (error != ESP_OK) fatal("Cannot register I2S overflow callback", error);
  error = i2s_channel_enable(receiveChannel);
  if (error != ESP_OK) fatal("Cannot start I2S", error);

#if CONFIG_FREERTOS_UNICORE
  const BaseType_t captureCore = 0;
#else
  const BaseType_t captureCore = (ARDUINO_RUNNING_CORE == 0) ? 1 : 0;
#endif
  if (xTaskCreatePinnedToCore(captureTask, "audio_capture", 6144, nullptr,
                              3, nullptr, captureCore) != pdPASS) {
    fatal("Cannot create audio capture task");
  }
  Serial.printf("Free heap: %lu bytes | capture core: %d\n",
                (unsigned long)ESP.getFreeHeap(), (int)captureCore);
  Serial.println("Warming up for 2 seconds. Then classify continuously.");
  Serial.println("Constant PCM -> no_signal. Model probability is not calibrated accuracy.");
}

inline void tick() {
  static uint32_t lastStatusMs = millis();
  AudioWindow* window = nullptr;
  if (xQueueReceive(readyWindows, &window, pdMS_TO_TICKS(100)) != pdTRUE) {
    if ((uint32_t)(millis() - lastStatusMs) >= 1000) {
      const StreamStats state = snapshotStats();
      Serial.printf("%s | overrun=%lu read_err=%lu skipped=%lu last_error=%d\n",
                    state.warmedUp ? "Waiting for a complete window" : "Warming up",
                    (unsigned long)state.dmaOverruns, (unsigned long)state.readErrors,
                    (unsigned long)state.skippedWindows, state.lastReadError);
      lastStatusMs = millis();
    }
    return;
  }

  const uint32_t sequence = window->sequence;
  const uint32_t endedAtMs = window->endedAtMs;
  int16_t minimum = window->pcm[0];
  int16_t maximum = minimum;
  unsigned clipped = 0;
  for (int i = 0; i < kWindowSize; ++i) {
    const int16_t sample = window->pcm[i];
    if (sample < minimum) minimum = sample;
    if (sample > maximum) maximum = sample;
    if (sample <= -32760 || sample >= 32760) ++clipped;
  }

  float features[18] = {};
  float probabilities[4] = {};
  const char* label = "no_signal";
  float probability = NAN;
  uint32_t featureTime = 0;
  uint32_t modelTime = 0;
  if (minimum != maximum) {
    uint32_t started = micros();
    AudioFeatures::extract(window->pcm, features);
    featureTime = micros() - started;
    bool valid = true;
    for (int i = 0; i < 18; ++i) valid = valid && isfinite(features[i]);
    if (valid) {
      started = micros();
      runModel(features, probabilities);
      modelTime = micros() - started;
      for (int j = 0; j < 4; ++j) valid = valid && isfinite(probabilities[j]);
    }
    if (valid) {
      const int predicted = topClass(probabilities);
      label = MODEL_CLASS_NAMES[predicted];
      probability = probabilities[predicted];
    } else {
      label = "invalid_features";
    }
  }
  // Release ownership before Serial output; capture can reuse this buffer now.
  if (xQueueSend(freeWindows, &window, 0) != pdTRUE) fatal("Window pool ownership error");
  const StreamStats state = snapshotStats();
  Serial.printf(
      "#%lu end_ms=%lu label=%s p=%.3f rms=%.5f peak=%.4f clipped=%u "
      "dsp_ms=%.1f model_us=%lu lag_ms=%lu overrun=%lu read_err=%lu skipped=%lu\n",
      (unsigned long)sequence, (unsigned long)endedAtMs, label, probability,
      features[0], features[1], clipped, featureTime / 1000.0f,
      (unsigned long)modelTime, (unsigned long)(millis() - endedAtMs),
      (unsigned long)state.dmaOverruns, (unsigned long)state.readErrors,
      (unsigned long)state.skippedWindows);
  lastStatusMs = millis();
}
}  // namespace LiveAudio
