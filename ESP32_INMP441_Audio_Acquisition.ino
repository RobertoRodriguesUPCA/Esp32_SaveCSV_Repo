// Arduino IDE: ESP32 Dev Module, esp32 by Espressif Systems package 3.x.
// INMP441 -> ESP32: VDD -> 3V3, GND and L/R -> GND,
// SCK -> GPIO 26, WS -> GPIO 25, SD -> GPIO 33.
// Record with 1 s01. Then reply Y to save on the computer or N to discard.
// Run save_csv.py in PyCharm on the computer to save CSV files.
// Arduino IDE: close the Serial Monitor before starting the receiver.
// Each recording lasts 5 seconds after a 3-second countdown.

#include <Arduino.h>
#include <ESP_I2S.h>
#include <esp_random.h>
#include <stdio.h>
#include <stdlib.h>

constexpr int SCK_PIN = 26;
constexpr int WS_PIN = 25;
constexpr int SD_PIN = 33;
constexpr uint32_t SAMPLE_RATE = 16000;
constexpr unsigned RECORDING_SECONDS = 5;
constexpr size_t SAMPLES_PER_RECORDING = SAMPLE_RATE * RECORDING_SECONDS;
constexpr size_t FRAMES_PER_READ = 256;
constexpr size_t SAMPLES_PER_CSV_ROW = 128;
constexpr size_t MAX_SESSION_LENGTH = 24;
constexpr unsigned COUNTDOWN_SECONDS = 3;
static_assert(SAMPLE_RATE % SAMPLES_PER_CSV_ROW == 0,
              "Each CSV row must fit within a one-second buffer.");

I2SClass microphone;
int32_t inputFrames[FRAMES_PER_READ][2];
// Allocate the audio in one-second buffers on the ESP32 heap.
int16_t *pcm[RECORDING_SECONDS] = {};

bool hasRecording = false;
bool awaitingConfirmation = false;
unsigned recordedClass = 0;
char recordingId[19];  // c_ followed by 16 hexadecimal digits.
char recordedSession[MAX_SESSION_LENGTH + 1];

void showConfirmation() {
  Serial.println("Save this recording on the computer? (Y/N)");
  Serial.println("#CONFIRM");
}

bool readOneSecond(int16_t *destination) {
  for (size_t offset = 0; offset < SAMPLE_RATE;) {
    const size_t remaining = SAMPLE_RATE - offset;
    const size_t frames = remaining < FRAMES_PER_READ ? remaining : FRAMES_PER_READ;
    const size_t bytes = frames * sizeof(inputFrames[0]);
    if (microphone.readBytes(reinterpret_cast<char *>(inputFrames), bytes) != bytes) {
      return false;
    }

    if (destination != nullptr) {
      for (size_t i = 0; i < frames; ++i) {
        // With L/R connected to GND, data is in the first slot (left channel).
        // The upper 16 bits of the slot preserve the signed PCM16 sample.
        destination[offset + i] = static_cast<int16_t>(inputFrames[i][0] >> 16);
      }
    }
    offset += frames;
  }
  return true;
}

bool signalVaries() {
  for (size_t second = 0; second < RECORDING_SECONDS; ++second) {
    for (size_t i = 0; i < SAMPLE_RATE; ++i) {
      if (pcm[second][i] != pcm[0][0]) {
        return true;
      }
    }
  }
  return false;
}

void recordAudio(unsigned classId, const String &session) {
  microphone.setPins(SCK_PIN, WS_PIN, -1, SD_PIN);
  // Two 32-bit slots provide the 64 SCK pulses required per INMP441 frame.
  if (!microphone.begin(I2S_MODE_STD, SAMPLE_RATE,
                       I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO)) {
    microphone.end();
    Serial.println("Failed to initialize I2S.");
    Serial.println("#READY");
    return;
  }

  for (unsigned second = COUNTDOWN_SECONDS; second > 0; --second) {
    Serial.printf("%u...\n", second);
    // Drain DMA continuously during the countdown and microphone startup.
    if (!readOneSecond(nullptr)) {
      microphone.end();
      Serial.println("I2S read failed during the countdown.");
      Serial.println("#READY");
      return;
    }
  }

  Serial.println("NOW");
  hasRecording = false;
  for (size_t second = 0; second < RECORDING_SECONDS; ++second) {
    if (!readOneSecond(pcm[second])) {
      microphone.end();
      Serial.println("Incomplete recording. Send the command again.");
      Serial.println("#READY");
      return;
    }
  }
  microphone.end();
  if (!signalVaries()) {
    Serial.println("Constant signal. Check the microphone wiring.");
    Serial.println("#READY");
    return;
  }

  const unsigned long idHigh = esp_random();
  const unsigned long idLow = esp_random();
  snprintf(recordingId, sizeof(recordingId), "c_%08lx%08lx", idHigh, idLow);
  recordedClass = classId;
  session.toCharArray(recordedSession, sizeof(recordedSession));
  hasRecording = true;
  awaitingConfirmation = true;
  Serial.printf("Recording %s complete.\n", recordingId);
  showConfirmation();
}

uint32_t calculatePcmChecksum() {
  // FNV-1a over little-endian PCM16, verified by the computer receiver.
  uint32_t checksum = 2166136261u;
  for (size_t second = 0; second < RECORDING_SECONDS; ++second) {
    for (size_t i = 0; i < SAMPLE_RATE; ++i) {
      const uint16_t sampleValue = static_cast<uint16_t>(pcm[second][i]);
      checksum = (checksum ^ (sampleValue & 0xffu)) * 16777619u;
      checksum = (checksum ^ (sampleValue >> 8)) * 16777619u;
    }
  }
  return checksum;
}

void exportCsv() {
  if (!hasRecording) {
    Serial.println("First record using 0, 1, 2 or 3.");
    return;
  }

  Serial.println("Sending the recording to the computer. Please wait...");
  Serial.printf("#CSV_BEGIN,%s,%u,%s,%u,%u\n", recordingId, recordedClass,
                recordedSession, static_cast<unsigned>(SAMPLE_RATE),
                static_cast<unsigned>(SAMPLES_PER_RECORDING));
  Serial.println("recording_id,class_id,session,sample_rate_hz,start_sample,pcm_s16");
  // Each PCM16 value needs at most 7 characters including its separator.
  char line[128 + SAMPLES_PER_CSV_ROW * 7];
  for (size_t offset = 0; offset < SAMPLES_PER_RECORDING; offset += SAMPLES_PER_CSV_ROW) {
    size_t position = snprintf(line, sizeof(line), "%s,%u,%s,%u,%u,\"",
                             recordingId, recordedClass, recordedSession,
                             static_cast<unsigned>(SAMPLE_RATE),
                             static_cast<unsigned>(offset));
    for (size_t i = 0; i < SAMPLES_PER_CSV_ROW; ++i) {
      const size_t index = offset + i;
      const int sampleValue = pcm[index / SAMPLE_RATE][index % SAMPLE_RATE];
      position += snprintf(line + position, sizeof(line) - position,
                          "%s%d", i == 0 ? "" : " ", sampleValue);
    }
    line[position++] = '"';
    line[position] = '\0';
    Serial.println(line);
  }
  Serial.printf("#CSV_END,%s,%08lx\n", recordingId,
                static_cast<unsigned long>(calculatePcmChecksum()));
}

bool isSessionValid(const String &session) {
  if (session.length() > MAX_SESSION_LENGTH) {
    return false;
  }
  for (size_t i = 0; i < session.length(); ++i) {
    const char c = session[i];
    const bool isLetter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    const bool isDigit = c >= '0' && c <= '9';
    if (!isLetter && !isDigit && c != '_' && c != '-') {
      return false;
    }
  }
  return true;
}

void showCommands() {
  Serial.printf("Recording length %u seconds. Countdown %u seconds.\n",
                RECORDING_SECONDS, COUNTDOWN_SECONDS);
  Serial.println("Classes 0 background, 1 claps, 2 whistle, 3 table taps.");
  Serial.println("Send a class and an optional session. Example command 1 s01.");
  Serial.println("Session labels accept up to 24 ASCII letters, digits, _ or -.");
  Serial.println("After recording, Y saves and N discards.");
  Serial.println("Run save_csv.py on the computer to save CSV files.");
  Serial.println("Send csv to request export of the last recording again.");
  Serial.println("#READY");
}

void setup() {
  Serial.begin(921600);
  Serial.setTimeout(250);
  microphone.setTimeout(500);
  for (size_t second = 0; second < RECORDING_SECONDS; ++second) {
    pcm[second] = static_cast<int16_t *>(malloc(SAMPLE_RATE * sizeof(int16_t)));
    if (pcm[second] == nullptr) {
      for (size_t i = 0; i < second; ++i) {
        free(pcm[i]);
      }
      Serial.println("Insufficient memory for recording. Restart the ESP32.");
      while (true) {
        delay(1000);
      }
    }
  }
  showCommands();
}

void loop() {
  if (!Serial.available()) {
    delay(2);
    return;
  }

  String command = Serial.readStringUntil('\n');
  command.trim();

  if (command.startsWith("state ")) {
    const String requestToken = command.substring(6);
    Serial.printf("#STATE,%s,%s\n", requestToken.c_str(),
                  awaitingConfirmation ? "CONFIRM" : "READY");
    return;
  }

  if (command == "state") {
    if (awaitingConfirmation) {
      showConfirmation();
    } else {
      showCommands();
    }
    return;
  }

  if (awaitingConfirmation) {
    if (command.equalsIgnoreCase("Y")) {
      exportCsv();
    } else if (command.equalsIgnoreCase("N")) {
      hasRecording = false;
      awaitingConfirmation = false;
      Serial.println("Recording discarded.");
      showCommands();
    } else if (command == String("saved ") + recordingId) {
      // The computer acknowledges the recording after validating and saving the file.
      awaitingConfirmation = false;
      Serial.println("Recording saved on the computer.");
      showCommands();
    } else {
      showConfirmation();
    }
    return;
  }

  if (command == "csv") {
    if (hasRecording) {
      awaitingConfirmation = true;
      showConfirmation();
    } else {
      Serial.println("First record using 0, 1, 2 or 3.");
      Serial.println("#READY");
    }
    return;
  }

  if (command.length() == 0 || command[0] < '0' || command[0] > '3' ||
      (command.length() > 1 && command[1] != ' ')) {
    showCommands();
    return;
  }

  String session = command.substring(1);
  session.trim();
  if (!isSessionValid(session)) {
    showCommands();
    return;
  }
  if (session.length() == 0) {
    session = "no_session";
  }
  recordAudio(static_cast<unsigned>(command[0] - '0'), session);
}
