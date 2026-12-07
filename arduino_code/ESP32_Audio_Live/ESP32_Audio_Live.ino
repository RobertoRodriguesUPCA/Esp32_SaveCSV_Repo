#include "live_audio.h"

void setup() {
  LiveAudio::begin();
}

void loop() {
  LiveAudio::tick();
}
