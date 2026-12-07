#pragma once
#include <math.h>
#include <stdint.h>

// Matches the notebook: PCM16 / 32768, 0.5 s, periodic Hann, 512/256 FFT.
// A single workspace is reused. Call from one task at a time.
namespace AudioFeatures {
constexpr int SAMPLE_RATE = 16000;
constexpr int WINDOW_SIZE = 8000;
constexpr int FFT_SIZE = 512;
constexpr int FRAME_HOP = 256;
constexpr int FRAME_COUNT = 1 + (WINDOW_SIZE - FFT_SIZE) / FRAME_HOP;
constexpr int BIN_COUNT = FFT_SIZE / 2 + 1;
constexpr int FEATURE_COUNT = 18;
constexpr double kEpsilon = 1e-12;
constexpr double kPi = 3.14159265358979323846;

static const char* const NAMES[FEATURE_COUNT] = {
    "rms", "peak", "zcr", "crest_factor", "frame_rms_mean",
    "frame_rms_std", "frame_rms_max", "spectral_centroid_hz",
    "spectral_bandwidth_hz", "spectral_rolloff85_hz",
    "spectral_flatness", "spectral_entropy", "band_0_250",
    "band_250_500", "band_500_1000", "band_1000_2000",
    "band_2000_4000", "band_4000_8000"};

static float centered[WINDOW_SIZE];
static float realPart[FFT_SIZE];
static float imagPart[FFT_SIZE];
static float hann[FFT_SIZE];
static float twiddleReal[FFT_SIZE / 2];
static float twiddleImag[FFT_SIZE / 2];
static double power[BIN_COUNT];
static bool initialized = false;

inline void begin() {
  if (initialized) return;
  for (int i = 0; i < FFT_SIZE; ++i) {
    hann[i] = (float)(0.5 - 0.5 * cos(2.0 * kPi * i / FFT_SIZE));
  }
  for (int i = 0; i < FFT_SIZE / 2; ++i) {
    twiddleReal[i] = (float)cos(2.0 * kPi * i / FFT_SIZE);
    twiddleImag[i] = (float)-sin(2.0 * kPi * i / FFT_SIZE);
  }
  initialized = true;
}

// Unnormalized forward complex FFT, in place; only bins 0..256 are used.
inline void fft() {
  int j = 0;
  for (int i = 1; i < FFT_SIZE; ++i) {
    int bit = FFT_SIZE >> 1;
    while (j & bit) { j ^= bit; bit >>= 1; }
    j ^= bit;
    if (i < j) {
      float temporary = realPart[i];
      realPart[i] = realPart[j]; realPart[j] = temporary;
      temporary = imagPart[i];
      imagPart[i] = imagPart[j]; imagPart[j] = temporary;
    }
  }
  for (int length = 2; length <= FFT_SIZE; length <<= 1) {
    const int half = length / 2;
    const int step = FFT_SIZE / length;
    for (int base = 0; base < FFT_SIZE; base += length) {
      for (int k = 0; k < half; ++k) {
        const int even = base + k;
        const int odd = even + half;
        const float wr = twiddleReal[k * step];
        const float wi = twiddleImag[k * step];
        const float tr = wr * realPart[odd] - wi * imagPart[odd];
        const float ti = wr * imagPart[odd] + wi * realPart[odd];
        const float er = realPart[even];
        const float ei = imagPart[even];
        realPart[even] = er + tr; imagPart[even] = ei + ti;
        realPart[odd] = er - tr; imagPart[odd] = ei - ti;
      }
    }
  }
}

inline void extract(const int16_t* pcm, float* output) {
  begin();
  for (int i = 0; i < FEATURE_COUNT; ++i) output[i] = 0.0f;
  for (int k = 0; k < BIN_COUNT; ++k) power[k] = 0.0;

  int64_t pcmSum = 0;
  for (int i = 0; i < WINDOW_SIZE; ++i) pcmSum += pcm[i];
  const float mean = (float)((double)pcmSum / (WINDOW_SIZE * 32768.0));
  double squaredSum = 0.0;
  float peak = 0.0f;
  int crossings = 0;
  for (int i = 0; i < WINDOW_SIZE; ++i) {
    const float x = pcm[i] / 32768.0f - mean;
    centered[i] = x;
    squaredSum += (double)x * x;
    peak = fmaxf(peak, fabsf(x));
    if (i > 0 && ((x >= 0.0f) != (centered[i - 1] >= 0.0f))) ++crossings;
  }
  output[0] = (float)sqrt(squaredSum / WINDOW_SIZE);
  output[1] = peak;
  output[2] = (float)crossings / (WINDOW_SIZE - 1);
  output[3] = (float)(peak / (output[0] + kEpsilon));

  float frameRms[FRAME_COUNT];
  double frameRmsSum = 0.0;
  float frameRmsMax = 0.0f;
  for (int frame = 0; frame < FRAME_COUNT; ++frame) {
    const int offset = frame * FRAME_HOP;
    double sum = 0.0;
    double squares = 0.0;
    for (int i = 0; i < FFT_SIZE; ++i) {
      const float x = centered[offset + i];
      sum += x; squares += (double)x * x;
    }
    frameRms[frame] = (float)sqrt(squares / FFT_SIZE);
    frameRmsSum += frameRms[frame];
    frameRmsMax = fmaxf(frameRmsMax, frameRms[frame]);
    const float frameMean = (float)(sum / FFT_SIZE);
    for (int i = 0; i < FFT_SIZE; ++i) {
      realPart[i] = (centered[offset + i] - frameMean) * hann[i];
      imagPart[i] = 0.0f;
    }
    fft();
    for (int k = 1; k < BIN_COUNT; ++k) {
      power[k] += (double)realPart[k] * realPart[k]
                + (double)imagPart[k] * imagPart[k];
    }
  }
  const double rmsMean = frameRmsSum / FRAME_COUNT;
  double rmsVariance = 0.0;
  for (int frame = 0; frame < FRAME_COUNT; ++frame) {
    const double difference = frameRms[frame] - rmsMean;
    rmsVariance += difference * difference;
  }
  output[4] = (float)rmsMean;
  output[5] = (float)sqrt(rmsVariance / FRAME_COUNT);
  output[6] = frameRmsMax;

  double totalPower = 0.0;
  for (int k = 1; k < BIN_COUNT; ++k) {
    power[k] /= FRAME_COUNT;
    totalPower += power[k];
  }
  if (totalPower <= kEpsilon) return;

  double centroid = 0.0;
  double entropy = 0.0;
  double logPowerSum = 0.0;
  double cumulative = 0.0;
  double bands[6] = {};
  int rolloffBin = BIN_COUNT - 1;
  bool rolloffFound = false;
  for (int k = 1; k < BIN_COUNT; ++k) {
    const double frequency = (double)k * SAMPLE_RATE / FFT_SIZE;
    const double probability = power[k] / totalPower;
    centroid += frequency * probability;
    entropy -= probability * log(probability + kEpsilon);
    logPowerSum += log(power[k] + kEpsilon);
    cumulative += power[k];
    if (!rolloffFound && cumulative >= 0.85 * totalPower) {
      rolloffBin = k; rolloffFound = true;
    }
    const int band = frequency < 250 ? 0 : frequency < 500 ? 1
                   : frequency < 1000 ? 2 : frequency < 2000 ? 3
                   : frequency < 4000 ? 4 : 5;
    bands[band] += power[k];
  }
  double variance = 0.0;
  for (int k = 1; k < BIN_COUNT; ++k) {
    const double difference = (double)k * SAMPLE_RATE / FFT_SIZE - centroid;
    variance += difference * difference * power[k] / totalPower;
  }
  output[7] = (float)centroid;
  output[8] = (float)sqrt(variance);
  output[9] = (float)rolloffBin * SAMPLE_RATE / FFT_SIZE;
  output[10] = (float)(exp(logPowerSum / (BIN_COUNT - 1))
                      / (totalPower / (BIN_COUNT - 1) + kEpsilon));
  output[11] = (float)(entropy / log((double)(BIN_COUNT - 1)));
  for (int band = 0; band < 6; ++band) {
    output[12 + band] = (float)(bands[band] / totalPower);
  }
}
}  // namespace AudioFeatures
