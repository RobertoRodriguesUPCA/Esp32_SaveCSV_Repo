#pragma once

#include <stdint.h>
#include <cmath>
#include <esp_err.h>
#include <dsps_fft2r.h>

#include "audio_frontend_config.h"

class AudioFrontend {
 public:
  esp_err_t begin() {
    return dsps_fft2r_init_fc32(nullptr, kAudioFftSize);
  }

  bool process(
      const int16_t* pcm,
      float* logmel,
      float* scaled,
      int8_t* quantized
  ) {
    // Remove the mean of the complete 1024-sample window.
    int32_t sum = 0;

    for (int i = 0; i < kAudioWindowSamples; ++i) {
      sum += pcm[i];
    }

    const float mean =
        static_cast<float>(sum) /
        (kAudioPcmDivisor * kAudioWindowSamples);

    const float reference_db = 10.0f * log10f(
        fmaxf(kAudioDbReference, kAudioDbMinPower)
    );

    for (int frame = 0; frame < kAudioFrameCount; ++frame) {
      const int start = frame * kAudioFrameHop;

      for (int i = 0; i < kAudioFftSize; ++i) {
        const float sample =
            static_cast<float>(pcm[start + i])
            / kAudioPcmDivisor - mean;

        fft_data_[2 * i] =
            sample * g_audio_hann_window[i];
        fft_data_[2 * i + 1] = 0.0f;
      }

      // Complex FFT with zero imaginary input.
      // Keep the original, unnormalized FFT scale.
      if (dsps_fft2r_fc32(
              fft_data_, kAudioFftSize
          ) != ESP_OK) {
        return false;
      }

      if (dsps_bit_rev_fc32(
              fft_data_, kAudioFftSize
          ) != ESP_OK) {
        return false;
      }

      // Include DC and Nyquist: 257 frequency bins.
      for (int bin = 0; bin < kAudioSpectrumBins; ++bin) {
        const float re = fft_data_[2 * bin];
        const float im = fft_data_[2 * bin + 1];

        power_[bin] = re * re + im * im;
      }

      for (int band = 0; band < kAudioMelBands; ++band) {
        float mel_power = 0.0f;

        const float* weights =
            g_audio_mel_weights
            + band * kAudioSpectrumBins;

        for (int bin = 0; bin < kAudioSpectrumBins; ++bin) {
          if (weights[bin] > 0.0f) {
            mel_power += weights[bin] * power_[bin];
          }
        }

        const float db = 10.0f * log10f(
            fmaxf(mel_power, kAudioDbMinPower)
        ) - reference_db;

        const float normalized =
            (db - g_audio_norm_means[band])
            / g_audio_norm_scales[band];

        if (!std::isfinite(db) ||
            !std::isfinite(normalized)) {
          return false;
        }

        // Match NumPy C order: mel band first, time last.
        const int index =
            band * kAudioFrameCount + frame;

        logmel[index] = db;
        scaled[index] = normalized;

        quantized[index] = quantize(
            normalized / kAudioInputScale
            + kAudioInputZeroPoint
        );
      }
    }

    return true;
  }

 private:
  alignas(16) float fft_data_[2 * kAudioFftSize];
  alignas(16) float power_[kAudioSpectrumBins];

  static int8_t quantize(float value) {
    if (value <= -128.0f) return -128;
    if (value >= 127.0f) return 127;

    // Round to nearest, with ties to even, like np.rint.
    int lower = static_cast<int>(floorf(value));
    const float fraction = value - lower;

    if (fraction > 0.5f ||
        (fraction == 0.5f && lower % 2 != 0)) {
      ++lower;
    }

    return static_cast<int8_t>(lower);
  }
};