#include "eeg_dsp.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

using namespace synapse;

static std::array<std::vector<double>, kNumChannels> make_base_epoch(int n_samples, double alpha_amp = 25.0) {
    std::array<std::vector<double>, kNumChannels> ch;
    for (int c = 0; c < kNumChannels; ++c) {
        ch[c].resize(n_samples, 0.0);
        double phase = c * 0.35;
        for (int i = 0; i < n_samples; ++i) {
            double t = static_cast<double>(i) / kSampleRate;
            ch[c][i] = alpha_amp * std::sin(2.0 * kPi * 10.0 * t + phase)
                     + 6.0 * std::sin(2.0 * kPi * 6.0 * t + 0.5 * phase)
                     + 3.0 * std::sin(2.0 * kPi * 18.0 * t);
        }
    }
    return ch;
}

int main() {
    const int N = 1024; // 4.0 seconds @ 256 Hz

    // Assertion 1: Pure 10 Hz Alpha rest rhythm -> CLEAN & dominant Alpha band
    auto ep_alpha = make_base_epoch(N, 32.0);
    auto r1 = analyze_epoch(ep_alpha, Montage::CAR);
    assert(!r1.rejected && r1.rejection_reason == "CLEAN");
    assert(r1.bands.alpha > 0.65);

    // Assertion 2: 60 Hz powerline interference -> rejected as LINE_NOISE_60HZ
    auto ep_line = make_base_epoch(N, 12.0);
    for (int c = 0; c < kNumChannels; ++c) {
        for (int i = 0; i < N; ++i) {
            double t = static_cast<double>(i) / kSampleRate;
            ep_line[c][i] += 35.0 * std::sin(2.0 * kPi * 60.0 * t + c * 0.7);
        }
    }
    auto r2 = analyze_epoch(ep_line, Montage::CAR);
    assert(r2.rejected && r2.rejection_reason == "LINE_NOISE_60HZ");

    // Assertion 3: Frontal EOG blink (>180 uV slow delta wave on Fp1/Fp2) -> rejected as EOG_BLINK
    auto ep_eog = make_base_epoch(N, 8.0);
    for (int c = 0; c < 2; ++c) {
        for (int i = 0; i < N; ++i) {
            double t = static_cast<double>(i) / kSampleRate;
            ep_eog[c][i] += 210.0 * std::exp(-std::pow((t - 1.5) / 0.14, 2.0));
        }
    }
    auto r3 = analyze_epoch(ep_eog, Montage::RAW);
    assert(r3.rejected && r3.rejection_reason == "EOG_BLINK");

    // Assertion 4: 260 uV interictal epileptiform spike on C3 -> detected by TKEO
    auto ep_spike = make_base_epoch(N, 16.0);
    for (int i = 0; i < N; ++i) {
        double t = static_cast<double>(i) / kSampleRate;
        ep_spike[2][i] += 260.0 * std::exp(-std::pow((t - 2.0) / 0.014, 2.0));
    }
    auto r4 = analyze_epoch(ep_spike, Montage::CAR);
    assert(!r4.spikes.empty());
    bool found_c3 = false;
    for (const auto& sp : r4.spikes) {
        if (sp.channel == "C3" && std::abs(sp.t_sec - 2.0) < 0.05) found_c3 = true;
    }
    assert(found_c3);

    // P99 Latency Benchmark (500 iterations of 8ch x 1024-sample Welch + TKEO pipeline)
    std::vector<double> lat_us;
    lat_us.reserve(500);
    for (int it = 0; it < 500; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        volatile auto out = analyze_epoch(ep_spike, Montage::CAR).snr_db;
        (void)out;
        auto t1 = std::chrono::steady_clock::now();
        lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(lat_us.begin(), lat_us.end());
    double p50 = lat_us[lat_us.size() / 2];
    double p99 = lat_us[static_cast<std::size_t>(lat_us.size() * 0.99)];

    std::cout << "SYNAPSE_CPP17_PASS: 4/4 assertions | Alpha=" << r1.bands.alpha
              << " | Spikes=" << r4.spikes.size()
              << " | P50=" << p50 << " us | P99=" << p99 << " us\n";
    return 0;
}
