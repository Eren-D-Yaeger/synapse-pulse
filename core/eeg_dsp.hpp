#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <string>
#include <vector>

namespace synapse {

constexpr double kPi = 3.14159265358979323846;
constexpr int kSampleRate = 256;
constexpr int kNumChannels = 8;

inline const std::array<std::string, kNumChannels> kChannelNames = {
    "Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"
};

enum class Montage {
    RAW,
    CAR,            // Common Average Reference
    BIPOLAR_BANANA  // Longitudinal bipolar chains (Fp1-C3, C3-P3, P3-O1, Fp2-C4, C4-P4, P4-O2, Fp1-Fp2, O1-O2)
};

struct BandPowers {
    double delta = 0.0;  // 0.5 - 4 Hz
    double theta = 0.0;  // 4 - 8 Hz
    double alpha = 0.0;  // 8 - 13 Hz
    double beta = 0.0;   // 13 - 30 Hz
    double gamma = 0.0;  // 30 - 45 Hz
    double line60 = 0.0; // 58 - 62 Hz
    double alpha_theta_ratio = 0.0;
};

struct SpikeCandidate {
    std::string channel;
    int sample_idx = 0;
    double t_sec = 0.0;
    double peak_uv = 0.0;
    double confidence = 0.0;
};

struct EpochAnalysis {
    std::string montage_name;
    std::string rejection_reason; // CLEAN | EOG_BLINK | EMG_MUSCLE | LINE_NOISE_60HZ | FLATLINE
    bool rejected = false;
    double snr_db = 0.0;
    double quality_score = 1.0;
    BandPowers bands;
    std::vector<SpikeCandidate> spikes;
};

// In-place iterative Radix-2 Cooley-Tukey FFT (n must be power of 2)
inline void fft_radix2(std::vector<std::complex<double>>& a) {
    const std::size_t n = a.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (std::size_t len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * kPi / static_cast<double>(len);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (std::size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (std::size_t j = 0; j < len / 2; ++j) {
                auto u = a[i + j];
                auto v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

inline std::array<std::vector<double>, kNumChannels> apply_montage(
    const std::array<std::vector<double>, kNumChannels>& raw,
    Montage m
) {
    const std::size_t n = raw[0].size();
    std::array<std::vector<double>, kNumChannels> out;
    for (int c = 0; c < kNumChannels; ++c) out[c].resize(n, 0.0);

    if (m == Montage::RAW) {
        return raw;
    }
    if (m == Montage::CAR) {
        for (std::size_t i = 0; i < n; ++i) {
            double mean = 0.0;
            for (int c = 0; c < kNumChannels; ++c) mean += raw[c][i];
            mean /= static_cast<double>(kNumChannels);
            for (int c = 0; c < kNumChannels; ++c) out[c][i] = raw[c][i] - mean;
        }
        return out;
    }
    // Longitudinal bipolar banana pairs:
    // 0:Fp1-C3, 1:C3-P3, 2:P3-O1, 3:Fp2-C4, 4:C4-P4, 5:P4-O2, 6:Fp1-Fp2, 7:O1-O2
    constexpr int pairs[kNumChannels][2] = {
        {0, 2}, {2, 4}, {4, 6}, {1, 3}, {3, 5}, {5, 7}, {0, 1}, {6, 7}
    };
    for (int c = 0; c < kNumChannels; ++c) {
        int a = pairs[c][0], b = pairs[c][1];
        for (std::size_t i = 0; i < n; ++i) {
            out[c][i] = raw[a][i] - raw[b][i];
        }
    }
    return out;
}

inline BandPowers compute_welch_bands(const std::vector<double>& sig, int fs = kSampleRate) {
    const std::size_t win = 256; // 1.0s window -> 1 Hz resolution
    const std::size_t step = 128; // 50% overlap
    std::vector<double> psd(win / 2 + 1, 0.0);
    int segs = 0;

    std::vector<double> hann(win);
    double win_norm = 0.0;
    for (std::size_t i = 0; i < win; ++i) {
        hann[i] = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(win - 1)));
        win_norm += hann[i] * hann[i];
    }

    for (std::size_t start = 0; start + win <= sig.size(); start += step) {
        double mean = 0.0;
        for (std::size_t i = 0; i < win; ++i) mean += sig[start + i];
        mean /= static_cast<double>(win);

        std::vector<std::complex<double>> buf(win);
        for (std::size_t i = 0; i < win; ++i) {
            buf[i] = std::complex<double>((sig[start + i] - mean) * hann[i], 0.0);
        }
        fft_radix2(buf);
        for (std::size_t k = 0; k <= win / 2; ++k) {
            double p = std::norm(buf[k]) / (static_cast<double>(fs) * win_norm);
            if (k > 0 && k < win / 2) p *= 2.0;
            psd[k] += p;
        }
        ++segs;
    }

    BandPowers bp;
    if (segs == 0) return bp;
    for (auto& v : psd) v /= static_cast<double>(segs);

    double df = static_cast<double>(fs) / static_cast<double>(win);
    double total_physio = 1e-12;
    for (std::size_t k = 1; k <= win / 2; ++k) {
        double f = static_cast<double>(k) * df;
        double p = psd[k] * df;
        if (f >= 0.5 && f < 4.0) { bp.delta += p; total_physio += p; }
        else if (f >= 4.0 && f < 8.0) { bp.theta += p; total_physio += p; }
        else if (f >= 8.0 && f < 13.0) { bp.alpha += p; total_physio += p; }
        else if (f >= 13.0 && f < 30.0) { bp.beta += p; total_physio += p; }
        else if (f >= 30.0 && f <= 45.0) { bp.gamma += p; total_physio += p; }
        else if (f >= 58.0 && f <= 62.0) { bp.line60 += p; }
    }
    bp.delta /= total_physio;
    bp.theta /= total_physio;
    bp.alpha /= total_physio;
    bp.beta /= total_physio;
    bp.gamma /= total_physio;
    bp.line60 /= (total_physio + bp.line60);
    bp.alpha_theta_ratio = bp.alpha / std::max(bp.theta, 1e-6);
    return bp;
}

inline EpochAnalysis analyze_epoch(
    const std::array<std::vector<double>, kNumChannels>& raw,
    Montage montage = Montage::CAR,
    int fs = kSampleRate
) {
    EpochAnalysis res;
    res.montage_name = (montage == Montage::CAR) ? "CAR"
                     : (montage == Montage::BIPOLAR_BANANA ? "BIPOLAR_BANANA" : "RAW");

    auto data = apply_montage(raw, montage);
    const std::size_t n = data[0].size();

    // Average band powers across all 8 channels + track frontal Fp1/Fp2 delta specifically for EOG blink dipoles
    BandPowers avg;
    double frontal_delta = 0.0;
    double max_frontal_abs = 0.0;
    double min_channel_std = 1e9;
    double signal_var_sum = 0.0;

    for (int c = 0; c < kNumChannels; ++c) {
        auto bp = compute_welch_bands(data[c], fs);
        avg.delta += bp.delta;
        if (c < 2) frontal_delta += bp.delta * 0.5;
        avg.theta += bp.theta;
        avg.alpha += bp.alpha;
        avg.beta += bp.beta;
        avg.gamma += bp.gamma;
        avg.line60 += bp.line60;

        double mean = 0.0;
        for (double v : data[c]) mean += v;
        mean /= static_cast<double>(n);
        double var = 0.0;
        for (double v : data[c]) {
            double d = v - mean;
            var += d * d;
            if (c < 2) max_frontal_abs = std::max(max_frontal_abs, std::abs(v));
        }
        var /= static_cast<double>(n);
        min_channel_std = std::min(min_channel_std, std::sqrt(var));
        signal_var_sum += var;
    }

    avg.delta /= kNumChannels;
    avg.theta /= kNumChannels;
    avg.alpha /= kNumChannels;
    avg.beta /= kNumChannels;
    avg.gamma /= kNumChannels;
    avg.line60 /= kNumChannels;
    avg.alpha_theta_ratio = avg.alpha / std::max(avg.theta, 1e-6);
    res.bands = avg;

    // Teager-Kaiser Energy Operator (TKEO) spike candidate detection
    for (int c = 0; c < kNumChannels; ++c) {
        const auto& s = data[c];
        std::vector<double> tkeo(n, 0.0);
        double sum = 0.0;
        for (std::size_t i = 1; i + 1 < n; ++i) {
            tkeo[i] = std::abs(s[i] * s[i] - s[i - 1] * s[i + 1]);
            sum += tkeo[i];
        }
        double mean_t = sum / static_cast<double>(n);
        double var_t = 0.0;
        for (double v : tkeo) {
            double d = v - mean_t;
            var_t += d * d;
        }
        double std_t = std::sqrt(var_t / static_cast<double>(n) + 1e-9);
        double thresh = mean_t + 6.5 * std_t;

        int cooldown = 0;
        for (std::size_t i = 6; i + 6 < n; ++i) {
            if (cooldown > 0) { --cooldown; continue; }
            double sharpness = std::abs(s[i] - 0.5 * (s[i - 6] + s[i + 6]));
            if (tkeo[i] > thresh && std::abs(s[i]) >= 120.0 && sharpness >= 75.0 &&
                tkeo[i] >= tkeo[i - 1] && tkeo[i] >= tkeo[i + 1]) {
                double z = (tkeo[i] - mean_t) / std_t;
                double conf = std::min(0.99, std::max(0.55, 1.0 - std::exp(-(z - 4.0) * 0.25)));
                res.spikes.push_back(SpikeCandidate{
                    kChannelNames[c],
                    static_cast<int>(i),
                    static_cast<double>(i) / static_cast<double>(fs),
                    s[i],
                    conf
                });
                cooldown = fs / 4; // 250ms refractory window
            }
        }
    }

    // Artifact rejection hierarchy with explicit auditable reason
    if (min_channel_std < 0.5) {
        res.rejected = true;
        res.rejection_reason = "FLATLINE";
        res.quality_score = 0.10;
    } else if (avg.line60 > 0.22) {
        res.rejected = true;
        res.rejection_reason = "LINE_NOISE_60HZ";
        res.quality_score = std::max(0.15, 1.0 - avg.line60 * 1.6);
    } else if (max_frontal_abs > 135.0 && frontal_delta > 0.48 && res.spikes.empty()) {
        res.rejected = true;
        res.rejection_reason = "EOG_BLINK";
        res.quality_score = 0.32;
    } else if (avg.gamma > 0.32) {
        res.rejected = true;
        res.rejection_reason = "EMG_MUSCLE";
        res.quality_score = 0.38;
    } else {
        res.rejected = false;
        res.rejection_reason = "CLEAN";
        res.quality_score = std::min(0.99, std::max(0.70, 0.96 - avg.line60 * 1.2 - avg.gamma * 0.4));
    }

    double physio_ratio = std::max(0.05, avg.delta + avg.theta + avg.alpha + avg.beta);
    double noise_ratio = std::max(0.01, avg.line60 + avg.gamma * 0.65);
    res.snr_db = 10.0 * std::log10(physio_ratio / noise_ratio);
    return res;
}

} // namespace synapse
