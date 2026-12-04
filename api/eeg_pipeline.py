"""
SynapsePulse Auditable EEG Signal Pipeline (256 Hz, 8-ch 10-20 Montage).
Aligned mathematically with core/eeg_dsp.hpp:
  - Montage re-referencing: RAW / CAR (Common Average Reference) / BIPOLAR_BANANA
  - Hann-windowed Welch PSD across Delta/Theta/Alpha/Beta/Gamma + 60 Hz line band
  - Auditable per-epoch artifact rejection (FLATLINE / LINE_NOISE_60HZ / EOG_BLINK / EMG_MUSCLE / CLEAN) + SNR (dB)
  - Teager-Kaiser Energy Operator (TKEO) interictal epileptiform spike candidate scoring
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

SAMPLE_RATE = 256
CHANNELS = ["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"]
BIPOLAR_LABELS = ["Fp1-C3", "C3-P3", "P3-O1", "Fp2-C4", "C4-P4", "P4-O2", "Fp1-Fp2", "O1-O2"]
BIPOLAR_PAIRS = [(0, 2), (2, 4), (4, 6), (1, 3), (3, 5), (5, 7), (0, 1), (6, 7)]


def generate_preset_epoch(preset_id: str, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = 1024  # 4.0 seconds @ 256 Hz
    t = np.arange(n) / SAMPLE_RATE
    raw = np.zeros((len(CHANNELS), n), dtype=np.float64)

    for c in range(len(CHANNELS)):
        phase = c * 0.38
        # Occipital channels O1/O2 naturally carry stronger eyes-closed alpha
        occ_boost = 1.45 if c >= 6 else 1.0
        raw[c] = (
            18.0 * occ_boost * np.sin(2.0 * math.pi * 10.2 * t + phase)
            + 6.5 * np.sin(2.0 * math.pi * 6.0 * t + 0.5 * phase)
            + 4.0 * np.sin(2.0 * math.pi * 18.0 * t + 0.2 * c)
            + rng.normal(0.0, 2.2, size=n)
        )

    meta = {
        "preset_id": preset_id,
        "title": "Eyes-Closed Occipital Alpha (Clean Baseline)",
        "clinical_note": "Healthy resting 10.2 Hz occipital alpha rhythm, clean impedance across all 8 10-20 leads.",
        "expected_status": "CLEAN",
    }

    if preset_id == "temporal_ied_spike":
        meta["title"] = "Left Central-Temporal IED Spike Candidate"
        meta["clinical_note"] = "Two focal 250-290 uV sharp-and-slow-wave discharges on C3/P3 at t=1.45s and t=2.85s."
        meta["expected_status"] = "CLEAN_WITH_SPIKES"
        for t0, amp in [(1.45, 275.0), (2.85, 240.0)]:
            spike = amp * np.exp(-((t - t0) / 0.014) ** 2) - 48.0 * np.exp(-((t - (t0 + 0.09)) / 0.06) ** 2)
            raw[2] += spike
            raw[4] += 0.55 * spike
    elif preset_id == "eog_blink_artifact":
        meta["title"] = "Frontal EOG Eye-Blink Surge (Artifact Rejection)"
        meta["clinical_note"] = "High-amplitude 220 uV vertical eye-blink dipole on Fp1/Fp2 at t=1.60s; must reject as EOG_BLINK."
        meta["expected_status"] = "EOG_BLINK"
        raw *= 0.45
        blink = 225.0 * np.exp(-((t - 1.60) / 0.14) ** 2) + 185.0 * np.exp(-((t - 3.05) / 0.15) ** 2)
        raw[0] += blink
        raw[1] += 0.94 * blink
    elif preset_id == "emg_jaw_clench_edge":
        meta["title"] = "Temporalis EMG Jaw Clench + 60 Hz Mains (Hard Edge Case)"
        meta["clinical_note"] = "Sustained 32-44 Hz muscle burst plus 60 Hz powerline pickup; demonstrates auditable rejection and clinician override."
        meta["expected_status"] = "EMG_MUSCLE"
        for c in range(len(CHANNELS)):
            raw[c] += (
                28.0 * np.sin(2.0 * math.pi * 36.0 * t + c * 0.4)
                + 24.0 * np.sin(2.0 * math.pi * 41.0 * t + c * 0.8)
                + 12.0 * np.sin(2.0 * math.pi * 60.0 * t + c * 0.6)
                + rng.normal(0.0, 9.0, size=n)
            )
    elif preset_id == "line_noise_60hz":
        meta["title"] = "Unshielded 60 Hz Powerline Interference"
        meta["clinical_note"] = "Poor ground impedance injecting dominant 60 Hz mains hum across channels."
        meta["expected_status"] = "LINE_NOISE_60HZ"
        for c in range(len(CHANNELS)):
            raw[c] += 42.0 * np.sin(2.0 * math.pi * 60.0 * t + c * 0.5)

    return {
        **meta,
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
        "signals": raw.tolist(),
    }


def apply_montage(raw: np.ndarray, montage: str) -> tuple[np.ndarray, List[str]]:
    m = montage.upper()
    if m == "RAW":
        return raw.copy(), list(CHANNELS)
    if m == "CAR":
        return raw - np.mean(raw, axis=0, keepdims=True), list(CHANNELS)
    if m == "BIPOLAR_BANANA":
        out = np.zeros_like(raw)
        for idx, (a, b) in enumerate(BIPOLAR_PAIRS):
            out[idx] = raw[a] - raw[b]
        return out, list(BIPOLAR_LABELS)
    raise ValueError(f"Unsupported montage: {montage}")


def welch_bands(sig: np.ndarray, fs: int = SAMPLE_RATE) -> Dict[str, float]:
    win = 256
    step = 128
    hann = np.hanning(win)
    norm = float(np.sum(hann ** 2))
    psd = np.zeros(win // 2 + 1, dtype=np.float64)
    segs = 0
    for start in range(0, len(sig) - win + 1, step):
        seg = sig[start : start + win]
        seg = (seg - np.mean(seg)) * hann
        spec = np.fft.rfft(seg)
        p = (np.abs(spec) ** 2) / (fs * norm)
        p[1:-1] *= 2.0
        psd += p
        segs += 1
    if segs == 0:
        return {"delta": 0.0, "theta": 0.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.0, "line60": 0.0, "alpha_theta_ratio": 0.0}
    psd /= segs
    freqs = np.fft.rfftfreq(win, d=1.0 / fs)
    df = freqs[1] - freqs[0]

    def band(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs < hi)
        return float(np.sum(psd[mask]) * df)

    delta = band(0.5, 4.0)
    theta = band(4.0, 8.0)
    alpha = band(8.0, 13.0)
    beta = band(13.0, 30.0)
    gamma = band(30.0, 45.5)
    line60 = band(58.0, 62.5)
    total = max(1e-12, delta + theta + alpha + beta + gamma)
    return {
        "delta": delta / total,
        "theta": theta / total,
        "alpha": alpha / total,
        "beta": beta / total,
        "gamma": gamma / total,
        "line60": line60 / (total + line60),
        "alpha_theta_ratio": (delta * 0.0 + alpha) / max(theta, 1e-6),
    }


def analyze_eeg_epoch(
    signals: List[List[float]],
    montage: str = "CAR",
    override_artifact: bool = False,
) -> Dict[str, Any]:
    raw = np.asarray(signals, dtype=np.float64)
    if raw.shape[0] != len(CHANNELS) or raw.shape[1] < 256:
        raise ValueError("Expected shape (8, >=256)")

    data, labels = apply_montage(raw, montage)
    n = data.shape[1]

    per_ch_bands = [welch_bands(data[c]) for c in range(len(CHANNELS))]
    avg_bands = {
        k: round(float(np.mean([b[k] for b in per_ch_bands])), 4)
        for k in ["delta", "theta", "alpha", "beta", "gamma", "line60"]
    }
    avg_bands["alpha_theta_ratio"] = round(avg_bands["alpha"] / max(avg_bands["theta"], 1e-4), 3)

    # TKEO spike candidate detector
    spikes: List[Dict[str, Any]] = []
    for c in range(len(CHANNELS)):
        s = data[c]
        tkeo = np.zeros(n, dtype=np.float64)
        tkeo[1:-1] = np.abs(s[1:-1] ** 2 - s[:-2] * s[2:])
        mean_t = float(np.mean(tkeo))
        std_t = float(np.std(tkeo) + 1e-9)
        thresh = mean_t + 6.5 * std_t
        cooldown = 0
        for i in range(6, n - 6):
            if cooldown > 0:
                cooldown -= 1
                continue
            sharpness = abs(s[i] - 0.5 * (s[i - 6] + s[i + 6]))
            if tkeo[i] > thresh and abs(s[i]) >= 120.0 and sharpness >= 75.0 and tkeo[i] >= tkeo[i - 1] and tkeo[i] >= tkeo[i + 1]:
                z = (tkeo[i] - mean_t) / std_t
                conf = min(0.99, max(0.55, 1.0 - math.exp(-(z - 4.0) * 0.25)))
                spikes.append({
                    "channel": labels[c],
                    "sample_idx": int(i),
                    "t_sec": round(i / SAMPLE_RATE, 3),
                    "peak_uv": round(float(s[i]), 1),
                    "confidence": round(conf, 3),
                })
                cooldown = SAMPLE_RATE // 4

    min_std = float(np.min(np.std(data, axis=1)))
    max_frontal = float(np.max(np.abs(data[:2])))
    frontal_delta = float(np.mean([per_ch_bands[0]["delta"], per_ch_bands[1]["delta"]]))

    # Auditable artifact rejection
    if min_std < 0.5:
        rejected, reason, quality = True, "FLATLINE", 0.10
    elif avg_bands["line60"] > 0.22:
        rejected, reason, quality = True, "LINE_NOISE_60HZ", max(0.15, 1.0 - avg_bands["line60"] * 1.6)
    elif max_frontal > 135.0 and frontal_delta > 0.48 and len(spikes) == 0:
        rejected, reason, quality = True, "EOG_BLINK", 0.32
    elif avg_bands["gamma"] > 0.32:
        rejected, reason, quality = True, "EMG_MUSCLE", 0.38
    else:
        rejected, reason = False, "CLEAN"
        quality = min(0.99, max(0.70, 0.96 - avg_bands["line60"] * 1.2 - avg_bands["gamma"] * 0.4))

    effective_rejected = False if override_artifact else rejected
    physio = max(0.05, avg_bands["delta"] + avg_bands["theta"] + avg_bands["alpha"] + avg_bands["beta"])
    noise = max(0.01, avg_bands["line60"] + avg_bands["gamma"] * 0.65)
    snr_db = round(10.0 * math.log10(physio / noise), 2)

    # 8-window quality heat-ribbon (0.5s per window across 4.0s epoch)
    window_quality: List[Dict[str, Any]] = []
    win_len = SAMPLE_RATE // 2
    for w in range(n // win_len):
        seg = data[:, w * win_len : (w + 1) * win_len]
        peak = float(np.max(np.abs(seg)))
        hi_energy = float(np.mean(np.abs(np.diff(seg, axis=1))))
        q = max(0.15, min(0.99, 1.0 - max(0.0, (peak - 110.0) / 260.0) - max(0.0, (hi_energy - 14.0) / 45.0)))
        window_quality.append({
            "window_idx": w,
            "t_start": round(w * 0.5, 2),
            "t_end": round((w + 1) * 0.5, 2),
            "quality": round(q, 3),
        })

    # Downsample traces to 256 points (4s @ 64Hz visual display) for crisp fast browser oscilloscope rendering
    vis_step = max(1, n // 256)
    traces = [
        {"channel": labels[c], "samples": [round(float(v), 2) for v in data[c, ::vis_step]]}
        for c in range(len(CHANNELS))
    ]

    return {
        "montage": montage.upper(),
        "labels": labels,
        "rejected": effective_rejected,
        "raw_rejected": rejected,
        "override_applied": bool(override_artifact and rejected),
        "rejection_reason": reason,
        "quality_score": round(quality, 3),
        "snr_db": snr_db,
        "bands": avg_bands,
        "spikes": spikes,
        "window_quality": window_quality,
        "traces": traces,
    }
