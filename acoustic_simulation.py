"""ROBO-SPIDER acoustic processing simulation.

This script simulates ambulance siren detection in overlapping traffic noise.
It supports real WAV inputs and a synthetic fallback mode for quick demos.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from scipy.signal import butter, sosfiltfilt

try:
    import winsound
except ImportError:  # pragma: no cover - winsound is Windows-only
    winsound = None


@dataclass
class DetectionResult:
    detected: bool
    max_band_energy_db: float
    max_contrast_db: float
    min_band_energy_db: float
    contrast_threshold_db: float
    max_consecutive_frames: int


def compute_band_contrast_series(
    spectrogram_db: np.ndarray,
    sr: int,
    n_fft: int,
    low_hz: float,
    high_hz: float,
) -> Tuple[np.ndarray, np.ndarray]:
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    band_mask = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(band_mask):
        raise ValueError("Target frequency band is empty. Adjust sr/n_fft/band limits.")

    low_ref_mask = (freqs >= 120.0) & (freqs <= 350.0)
    high_ref_mask = (freqs >= 1800.0) & (freqs <= 3200.0)
    ref_mask = low_ref_mask | high_ref_mask
    if not np.any(ref_mask):
        raise ValueError("Reference frequency bands are empty. Adjust sr/n_fft.")

    band_energy_db = np.mean(spectrogram_db[band_mask, :], axis=0)
    ref_energy_db = np.mean(spectrogram_db[ref_mask, :], axis=0)
    contrast_db = band_energy_db - ref_energy_db
    return band_energy_db, contrast_db


def compute_detection_flags(
    band_energy_db: np.ndarray,
    contrast_db: np.ndarray,
    min_band_energy_db: float,
    contrast_threshold_db: float,
    consecutive_frames: int,
    alert_hold_frames: int,
) -> Tuple[np.ndarray, int]:
    raw_hit = (band_energy_db >= min_band_energy_db) & (
        contrast_db >= contrast_threshold_db
    )

    alert = np.zeros_like(raw_hit, dtype=bool)
    best_run = 0
    run = 0
    hold_left = 0

    for i, flag in enumerate(raw_hit):
        if flag:
            run += 1
            best_run = max(best_run, run)
        else:
            run = 0

        if run >= consecutive_frames:
            hold_left = alert_hold_frames

        if hold_left > 0:
            alert[i] = True
            hold_left -= 1

    return alert, best_run


def load_audio(path: Path, sr: int) -> np.ndarray:
    """Load mono audio at target sample rate."""
    signal, _ = librosa.load(path.as_posix(), sr=sr, mono=True)
    return signal


def normalize(signal: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(signal))
    if peak < 1e-12:
        return signal
    return signal / peak


def align_lengths(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Trim both signals to the same minimum length for stable mixing."""
    n = min(len(a), len(b))
    return a[:n], b[:n]


def mix_signals(noise: np.ndarray, siren: np.ndarray, noise_ratio: float) -> np.ndarray:
    """Create a weighted mixture signal and keep it in [-1, 1]."""
    siren_ratio = 1.0 - noise_ratio
    mixed = noise_ratio * noise + siren_ratio * siren
    return normalize(mixed)


def build_bandpass_sos(sr: int, low_hz: float, high_hz: float, order: int = 6):
    nyq = sr / 2.0
    if not (0 < low_hz < high_hz < nyq):
        raise ValueError(
            f"Invalid band [{low_hz}, {high_hz}] for sampling rate {sr} Hz."
        )
    return butter(order, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")


def apply_bandpass(signal: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    sos = build_bandpass_sos(sr, low_hz, high_hz)
    filtered = sosfiltfilt(sos, signal)
    return normalize(filtered)


def compute_stft_db(
    signal: np.ndarray, n_fft: int = 2048, hop_length: int = 512
) -> np.ndarray:
    stft = librosa.stft(signal, n_fft=n_fft, hop_length=hop_length)
    mag = np.abs(stft)
    return librosa.amplitude_to_db(mag, ref=np.max)


def detect_ambulance_from_spectrogram(
    spectrogram_db: np.ndarray,
    sr: int,
    n_fft: int,
    low_hz: float,
    high_hz: float,
    min_band_energy_db: float,
    contrast_threshold_db: float,
    consecutive_frames: int,
) -> DetectionResult:
    """Detect siren by combining in-band energy and in-band contrast over time."""
    band_energy_db, contrast_db = compute_band_contrast_series(
        spectrogram_db=spectrogram_db,
        sr=sr,
        n_fft=n_fft,
        low_hz=low_hz,
        high_hz=high_hz,
    )
    alert_flags, best_run = compute_detection_flags(
        band_energy_db=band_energy_db,
        contrast_db=contrast_db,
        min_band_energy_db=min_band_energy_db,
        contrast_threshold_db=contrast_threshold_db,
        consecutive_frames=consecutive_frames,
        alert_hold_frames=1,
    )

    detected = bool(np.any(alert_flags))
    return DetectionResult(
        detected=detected,
        max_band_energy_db=float(np.max(band_energy_db)),
        max_contrast_db=float(np.max(contrast_db)),
        min_band_energy_db=min_band_energy_db,
        contrast_threshold_db=contrast_threshold_db,
        max_consecutive_frames=best_run,
    )


def maybe_generate_synthetic_signals(
    sr: int, duration_s: float = 10.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate demo traffic-like noise and siren-like signal if files are missing."""
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)

    # Traffic-like background: colored random noise + low-frequency hum.
    rng = np.random.default_rng(42)
    white = rng.normal(0.0, 0.2, size=t.shape[0])
    hum = 0.15 * np.sin(2 * np.pi * 80 * t)
    noise = normalize(white + hum)

    # Siren-like wail: oscillating fundamental between ~650 and ~1400 Hz + harmonics.
    lfo = 0.5 * (1.0 + np.sin(2 * np.pi * 0.6 * t))
    f0 = 650 + 750 * lfo
    phase = 2 * np.pi * np.cumsum(f0) / sr
    siren = 0.7 * np.sin(phase) + 0.25 * np.sin(2 * phase)
    siren = normalize(siren)

    return noise.astype(np.float32), siren.astype(np.float32)


def save_waveforms_plot(
    raw_mix: np.ndarray,
    filtered: np.ndarray,
    sr: int,
    out_path: Path,
) -> None:
    times = np.arange(len(raw_mix)) / sr

    plt.figure(figsize=(14, 7), dpi=220)
    plt.subplot(2, 1, 1)
    plt.plot(times, raw_mix, linewidth=0.7, color="#0b5fa5")
    plt.title("Noisy Mixed Signal (Traffic + Siren)")
    plt.ylabel("Amplitude")
    plt.grid(alpha=0.25)

    plt.subplot(2, 1, 2)
    plt.plot(times, filtered, linewidth=0.7, color="#c0392b")
    plt.title("Bandpass Filtered Signal (500-1500 Hz)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path.as_posix(), bbox_inches="tight")
    plt.close()


def save_spectrogram_plot(
    spectrogram_db: np.ndarray,
    sr: int,
    n_fft: int,
    hop_length: int,
    low_hz: float,
    high_hz: float,
    out_path: Path,
) -> None:
    plt.figure(figsize=(14, 6), dpi=240)
    librosa.display.specshow(
        spectrogram_db,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        x_axis="time",
        y_axis="hz",
        cmap="magma",
    )
    plt.colorbar(format="%+2.0f dB", label="Intensity (dB)")
    plt.title("Filtered Signal Spectrogram (STFT)")

    # Highlight the target siren band used by the detector.
    plt.axhline(low_hz, color="cyan", linestyle="--", linewidth=1.2, alpha=0.8)
    plt.axhline(high_hz, color="cyan", linestyle="--", linewidth=1.2, alpha=0.8)
    plt.text(0.02, high_hz + 40, f"Target Band: {int(low_hz)}-{int(high_hz)} Hz", color="cyan")

    plt.tight_layout()
    plt.savefig(out_path.as_posix(), bbox_inches="tight")
    plt.close()


def run_realtime_animation(
    filtered: np.ndarray,
    spectrogram_db: np.ndarray,
    sr: int,
    hop_length: int,
    low_hz: float,
    high_hz: float,
    alert_flags: np.ndarray,
    fps: int,
    window_sec: float,
    beep_on_detect: bool,
    no_show_animation: bool,
) -> None:
    if no_show_animation:
        return

    times = np.arange(len(filtered)) / sr
    frame_count = spectrogram_db.shape[1]
    frame_times = np.arange(frame_count) * hop_length / sr
    min_db = float(np.min(spectrogram_db))
    max_db = float(np.max(spectrogram_db))

    fig = plt.figure(figsize=(14, 8), dpi=150)
    gs = fig.add_gridspec(2, 2, width_ratios=[9, 2], height_ratios=[1, 1])
    ax_wave = fig.add_subplot(gs[0, 0])
    ax_spec = fig.add_subplot(gs[1, 0])
    ax_led = fig.add_subplot(gs[:, 1])

    ax_wave.plot(times, filtered, color="#c0392b", linewidth=0.7)
    ax_wave.set_title("Realtime Filtered Signal")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.grid(alpha=0.25)
    cursor_wave = ax_wave.axvline(0.0, color="#00b894", linestyle="--", linewidth=1.8)
    ax_wave.set_xlim(0.0, min(window_sec, times[-1] if len(times) else window_sec))
    ax_wave.set_ylim(-1.05, 1.05)

    img = ax_spec.imshow(
        spectrogram_db,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=min_db,
        vmax=max_db,
        extent=[0.0, frame_times[-1] if frame_count > 1 else 1.0, 0.0, sr / 2.0],
    )
    fig.colorbar(img, ax=ax_spec, format="%+2.0f dB", label="Intensity (dB)")
    ax_spec.set_title("Realtime Spectrogram (STFT)")
    ax_spec.set_xlabel("Time (s)")
    ax_spec.set_ylabel("Hz")
    ax_spec.axhline(low_hz, color="cyan", linestyle="--", linewidth=1.1, alpha=0.85)
    ax_spec.axhline(high_hz, color="cyan", linestyle="--", linewidth=1.1, alpha=0.85)
    cursor_spec = ax_spec.axvline(0.0, color="#00e676", linestyle="--", linewidth=1.8)

    ax_led.set_axis_off()
    ax_led.set_title("Detection Alert", fontsize=12)
    led = Circle((0.5, 0.6), 0.18, color="#636e72", alpha=0.45)
    ax_led.add_patch(led)
    led_text = ax_led.text(
        0.5,
        0.28,
        "MONITORING",
        ha="center",
        va="center",
        fontsize=11,
        color="#2d3436",
        weight="bold",
    )
    alert_banner = ax_led.text(
        0.5,
        0.88,
        "AMBULANCE\nDETECTED",
        ha="center",
        va="center",
        fontsize=14,
        color="#d63031",
        weight="bold",
        alpha=0.0,
    )

    beep_state = {"prev": False}

    def update(frame_idx: int):
        t_cur = frame_times[frame_idx] if frame_idx < len(frame_times) else 0.0
        t0 = max(0.0, t_cur - window_sec)
        t1 = max(window_sec, t_cur)
        if t1 - t0 < 0.1:
            t1 = t0 + 0.1

        ax_wave.set_xlim(t0, t1)
        cursor_wave.set_xdata([t_cur, t_cur])
        cursor_spec.set_xdata([t_cur, t_cur])

        active = bool(alert_flags[frame_idx]) if frame_idx < len(alert_flags) else False
        if active:
            pulse = 0.18 + 0.035 * (1.0 + np.sin(frame_idx * 0.55))
            led.set_radius(pulse)
            led.set_color("#ff3b30")
            led.set_alpha(0.9)
            led_text.set_text("ALERT")
            led_text.set_color("#d63031")
            alert_banner.set_alpha(1.0 if (frame_idx % 10 < 6) else 0.35)
        else:
            led.set_radius(0.18)
            led.set_color("#636e72")
            led.set_alpha(0.45)
            led_text.set_text("MONITORING")
            led_text.set_color("#2d3436")
            alert_banner.set_alpha(0.0)

        if beep_on_detect and winsound is not None and active and not beep_state["prev"]:
            try:
                winsound.Beep(1400, 170)
            except RuntimeError:
                pass
        beep_state["prev"] = active

        return cursor_wave, cursor_spec, led, led_text, alert_banner

    anim = FuncAnimation(
        fig,
        update,
        frames=frame_count,
        interval=1000 / max(1, fps),
        blit=False,
        repeat=True,
    )

    if not no_show_animation:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ambulance acoustic detection simulation")
    parser.add_argument("--noise", type=Path, default=Path("data/street_noise.wav"))
    parser.add_argument("--siren", type=Path, default=Path("data/ambulance_siren.wav"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--sr", type=int, default=22050)
    parser.add_argument("--noise-ratio", type=float, default=0.70)
    parser.add_argument("--low-hz", type=float, default=500.0)
    parser.add_argument("--high-hz", type=float, default=1500.0)
    parser.add_argument("--n-fft", type=int, default=2048)
    parser.add_argument("--hop-length", type=int, default=512)
    parser.add_argument("--min-band-energy-db", type=float, default=-40.0)
    parser.add_argument("--contrast-threshold-db", type=float, default=10.0)
    parser.add_argument("--consecutive-frames", type=int, default=12)
    parser.add_argument("--alert-hold-frames", type=int, default=8)
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--animation-fps", type=int, default=24)
    parser.add_argument("--animation-window-sec", type=float, default=3.5)
    parser.add_argument("--beep-on-detect", action="store_true")
    parser.add_argument("--no-show-animation", action="store_true")
    parser.add_argument(
        "--synthetic-if-missing",
        action="store_true",
        default=True,
        help="Generate demo signals when expected WAV files are not found.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not (0.0 <= args.noise_ratio <= 1.0):
        raise ValueError("--noise-ratio must be within [0, 1].")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.noise.exists() and args.siren.exists():
        noise = load_audio(args.noise, args.sr)
        siren = load_audio(args.siren, args.sr)
        source_mode = "WAV files"
    else:
        if not args.synthetic_if_missing:
            missing = []
            if not args.noise.exists():
                missing.append(args.noise.as_posix())
            if not args.siren.exists():
                missing.append(args.siren.as_posix())
            raise FileNotFoundError(f"Missing input files: {missing}")
        noise, siren = maybe_generate_synthetic_signals(sr=args.sr, duration_s=10.0)
        source_mode = "synthetic demo"

    noise = normalize(noise)
    siren = normalize(siren)
    noise, siren = align_lengths(noise, siren)

    mixed = mix_signals(noise, siren, args.noise_ratio)
    filtered = apply_bandpass(mixed, args.sr, args.low_hz, args.high_hz)

    spec_db = compute_stft_db(filtered, n_fft=args.n_fft, hop_length=args.hop_length)
    result = detect_ambulance_from_spectrogram(
        spectrogram_db=spec_db,
        sr=args.sr,
        n_fft=args.n_fft,
        low_hz=args.low_hz,
        high_hz=args.high_hz,
        min_band_energy_db=args.min_band_energy_db,
        contrast_threshold_db=args.contrast_threshold_db,
        consecutive_frames=args.consecutive_frames,
    )

    band_energy_db, contrast_db = compute_band_contrast_series(
        spectrogram_db=spec_db,
        sr=args.sr,
        n_fft=args.n_fft,
        low_hz=args.low_hz,
        high_hz=args.high_hz,
    )
    alert_flags, _ = compute_detection_flags(
        band_energy_db=band_energy_db,
        contrast_db=contrast_db,
        min_band_energy_db=args.min_band_energy_db,
        contrast_threshold_db=args.contrast_threshold_db,
        consecutive_frames=args.consecutive_frames,
        alert_hold_frames=max(1, args.alert_hold_frames),
    )

    waveform_plot = args.output_dir / "waveforms.png"
    spec_plot = args.output_dir / "spectrogram.png"

    save_waveforms_plot(mixed, filtered, args.sr, waveform_plot)
    save_spectrogram_plot(
        spec_db,
        args.sr,
        args.n_fft,
        args.hop_length,
        args.low_hz,
        args.high_hz,
        spec_plot,
    )

    print(f"Input mode: {source_mode}")
    print(f"Max target-band energy (dB): {result.max_band_energy_db:.2f}")
    print(f"Max band contrast vs refs (dB): {result.max_contrast_db:.2f}")
    print(f"Min in-band threshold (dB): {result.min_band_energy_db:.2f}")
    print(f"Contrast threshold (dB): {result.contrast_threshold_db:.2f}")
    print(f"Max consecutive frames above threshold: {result.max_consecutive_frames}")

    if result.detected:
        print("AMBULANCE DETECTED")
    else:
        print("No ambulance pattern detected")

    print(f"Saved waveform plot: {waveform_plot.as_posix()}")
    print(f"Saved spectrogram plot: {spec_plot.as_posix()}")

    if args.animate:
        run_realtime_animation(
            filtered=filtered,
            spectrogram_db=spec_db,
            sr=args.sr,
            hop_length=args.hop_length,
            low_hz=args.low_hz,
            high_hz=args.high_hz,
            alert_flags=alert_flags,
            fps=args.animation_fps,
            window_sec=args.animation_window_sec,
            beep_on_detect=args.beep_on_detect,
            no_show_animation=args.no_show_animation,
        )


if __name__ == "__main__":
    main()
