"""Integration test: run original audio files through DTLNNoiseSuppressor and verify noise reduction."""

import os
import subprocess
import tempfile
import wave

import numpy as np
from livekit import rtc
from livekit.plugins.dtln import DTLNNoiseSuppressor

AUDIO_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "audio", "originals")

# Expected RMS reduction (%) for each file, as (minimum, maximum).
# Noisy recordings lose at least 10%; real reduction is typically higher.
# Clean speech keeps its level, because the suppressor and the high-frequency
# shelf leave the speech band alone.
TEST_FILES = {
    "krisp-original.mp3": (10, 100),
    "taxi-sample.mp3": (10, 100),
    "noproblem_raw.wav": (-3, 3),
}


def read_wav_int16(path: str) -> tuple[np.ndarray, int]:
    """Read a WAV file and return (int16 samples mono, sample_rate)."""
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16)
        if n_channels > 1:
            samples = samples.reshape(-1, n_channels)[:, 0]  # take first channel
    return samples, sr


def convert_to_wav(src: str) -> str:
    """Convert mp3 to a temporary 16-bit PCM WAV via ffmpeg. Returns path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    subprocess.run(
        ["ffmpeg", "-y", "-i", src, "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", tmp.name],
        check=True,
        capture_output=True,
    )
    return tmp.name


def process_audio(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Run int16 mono samples through DTLNNoiseSuppressor, return int16 output."""
    ns = DTLNNoiseSuppressor()

    chunk_ms = 20
    chunk_size = sample_rate * chunk_ms // 1000
    output_chunks = []

    for i in range(0, len(samples) - chunk_size + 1, chunk_size):
        chunk = samples[i : i + chunk_size]
        frame = rtc.AudioFrame(
            data=chunk.tobytes(),
            sample_rate=sample_rate,
            num_channels=1,
            samples_per_channel=chunk_size,
        )
        out_frame = ns._process(frame)
        out_samples = np.frombuffer(out_frame.data, dtype=np.int16)
        output_chunks.append(out_samples)

    return np.concatenate(output_chunks)


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


def test_file(name: str, min_reduction_pct: float, max_reduction_pct: float) -> bool:
    src = os.path.join(AUDIO_DIR, name)
    assert os.path.exists(src), f"Missing: {src}"

    tmp_wav = None
    if name.endswith(".mp3"):
        tmp_wav = convert_to_wav(src)
        wav_path = tmp_wav
    else:
        wav_path = src

    try:
        samples, sr = read_wav_int16(wav_path)
        output = process_audio(samples, sr)

        # Trim to same length for fair comparison
        n = min(len(samples), len(output))
        in_rms = rms(samples[:n])
        out_rms = rms(output[:n])
        reduction_pct = (1 - out_rms / in_rms) * 100

        print(f"  {name}")
        print(f"    Input RMS:  {in_rms:.1f}")
        print(f"    Output RMS: {out_rms:.1f}")
        print(f"    Reduction:  {reduction_pct:.1f}%")

        if not min_reduction_pct <= reduction_pct <= max_reduction_pct:
            print(f"    FAIL: expected {min_reduction_pct}% to {max_reduction_pct}% reduction")
            return False
        else:
            print(f"    PASS")
            return True
    finally:
        if tmp_wav:
            os.unlink(tmp_wav)


def best_correlation_lag(x: np.ndarray, y: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Return (lag, r) where y[lag:] best matches x[:-lag] by correlation."""
    x = x.astype(np.float64) - x.mean()
    y = y.astype(np.float64) - y.mean()
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    best_lag, best_r = 0, -2.0
    for lag in range(max_lag):
        a, b = x[: n - lag], y[lag:n]
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        r = 0.0 if denom == 0 else float(np.dot(a, b) / denom)
        if r > best_r:
            best_lag, best_r = lag, r
    return best_lag, best_r


def test_wet_dry_alignment() -> bool:
    """Regression test: the wet and dry paths must line up in time before blending.

    The overlap-add loop only emits a sample once the 512-sample synthesis
    window has slid past it, so the denoised (wet) signal trails the input by
    BLOCK_LEN - BLOCK_SHIFT = 384 samples (24ms). The dry signal used for the
    wet/dry blend has to carry the same delay. Previously it did not: both
    queues were drained by the same sample COUNT, which is not the same as the
    same point in TIME, so for any 0 < strength < 1 the output was a sum of the
    signal and a 24ms-shifted copy of itself — a comb filter, audible as echo
    and hollowness, and costing ~3dB of level on speech.

    Two checks, both on the repo's own clean-speech sample:

    1. The strength=1.0 (wet only) and strength=0.0 (dry only) outputs must
       peak-correlate at a lag near zero. A 384-sample peak means the paths
       are offset and the blend combs.
    2. The strength=0.5 output must keep its level. Two aligned, highly
       correlated signals average to roughly their own amplitude; two
       misaligned ones partially cancel.
    """
    sample_rate = 16000
    chunk_size = sample_rate * 10 // 1000        # 10ms frames = 160 samples
    duration_s = 3
    max_lag = 1024                               # covers the 384-sample offset
    max_allowed_offset = 8                       # HF-rolloff IIR group delay only
    min_level_ratio = 0.90                       # of the un-cancelled average

    samples, sr = read_wav_int16(os.path.join(AUDIO_DIR, "noproblem_raw.wav"))
    assert sr == sample_rate, f"expected {sample_rate} Hz sample, got {sr}"
    samples = samples[: sample_rate * duration_s]
    n_frames = len(samples) // chunk_size

    def run(strength: float) -> np.ndarray:
        ns = DTLNNoiseSuppressor(strength=strength)
        out = []
        for i in range(n_frames):
            chunk = np.ascontiguousarray(samples[i * chunk_size : (i + 1) * chunk_size])
            frame = rtc.AudioFrame(
                data=chunk.tobytes(),
                sample_rate=sample_rate,
                num_channels=1,
                samples_per_channel=chunk_size,
            )
            out.append(np.frombuffer(ns._process(frame).data, dtype=np.int16))
        return np.concatenate(out).astype(np.float64)

    dry, wet, mix = run(0.0), run(1.0), run(0.5)
    offset, r = best_correlation_lag(dry, wet, max_lag)

    n = min(len(dry), len(wet), len(mix))
    level_ratio = rms(mix[:n]) / ((rms(dry[:n]) + rms(wet[:n])) / 2)

    print(f"  wet-vs-dry offset: {offset} samples "
          f"({offset / sample_rate * 1000:.2f}ms, r={r:.3f}) "
          f"(threshold: <= {max_allowed_offset})")
    print(f"  strength=0.5 level: {level_ratio * 100:.1f}% of the dry/wet average "
          f"(threshold: >= {min_level_ratio * 100:.0f}%)")

    ok = True
    if offset > max_allowed_offset:
        print(f"    FAIL: wet and dry are {offset} samples apart — the blend combs")
        ok = False
    if level_ratio < min_level_ratio:
        print(f"    FAIL: blended output lost "
              f"{20 * np.log10(level_ratio):.2f}dB to comb cancellation")
        ok = False
    if ok:
        print("    PASS")
    return ok


def main():
    print("DTLN Noise Suppression — Integration Test")
    print("=" * 50)

    results = []
    for name, (low, high) in TEST_FILES.items():
        results.append(test_file(name, low, high))

    print()
    print("Wet/dry alignment regression test:")
    results.append(test_wet_dry_alignment())

    print()
    passed = sum(results)
    total = len(results)
    print(f"Results: {passed}/{total} passed")

    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
