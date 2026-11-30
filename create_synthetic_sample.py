"""
Generates a realistic synthetic humming/singing audio sample for testing Phase 1.
Includes:
- Musical scale melody (C4, D4, E4, G4, A4, G4, E4, C4)
- Natural 5.5 Hz vocal vibrato and pitch drift
- Natural attack, decay, and dynamic loudness variations
- Harmonic overtones typical of vocal humming/phonation
- Leading and trailing silence to verify automated trimming
"""

from pathlib import Path
import numpy as np
import soundfile as sf
import librosa


def generate_humming_sample(
    output_path: str = "sample_humming.wav",
    sr: int = 44100,  # Original high-res SR to test resampling to 16kHz
) -> Path:
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    # Note frequencies (C4=261.63, D4=293.66, E4=329.63, G4=392.00, A4=440.00)
    notes = [
        ("C4", 261.63, 0.65),
        ("D4", 293.66, 0.60),
        ("E4", 329.63, 0.65),
        ("G4", 392.00, 0.75),
        ("A4", 440.00, 0.80),
        ("G4", 392.00, 0.65),
        ("E4", 329.63, 0.60),
        ("C4", 261.63, 0.90),
    ]

    audio_segments = []

    # 1. Leading silence (0.6 seconds)
    leading_silence = np.random.normal(0, 0.0002, int(0.6 * sr))
    audio_segments.append(leading_silence)

    # 2. Render each musical note
    for name, base_freq, duration in notes:
        n_samples = int(duration * sr)
        t = np.arange(n_samples) / sr

        # Natural vibrato: 5.5 Hz LFO with ~35 cents depth starting after onset (delayed vibrato)
        vibrato_delay = 0.15  # seconds
        vibrato_ramp = np.clip((t - vibrato_delay) / 0.25, 0.0, 1.0)
        vibrato_depth_hz = base_freq * (2 ** (35 / 1200) - 1.0)  # ~35 cents
        vibrato = vibrato_depth_hz * np.sin(2 * np.pi * 5.5 * t) * vibrato_ramp

        # Subtle natural pitch scoop at onset
        scoop = -15.0 * np.exp(-t / 0.06)

        # Instantaneous frequency
        inst_freq = base_freq + vibrato + scoop
        phase = 2 * np.pi * np.cumsum(inst_freq) / sr

        # Human vocal humming harmonics: fundamental + 2nd harmonic (warm) + 3rd harmonic (softer)
        # Humming has strong fundamental, attenuated upper harmonics due to closed lips
        signal = (
            1.00 * np.sin(phase) +
            0.45 * np.sin(2 * phase) +
            0.15 * np.sin(3 * phase) +
            0.05 * np.sin(4 * phase)
        )

        # Envelope: soft attack, sustained body, decay
        attack_sec = 0.08
        release_sec = 0.08
        env = np.ones(n_samples)
        attack_n = int(attack_sec * sr)
        release_n = int(release_sec * sr)

        env[:attack_n] = 0.5 * (1 - np.cos(np.pi * np.arange(attack_n) / attack_n))
        env[-release_n:] = 0.5 * (1 + np.cos(np.pi * np.arange(release_n) / release_n))

        # Dynamic variation (swelling loudness)
        dynamics = 0.7 + 0.3 * np.sin(np.pi * t / duration)
        note_audio = signal * env * dynamics * 0.7

        audio_segments.append(note_audio)

        # Brief breath/pause between notes (60 ms)
        pause = np.random.normal(0, 0.0003, int(0.06 * sr))
        audio_segments.append(pause)

    # 3. Trailing silence (0.7 seconds)
    trailing_silence = np.random.normal(0, 0.0002, int(0.7 * sr))
    audio_segments.append(trailing_silence)

    # Concatenate all parts
    full_audio = np.concatenate(audio_segments)

    # Peak normalization
    full_audio = full_audio / np.max(np.abs(full_audio)) * 0.90

    # Save to disk as 44.1kHz stereo/mono WAV to test loader
    sf.write(str(out), full_audio.astype(np.float32), sr, subtype="PCM_16")
    print(f"[+] Created synthetic test humming sample: {out} ({len(full_audio)/sr:.2f}s)")
    return out


if __name__ == "__main__":
    generate_humming_sample("sample_humming.wav")
