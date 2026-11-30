"""
Helper script to generate synthetic solo violin audio recordings for testing Step 2A.
Simulates bowed violin string acoustics with rich harmonic overtones,
expressive vibrato, and dynamic bowing envelopes.
"""

from pathlib import Path
import numpy as np
import soundfile as sf


def synthesize_violin_phrase(notes, sr=16000):
    """
    Synthesize an expressive violin phrase from a sequence of (note_name, freq, duration) tuples.
    """
    audio_segments = []

    for name, f0, dur in notes:
        n_samples = int(dur * sr)
        t = np.arange(n_samples) / sr

        # 6 Hz natural violin vibrato (depth ~30 cents, ramps in)
        vibrato_ramp = np.clip(t / 0.2, 0.0, 1.0)
        vibrato = (f0 * 0.02) * np.sin(2 * np.pi * 6.0 * t) * vibrato_ramp
        inst_f0 = f0 + vibrato

        phase = 2 * np.pi * np.cumsum(inst_f0) / sr

        # Rich violin string harmonics (sawtooth-like decay with Helmholtz resonance)
        harmonics = [1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05]
        signal = np.zeros(n_samples)
        for h_idx, amp in enumerate(harmonics, 1):
            signal += amp * np.sin(h_idx * phase)

        # Expressive bowing envelope
        attack_n = int(0.08 * sr)
        release_n = int(0.08 * sr)
        env = np.ones(n_samples)
        env[:attack_n] = np.sin(np.linspace(0, np.pi / 2, attack_n))
        env[-release_n:] = np.cos(np.linspace(0, np.pi / 2, release_n))

        # Dynamic bowing pressure variation
        dynamics = 0.75 + 0.25 * np.sin(np.pi * t / dur)
        note_audio = signal * env * dynamics

        audio_segments.append(note_audio)

        # Brief bowing breath/rest (50ms)
        rest = np.zeros(int(0.05 * sr))
        audio_segments.append(rest)

    return np.concatenate(audio_segments)


def generate_test_violin_dataset(output_dir="data/raw/violin", sr=16000):
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # File 1: Violin Etude in G major (G3, B3, D4, G4, B4, D5, G5) ~ 10 seconds
    etude_1_notes = [
        ("G3", 196.00, 1.2),
        ("B3", 246.94, 1.0),
        ("D4", 293.66, 1.2),
        ("G4", 392.00, 1.4),
        ("B4", 493.88, 1.2),
        ("D5", 587.33, 1.2),
        ("G5", 783.99, 1.8),
    ]
    audio_1 = synthesize_violin_phrase(etude_1_notes, sr=sr)
    audio_1 = (audio_1 / np.max(np.abs(audio_1))) * 0.90
    path_1 = out / "violin_etude_g_major.wav"
    sf.write(str(path_1), audio_1.astype(np.float32), sr)

    # File 2: Violin Cantabile in D (D4, F#4, A4, B4, A4, F#4, D4) ~ 11 seconds
    etude_2_notes = [
        ("D4", 293.66, 1.3),
        ("F#4", 369.99, 1.1),
        ("A4", 440.00, 1.5),
        ("B4", 493.88, 1.4),
        ("A4", 440.00, 1.2),
        ("F#4", 369.99, 1.1),
        ("D4", 293.66, 1.8),
    ]
    audio_2 = synthesize_violin_phrase(etude_2_notes, sr=sr)
    audio_2 = (audio_2 / np.max(np.abs(audio_2))) * 0.90
    path_2 = out / "violin_cantabile_d.wav"
    sf.write(str(path_2), audio_2.astype(np.float32), sr)

    print(f"[+] Generated test violin recordings in {out}:")
    print(f"    - {path_1.name} ({len(audio_1)/sr:.2f}s)")
    print(f"    - {path_2.name} ({len(audio_2)/sr:.2f}s)")
    return [path_1, path_2]


if __name__ == "__main__":
    generate_test_violin_dataset()
