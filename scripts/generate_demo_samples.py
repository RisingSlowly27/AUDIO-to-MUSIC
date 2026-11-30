#!/usr/bin/env python3
"""
Generate a diverse collection of realistic vocal humming and singing audio samples
for live demonstration and testing of the Voice-to-Instrument converter.

Melodies included:
1. 01_twinkle_melody.wav       - Iconic, universally recognizable folk melody.
2. 02_ode_to_joy_beethoven.wav - Classical anthem, powerful on Violin & Trumpet.
3. 03_vocal_arpeggio.wav       - Wide pitch range (C4 to C5) with continuous legato.
4. 04_blues_jazz_riff.wav      - Expressive pitch scoops and deep vibrato.
5. 05_gentle_lullaby.wav       - Soft, warm, breathy melody (superb on Flute).
6. 06_ascending_scale.wav      - Clean octave scale (C4 to C5) for technical proof.
"""

import os
from pathlib import Path
import numpy as np
import soundfile as sf

OUTPUT_DIR = Path("demo_audio_samples")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def synthesize_vocal_phrase(
    notes: list,
    output_path: Path,
    sr: int = 44100,
    vibrato_rate: float = 5.5,
    vibrato_cents: float = 35.0,
    scoop_depth: float = 12.0,
    harmonics_profile: str = "humming",  # 'humming' or 'open_vocal'
):
    """
    Synthesizes a realistic human singing/humming melody.
    
    Parameters
    ----------
    notes : list of tuples (note_name, freq_hz, duration_sec, is_legato)
    """
    audio_segments = []

    # Leading gentle silence (0.2s)
    audio_segments.append(np.random.normal(0, 0.0001, int(0.2 * sr)))

    for i, item in enumerate(notes):
        name, base_freq, duration = item[0], item[1], item[2]
        is_legato = item[3] if len(item) > 3 else False

        n_samples = int(duration * sr)
        t = np.arange(n_samples) / sr

        # 1. Delayed natural vocal vibrato
        vibrato_delay = 0.12 if duration > 0.4 else 0.05
        vibrato_ramp = np.clip((t - vibrato_delay) / 0.25, 0.0, 1.0)
        vibrato_depth_hz = base_freq * (2 ** (vibrato_cents / 1200) - 1.0)
        vibrato = vibrato_depth_hz * np.sin(2 * np.pi * vibrato_rate * t) * vibrato_ramp

        # 2. Natural vocal pitch scoop at note onset
        scoop = -scoop_depth * np.exp(-t / 0.05) if not is_legato else 0.0

        # Continuous phase integration
        inst_freq = base_freq + vibrato + scoop
        phase = 2 * np.pi * np.cumsum(inst_freq) / sr

        # 3. Harmonic spectrum
        if harmonics_profile == "humming":
            # Closed-lip humming: strong fundamental, steep harmonic rolloff
            signal = (
                1.00 * np.sin(phase) +
                0.40 * np.sin(2 * phase) +
                0.12 * np.sin(3 * phase) +
                0.04 * np.sin(4 * phase)
            )
        else:
            # Open vocal singing: richer upper overtones
            signal = (
                1.00 * np.sin(phase) +
                0.55 * np.sin(2 * phase) +
                0.30 * np.sin(3 * phase) +
                0.15 * np.sin(4 * phase) +
                0.08 * np.sin(5 * phase)
            )

        # 4. Amplitude envelope (Attack, Sustain, Release)
        env = np.ones(n_samples)
        attack_sec = 0.04 if is_legato else 0.07
        release_sec = 0.03 if is_legato else 0.08

        attack_n = min(n_samples // 4, int(attack_sec * sr))
        release_n = min(n_samples // 4, int(release_sec * sr))

        if attack_n > 0:
            env[:attack_n] = 0.5 * (1 - np.cos(np.pi * np.arange(attack_n) / attack_n))
        if release_n > 0:
            env[-release_n:] = 0.5 * (1 + np.cos(np.pi * np.arange(release_n) / release_n))

        # Dynamic swell within each note
        dynamics = 0.8 + 0.2 * np.sin(np.pi * t / duration)
        note_audio = signal * env * dynamics
        audio_segments.append(note_audio)

        # Subtle natural inter-note pause if not legato
        if not is_legato:
            pause_samples = int(0.04 * sr)
            audio_segments.append(np.random.normal(0, 0.0001, pause_samples))

    # Trailing gentle silence (0.2s)
    audio_segments.append(np.random.normal(0, 0.0001, int(0.2 * sr)))

    full_audio = np.concatenate(audio_segments)
    # Peak normalization to -1.5 dBFS
    full_audio = full_audio / np.max(np.abs(full_audio)) * 0.85

    sf.write(str(output_path), full_audio.astype(np.float32), sr)
    dur = len(full_audio) / sr
    print(f"[+] Generated: {output_path.name} ({dur:.2f}s | {len(notes)} notes)")


def main():
    print("=" * 65)
    print("GENERATING DEMO AUDIO SAMPLES FOR PROFESSOR PRESENTATION")
    print("=" * 65)

    # 1. Twinkle Twinkle Melody (C4, C4, G4, G4, A4, A4, G4, F4, F4, E4, E4, D4, D4, C4)
    # Universally recognizable - brilliant for comparing Violin, Flute, Trumpet
    twinkle_notes = [
        ("C4", 261.63, 0.45), ("C4", 261.63, 0.45),
        ("G4", 392.00, 0.45), ("G4", 392.00, 0.45),
        ("A4", 440.00, 0.45), ("A4", 440.00, 0.45),
        ("G4", 392.00, 0.85),
        ("F4", 349.23, 0.45), ("F4", 349.23, 0.45),
        ("E4", 329.63, 0.45), ("E4", 329.63, 0.45),
        ("D4", 293.66, 0.45), ("D4", 293.66, 0.45),
        ("C4", 261.63, 0.90),
    ]
    synthesize_vocal_phrase(
        twinkle_notes,
        OUTPUT_DIR / "01_twinkle_melody.wav",
        vibrato_cents=30,
        harmonics_profile="humming"
    )

    # 2. Beethoven's Ode to Joy (E4, E4, F4, G4, G4, F4, E4, D4, C4, C4, D4, E4, E4, D4, D4)
    # Majestic classical anthem - sounds incredible on Violin and Trumpet!
    ode_notes = [
        ("E4", 329.63, 0.40), ("E4", 329.63, 0.40),
        ("F4", 349.23, 0.40), ("G4", 392.00, 0.40),
        ("G4", 392.00, 0.40), ("F4", 349.23, 0.40),
        ("E4", 329.63, 0.40), ("D4", 293.66, 0.40),
        ("C4", 261.63, 0.40), ("C4", 261.63, 0.40),
        ("D4", 293.66, 0.40), ("E4", 329.63, 0.40),
        ("E4", 329.63, 0.60), ("D4", 293.66, 0.25),
        ("D4", 293.66, 0.80),
    ]
    synthesize_vocal_phrase(
        ode_notes,
        OUTPUT_DIR / "02_ode_to_joy_beethoven.wav",
        vibrato_cents=35,
        harmonics_profile="open_vocal"
    )

    # 3. Vocal Arpeggio Legato (C4 -> E4 -> G4 -> C5 -> G4 -> E4 -> C4)
    # Shows seamless octave-spanning glissando and continuous pitch tracking
    arpeggio_notes = [
        ("C4", 261.63, 0.50, True),
        ("E4", 329.63, 0.50, True),
        ("G4", 392.00, 0.50, True),
        ("C5", 523.25, 0.80, False),
        ("G4", 392.00, 0.50, True),
        ("E4", 329.63, 0.50, True),
        ("C4", 261.63, 0.90, False),
    ]
    synthesize_vocal_phrase(
        arpeggio_notes,
        OUTPUT_DIR / "03_vocal_arpeggio_legato.wav",
        vibrato_cents=40,
        harmonics_profile="humming"
    )

    # 4. Expressive Blues/Jazz Riff (C4, Eb4, F4, F#4, G4, Bb4, C5)
    # Pitch scoops, blue-notes, dynamic phrasing - phenomenal on Trumpet & Violin
    blues_notes = [
        ("C4", 261.63, 0.35),
        ("Eb4", 311.13, 0.35),
        ("F4", 349.23, 0.35),
        ("Gb4", 369.99, 0.30),
        ("G4", 392.00, 0.60),
        ("Bb4", 466.16, 0.45),
        ("C5", 523.25, 0.90),
    ]
    synthesize_vocal_phrase(
        blues_notes,
        OUTPUT_DIR / "04_blues_jazz_riff.wav",
        vibrato_cents=45,
        scoop_depth=18.0,
        harmonics_profile="open_vocal"
    )

    # 5. Gentle Lullaby Humming (Soft, slow, warm)
    # Perfect for Concert Flute (+1 Octave) to demonstrate airy breathy tones
    lullaby_notes = [
        ("E4", 329.63, 0.55), ("E4", 329.63, 0.55),
        ("G4", 392.00, 0.90),
        ("E4", 329.63, 0.55), ("E4", 329.63, 0.55),
        ("G4", 392.00, 0.90),
        ("E4", 329.63, 0.40), ("G4", 392.00, 0.40),
        ("C5", 523.25, 0.60), ("B4", 493.88, 0.40),
        ("A4", 440.00, 0.50), ("A4", 440.00, 0.40),
        ("G4", 392.00, 1.00),
    ]
    synthesize_vocal_phrase(
        lullaby_notes,
        OUTPUT_DIR / "05_gentle_lullaby_humming.wav",
        vibrato_cents=25,
        vibrato_rate=5.0,
        scoop_depth=8.0,
        harmonics_profile="humming"
    )

    # 6. Ascending Major Scale (C4 to C5 stepwise)
    # The gold-standard technical benchmark test
    scale_notes = [
        ("C4", 261.63, 0.45),
        ("D4", 293.66, 0.45),
        ("E4", 329.63, 0.45),
        ("F4", 349.23, 0.45),
        ("G4", 392.00, 0.45),
        ("A4", 440.00, 0.45),
        ("B4", 493.88, 0.45),
        ("C5", 523.25, 0.85),
    ]
    synthesize_vocal_phrase(
        scale_notes,
        OUTPUT_DIR / "06_ascending_major_scale.wav",
        vibrato_cents=30,
        harmonics_profile="humming"
    )

    print("-" * 65)
    print(f"[*] All 6 demo audio files successfully written to: {OUTPUT_DIR.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    main()
