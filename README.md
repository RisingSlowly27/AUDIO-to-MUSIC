# Voice-to-Musical-Instrument Converter

A machine learning system that transforms human singing and humming into realistic solo musical instrument performances (e.g. Violin, Flute, Cello) using Differentiable Digital Signal Processing (DDSP).

---

## Project Architecture & Roadmap

- **Phase 1**: [Audio Feature Extraction & Verification Pipeline](phase1_extraction/)
  - Resampling to 16 kHz mono, dynamic silence trimming.
  - Sub-semitone fundamental frequency ($f_0$) tracking via probabilistic YIN (`pYIN`).
  - Pitch glitch, micro-dropout, and octave doubling/halving error correction.
  - Loudness envelope extraction (RMS/dB) and fractional MIDI note mapping.
  - Multi-modal verification: 300 DPI 3-panel dashboard (`.png`) & continuous-phase resynthesizer (`.wav`).
  - Interactive browser studio with live microphone recording at `http://localhost:8000`.
- **Phase 2A**: [DDSP Solo Instrument Dataset Pipeline](phase2_ddsp/)
  - Converts solo instrument recordings (`.wav`, `.mp3`, `.flac`) into precomputed PyTorch `.pt` training chunks.
  - Synchronized feature extraction with 4.0-second sliding windows (64,000 samples) and 2.0-second hop (50% overlap).
  - A-weighted loudness and probabilistic voicing at 100 Hz frame rate (400 frames per chunk).
  - Unpitched and silent chunk rejection filters (`min_voicing >= 0.5`, `min_loudness >= -60 dB`).
  - Continuous MIDI scale normalization $[0, 1]$ and loudness normalization $[0, 1]$.
  - Pitch-shift data augmentation ($-2$ and $+2$ semitones) for small instrument corpora.
  - Sharded PyTorch tensor serialization (`dataset_shard_XXX.pt`) with `metadata.json` and diagnostic verification.
- **Phase 2B (Current)**: [DDSP Neural Synthesizer, Loss, Training & Inference](phase2_ddsp/)
  - **DDSPDecoder**: GRU + MLP decoder predicting global harmonic amplitude $A(t)$, 60 harmonic weights $c_k(t)$ (softmax), and 65 noise filter bands $H(t)$ (exp_sigmoid).
  - **Harmonic Additive Synthesizer**: Continuous phase integration via cumulative sum with Nyquist anti-aliasing (zeros harmonics $\ge 8000\text{ Hz}$).
  - **Filtered Noise Synthesizer**: Differentiable frequency-domain FIR filtering via `irfft` with Hann window overlap-add.
  - **Multi-Scale Spectral Loss**: Multi-resolution L1 distance across 6 STFT scales (`[2048, 1024, 512, 256, 128, 64]`) combining linear and log magnitude spectrograms.
  - **Training Pipeline**: PyTorch DataLoader with Adam optimizer, exponential learning rate decay, periodic audio sample exports, and auto-device selection (CUDA/CPU).
  - **Voice-to-Instrument Inference**: Transforms human vocal humming into realistic solo violin with customizable octave shifts (`--octave_shift +1`).

---

## Directory Structure

```text
MAJOR_PROJECT/
├── phase1_extraction/            # Phase 1: Feature Extraction & Verification
│   ├── preprocess.py             # Audio loader, 16kHz mono converter, silence trimmer
│   ├── extract_features.py       # pYIN pitch, RMS loudness, glitch smoothing, CSV/JSON export
│   ├── synthesizer.py            # Phase-accumulating verification audio synthesizer
│   ├── visualizer.py             # 3-panel matplotlib verification dashboard
│   └── verify_extraction.py      # Phase 1 runner
├── phase2_ddsp/                  # Phase 2: DDSP Dataset, Neural Synthesizer & Training
│   ├── __init__.py               # Package exports
│   ├── audio_utils.py            # Slicing, A-weighting, pitch augmentation
│   ├── dataset.py                # AudioChunk, ML normalization, sharded serializer, PyTorch Dataset
│   ├── prepare_dataset.py        # Dataset preparation pipeline and verifier
│   ├── model.py                  # DDSPModel, DDSPDecoder, HarmonicSynth, NoiseSynth
│   ├── loss.py                   # MultiScaleSpectralLoss (6 scales, 75% overlap)
│   ├── train.py                  # Training pipeline with checkpointing & audio sample export
│   └── infer.py                  # Voice-to-instrument synthesis inference CLI
├── scripts/
│   └── extract_urmp_instrument.py # Selective URMP archive streaming extractor
├── web_app/                      # Interactive Browser Studio
│   ├── server.py                 # FastAPI backend
│   └── static/                   # In-browser WAV recorder, canvas visualizer, UI
├── tests/
│   ├── test_pipeline.py          # Phase 1 unit & integration tests
│   ├── test_phase2_dataset.py    # Phase 2A dataset preparation unit tests
│   └── test_phase2_model.py      # Phase 2B model, synthesizers, loss & inference tests
├── data/
│   ├── raw/violin/               # 34 authentic URMP solo violin stems (60.95 minutes)
│   └── processed/violin/         # 18 PyTorch shards (4,453 chunks, ~4.95 hours)
├── train_ddsp.py                 # Root CLI training entrypoint
├── infer_ddsp.py                 # Root CLI inference entrypoint
├── prepare_dataset.py            # Root CLI dataset entrypoint
├── verify_extraction.py          # Root CLI feature extraction entrypoint
├── app.py                        # Root launcher for browser studio
└── requirements.txt              # PyTorch, Librosa, NumPy, SciPy, FastAPI, SoundFile
```

---

## Phase 2B: Neural Synthesizer & Training CLI

### 1. Training the DDSP Model

To train the DDSP neural synthesizer on our processed violin dataset:

```bash
python train_ddsp.py --data_dir data/processed/violin --save_dir checkpoints/violin --epochs 100 --batch_size 16 --lr 1e-3
```

#### Training Arguments

| Argument | Default | Description |
|---|---|---|
| `--data_dir`, `-d` | `data/processed/violin` | Path to directory containing `.pt` shards |
| `--save_dir`, `-s` | `checkpoints/violin` | Target folder for checkpoints and sample WAVs |
| `--epochs`, `-e` | `100` | Number of training epochs |
| `--batch_size`, `-b` | `16` | Mini-batch size |
| `--lr` | `1e-3` | Initial learning rate with exponential decay |
| `--sample_every` | `10` | Frequency (in epochs) to export reconstructed audio |
| `--device` | `auto` | Execution device (`auto`, `cuda`, `cpu`) |

---

### 2. Voice-to-Instrument Inference

To transform a human vocal humming or singing file into a solo violin performance:

```bash
python infer_ddsp.py --input sample_humming.wav --checkpoint checkpoints/violin/best_model.pt --octave_shift 1 --output violin_humming.wav
```

#### Inference Arguments

| Argument | Default | Description |
|---|---|---|
| `--input`, `-i` | *(Required)* | Input vocal humming/singing audio (`.wav`, `.mp3`) |
| `--checkpoint`, `-c` | *(Required)* | Path to trained model checkpoint (`best_model.pt`) |
| `--output`, `-o` | `synthesized_instrument.wav` | Destination path for synthesized instrument audio |
| `--octave_shift` | `0` | Octave transposition (`+1` for +12 semitones, `+2` for +24 semitones) |
| `--device` | `auto` | Compute device (`auto`, `cuda`, `cpu`) |

---

## Multi-Scale Spectral Loss (MSS Loss)

$$\mathcal{L}_{\text{total}} = \sum_{S \in \{2048, 1024, 512, 256, 128, 64\}} \left( \| |Y_S| - |\hat{Y}_S| \|_1 + \| \log(|Y_S| + \epsilon) - \log(|\hat{Y}_S| + \epsilon) \|_1 \right)$$

where:
- $S$ is the FFT size, with $75\%$ overlap ($hop = S // 4$).
- Linear spectral loss enforces accurate harmonic peaks and global energy distribution.
- Log spectral loss enforces accurate quiet details, breathiness, and upper harmonic decay.

---

## Available Instrument Models

We trained separate DDSP neural synthesizers across three major acoustic instrument families using URMP isolated studio recordings on Tesla T4 GPUs:

| Instrument Family | Instrument | Model Checkpoint | Register & Sweet Spot | Recommended Shift |
|---|---|---|---|---|
| **Bowed Strings** | **🎻 Solo Violin** | `checkpoints/violin/best_model.pt` | Soprano ($G_3$ to $E_7$) | `0` or `+1 Octave` |
| **Woodwinds** | **🪈 Concert Flute** | `checkpoints/flute/best_model.pt` | High / Airy ($C_4$ to $C_7$) | `+1 Octave` |
| **Brass** | **🎺 Solo Trumpet** | `checkpoints/trumpet/best_model.pt` | Tenor / Brassy ($E_3$ to $C_6$) | `0 (Original Voice)` |

---

## Interactive Web Studio

To launch the real-time browser studio:

```bash
python app.py
```

Open your browser at **`http://localhost:8000`** to:
1. **Record Live Microphone Audio** or upload any `.wav`/`.mp3` vocal file.
2. **Switch Instruments** dynamically between Violin, Flute, and Trumpet.
3. **Transpose Octaves** ($-2$ to $+2$ octaves) to place any human voice into the sweet spot of the target instrument.
4. **Instant Re-Generation**: Re-synthesize with different instruments in $<0.5\text{ seconds}$ without re-recording.
5. **Inspect 4-Panel Verification Dashboard**: Real-time waveform, spectrogram, pYIN pitch track with voicing mask, and RMS loudness envelope.

---

## Demo Audio Samples

A collection of pre-synthesized vocal melodies is provided in [`demo_audio_samples/`](demo_audio_samples/) for instant testing and demonstration:

* `01_twinkle_melody.wav` - Classic folk melody (superb on Violin).
* `02_ode_to_joy_beethoven.wav` - Beethoven's classical anthem (superb on Trumpet).
* `03_vocal_arpeggio_legato.wav` - Octave-spanning continuous glissando.
* `04_blues_jazz_riff.wav` - Expressive pitch scoops and vibrato.
* `05_gentle_lullaby_humming.wav` - Soft, airy lullaby (superb on Flute with `+1 Octave`).
* `06_ascending_major_scale.wav` - Stepwise major scale ($C_4$ to $C_5$).

---

## Unit Testing

Run all unit and integration tests across the entire codebase:

```bash
python -m unittest discover tests
```
