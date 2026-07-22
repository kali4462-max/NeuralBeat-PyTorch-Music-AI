# 🎵 AI Music Generation using PyTorch & LSTM

An AI-driven music generation model that uses Long Short-Term Memory (LSTM) Recurrent Neural Networks to learn musical structures from MIDI files and generate new compositions.

## 🚀 Features
- **MIDI Parsing**: Uses `music21` to extract musical notes and chords.
- **Deep Learning Model**: PyTorch-based multi-layer LSTM neural network.
- **Custom Generation**: Generates brand new `.mid` audio files based on learned patterns.

## 🛠️ Tech Stack
- **Language**: Python 3.14+
- **Framework**: PyTorch
- **Music Processing**: `music21`
- **Math/Array Operations**: NumPy

## 📁 Project Structure
```text
ai-music-generator/
│
├── midi_songs/             # Input MIDI dataset files
├── data/                   # Saved notes pickle & model weights (.pth)
├── train.py                # Script to parse MIDI and train LSTM
├── generate.py             # Script to generate new MIDI track
├── output_generated_music.mid # Output generated AI music file
└── requirements.txt        # Dependencies