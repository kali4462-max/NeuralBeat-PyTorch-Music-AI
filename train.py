import os
import glob
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from music21 import converter, instrument, note, chord

# --- 1. MIDI Parsing ---
def get_notes():
    notes = []
    midi_files = glob.glob("midi_songs/*.mid") + glob.glob("midi_songs/*.midi")
    
    if not midi_files:
        print("❌ Error: No .mid files found inside 'midi_songs/' directory!")
        return None

    for file in midi_files:
        try:
            print(f"Parsing {file}...")
            midi = converter.parse(file)
            parts = instrument.partitionByInstrument(midi)
            notes_to_parse = parts.parts[0].recurse() if parts else midi.flat.notes

            for element in notes_to_parse:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    notes.append('.'.join(str(n) for n in element.normalOrder))
        except Exception as e:
            print(f"Skipping {file} due to error: {e}")

    if not os.path.exists('data'):
        os.makedirs('data')

    with open('data/notes', 'wb') as filepath:
        pickle.dump(notes, filepath)

    return notes

# --- 2. PyTorch Dataset ---
class MusicDataset(Dataset):
    def __init__(self, notes, sequence_length=100):
        pitchnames = sorted(set(item for item in notes))
        self.n_vocab = len(pitchnames)
        self.note_to_int = dict((note, number) for number, note in enumerate(pitchnames))

        self.inputs = []
        self.targets = []

        for i in range(0, len(notes) - sequence_length):
            seq_in = notes[i:i + sequence_length]
            seq_out = notes[i + sequence_length]
            self.inputs.append([self.note_to_int[char] for char in seq_in])
            self.targets.append(self.note_to_int[seq_out])

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        x = torch.tensor(self.inputs[idx], dtype=torch.long)
        y = torch.tensor(self.targets[idx], dtype=torch.long)
        return x, y

# --- 3. PyTorch LSTM Model ---
class MusicLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_layers=2):
        super(MusicLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        out = self.embedding(x)
        out, _ = self.lstm(out)
        out = self.fc(out[:, -1, :])
        return out

# --- 4. Training ---
def train():
    notes = get_notes()
    if not notes:
        return

    dataset = MusicDataset(notes)
    if len(dataset) == 0:
        print("❌ Not enough notes to train! Add more/longer MIDI files.")
        return

    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    vocab_size = dataset.n_vocab

    model = MusicLSTM(vocab_size=vocab_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("\n🚀 Training Music Model on PyTorch...")
    epochs = 20
    for epoch in range(epochs):
        total_loss = 0
        for x, y in dataloader:
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {total_loss/len(dataloader):.4f}")

    torch.save(model.state_dict(), 'data/music_model.pth')
    print("\n✅ Training Complete! Model saved to 'data/music_model.pth'")

if __name__ == '__main__':
    train()