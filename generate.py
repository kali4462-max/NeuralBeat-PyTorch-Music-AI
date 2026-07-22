import os
import pickle
import numpy as np
import torch
import torch.nn as nn
from music21 import instrument, note, stream, chord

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

def generate_music():
    if not os.path.exists('data/notes') or not os.path.exists('data/music_model.pth'):
        print("❌ Error: Train the model first using 'python train.py'")
        return

    with open('data/notes', 'rb') as filepath:
        notes = pickle.load(filepath)

    pitchnames = sorted(set(item for item in notes))
    vocab_size = len(pitchnames)
    note_to_int = dict((note, number) for number, note in enumerate(pitchnames))
    int_to_note = dict((number, note) for number, note in enumerate(pitchnames))

    model = MusicLSTM(vocab_size=vocab_size)
    model.load_state_dict(torch.load('data/music_model.pth'))
    model.eval()

    sequence_length = 100
    start_idx = np.random.randint(0, len(notes) - sequence_length - 1)
    pattern = [note_to_int[char] for char in notes[start_idx:start_idx + sequence_length]]

    prediction_output = []
    print("🎶 Generating new AI music sequence...")

    with torch.no_grad():
        for _ in range(200):
            input_tensor = torch.tensor([pattern], dtype=torch.long)
            output = model(input_tensor)
            idx = torch.argmax(output, dim=1).item()
            
            result = int_to_note[idx]
            prediction_output.append(result)

            pattern.append(idx)
            pattern = pattern[1:]

    create_midi(prediction_output)

def create_midi(prediction_output):
    offset = 0
    output_notes = []

    for pattern in prediction_output:
        if ('.' in pattern) or pattern.isdigit():
            notes_in_chord = pattern.split('.')
            notes_list = []
            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano()
                notes_list.append(new_note)
            new_chord = chord.Chord(notes_list)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)

        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp='output_generated_music.mid')
    print("✨ SUCCESS! Saved generated music as 'output_generated_music.mid'")

if __name__ == '__main__':
    generate_music()