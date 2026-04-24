import librosa
import numpy as np
import pandas as pd
import os

# Configuration
DATA_PATH = 'my_music_dataset'
OUTPUT_FILE = 'artist_features.csv'

def extract_features(file_path):
    # Load audio (duration=30s is usually enough for classification)
    y, sr = librosa.load(file_path, mono=True, duration=30)
    
    # Feature extraction
    features = {
        "chroma_stft": np.mean(librosa.feature.chroma_stft(y=y, sr=sr)),
        "rms": np.mean(librosa.feature.rms(y=y)),
        "spectral_centroid": np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
        "spectral_bandwidth": np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
        "rolloff": np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)),
        "zero_crossing_rate": np.mean(librosa.feature.zero_crossing_rate(y)),
    }
    
    # Extract 20 MFCCs (Mel-frequency cepstral coefficients)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for i, m in enumerate(mfcc):
        features[f'mfcc{i+1}'] = np.mean(m)
        
    return features

# Process dataset
data_list = []
for artist in os.listdir(DATA_PATH):
    artist_dir = os.path.join(DATA_PATH, artist)
    if os.path.isdir(artist_dir):
        print(f"Processing artist: {artist}...")
        for song in os.listdir(artist_dir):
            if song.endswith('.mp3'):
                file_path = os.path.join(artist_dir, song)
                try:
                    feat = extract_features(file_path)
                    feat['filename'] = song
                    feat['artist'] = artist
                    data_list.append(feat)
                except Exception as e:
                    print(f"Error processing {song}: {e}")

# Save to CSV
df = pd.DataFrame(data_list)
df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ Success! Data saved to {OUTPUT_FILE}")