
import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

def extract_audio_features(file_path):
    try:
        # Load audio file
        y, sr = librosa.load(file_path, mono=True, duration=30)
        
        # Extract features
        mfccs_mean = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13), axis=1) # Mel-Frequency Cepstral Coefficients
        centroid_mean = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)) # "center of mass" of the sound is. 
                                         #High-pitched, bright sounds have a high centroid; deep, muffled sounds have a low one.
        zcr_mean = np.mean(librosa.feature.zero_crossing_rate(y)) # signal crosses the zero-axis (the middle line).
                #It is a quick way to distinguish between "noisy" audio (like breathing or consonants) and "tonal" audio (like a sung vowel).
        chroma_mean = np.mean(librosa.feature.chroma_stft(y=y, sr=sr)) # This tracks the energy across the 12 different pitch classes (like the notes on a piano: A, A#, B, C, etc.). 
                       #This helps the model identify if the singer is holding specific musical keys.

        # Combine into one row
        feature_row = list(mfccs_mean) + [centroid_mean, zcr_mean, chroma_mean]
        return feature_row
    except Exception as e:
        # Silently skip unreadable files to keep the loop going
        return None

# --- UPDATED MAIN LOOP ---
# 1. Point directly to the FULL folder
dataset_path = r'C:\Users\ahri\Documents\ml\mlaudio' 

data = []
columns = [f'mfcc_{i}' for i in range(1, 14)] + ['spectral_centroid', 'zcr', 'chroma_mean', 'label']

# 2. Get all singer folders, ignoring weird files like .DS_Store
singer_folders = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]

for singer in singer_folders:
    singer_dir = os.path.join(dataset_path, singer)
    print(f"Mining audio for singer: {singer}...")
    
    # 3. os.walk() searches ALL subfolders inside the singer's directory
    for root, dirs, files in os.walk(singer_dir):
        for file in files:
            # Check if it's a WAV file (ignoring case)
            if file.lower().endswith('.mp3'):
                file_path = os.path.join(root, file)
                
                features = extract_audio_features(file_path)
                if features:
                    features.append(singer) # The label is the singer's name/ID
                    data.append(features)

# Save to CSV

file_name = 'singer_features.csv'

# Combine them

df = pd.DataFrame(data, columns=columns)
#df.to_csv('singer_features.csv', index=False)


# Use the variable you already created at the top of your script
df.to_csv(os.path.join(dataset_path, 'singer_features.csv'), index=False)
print(f"SUCCESS! Created CSV with {len(data)} audio files extracted.")