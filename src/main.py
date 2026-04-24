


# terminal
# spleeter separate -p spleeter:2stems joji_song.mp3





import os
import librosa
import numpy as np
import pandas as pd

def extract_features_from_folders(main_path):
    data = []
    artists = os.listdir(main_path) # ['joji', 'chainsmokers', 'avicii']

    for artist in artists:
        artist_folder = os.path.join(main_path, artist)
        print(f"Processing: {artist}")
        
        for song_file in os.listdir(artist_folder):
            if song_file.endswith('.wav'):
                file_path = os.path.join(artist_folder, song_file)
                
                # Extract the voiceprint (MFCCs)
                y, sr = librosa.load(file_path, duration=30)
                mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
                
                # Add features + the artist name to our list
                feature_row = list(mfccs) + [artist]
                data.append(feature_row)

    # Create a CSV for training
    columns = [f'mfcc_{i}' for i in range(40)] + ['artist_name']
    df = pd.DataFrame(data, columns=columns)
    df.to_csv('multi_singer_data.csv', index=False)
    print("Dataset Created!")

# Run it:
# extract_features_from_folders('dataset/')




















'''



import librosa
import numpy as np
import os

def get_voiceprint(audio_path):
    # Load the vocal-only file
    y, sr = librosa.load(audio_path, duration=30) 
    
    # Extract MFCCs (The "Voiceprint")
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    
    # Calculate the average of these features over time
    mfccs_processed = np.mean(mfccs.T, axis=0)
    return mfccs_processed


# features = get_voiceprint('output/joji_song/vocals.wav')


'''