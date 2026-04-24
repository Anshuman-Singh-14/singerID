import os
import librosa
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ==========================================
# 1. FEATURE EXTRACTION (The "Voice Print")
# ==========================================
def extract_audio_features(file_path):
    """Extracts a consistent set of features from any audio file."""
    try:
        # Load 30 seconds of audio
        y, sr = librosa.load(file_path, mono=True, duration=30)
        
        # Extract 20 MFCCs (The 'shape' of the voice)
        mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20), axis=1)
        
        # Spectral features (The 'texture' of the voice)
        centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
        chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr))
        rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        flatness = np.mean(librosa.feature.spectral_flatness(y=y))

        # Combine everything into one list
        return list(mfccs) + [centroid, zcr, chroma, rolloff, flatness]
    except Exception as e:
        return None

# ==========================================
# 2. DATA MINING (Create/Update CSV)
# ==========================================
def create_csv_from_folders(dataset_path, output_csv):
    print(f"Mining audio from: {dataset_path}...")
    data = []
    # Create column names
    columns = [f'mfcc_{i}' for i in range(1, 21)] + \
              ['spectral_centroid', 'zcr', 'chroma_mean', 'rolloff', 'flatness', 'label']

    singer_folders = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]

    for singer in singer_folders:
        singer_dir = os.path.join(dataset_path, singer)
        print(f" -> Processing singer: {singer}")
        
        for root, dirs, files in os.walk(singer_dir):
            for file in files:
                if file.lower().endswith(('.mp3', '.wav')):
                    file_path = os.path.join(root, file)
                    features = extract_audio_features(file_path)
                    if features:
                        features.append(singer)
                        data.append(features)

    df = pd.DataFrame(data, columns=columns)
    df.to_csv(output_csv, index=False)
    print(f"SUCCESS! Created CSV with {len(data)} samples.")

# ==========================================
# 3. TRAINING & PREDICTION
# ==========================================
def run_prediction(csv_path, test_file):
    if not os.path.exists(csv_path):
        print("Error: CSV file not found. Run 'MINE' mode first.")
        return

    # Load Data
    df = pd.read_csv(csv_path)
    X = df.drop('label', axis=1)
    y = df['label']
    feature_names = X.columns.tolist()

    # Prep AI
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    model = RandomForestClassifier(n_estimators=250, random_state=42)
    model.fit(X_scaled, y_encoded)

    # Process Test Sample
    print(f"\nAnalyzing: {test_file}")
    new_features = extract_audio_features(test_file)
    
    if new_features:
        # Scale and Predict
        new_features_df = pd.DataFrame([new_features], columns=feature_names)
        new_features_scaled = scaler.transform(new_features_df)
        
        prediction = model.predict(new_features_scaled)
        probs = model.predict_proba(new_features_scaled)
        
        singer_name = encoder.inverse_transform(prediction)[0]
        confidence = np.max(probs) * 100
        
        print("-" * 30)
        print(f"RESULT: {singer_name}")
        print(f"CONFIDENCE: {confidence:.2f}%")
        print("-" * 30)
    else:
        print("Failed to process test audio.")

# ==========================================
# 4. CONFIGURATION (Change these paths!)
# ==========================================
DATASET_DIR = r"C:\Users\ahri\Documents\ml\mlaudio"
CSV_FILE = r"C:\Users\ahri\Documents\GitHub\singerID\singer_features.csv"
TEST_AUDIO = r"C:\Users\ahri\Documents\ml\mlaudio\v2.mp3"

# --- CHOOSE WHAT TO DO ---
# Set this to "MINE" if you added new singers or files.
# Set this to "TEST" if you just want to identify a voice.
MODE = "TEST" 

if __name__ == "__main__":
    if MODE == "MINE":
        create_csv_from_folders(DATASET_DIR, CSV_FILE)
    else:
        run_prediction(CSV_FILE, TEST_AUDIO)