




from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib

def train_multi_model(csv_path):
    df = pd.read_csv(csv_path)
    X = df.drop(columns=['artist_name'])
    y = df['artist_name']

    # Turn names into numbers
    le = LabelEncoder()
    y_encoded = le.fit_transform(y) 

    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2)

    model = RandomForestClassifier(n_estimators=200)
    model.fit(X_train, y_train)

    # CRITICAL: Save both the model AND the label encoder
    joblib.dump(model, 'singer_ai.pkl')
    joblib.dump(le, 'label_encoder.pkl')
    
    print(f"Model trained to recognize: {list(le.classes_)}")

# train_multi_model('multi_singer_data.csv')


















'''



import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. PREPARE YOUR DATA
# Create a CSV where you have features extracted from 10-20 Joji songs
# and 10-20 songs by other artists.
# Let's assume you have a file called 'singer_data.csv'

def train_model(csv_file):
    df = pd.read_csv(csv_file)
    X = df.drop(columns=['label']) # The numbers
    y = df['label']                # The names (e.g., 'Joji', 'Other')
    
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)
    
    # Save the model so you don't have to train it every time
    joblib.dump(model, 'singer_recognizer.pkl')
    print("Model Trained and Saved!")

# 2. THE "TELL ME WHO SANG THIS" FUNCTION
def identify_singer(new_audio_path):
    # Step A: Extract features from the new song
    features = get_voiceprint(new_audio_path)
    
    # Step B: Load the trained AI
    model = joblib.load('singer_recognizer.pkl')
    
    # Step C: Predict
    prediction = model.predict([features])
    return prediction[0]

# --- EXECUTION ---
# identify_singer('path_to_isolated_vocals_from_new_song.wav')






'''