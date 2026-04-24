
def who_is_singing(new_vocal_path):
    # 1. Get features from new song
    y, sr = librosa.load(new_vocal_path, duration=30)
    features = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    
    # 2. Load AI and the Name Mapper
    model = joblib.load('singer_ai.pkl')
    le = joblib.load('label_encoder.pkl')
    
    # 3. Predict
    prediction_num = model.predict([features])
    artist_name = le.inverse_transform(prediction_num)
    
    return artist_name[0]

# result = who_is_singing('new_avicii_vocal.wav')
# print(f"This sounds like: {result}")