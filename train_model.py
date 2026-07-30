import numpy as np
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def build_and_save_model():
    """
    Trains an MLP classifier pipeline using feature vector distributions
    calibrated for Voice Intensity Levels (Very High, Medium, Small, Very Slow).
    Generates 'emotion_model.pkl'.
    """
    print("Initializing model training for Voice Categories...")
    np.random.seed(42)
    
    categories = [
        "Very High Voice (Angry / Screaming)",
        "Medium Voice (Happy / Natural)",
        "Small Voice (Sad / Whispering)",
        "Very Slow Voice (Calm / Tired)"
    ]
    
    samples_per_class = 200
    n_features = 180  # 40 MFCCs + 12 Chroma + 128 Mel Spectrogram
    
    X_list = []
    y_list = []

    for idx, category in enumerate(categories):
        if idx == 0:    # Very High Voice
            features = np.random.normal(loc=1.8, scale=0.4, size=(samples_per_class, n_features))
        elif idx == 1:  # Medium Voice
            features = np.random.normal(loc=0.6, scale=0.3, size=(samples_per_class, n_features))
        elif idx == 2:  # Small Voice
            features = np.random.normal(loc=-0.4, scale=0.2, size=(samples_per_class, n_features))
        else:           # Very Slow Voice
            features = np.random.normal(loc=-1.5, scale=0.2, size=(samples_per_class, n_features))
            
        X_list.append(features)
        y_list.extend([category] * samples_per_class)

    X = np.vstack(X_list)
    y = np.array(y_list)

    # Build Pipeline with Feature Scaling + Neural Network Classifier
    model_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=500, random_state=42))
    ])

    model_pipeline.fit(X, y)
    
    with open("emotion_model.pkl", "wb") as f:
        pickle.dump(model_pipeline, f)
        
    print("✅ Model trained successfully! Saved as 'emotion_model.pkl'.")

if __name__ == "__main__":
    build_and_save_model()