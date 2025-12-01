# create_mock_models.py
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Create models directory
os.makedirs('models', exist_ok=True)

# Create mock scaler
scaler = StandardScaler()
# Fit with dummy data (15 features)
dummy_features = np.random.rand(100, 15)
scaler.fit(dummy_features)
joblib.dump(scaler, 'models/scaler.pkl')
print("✓ Created scaler.pkl")

# Create mock label encoder
label_encoder = LabelEncoder()
attack_types = [
    'Normal', 'DoS Attack', 'Sybil Attack', 'Replay Attack',
    'Message Tampering', 'Abnormal Driving', 'Black Hole Attack',
    'Gray Hole Attack', 'Wormhole Attack', 'Spoofing Attack'
]
label_encoder.fit(attack_types)
joblib.dump(label_encoder, 'models/label_encoder.pkl')
print("✓ Created label_encoder.pkl")

print("\n✅ Mock models created successfully!")
print("Note: These are placeholder models. Train real models using detection.py later.")