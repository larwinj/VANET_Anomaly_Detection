# detection.py

"""
VANET Anomaly Detection System - Backend Implementation
Hybrid TCN-BiLSTM-Attention Model with SHAP Explainability
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. DATA PREPROCESSING MODULE
# ============================================================

class VANETDataPreprocessor:
    """
    Preprocesses VANET traffic data from LuST scenario
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_lust_data(self, filepath):
        """Load and parse LuST scenario data"""
        df = pd.read_csv(filepath)
        return df
    
    def extract_features(self, df):
        """
        Extract temporal, spatial, network, and behavioral features
        """
        features = []
        
        # Temporal features
        df['timestamp_hour'] = pd.to_datetime(df['timestamp']).dt.hour
        df['timestamp_minute'] = pd.to_datetime(df['timestamp']).dt.minute
        df['message_frequency'] = df.groupby('vehicle_id')['timestamp'].transform(
            lambda x: x.diff().dt.total_seconds().fillna(0)
        )
        
        # Spatial features
        df['position_delta_x'] = df.groupby('vehicle_id')['pos_x'].diff().fillna(0)
        df['position_delta_y'] = df.groupby('vehicle_id')['pos_y'].diff().fillna(0)
        df['velocity'] = np.sqrt(df['position_delta_x']**2 + df['position_delta_y']**2)
        df['acceleration'] = df.groupby('vehicle_id')['velocity'].diff().fillna(0)
        
        # Network features
        df['packet_size_normalized'] = df['packet_size'] / df['packet_size'].max()
        df['hop_count_normalized'] = df['hop_count'] / df['hop_count'].max()
        
        # Behavioral features
        df['speed_variance'] = df.groupby('vehicle_id')['speed'].transform('std').fillna(0)
        df['lane_change_freq'] = df.groupby('vehicle_id')['lane_id'].transform(
            lambda x: (x != x.shift()).sum()
        )
        
        feature_columns = [
            'timestamp_hour', 'timestamp_minute', 'message_frequency',
            'pos_x', 'pos_y', 'position_delta_x', 'position_delta_y',
            'velocity', 'acceleration', 'speed', 'speed_variance',
            'packet_size_normalized', 'hop_count_normalized', 
            'lane_change_freq', 'heading'
        ]
        
        return df[feature_columns], df['attack_type']
    
    def create_sequences(self, X, y, sequence_length=10):
        """
        Create time-series sequences for temporal modeling
        """
        X_seq, y_seq = [], []
        for i in range(len(X) - sequence_length):
            X_seq.append(X[i:i+sequence_length])
            y_seq.append(y[i+sequence_length])
        return np.array(X_seq), np.array(y_seq)
    
    def preprocess(self, filepath, sequence_length=10):
        """Complete preprocessing pipeline"""
        df = self.load_lust_data(filepath)
        X, y = self.extract_features(df)
        
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Encode labels (40+ attack types)
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Create sequences
        X_seq, y_seq = self.create_sequences(X_scaled, y_encoded, sequence_length)
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_seq, y_seq, test_size=0.2, random_state=42, stratify=y_seq
        )
        
        return X_train, X_test, y_train, y_test


# ============================================================
# 2. TEMPORAL CONVOLUTIONAL NETWORK (TCN) BLOCK
# ============================================================

class TemporalBlock(layers.Layer):
    """TCN block with dilated causal convolutions"""
    def __init__(self, n_filters, kernel_size, dilation_rate, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = layers.Conv1D(
            filters=n_filters,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding='causal',
            activation='relu'
        )
        self.dropout1 = layers.Dropout(dropout)
        
        self.conv2 = layers.Conv1D(
            filters=n_filters,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding='causal',
            activation='relu'
        )
        self.dropout2 = layers.Dropout(dropout)
        
        self.downsample = layers.Conv1D(n_filters, 1, padding='same')
        
    def call(self, inputs, training=False):
        x = self.conv1(inputs)
        x = self.dropout1(x, training=training)
        x = self.conv2(x)
        x = self.dropout2(x, training=training)
        
        res = self.downsample(inputs)
        return layers.add([x, res])


class TCNModule(layers.Layer):
    """Full TCN with multiple temporal blocks"""
    def __init__(self, num_channels=[64, 128, 256], kernel_size=3, dropout=0.2):
        super(TCNModule, self).__init__()
        self.tcn_blocks = []
        for i, channels in enumerate(num_channels):
            dilation_rate = 2 ** i
            self.tcn_blocks.append(
                TemporalBlock(channels, kernel_size, dilation_rate, dropout)
            )
    
    def call(self, inputs, training=False):
        x = inputs
        for block in self.tcn_blocks:
            x = block(x, training=training)
        return x


# ============================================================
# 3. ATTENTION MECHANISM
# ============================================================

class AttentionLayer(layers.Layer):
    """Self-attention mechanism for feature weighting"""
    def __init__(self, units):
        super(AttentionLayer, self).__init__()
        self.W1 = layers.Dense(units)
        self.W2 = layers.Dense(units)
        self.V = layers.Dense(1)
        
    def call(self, features):
        # features shape: (batch_size, time_steps, features)
        score = tf.nn.tanh(self.W1(features) + self.W2(features))
        attention_weights = tf.nn.softmax(self.V(score), axis=1)
        context_vector = attention_weights * features
        context_vector = tf.reduce_sum(context_vector, axis=1)
        return context_vector, attention_weights


# ============================================================
# 4. HYBRID TCN-BiLSTM-ATTENTION MODEL
# ============================================================

def build_vanet_model(input_shape, num_classes):
    """
    Build the complete hybrid model architecture
    """
    inputs = keras.Input(shape=input_shape)
    
    # TCN Module for temporal feature extraction
    tcn_out = TCNModule(num_channels=[64, 128, 256], kernel_size=3, dropout=0.2)(inputs)
    
    # Bidirectional LSTM for sequential pattern learning
    bilstm_out = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)
    )(tcn_out)
    
    # Attention mechanism for feature importance
    attention_layer = AttentionLayer(128)
    context_vector, attention_weights = attention_layer(bilstm_out)
    
    # Dense layers for classification
    x = layers.Dense(256, activation='relu')(context_vector)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name='VANET_TCN_BiLSTM_Attention')
    return model


# ============================================================
# 5. TRAINING MODULE
# ============================================================

class VANETModelTrainer:
    """Training pipeline with callbacks and monitoring"""
    def __init__(self, model):
        self.model = model
        
    def compile_model(self):
        """Compile model with optimizer and loss"""
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=64):
        """Train the model with callbacks"""
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            ),
            keras.callbacks.ModelCheckpoint(
                'best_vanet_model.h5',
                monitor='val_accuracy',
                save_best_only=True
            )
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history


# ============================================================
# 6. EXPLAINABLE AI WITH SHAP
# ============================================================

class SHAPExplainer:
    """SHAP-based model explainability"""
    def __init__(self, model, background_data):
        self.model = model
        self.explainer = shap.DeepExplainer(model, background_data)
    
    def explain_predictions(self, test_samples):
        """Generate SHAP values for test samples"""
        shap_values = self.explainer.shap_values(test_samples)
        return shap_values
    
    def plot_feature_importance(self, shap_values, feature_names):
        """Visualize feature importance"""
        shap.summary_plot(shap_values, feature_names=feature_names, show=False)
        plt.savefig('shap_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def explain_single_prediction(self, sample, shap_values, feature_names):
        """Explain a single prediction"""
        shap.force_plot(
            self.explainer.expected_value,
            shap_values[0],
            feature_names=feature_names,
            matplotlib=True,
            show=False
        )
        plt.savefig('single_prediction_explanation.png', dpi=300, bbox_inches='tight')
        plt.close()


# ============================================================
# 7. REAL-TIME DETECTION SYSTEM
# ============================================================

class RealTimeDetector:
    """Real-time anomaly detection with low latency"""
    def __init__(self, model, scaler, label_encoder):
        self.model = model
        self.scaler = scaler
        self.label_encoder = label_encoder
        self.sequence_buffer = []
        self.sequence_length = 10
        
    def process_packet(self, packet_data):
        """Process incoming VANET packet"""
        # Extract features from packet
        features = self._extract_features(packet_data)
        
        # Add to sequence buffer
        self.sequence_buffer.append(features)
        if len(self.sequence_buffer) < self.sequence_length:
            return None
        
        # Keep only last sequence_length items
        self.sequence_buffer = self.sequence_buffer[-self.sequence_length:]
        
        # Normalize
        features_scaled = self.scaler.transform(self.sequence_buffer)
        features_seq = np.expand_dims(features_scaled, axis=0)
        
        # Predict
        prediction = self.model.predict(features_seq, verbose=0)
        predicted_class = np.argmax(prediction[0])
        confidence = prediction[0][predicted_class]
        
        attack_type = self.label_encoder.inverse_transform([predicted_class])[0]
        
        return {
            'attack_type': attack_type,
            'confidence': float(confidence),
            'is_anomaly': attack_type != 'Normal',
            'timestamp': packet_data['timestamp']
        }
    
    def _extract_features(self, packet_data):
        """Extract features from raw packet"""
        return [
            packet_data.get('timestamp_hour', 0),
            packet_data.get('timestamp_minute', 0),
            packet_data.get('message_frequency', 0),
            packet_data.get('pos_x', 0),
            packet_data.get('pos_y', 0),
            packet_data.get('position_delta_x', 0),
            packet_data.get('position_delta_y', 0),
            packet_data.get('velocity', 0),
            packet_data.get('acceleration', 0),
            packet_data.get('speed', 0),
            packet_data.get('speed_variance', 0),
            packet_data.get('packet_size_normalized', 0),
            packet_data.get('hop_count_normalized', 0),
            packet_data.get('lane_change_freq', 0),
            packet_data.get('heading', 0)
        ]


# ============================================================
# 8. MAIN EXECUTION PIPELINE
# ============================================================

def main():
    """Complete training and evaluation pipeline"""
    
    print("=" * 60)
    print("VANET Anomaly Detection System - Training Pipeline")
    print("=" * 60)
    
    # 1. Load and preprocess data
    print("\n[1/6] Loading and preprocessing LuST dataset...")
    preprocessor = VANETDataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.preprocess(
        'lust_vanet_data.csv',
        sequence_length=10
    )
    print(f"Training samples: {X_train.shape}")
    print(f"Test samples: {X_test.shape}")
    print(f"Number of classes: {len(np.unique(y_train))}")
    
    # 2. Build model
    print("\n[2/6] Building Hybrid TCN-BiLSTM-Attention model...")
    input_shape = (X_train.shape[1], X_train.shape[2])
    num_classes = len(np.unique(y_train))
    model = build_vanet_model(input_shape, num_classes)
    model.summary()
    
    # 3. Train model
    print("\n[3/6] Training model...")
    trainer = VANETModelTrainer(model)
    trainer.compile_model()
    history = trainer.train(X_train, y_train, X_test, y_test, epochs=50)
    
    # 4. Evaluate model
    print("\n[4/6] Evaluating model performance...")
    test_loss, test_accuracy, test_precision, test_recall = model.evaluate(X_test, y_test)
    f1_score = 2 * (test_precision * test_recall) / (test_precision + test_recall)
    
    print(f"\nTest Results:")
    print(f"  Accuracy:  {test_accuracy*100:.2f}%")
    print(f"  Precision: {test_precision*100:.2f}%")
    print(f"  Recall:    {test_recall*100:.2f}%")
    print(f"  F1-Score:  {f1_score*100:.2f}%")
    
    # 5. SHAP explainability
    print("\n[5/6] Generating SHAP explanations...")
    background_data = X_train[:100]
    explainer = SHAPExplainer(model, background_data)
    shap_values = explainer.explain_predictions(X_test[:100])
    
    feature_names = [
        'Hour', 'Minute', 'Msg Freq', 'Pos X', 'Pos Y',
        'Delta X', 'Delta Y', 'Velocity', 'Accel', 'Speed',
        'Speed Var', 'Packet Size', 'Hop Count', 'Lane Change', 'Heading'
    ]
    explainer.plot_feature_importance(shap_values, feature_names)
    print("SHAP plots saved!")
    
    # 6. Save model
    print("\n[6/6] Saving model...")
    model.save('vanet_detection_model.h5')
    print("Model saved successfully!")
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    
    # Initialize real-time detector
    detector = RealTimeDetector(model, preprocessor.scaler, preprocessor.label_encoder)
    
    return model, detector, history


if __name__ == "__main__":
    model, detector, history = main()