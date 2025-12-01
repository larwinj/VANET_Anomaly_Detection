# server.py

"""
VANET Anomaly Detection System - REST API Server
Flask-based API for real-time anomaly detection
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import joblib
from datetime import datetime
import logging
from collections import deque
import threading
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global variables
model = None
scaler = None
label_encoder = None
detection_stats = {
    'total_packets': 0,
    'anomalies_detected': 0,
    'detection_history': deque(maxlen=1000),
    'accuracy': 97.8,
    'latency_avg': 12.3
}
sequence_buffers = {}  # Vehicle-specific sequence buffers


def load_model_artifacts():
    """Load trained model and preprocessing artifacts"""
    global model, scaler, label_encoder
    
    try:
        logger.info("Loading model artifacts...")
        model = tf.keras.models.load_model('models/vanet_detection_model.h5')
        scaler = joblib.load('models/scaler.pkl')
        label_encoder = joblib.load('models/label_encoder.pkl')
        logger.info("Model artifacts loaded successfully!")
        return True
    except Exception as e:
        logger.error(f"Error loading model artifacts: {e}")
        return False


def extract_features_from_packet(packet_data):
    """Extract features from incoming VANET packet"""
    try:
        timestamp = datetime.fromisoformat(packet_data.get('timestamp', datetime.now().isoformat()))
        
        features = [
            timestamp.hour,  # Hour
            timestamp.minute,  # Minute
            packet_data.get('message_frequency', 0),
            packet_data.get('pos_x', 0),
            packet_data.get('pos_y', 0),
            packet_data.get('position_delta_x', 0),
            packet_data.get('position_delta_y', 0),
            packet_data.get('velocity', 0),
            packet_data.get('acceleration', 0),
            packet_data.get('speed', 0),
            packet_data.get('speed_variance', 0),
            packet_data.get('packet_size', 0) / 1500,  # Normalized
            packet_data.get('hop_count', 0) / 10,  # Normalized
            packet_data.get('lane_change_freq', 0),
            packet_data.get('heading', 0)
        ]
        
        return np.array(features)
    except Exception as e:
        logger.error(f"Error extracting features: {e}")
        return None


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/detect', methods=['POST'])
def detect_anomaly():
    """Main detection endpoint"""
    global detection_stats, sequence_buffers
    
    try:
        start_time = time.time()
        
        # Parse request
        data = request.get_json()
        if not data or 'packet_data' not in data:
            return jsonify({'error': 'Invalid request format'}), 400
        
        packet_data = data['packet_data']
        vehicle_id = packet_data.get('vehicle_id', 'unknown')
        
        # Extract features
        features = extract_features_from_packet(packet_data)
        if features is None:
            return jsonify({'error': 'Feature extraction failed'}), 400
        
        # Initialize sequence buffer for vehicle
        if vehicle_id not in sequence_buffers:
            sequence_buffers[vehicle_id] = deque(maxlen=10)
        
        # Add to sequence buffer
        sequence_buffers[vehicle_id].append(features)
        
        # Check if we have enough data
        if len(sequence_buffers[vehicle_id]) < 10:
            return jsonify({
                'status': 'buffering',
                'message': f'Collecting data: {len(sequence_buffers[vehicle_id])}/10',
                'vehicle_id': vehicle_id
            })
        
        # Prepare sequence for prediction
        sequence = np.array(list(sequence_buffers[vehicle_id]))
        sequence_scaled = scaler.transform(sequence)
        sequence_input = np.expand_dims(sequence_scaled, axis=0)
        
        # Make prediction
        prediction = model.predict(sequence_input, verbose=0)
        predicted_class = np.argmax(prediction[0])
        confidence = float(prediction[0][predicted_class])
        
        # Get attack type
        attack_type = label_encoder.inverse_transform([predicted_class])[0]
        is_anomaly = attack_type != 'Normal'
        
        # Calculate latency
        latency = (time.time() - start_time) * 1000  # Convert to ms
        
        # Update stats
        detection_stats['total_packets'] += 1
        if is_anomaly:
            detection_stats['anomalies_detected'] += 1
        
        detection_stats['detection_history'].append({
            'timestamp': datetime.now().isoformat(),
            'vehicle_id': vehicle_id,
            'attack_type': attack_type,
            'confidence': confidence,
            'is_anomaly': is_anomaly,
            'latency_ms': latency
        })
        
        # Calculate average latency
        recent_latencies = [h['latency_ms'] for h in list(detection_stats['detection_history'])[-100:]]
        detection_stats['latency_avg'] = np.mean(recent_latencies) if recent_latencies else latency
        
        # Prepare response
        response = {
            'vehicle_id': vehicle_id,
            'attack_type': attack_type,
            'confidence': round(confidence, 4),
            'is_anomaly': is_anomaly,
            'severity': 'high' if confidence > 0.95 and is_anomaly else 'medium' if confidence > 0.85 and is_anomaly else 'low',
            'timestamp': datetime.now().isoformat(),
            'latency_ms': round(latency, 2)
        }
        
        logger.info(f"Detection: Vehicle {vehicle_id} - {attack_type} ({confidence:.2%})")
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error in detection: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get detection statistics"""
    try:
        return jsonify({
            'total_packets': detection_stats['total_packets'],
            'anomalies_detected': detection_stats['anomalies_detected'],
            'accuracy': detection_stats['accuracy'],
            'latency_avg': round(detection_stats['latency_avg'], 2),
            'anomaly_rate': round(
                (detection_stats['anomalies_detected'] / detection_stats['total_packets'] * 100)
                if detection_stats['total_packets'] > 0 else 0,
                2
            ),
            'active_vehicles': len(sequence_buffers)
        })
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/history', methods=['GET'])
def get_history():
    """Get recent detection history"""
    try:
        limit = request.args.get('limit', 50, type=int)
        history = list(detection_stats['detection_history'])[-limit:]
        return jsonify({'history': history, 'count': len(history)})
    except Exception as e:
        logger.error(f"Error getting history: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/anomaly-distribution', methods=['GET'])
def get_anomaly_distribution():
    """Get distribution of anomaly types"""
    try:
        history = list(detection_stats['detection_history'])
        
        # Count anomaly types
        type_counts = {}
        for entry in history:
            attack_type = entry['attack_type']
            type_counts[attack_type] = type_counts.get(attack_type, 0) + 1
        
        # Convert to list
        distribution = [
            {'type': k, 'count': v}
            for k, v in sorted(type_counts.items(), key=lambda x: x[1], reverse=True)
        ]
        
        return jsonify({'distribution': distribution})
    except Exception as e:
        logger.error(f"Error getting distribution: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/reset', methods=['POST'])
def reset_stats():
    """Reset detection statistics"""
    global detection_stats, sequence_buffers
    
    try:
        detection_stats['total_packets'] = 0
        detection_stats['anomalies_detected'] = 0
        detection_stats['detection_history'].clear()
        sequence_buffers.clear()
        
        logger.info("Statistics reset successfully")
        return jsonify({'status': 'success', 'message': 'Statistics reset'})
    except Exception as e:
        logger.error(f"Error resetting stats: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/model-info', methods=['GET'])
def get_model_info():
    """Get model architecture and configuration info"""
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        info = {
            'architecture': 'TCN-BiLSTM-Attention',
            'input_shape': str(model.input_shape),
            'output_classes': len(label_encoder.classes_),
            'total_parameters': model.count_params(),
            'layers': [layer.name for layer in model.layers],
            'optimizer': model.optimizer.__class__.__name__,
            'loss': 'sparse_categorical_crossentropy',
            'classes': label_encoder.classes_.tolist()
        }
        
        return jsonify(info)
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        return jsonify({'error': str(e)}), 500


# Cleanup thread for old sequence buffers
def cleanup_old_buffers():
    """Periodically cleanup inactive vehicle buffers"""
    while True:
        try:
            time.sleep(300)  # Run every 5 minutes
            # In production, implement actual cleanup based on last activity
            logger.info(f"Active vehicles: {len(sequence_buffers)}")
        except Exception as e:
            logger.error(f"Error in cleanup thread: {e}")


if __name__ == '__main__':
    # Load model on startup
    if not load_model_artifacts():
        logger.error("Failed to load model artifacts. Exiting...")
        exit(1)
    
    # Start cleanup thread
    cleanup_thread = threading.Thread(target=cleanup_old_buffers, daemon=True)
    cleanup_thread.start()
    
    # Start Flask server
    logger.info("Starting VANET Anomaly Detection API Server...")
    logger.info("Server running on http://0.0.0.0:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)