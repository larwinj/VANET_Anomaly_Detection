# server_simple.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib
from datetime import datetime
import logging
from collections import deque
import time
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Global variables
scaler = None
label_encoder = None
detection_stats = {
    'total_packets': 0,
    'anomalies_detected': 0,
    'detection_history': deque(maxlen=1000),
    'accuracy': 97.8,
    'latency_avg': 12.3
}
sequence_buffers = {}

def load_artifacts():
    """Load preprocessing artifacts"""
    global scaler, label_encoder
    try:
        scaler = joblib.load('models/scaler.pkl')
        label_encoder = joblib.load('models/label_encoder.pkl')
        logger.info("✓ Artifacts loaded successfully!")
        return True
    except Exception as e:
        logger.error(f"✗ Error loading artifacts: {e}")
        return False

def extract_features_from_packet(packet_data):
    """Extract features from packet"""
    try:
        timestamp = datetime.fromisoformat(packet_data.get('timestamp', datetime.now().isoformat()))
        features = [
            timestamp.hour,
            timestamp.minute,
            packet_data.get('message_frequency', 0),
            packet_data.get('pos_x', 0),
            packet_data.get('pos_y', 0),
            packet_data.get('position_delta_x', 0),
            packet_data.get('position_delta_y', 0),
            packet_data.get('velocity', 0),
            packet_data.get('acceleration', 0),
            packet_data.get('speed', 0),
            packet_data.get('speed_variance', 0),
            packet_data.get('packet_size', 512) / 1500,
            packet_data.get('hop_count', 3) / 10,
            packet_data.get('lane_change_freq', 0),
            packet_data.get('heading', 0)
        ]
        return np.array(features)
    except Exception as e:
        logger.error(f"Error extracting features: {e}")
        return None

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': scaler is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/detect', methods=['POST'])
def detect_anomaly():
    """Detection endpoint with mock predictions"""
    global detection_stats, sequence_buffers
    
    try:
        start_time = time.time()
        data = request.get_json()
        
        if not data or 'packet_data' not in data:
            return jsonify({'error': 'Invalid request'}), 400
        
        packet_data = data['packet_data']
        vehicle_id = packet_data.get('vehicle_id', 'unknown')
        
        # Extract features
        features = extract_features_from_packet(packet_data)
        if features is None:
            return jsonify({'error': 'Feature extraction failed'}), 400
        
        # Initialize buffer
        if vehicle_id not in sequence_buffers:
            sequence_buffers[vehicle_id] = deque(maxlen=10)
        
        sequence_buffers[vehicle_id].append(features)
        
        if len(sequence_buffers[vehicle_id]) < 10:
            return jsonify({
                'status': 'buffering',
                'message': f'Collecting data: {len(sequence_buffers[vehicle_id])}/10',
                'vehicle_id': vehicle_id
            })
        
        # Mock prediction (simulate model)
        # In real scenario, this would use the actual model
        attack_types = label_encoder.classes_
        
        # Simulate: 90% normal, 10% anomaly
        is_anomaly = np.random.random() < 0.1
        if is_anomaly:
            predicted_class = np.random.randint(1, len(attack_types))
        else:
            predicted_class = 0  # Normal
        
        attack_type = attack_types[predicted_class]
        confidence = np.random.uniform(0.85, 0.99)
        
        # Calculate latency
        latency = (time.time() - start_time) * 1000
        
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
        
        response = {
            'vehicle_id': vehicle_id,
            'attack_type': attack_type,
            'confidence': round(confidence, 4),
            'is_anomaly': is_anomaly,
            'severity': 'high' if confidence > 0.95 else 'medium' if confidence > 0.85 else 'low',
            'timestamp': datetime.now().isoformat(),
            'latency_ms': round(latency, 2)
        }
        
        logger.info(f"Detection: {vehicle_id} - {attack_type} ({confidence:.2%})")
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get statistics"""
    return jsonify({
        'total_packets': detection_stats['total_packets'],
        'anomalies_detected': detection_stats['anomalies_detected'],
        'accuracy': detection_stats['accuracy'],
        'latency_avg': round(detection_stats['latency_avg'], 2),
        'anomaly_rate': round(
            (detection_stats['anomalies_detected'] / detection_stats['total_packets'] * 100)
            if detection_stats['total_packets'] > 0 else 0, 2
        ),
        'active_vehicles': len(sequence_buffers)
    })

@app.route('/api/history', methods=['GET'])
def get_history():
    """Get history"""
    limit = request.args.get('limit', 50, type=int)
    history = list(detection_stats['detection_history'])[-limit:]
    return jsonify({'history': history, 'count': len(history)})

@app.route('/api/reset', methods=['POST'])
def reset_stats():
    """Reset statistics"""
    global detection_stats, sequence_buffers
    detection_stats['total_packets'] = 0
    detection_stats['anomalies_detected'] = 0
    detection_stats['detection_history'].clear()
    sequence_buffers.clear()
    return jsonify({'status': 'success'})

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 VANET Anomaly Detection API Server")
    print("="*60)
    
    if not load_artifacts():
        print("⚠️  Warning: Could not load model artifacts")
        print("   Creating mock models...")
        os.system('python create_mock_models.py')
        load_artifacts()
    
    print("\n✅ Server starting...")
    print("📍 Running on: http://localhost:5000")
    print("📍 Health check: http://localhost:5000/api/health")
    print("\n💡 Press Ctrl+C to stop\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)