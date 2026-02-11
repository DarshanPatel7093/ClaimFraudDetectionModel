# ============================================
# MEDICAL BILL FRAUD DETECTION - FLASK BACKEND API
# Part 4: REST API for frontend integration
# Python 3.12 Compatible (TensorFlow Version)
# ============================================

from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
import pickle
from datetime import datetime
import json
import traceback

# Import custom modules
# Make sure part3_ocr_extraction.py is in the same directory
from part3_ocr_extraction import BillProcessor

app = Flask(__name__)

# CORS configuration - allows React frontend to communicate
CORS(app, resources={
    r"/api/*": {
        "origins": ["http://localhost:3000", "http://localhost:3001"],
        "methods": ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization"]
    }
})

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'png', 'jpg', 'jpeg', 'tiff', 'bmp'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Create upload folder if not exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ============================================
# MODEL LOADING
# ============================================

class FraudDetectionAPI:
    """API Handler for fraud detection"""
    
    def __init__(self, tesseract_path=None):
        """
        Initialize API
        
        Args:
            tesseract_path: Path to tesseract (Windows only)
        """
        self.fraud_model = None
        self.eligibility_model = None
        self.scaler = None
        self.encoders = {}
        self.item_price_map = {}
        self.bill_processor = BillProcessor(tesseract_path)
        self.models_loaded = False
        
        # Try to load models
        try:
            self.load_models()
        except Exception as e:
            print(f"⚠️ Models not loaded: {e}")
            print("API will run in extraction-only mode.")
    
    def load_models(self):
        """Load trained models and artifacts"""
        
        print("📦 Loading models...")
        
        # Check if model files exist
        required_files = ['fraud_model.h5', 'eligibility_model.h5', 'model_artifacts.pkl']
        missing_files = [f for f in required_files if not os.path.exists(f)]
        
        if missing_files:
            raise FileNotFoundError(
                f"Missing model files: {missing_files}. "
                "Please train models first using part2_model_training.py"
            )
        
        try:
            # Load model artifacts
            with open('model_artifacts.pkl', 'rb') as f:
                artifacts = pickle.load(f)
                self.scaler = artifacts['scaler']
                # Depending on how part2 saved them, they might be discrete keys or in a dict
                # Based on part2 code inspection:
                self.encoders = {
                    'diagnosis': artifacts['diagnosis_encoder'],
                    'gender': artifacts['gender_encoder'],
                    'severity': artifacts['severity_encoder']
                }
                self.item_price_map = artifacts['item_price_map']
            
            # Load Keras models
            self.fraud_model = keras.models.load_model('fraud_model.h5')
            self.eligibility_model = keras.models.load_model('eligibility_model.h5')
            
            self.models_loaded = True
            print("✅ Models loaded successfully!")
            print(f"   Items in database: {len(self.item_price_map)}")
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            traceback.print_exc()
            raise
    
    def prepare_features(self, bill_data):
        """Prepare features from bill data for model prediction"""
        
        try:
            # Encode categorical variables
            # Handle unknown categories gracefully
            diagnosis = bill_data['diagnosis']
             # Check if encoder has classes_ attribute (LabelEncoder)
            if hasattr(self.encoders['diagnosis'], 'classes_'):
                if diagnosis not in self.encoders['diagnosis'].classes_:
                    # Use most common diagnosis as fallback (usually first one)
                    diagnosis = self.encoders['diagnosis'].classes_[0]
                diagnosis_encoded = self.encoders['diagnosis'].transform([diagnosis])[0]
            else:
                 diagnosis_encoded = 0 # Fallback

            gender = bill_data['gender']
            if hasattr(self.encoders['gender'], 'classes_'):
                if gender not in self.encoders['gender'].classes_:
                    gender = 'Male' # Fallback
                gender_encoded = self.encoders['gender'].transform([gender])[0]
            else:
                gender_encoded = 0

            severity = bill_data['severity']
            if hasattr(self.encoders['severity'], 'classes_'):
                if severity not in self.encoders['severity'].classes_:
                    severity = 'low'
                severity_encoded = self.encoders['severity'].transform([severity])[0]
            else:
                severity_encoded = 0
            
            # Numerical features
            age_normalized = bill_data['age'] / 100
            amount_log = np.log1p(bill_data['total_amount'])
            amount_per_day = bill_data['total_amount'] / (bill_data['duration_days'] + 1)
            
            # Cost ratios
            total = bill_data['total_amount'] + 1
            medicine_ratio = bill_data['medicines_cost'] / total
            test_ratio = bill_data['tests_cost'] / total
            procedure_ratio = bill_data['procedures_cost'] / total
            consultation_ratio = bill_data.get('consultation_charges', 0) / total
            room_ratio = bill_data.get('room_charges', 0) / total
            other_ratio = bill_data.get('other_charges', 0) / total
            
            # Count features
            num_medicines = len(bill_data['medicines'].split(', ')) if bill_data['medicines'] else 0
            num_tests = len(bill_data['tests'].split(', ')) if bill_data['tests'] else 0
            num_procedures = len(bill_data['procedures'].split(', ')) if bill_data['procedures'] else 0
            
            # Additional features
            amount_mean = 25000
            amount_std = 35000
            amount_zscore = (bill_data['total_amount'] - amount_mean) / amount_std
            is_high_amount = 1 if bill_data['total_amount'] > 50000 else 0
            is_long_stay = 1 if bill_data['duration_days'] > 7 else 0
            duration_squared = bill_data['duration_days'] ** 2
            age_amount_interaction = age_normalized * amount_log
            severity_amount_interaction = severity_encoded * amount_log
            
            # Create feature array (must match training features exactly)
            # Order from part2: 
            # diagnosis_encoded, gender_encoded, severity_encoded,
            # age_normalized, duration_days, amount_log, amount_per_day,
            # medicines_cost, tests_cost, procedures_cost, 
            # consultation_charges, room_charges, other_charges,
            # medicine_ratio, test_ratio, procedure_ratio, 
            # consultation_ratio, room_ratio, other_ratio,
            # num_medicines, num_tests, num_procedures,
            # amount_zscore, is_high_amount, is_long_stay,
            # duration_squared, age_amount_interaction, severity_amount_interaction
            
            features = np.array([[
                diagnosis_encoded, gender_encoded, severity_encoded,
                age_normalized, bill_data['duration_days'], amount_log, amount_per_day,
                bill_data['medicines_cost'], bill_data['tests_cost'], bill_data['procedures_cost'],
                bill_data.get('consultation_charges', 0), bill_data.get('room_charges', 0), bill_data.get('other_charges', 0),
                medicine_ratio, test_ratio, procedure_ratio,
                consultation_ratio, room_ratio, other_ratio,
                num_medicines, num_tests, num_procedures,
                amount_zscore, is_high_amount, is_long_stay,
                duration_squared, age_amount_interaction, severity_amount_interaction
            ]], dtype=np.float32)
            
            # Scale features
            features_scaled = self.scaler.transform(features)
            
            return features_scaled
        
        except Exception as e:
            print(f"❌ Error preparing features: {e}")
            traceback.print_exc()
            raise
    
    def validate_price_ranges(self, bill_data):
        """Validate individual item prices against database"""
        
        violations = []
        
        try:
            # Check medicines
            if bill_data['medicines']:
                medicines = [m.strip() for m in bill_data['medicines'].split(',')]
                avg_medicine_cost = bill_data['medicines_cost'] / len(medicines) if medicines else 0
                
                for medicine in medicines:
                    if medicine in self.item_price_map:
                        price_range = self.item_price_map[medicine]
                        if avg_medicine_cost > price_range['max'] * 1.5:
                            violations.append({
                                'item': medicine,
                                'category': 'medicine',
                                'expected_max': price_range['max'],
                                'actual': avg_medicine_cost,
                                'reason': f'Price exceeds maximum by {((avg_medicine_cost/price_range["max"] - 1)*100):.1f}%'
                            })
            
            # Check tests
            if bill_data['tests']:
                tests = [t.strip() for t in bill_data['tests'].split(',')]
                avg_test_cost = bill_data['tests_cost'] / len(tests) if tests else 0
                
                for test in tests:
                    if test in self.item_price_map:
                        price_range = self.item_price_map[test]
                        if avg_test_cost > price_range['max'] * 1.5:
                            violations.append({
                                'item': test,
                                'category': 'test',
                                'expected_max': price_range['max'],
                                'actual': avg_test_cost,
                                'reason': f'Price exceeds maximum by {((avg_test_cost/price_range["max"] - 1)*100):.1f}%'
                            })
        
        except Exception as e:
            print(f"⚠️ Error in price validation: {e}")
        
        return violations
    
    def generate_fraud_reason(self, bill_data):
        """
        Generate a human-readable reason for why the model flagged the bill as fraud.
        This uses heuristics based on the features the model was trained on.
        """
        reasons = []
        
        try:
            # 1. High Amount Checks
            amount = float(bill_data.get('total_amount', 0))
            if amount > 50000:
                reasons.append(f"Total amount (₹{amount:,.0f}) is unusually high")
            
            # Z-score check (using approximate mean/std from training if scaler not available or just raw check)
            # Mean ~25000, Std ~35000
            if (amount - 25000) / 35000 > 2:
                reasons.append("Amount significantly deviates from historical average")

            # 2. Duration Mismatch
            duration = int(bill_data.get('duration_days', 0))
            amount_per_day = amount / (duration + 1)
            if amount_per_day > 20000:
                 reasons.append(f"Daily cost (₹{amount_per_day:,.0f}/day) is excessive")
            
            if duration > 14:
                reasons.append(f"Hospital stay duration ({duration} days) is unusually long")

            # 3. Medical Consistency
            diagnosis = bill_data.get('diagnosis', '').lower()
            severity = bill_data.get('severity', '').lower()
            
            if severity == 'low' and amount > 10000:
                reasons.append(f"High cost for '{diagnosis}' which is classified as low severity")
            
            if severity == 'medium' and amount > 50000:
                reasons.append(f"Cost is high for medium severity '{diagnosis}'")

            # 4. Cost Breakdown Structure
            medicines_cost = float(bill_data.get('medicines_cost', 0))
            tests_cost = float(bill_data.get('tests_cost', 0))
            procedures_cost = float(bill_data.get('procedures_cost', 0))
            consultation_charges = float(bill_data.get('consultation_charges', 0))
            room_charges = float(bill_data.get('room_charges', 0))
            other_charges = float(bill_data.get('other_charges', 0))
            
            total_components = medicines_cost + tests_cost + procedures_cost + consultation_charges + room_charges + other_charges
            
            # Check if components sum up roughly to total (allow 10% variance)
            if abs(total_components - amount) / (amount + 1) > 0.1:
                reasons.append("Sum of individual costs does not match total amount")
            
            if medicines_cost / (amount + 1) > 0.6:
                 reasons.append("Medicines account for >60% of total bill")
            
            if tests_cost / (amount + 1) > 0.6:
                 reasons.append("Lab tests account for >60% of total bill")
                 
            # 5. Age related
            age = int(bill_data.get('age', 0))
            if age > 90 and amount > 30000:
                 reasons.append(f"Unusual high claim for patient age {age}")
            
        except Exception as e:
            print(f"Error generating fraud reason: {e}")
            
        if not reasons:
            return "Anomalous pattern detected by AI model across multiple factors (amount, duration, medical details)."
        
        return "; ".join(reasons)

    def predict(self, bill_data):
        """Make fraud and eligibility predictions"""
        
        if not self.models_loaded:
            return {
                'status': 'PENDING',
                'reason': 'Models not loaded. Data extracted successfully but prediction unavailable.',
                'fraud_detection': None,
                'eligibility': None,
                'price_violations': [],
                'bill_amount': float(bill_data['total_amount'])
            }
        
        try:
            # Prepare features
            features = self.prepare_features(bill_data)
            
            # Predict fraud (TensorFlow/Keras)
            fraud_prob = self.fraud_model.predict(features, verbose=0)[0][0]
            is_fraud = fraud_prob > 0.5
            
            # Predict eligibility (TensorFlow/Keras)
            eligibility_prob = self.eligibility_model.predict(features, verbose=0)[0][0]
            is_eligible = eligibility_prob > 0.5
            
            # Validate price ranges
            price_violations = self.validate_price_ranges(bill_data)
            
            # Determine final status
            MAX_CLAIM_LIMIT = 100000
            
            reason = ""
            if is_fraud:
                status = 'REJECTED'
                reason = self.generate_fraud_reason(bill_data)
            elif price_violations:
                status = 'REJECTED'
                reason = f'{len(price_violations)} item(s) have price violations'
            elif bill_data['total_amount'] > MAX_CLAIM_LIMIT:
                status = 'REJECTED'
                reason = f'Amount ₹{bill_data["total_amount"]:,.2f} exceeds claim limit of ₹{MAX_CLAIM_LIMIT:,.2f}'
            elif not is_eligible:
                status = 'REJECTED'
                reason = 'Bill does not meet eligibility criteria'
            else:
                status = 'APPROVED'
                reason = 'Bill approved for insurance claim'
            
            return {
                'status': status,
                'reason': reason,
                'fraud_detection': {
                    'is_fraud': bool(is_fraud),
                    'fraud_probability': float(fraud_prob),
                    'confidence': float(max(fraud_prob, 1 - fraud_prob)),
                    'reason': reason if is_fraud else None
                },
                'eligibility': {
                    'is_eligible': bool(is_eligible),
                    'eligibility_probability': float(eligibility_prob),
                    'confidence': float(max(eligibility_prob, 1 - eligibility_prob))
                },
                'price_violations': price_violations,
                'bill_amount': float(bill_data['total_amount']),
                'claim_limit': MAX_CLAIM_LIMIT
            }
        
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            traceback.print_exc()
            return {
                'status': 'ERROR',
                'reason': f'Prediction error: {str(e)}',
                'fraud_detection': None,
                'eligibility': None,
                'price_violations': [],
                'bill_amount': float(bill_data.get('total_amount', 0))
            }

# Initialize API
# For Windows with custom Tesseract path:
# api = FraudDetectionAPI(tesseract_path=r'C:\Program Files\Tesseract-OCR\tesseract.exe')
api = FraudDetectionAPI()

# ============================================
# HELPER FUNCTIONS
# ============================================

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ============================================
# API ROUTES
# ============================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'message': 'Medical Bill Fraud Detection API is running',
        'models_loaded': api.models_loaded,
        'backend': 'TensorFlow/Keras',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/upload', methods=['POST'])
def upload_bill():
    """Upload and process bill (PDF or Image)"""
    
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({
                'success': False,
                'error': f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS).upper()}'
            }), 400
        
        # Save file with timestamp
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        print(f"📁 File saved: {filepath}")
        
        # Process bill (OCR + extraction)
        result = api.bill_processor.process(filepath)
        
        if not result['success']:
            return jsonify({
                'success': False,
                'error': result.get('error', 'Failed to process bill')
            }), 400
        
        # Get predictions
        bill_data = result['data']
        predictions = api.predict(bill_data)
        
        # Combine results
        response = {
            'success': True,
            'bill_data': bill_data,
            'predictions': predictions,
            'filename': filename,
            'processed_at': datetime.now().isoformat()
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        print(f"❌ Upload error: {e}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': f'Server error: {str(e)}'
        }), 500

@app.route('/api/validate', methods=['POST'])
def validate_bill_data():
    """Validate bill data (for manual entry)"""
    
    try:
        bill_data = request.json
        
        if not bill_data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400
        
        # Validate required fields
        required_fields = [
            'patient_id', 'age', 'gender', 'diagnosis', 'severity',
            'admit_date', 'discharge_date', 'duration_days',
            'medicines', 'medicines_cost', 'tests', 'tests_cost',
            'procedures', 'procedures_cost', 'total_amount'
        ]
        
        missing_fields = [f for f in required_fields if f not in bill_data]
        if missing_fields:
            return jsonify({
                'success': False,
                'error': f'Missing fields: {", ".join(missing_fields)}'
            }), 400
        
        # Get predictions
        predictions = api.predict(bill_data)
        
        response = {
            'success': True,
            'bill_data': bill_data,
            'predictions': predictions,
            'processed_at': datetime.now().isoformat()
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        print(f"❌ Validation error: {e}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': f'Server error: {str(e)}'
        }), 500

@app.route('/api/items', methods=['GET'])
def get_items():
    """Get available medicines, tests, procedures, diagnoses"""
    
    try:
        items = {
            'medicines': list(api.item_price_map.keys()) if api.models_loaded else [],
            'categories': list(set([v['category'] for v in api.item_price_map.values()])) if api.models_loaded else [],
            'diagnoses': list(api.encoders['diagnosis'].classes_) if api.models_loaded else [],
            'genders': list(api.encoders['gender'].classes_) if api.models_loaded else [],
            'severities': list(api.encoders['severity'].classes_) if api.models_loaded else []
        }
        
        return jsonify(items), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get system statistics"""
    
    stats = {
        'total_items': len(api.item_price_map) if api.models_loaded else 0,
        'diagnoses': len(api.encoders['diagnosis'].classes_) if api.models_loaded else 0,
        'models_loaded': api.models_loaded,
        'backend': 'TensorFlow/Keras',
        'upload_folder': app.config['UPLOAD_FOLDER'],
        'max_file_size_mb': app.config['MAX_CONTENT_LENGTH'] / (1024 * 1024)
    }
    
    return jsonify(stats), 200

@app.route('/api/price-check', methods=['POST'])
def check_price():
    """Check if a specific item price is valid"""
    
    try:
        data = request.json
        item_name = data.get('item_name', '').lower()
        price = float(data.get('price', 0))
        
        if not item_name or price <= 0:
            return jsonify({'error': 'Invalid item name or price'}), 400
        
        if not api.models_loaded:
            return jsonify({'error': 'Models not loaded'}), 503
        
        if item_name not in api.item_price_map:
            return jsonify({
                'found': False,
                'message': f'Item "{item_name}" not in database'
            }), 404
        
        price_range = api.item_price_map[item_name]
        
        is_valid = price_range['min'] <= price <= price_range['max'] * 1.3
        
        return jsonify({
            'found': True,
            'item': item_name,
            'provided_price': price,
            'expected_range': {
                'min': price_range['min'],
                'max': price_range['max'],
                'avg': price_range['avg']
            },
            'is_valid': is_valid,
            'deviation_percent': ((price - price_range['avg']) / price_range['avg'] * 100) if price_range['avg'] > 0 else 0
        }), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ============================================
# ERROR HANDLERS
# ============================================

@app.errorhandler(413)
def file_too_large(e):
    return jsonify({
        'success': False,
        'error': f'File too large. Maximum size is {app.config["MAX_CONTENT_LENGTH"] / (1024*1024):.0f}MB'
    }), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500

# ============================================
# MAIN
# ============================================

if __name__ == '__main__':
    print("="*70)
    print("🏥 MEDICAL BILL FRAUD DETECTION API (TensorFlow Backend)")
    print("="*70)
    print(f"\n📦 Models loaded: {api.models_loaded}")
    print("\n🚀 Starting Flask server...")
    print("📡 API will be available at: http://localhost:5000")
    print("\n📋 Available Endpoints:")
    print("  GET  /api/health       - Health check")
    print("  POST /api/upload       - Upload bill (PDF/Image)")
    print("  POST /api/validate     - Validate bill data (manual)")
    print("  GET  /api/items        - Get available items")
    print("  GET  /api/stats        - Get statistics")
    print("  POST /api/price-check  - Check item price")
    print("\n" + "="*70)
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)