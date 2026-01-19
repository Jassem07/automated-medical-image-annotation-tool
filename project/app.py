"""
Flask Web Application for Medical Image Classification
Provides REST API and web interface for medical image analysis
"""

from flask import Flask, request, jsonify, render_template, redirect, url_for
from werkzeug.utils import secure_filename
import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import json
import logging
from datetime import datetime
import uuid

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'medical-ai-classifier-2026'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Configuration
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
MODEL_PATH = 'medical_image_classifier.h5'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}

# Create necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs('static/uploads', exist_ok=True)

class MedicalImagePredictor:
    """
    Medical Image Prediction Service
    Handles model loading and inference
    """
    
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.class_names = ['Normal', 'Disease']  # Default class names
        self.img_height = 224
        self.img_width = 224
        self.load_model()
    
    def load_model(self):
        """Load the trained model"""
        try:
            if os.path.exists(self.model_path):
                self.model = tf.keras.models.load_model(self.model_path)
                logger.info(f"Model loaded successfully from {self.model_path}")
                
                # Try to load class names if available
                class_names_path = 'class_names.json'
                if os.path.exists(class_names_path):
                    with open(class_names_path, 'r') as f:
                        self.class_names = json.load(f)
                
            else:
                logger.warning(f"Model file {self.model_path} not found. Using dummy model.")
                self.create_dummy_model()
                
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            self.create_dummy_model()
    
    def create_dummy_model(self):
        """Create a dummy model for demonstration when real model is not available"""
        from tensorflow.keras import layers, models
        
        self.model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', 
                         input_shape=(self.img_height, self.img_width, 3)),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dense(len(self.class_names), activation='softmax')
        ])
        
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info("Dummy model created for demonstration")
    
    def preprocess_image(self, image_path):
        """
        Preprocess image for model prediction
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            numpy.ndarray: Preprocessed image array
        """
        try:
            # Load and resize image
            img = Image.open(image_path)
            
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize image
            img = img.resize((self.img_width, self.img_height))
            
            # Convert to array and normalize
            img_array = np.array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array.astype('float32') / 255.0
            
            return img_array
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {str(e)}")
            raise
    
    def predict(self, image_path):
        """
        Make prediction on medical image
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            dict: Prediction results
        """
        try:
            # Preprocess image
            img_array = self.preprocess_image(image_path)
            
            # Make prediction
            predictions = self.model.predict(img_array, verbose=0)
            
            # Get prediction results
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            predicted_class = self.class_names[predicted_class_idx]
            
            # Get all class probabilities
            class_probabilities = {}
            for i, class_name in enumerate(self.class_names):
                class_probabilities[class_name] = float(predictions[0][i])
            
            result = {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'confidence_percentage': confidence * 100,
                'class_probabilities': class_probabilities,
                'all_classes': self.class_names
            }
            
            logger.info(f"Prediction made: {predicted_class} ({confidence:.4f})")
            return result
            
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            raise

# Initialize predictor
predictor = MedicalImagePredictor(MODEL_PATH)

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def save_prediction_result(image_path, prediction_result):
    """Save prediction result to JSON file"""
    try:
        result_id = str(uuid.uuid4())
        result_data = {
            'id': result_id,
            'timestamp': datetime.now().isoformat(),
            'image_path': image_path,
            'prediction': prediction_result
        }
        
        result_file = os.path.join(RESULTS_FOLDER, f'{result_id}.json')
        with open(result_file, 'w') as f:
            json.dump(result_data, f, indent=2)
        
        return result_id
    except Exception as e:
        logger.error(f"Error saving result: {str(e)}")
        return None

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload_page():
    """Upload page"""
    if request.method == 'GET':
        return render_template('upload.html')
    
    # Handle file upload
    if 'file' not in request.files:
        return jsonify({'error': 'No file selected'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Save uploaded file
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            unique_filename = f"{timestamp}_{filename}"
            file_path = os.path.join(UPLOAD_FOLDER, unique_filename)
            file.save(file_path)
            
            # Copy to static folder for web display
            static_path = os.path.join('static/uploads', unique_filename)
            file.save(static_path)
            
            # Make prediction
            prediction_result = predictor.predict(file_path)
            
            # Save result
            result_id = save_prediction_result(file_path, prediction_result)
            
            # Return result
            return render_template('result.html', 
                                 image_path=f'uploads/{unique_filename}',
                                 prediction=prediction_result,
                                 result_id=result_id)
            
        except Exception as e:
            logger.error(f"Error processing upload: {str(e)}")
            return jsonify({'error': f'Error processing image: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    API endpoint for image prediction
    
    Returns:
        JSON response with prediction results
    """
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: PNG, JPG, JPEG, BMP, TIFF'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"
        file_path = os.path.join(UPLOAD_FOLDER, unique_filename)
        file.save(file_path)
        
        # Make prediction
        prediction_result = predictor.predict(file_path)
        
        # Save result
        result_id = save_prediction_result(file_path, prediction_result)
        
        # Add metadata to response
        response = {
            'success': True,
            'result_id': result_id,
            'timestamp': datetime.now().isoformat(),
            'filename': unique_filename,
            'prediction': prediction_result
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"API prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor.model is not None,
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    })

@app.route('/api/model-info')
def model_info():
    """Get model information"""
    try:
        info = {
            'model_path': predictor.model_path,
            'model_loaded': predictor.model is not None,
            'class_names': predictor.class_names,
            'input_shape': [predictor.img_height, predictor.img_width, 3],
            'num_classes': len(predictor.class_names)
        }
        
        if predictor.model:
            info['model_params'] = predictor.model.count_params()
        
        return jsonify(info)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/results')
def results_page():
    """View all prediction results"""
    try:
        results = []
        
        # Load all result files
        for filename in os.listdir(RESULTS_FOLDER):
            if filename.endswith('.json'):
                with open(os.path.join(RESULTS_FOLDER, filename), 'r') as f:
                    result_data = json.load(f)
                    results.append(result_data)
        
        # Sort by timestamp (newest first)
        results.sort(key=lambda x: x['timestamp'], reverse=True)
        
        return render_template('results.html', results=results)
        
    except Exception as e:
        logger.error(f"Error loading results: {str(e)}")
        return render_template('results.html', results=[], error=str(e))

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({'error': 'File too large. Maximum size is 16MB.'}), 413

@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return render_template('404.html'), 404

@app.errorhandler(500)
def server_error(e):
    """Handle 500 errors"""
    return render_template('500.html'), 500

if __name__ == '__main__':
    print("=" * 60)
    print("Medical Image Classification Web Application")
    print("=" * 60)
    print(f"Model path: {MODEL_PATH}")
    print(f"Model loaded: {predictor.model is not None}")
    print(f"Classes: {predictor.class_names}")
    print(f"Upload folder: {UPLOAD_FOLDER}")
    print("=" * 60)
    print("Starting Flask server...")
    print("Access the application at: http://localhost:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)