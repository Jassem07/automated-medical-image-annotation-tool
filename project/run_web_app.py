#!/usr/bin/env python3
"""
Medical Image Classifier Web Application Launcher
Provides easy startup with configuration options
"""

import os
import sys
import argparse
from pathlib import Path

def check_requirements():
    """Check if required packages are installed"""
    required_packages = [
        'flask',
        'tensorflow',
        'numpy',
        'PIL',
        'cv2'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'PIL':
                import PIL
            elif package == 'cv2':
                import cv2
            else:
                __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n📦 Install missing packages with:")
        print("   pip install -r web_requirements.txt")
        return False
    
    print("✅ All required packages are installed")
    return True

def check_model():
    """Check if model file exists"""
    model_path = "medical_image_classifier.h5"
    
    if os.path.exists(model_path):
        print(f"✅ Model found: {model_path}")
        return True
    else:
        print(f"⚠️  Model not found: {model_path}")
        print("   The app will use a dummy model for demonstration")
        print("   To use a real model:")
        print("   1. Train a model using medical_image_classifier.py")
        print("   2. Or place your trained model as 'medical_image_classifier.h5'")
        return False

def create_directories():
    """Create necessary directories"""
    directories = [
        'uploads',
        'results', 
        'static/uploads',
        'static/images'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"📁 Directory ready: {directory}")

def main():
    """Main launcher function"""
    parser = argparse.ArgumentParser(description='Medical Image Classifier Web App')
    parser.add_argument('--host', default='127.0.0.1', help='Host to bind to (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=5000, help='Port to bind to (default: 5000)')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--no-check', action='store_true', help='Skip requirement checks')
    
    args = parser.parse_args()
    
    print("🏥 Medical Image Classifier Web Application")
    print("=" * 50)
    
    # Check requirements unless skipped
    if not args.no_check:
        if not check_requirements():
            sys.exit(1)
    
    # Check model
    check_model()
    
    # Create directories
    create_directories()
    
    # Set environment variables
    os.environ['FLASK_APP'] = 'app.py'
    if args.debug:
        os.environ['FLASK_ENV'] = 'development'
        os.environ['FLASK_DEBUG'] = '1'
    
    print("\n🚀 Starting web application...")
    print(f"   Host: {args.host}")
    print(f"   Port: {args.port}")
    print(f"   Debug: {args.debug}")
    print(f"   URL: http://{args.host}:{args.port}")
    print("\n📝 Usage Instructions:")
    print("   1. Open the URL in your web browser")
    print("   2. Navigate to 'Upload & Analyze' page")
    print("   3. Upload a medical image (JPG, PNG, BMP, TIFF)")
    print("   4. View AI analysis results")
    print("\n⚠️  Important: This is for educational use only!")
    print("=" * 50)
    
    try:
        # Import and run Flask app
        from app import app
        app.run(
            host=args.host,
            port=args.port,
            debug=args.debug,
            threaded=True
        )
    except KeyboardInterrupt:
        print("\n\n👋 Application stopped by user")
    except Exception as e:
        print(f"\n❌ Error starting application: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()