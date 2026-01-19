# Medical Image Classifier - Deployment Guide

## 🚀 Quick Start

### 1. Install Dependencies
```bash
# Install web application requirements
pip install -r web_requirements.txt

# Or install all requirements (includes ML training dependencies)
pip install -r requirements.txt
```

### 2. Run the Application
```bash
# Simple start
python run_web_app.py

# With custom settings
python run_web_app.py --host 0.0.0.0 --port 8080 --debug

# Direct Flask run
python app.py
```

### 3. Access the Application
- Open your browser to: `http://localhost:5000`
- Navigate through the interface:
  - **Home**: Overview and features
  - **Upload & Analyze**: Upload medical images for analysis
  - **Results**: View analysis history
  - **About**: Technical details and information

## 📁 Project Structure

```
medical-image-classifier/
├── app.py                      # Main Flask application
├── run_web_app.py             # Application launcher with checks
├── medical_image_classifier.py # ML model training script
├── requirements.txt           # ML training dependencies
├── web_requirements.txt       # Web app only dependencies
├── deploy_guide.md           # This deployment guide
├── README.md                 # Project documentation
├── model_explanation.md      # Model architecture details
├── example_usage.py          # Usage examples
├── dataset_downloader.py     # Dataset download helper
├── templates/                # HTML templates
│   ├── base.html            # Base template
│   ├── index.html           # Home page
│   ├── upload.html          # Upload page
│   ├── result.html          # Results display
│   ├── results.html         # Results history
│   ├── about.html           # About page
│   ├── 404.html             # Error page
│   └── 500.html             # Server error page
├── static/                   # Static assets
│   ├── css/
│   │   └── style.css        # Custom styles
│   ├── js/
│   │   └── main.js          # JavaScript functionality
│   └── uploads/             # Uploaded images (created at runtime)
├── uploads/                  # Server-side uploads (created at runtime)
└── results/                  # Analysis results (created at runtime)
```

## 🔧 Configuration Options

### Environment Variables
```bash
# Flask configuration
export FLASK_APP=app.py
export FLASK_ENV=development  # or production
export FLASK_DEBUG=1          # for development

# Application settings
export MAX_CONTENT_LENGTH=16777216  # 16MB file upload limit
export UPLOAD_FOLDER=uploads
export MODEL_PATH=medical_image_classifier.h5
```

### Application Settings (in app.py)
```python
# File upload settings
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}

# Model settings
MODEL_PATH = 'medical_image_classifier.h5'
```

## 🏥 Model Setup

### Option 1: Use Existing Model
If you have a trained model:
```bash
# Place your model file as:
medical_image_classifier.h5

# Optional: Create class names file
echo '["Normal", "Disease"]' > class_names.json
```

### Option 2: Train New Model
```bash
# Download dataset (requires Kaggle API)
python dataset_downloader.py

# Train the model
python medical_image_classifier.py

# The trained model will be saved as medical_image_classifier.h5
```

### Option 3: Demo Mode
The application will automatically create a dummy model if no trained model is found. This allows you to test the interface without a real model.

## 🌐 Production Deployment

### Using Gunicorn (Recommended)
```bash
# Install gunicorn
pip install gunicorn

# Run with gunicorn
gunicorn --bind 0.0.0.0:5000 --workers 4 app:app

# With configuration file
gunicorn --config gunicorn.conf.py app:app
```

### Gunicorn Configuration (gunicorn.conf.py)
```python
bind = "0.0.0.0:5000"
workers = 4
worker_class = "sync"
worker_connections = 1000
max_requests = 1000
max_requests_jitter = 100
timeout = 30
keepalive = 2
preload_app = True
```

### Using Docker
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY . .

RUN pip install -r web_requirements.txt

EXPOSE 5000

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]
```

### Nginx Reverse Proxy
```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    location /static {
        alias /path/to/your/app/static;
        expires 1y;
        add_header Cache-Control "public, immutable";
    }

    client_max_body_size 16M;
}
```

## 🔒 Security Considerations

### File Upload Security
- File type validation (whitelist approach)
- File size limits (16MB default)
- Secure filename handling
- Upload directory isolation

### Production Security
```python
# Add these to production configuration
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['SESSION_COOKIE_SECURE'] = True
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
```

### HTTPS Setup
```bash
# Using Let's Encrypt with Certbot
sudo certbot --nginx -d your-domain.com
```

## 📊 Monitoring and Logging

### Application Logging
```python
import logging
from logging.handlers import RotatingFileHandler

if not app.debug:
    file_handler = RotatingFileHandler('logs/medical_classifier.log', 
                                     maxBytes=10240, backupCount=10)
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'
    ))
    file_handler.setLevel(logging.INFO)
    app.logger.addHandler(file_handler)
    app.logger.setLevel(logging.INFO)
```

### Health Check Endpoint
The application includes a health check endpoint:
```
GET /api/health
```

Response:
```json
{
    "status": "healthy",
    "model_loaded": true,
    "timestamp": "2026-01-19T10:30:00Z",
    "version": "1.0.0"
}
```

## 🚨 Troubleshooting

### Common Issues

1. **Model Not Found**
   ```
   Error: Model file not found
   Solution: Train a model or place medical_image_classifier.h5 in root directory
   ```

2. **File Upload Fails**
   ```
   Error: File too large
   Solution: Check MAX_CONTENT_LENGTH setting (default 16MB)
   ```

3. **Memory Issues**
   ```
   Error: Out of memory during prediction
   Solution: Reduce image size or increase system RAM
   ```

4. **Permission Errors**
   ```
   Error: Cannot create upload directory
   Solution: Check file permissions for uploads/ and static/uploads/
   ```

### Debug Mode
```bash
# Enable debug mode for detailed error messages
python run_web_app.py --debug

# Or set environment variable
export FLASK_DEBUG=1
python app.py
```

### Log Analysis
```bash
# View application logs
tail -f logs/medical_classifier.log

# Check system resources
htop
df -h
```

## 🔧 Performance Optimization

### Model Optimization
- Use TensorFlow Lite for mobile deployment
- Implement model caching
- Consider GPU acceleration for faster inference

### Web Application
- Enable gzip compression
- Implement Redis caching
- Use CDN for static assets
- Optimize image preprocessing

### Database Integration (Optional)
```python
# Add SQLAlchemy for result persistence
from flask_sqlalchemy import SQLAlchemy

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///medical_results.db'
db = SQLAlchemy(app)
```

## 📱 Mobile Considerations

The web interface is responsive and works on mobile devices. For native mobile apps:

### Progressive Web App (PWA)
Add to `templates/base.html`:
```html
<link rel="manifest" href="/static/manifest.json">
<meta name="theme-color" content="#0d6efd">
```

### API-Only Mode
Use the `/api/predict` endpoint for mobile app integration:
```javascript
const formData = new FormData();
formData.append('file', imageFile);

fetch('/api/predict', {
    method: 'POST',
    body: formData
})
.then(response => response.json())
.then(data => console.log(data));
```

## 📋 Maintenance

### Regular Tasks
- Monitor disk space (uploaded images)
- Clean old result files
- Update dependencies
- Backup model files
- Review security logs

### Updates
```bash
# Update dependencies
pip install --upgrade -r web_requirements.txt

# Restart application
sudo systemctl restart medical-classifier
```

## 🆘 Support

### Getting Help
1. Check this deployment guide
2. Review error logs
3. Verify system requirements
4. Test with sample images

### System Requirements
- **Minimum**: Python 3.7+, 4GB RAM, 2GB storage
- **Recommended**: Python 3.9+, 8GB RAM, GPU support, SSD storage
- **Supported OS**: Windows 10+, macOS 10.15+, Linux (Ubuntu 18.04+)

---

**Important**: This application is for educational purposes only and should not be used for actual medical diagnosis without proper validation and regulatory approval.