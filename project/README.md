# Medical Image Classification Tool

An automated medical image annotation system using deep learning to analyze X-ray, MRI, and CT scan images for disease detection and classification.

## 🎯 Project Overview

This project implements a Convolutional Neural Network (CNN) that can:
- Automatically analyze medical images
- Generate labels and annotations for diseases
- Classify normal vs. abnormal conditions
- Provide confidence scores for predictions

## 🚀 Features

- **Deep Learning Model**: Custom CNN architecture optimized for medical images
- **Data Augmentation**: Robust preprocessing to improve model generalization
- **Comprehensive Evaluation**: Accuracy, precision, recall, and confusion matrix analysis
- **Visualization**: Training history plots and sample prediction displays
- **Model Persistence**: Save and load trained models
- **Beginner Friendly**: Well-commented code suitable for learning

## 📋 Requirements

### System Requirements
- Python 3.7+
- GPU recommended (but not required)
- 8GB+ RAM recommended

### Python Libraries
```bash
pip install -r requirements.txt
```

Required packages:
- TensorFlow 2.10+
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- OpenCV
- Pillow

## 📁 Dataset Structure

Organize your medical images in the following structure:

```
dataset/
├── normal/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── disease_name/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

### Recommended Datasets

1. **Chest X-Ray Images (Pneumonia)** - Kaggle
   - 5,863 X-Ray images
   - Normal vs. Pneumonia classification
   - Use `dataset_downloader.py` to download

2. **Brain MRI Images** - Various sources
   - Tumor vs. No Tumor classification
   - Multiple brain conditions

3. **COVID-19 Chest X-Ray** - GitHub repositories
   - COVID-19 vs. Normal vs. Pneumonia
   - Recent pandemic-related dataset

## 🔧 Usage

### 1. Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download sample dataset (optional)
python dataset_downloader.py

# Run the main classification pipeline
python medical_image_classifier.py
```

### 2. Custom Dataset

```python
from medical_image_classifier import MedicalImageClassifier

# Initialize classifier
classifier = MedicalImageClassifier(img_height=224, img_width=224)

# Load your dataset
train_gen, val_gen = classifier.load_and_preprocess_data("path/to/your/dataset")

# Build and train model
model = classifier.build_cnn_model()
history = classifier.train_model(train_gen, val_gen, epochs=30)

# Evaluate and save
results = classifier.evaluate_model(val_gen)
classifier.save_model("my_medical_model.h5")
```

### 3. Using Pre-trained Model

```python
# Load existing model
classifier = MedicalImageClassifier()
classifier.load_model("medical_image_classifier.h5")

# Make predictions on new images
predictions = classifier.model.predict(new_images)
```

## 📊 Model Architecture

The CNN model consists of:

1. **4 Convolutional Blocks**
   - Progressive filter increase (32 → 64 → 128 → 256)
   - Batch normalization for training stability
   - MaxPooling for spatial reduction
   - Dropout for regularization

2. **Classification Head**
   - Fully connected layers (512 → 256 → num_classes)
   - Dropout for overfitting prevention
   - Softmax activation for probability output

3. **Key Features**
   - Data augmentation for robustness
   - Early stopping to prevent overfitting
   - Learning rate scheduling
   - Model checkpointing

For detailed architecture explanation, see [model_explanation.md](model_explanation.md).

## 📈 Expected Results

### Performance Metrics
- **Training Accuracy**: 85-95%
- **Validation Accuracy**: 80-90%
- **Test Accuracy**: 75-85%

### Output Files
- `best_medical_model.h5` - Best model during training
- `medical_image_classifier.h5` - Final trained model
- `model_architecture.txt` - Model summary
- `training_history.png` - Training curves
- `confusion_matrix.png` - Classification results
- `sample_predictions.png` - Example predictions

## 🔍 Model Evaluation

The system provides comprehensive evaluation:

1. **Accuracy Metrics**: Overall classification performance
2. **Precision**: Reduces false positive diagnoses
3. **Recall**: Minimizes missed disease cases
4. **Confusion Matrix**: Detailed classification breakdown
5. **Visual Predictions**: Sample images with predictions

## 🛠️ Customization Options

### Model Parameters
```python
classifier = MedicalImageClassifier(
    img_height=224,      # Input image height
    img_width=224,       # Input image width
    num_classes=2        # Number of disease classes
)
```

### Training Configuration
```python
history = classifier.train_model(
    train_generator,
    validation_generator,
    epochs=50           # Adjust based on dataset size
)
```

### Data Augmentation
Modify the `ImageDataGenerator` parameters in `load_and_preprocess_data()`:
- `rotation_range`: Image rotation degrees
- `zoom_range`: Zoom in/out factor
- `horizontal_flip`: Mirror images
- `width_shift_range`: Horizontal shifting

## 🏥 Medical AI Considerations

### Important Notes
- **Not for Clinical Use**: This is an educational project
- **Requires Medical Validation**: Always validate with healthcare professionals
- **Bias Awareness**: Ensure diverse training data
- **Privacy Compliance**: Follow HIPAA and data protection regulations

### Best Practices
1. **Data Quality**: Use high-quality, annotated medical images
2. **Cross-Validation**: Test on multiple datasets
3. **Expert Review**: Have medical professionals validate results
4. **Continuous Learning**: Update model with new data
5. **Interpretability**: Use techniques like Grad-CAM for explainability

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Transfer learning implementation
- Advanced architectures (U-Net, ResNet)
- Model interpretability features
- Additional evaluation metrics
- Support for more image formats

## 📚 Educational Resources

### Learning Materials
- [Deep Learning for Medical Imaging](https://www.coursera.org/learn/ai-for-medical-diagnosis)
- [Medical Image Analysis with Python](https://github.com/topics/medical-image-analysis)
- [TensorFlow Medical Imaging Tutorials](https://www.tensorflow.org/tutorials)

### Research Papers
- "Deep Learning for Medical Image Analysis" - Nature Medicine
- "CheXNet: Radiologist-Level Pneumonia Detection" - Stanford ML Group
- "Medical Image Classification: A Review" - IEEE Transactions

## 📄 License

This project is for educational purposes. Please ensure compliance with medical data regulations and obtain proper permissions for clinical applications.

## 🆘 Troubleshooting

### Common Issues

1. **GPU Memory Error**
   ```python
   # Reduce batch size in data generators
   batch_size=16  # Instead of 32
   ```

2. **Dataset Not Found**
   ```bash
   # Create sample dataset structure
   python dataset_downloader.py
   ```

3. **Low Accuracy**
   - Increase training epochs
   - Add more data augmentation
   - Try transfer learning
   - Check data quality

4. **Overfitting**
   - Increase dropout rates
   - Add more regularization
   - Use early stopping
   - Reduce model complexity

### Support
For questions and issues:
1. Check the troubleshooting section
2. Review the model explanation document
3. Ensure proper dataset structure
4. Verify all dependencies are installed

---

**Disclaimer**: This tool is for educational and research purposes only. It should not be used for actual medical diagnosis without proper validation and regulatory approval.