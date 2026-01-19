"""
Medical Image Classification Tool
Automated Medical Image Annotation using Deep Learning

This project implements a CNN-based classifier for medical images
that can identify diseases or abnormalities in X-ray, MRI, or CT scans.

Author: ML Student
Date: January 2026
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import cv2
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# Deep Learning Libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

print(f"TensorFlow version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")

class MedicalImageClassifier:
    """
    A comprehensive medical image classification system using CNN
    """
    
    def __init__(self, img_height=224, img_width=224, num_classes=2):
        """
        Initialize the classifier
        
        Args:
            img_height (int): Height of input images
            img_width (int): Width of input images  
            num_classes (int): Number of classes to classify
        """
        self.img_height = img_height
        self.img_width = img_width
        self.num_classes = num_classes
        self.model = None
        self.history = None
        
    def load_and_preprocess_data(self, data_dir):
        """
        Load and preprocess medical images from directory
        
        Args:
            data_dir (str): Path to dataset directory
            
        Returns:
            tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        print("Loading and preprocessing medical images...")
        
        # Create data generators with augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            validation_split=0.2
        )
        
        # Only rescaling for validation/test data
        test_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        # Load training data
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=(self.img_height, self.img_width),
            batch_size=32,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        # Load validation data
        validation_generator = test_datagen.flow_from_directory(
            data_dir,
            target_size=(self.img_height, self.img_width),
            batch_size=32,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        self.class_names = list(train_generator.class_indices.keys())
        self.num_classes = len(self.class_names)
        
        print(f"Found {train_generator.samples} training images")
        print(f"Found {validation_generator.samples} validation images")
        print(f"Classes: {self.class_names}")
        
        return train_generator, validation_generator
    
    def build_cnn_model(self):
        """
        Build a CNN model for medical image classification
        
        Returns:
            tensorflow.keras.Model: Compiled CNN model
        """
        print("Building CNN model architecture...")
        
        model = models.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', 
                         input_shape=(self.img_height, self.img_width, 3)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and Dense Layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile the model
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        self.model = model
        return model
    
    def train_model(self, train_generator, validation_generator, epochs=50):
        """
        Train the CNN model
        
        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs (int): Number of training epochs
            
        Returns:
            History: Training history
        """
        print("Starting model training...")
        
        # Define callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                'best_medical_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train the model
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=validation_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        self.history = history
        return history
    
    def evaluate_model(self, test_generator):
        """
        Evaluate the trained model
        
        Args:
            test_generator: Test data generator
            
        Returns:
            dict: Evaluation metrics
        """
        print("Evaluating model performance...")
        
        # Get predictions
        predictions = self.model.predict(test_generator)
        predicted_classes = np.argmax(predictions, axis=1)
        
        # Get true labels
        true_classes = test_generator.classes
        
        # Calculate metrics
        accuracy = accuracy_score(true_classes, predicted_classes)
        
        print(f"Test Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(true_classes, predicted_classes, 
                                  target_names=self.class_names))
        
        # Confusion Matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        
        return {
            'accuracy': accuracy,
            'predictions': predictions,
            'predicted_classes': predicted_classes,
            'true_classes': true_classes,
            'confusion_matrix': cm
        }
    
    def plot_training_history(self):
        """
        Plot training history graphs
        """
        if self.history is None:
            print("No training history available. Train the model first.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy plot
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss plot
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision plot
        if 'precision' in self.history.history:
            axes[1, 0].plot(self.history.history['precision'], label='Training Precision')
            axes[1, 0].plot(self.history.history['val_precision'], label='Validation Precision')
            axes[1, 0].set_title('Model Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Recall plot
        if 'recall' in self.history.history:
            axes[1, 1].plot(self.history.history['recall'], label='Training Recall')
            axes[1, 1].plot(self.history.history['val_recall'], label='Validation Recall')
            axes[1, 1].set_title('Model Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, cm):
        """
        Plot confusion matrix
        
        Args:
            cm: Confusion matrix
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def predict_sample_images(self, test_generator, num_samples=6):
        """
        Display sample predictions with images
        
        Args:
            test_generator: Test data generator
            num_samples (int): Number of samples to display
        """
        print("Generating sample predictions...")
        
        # Get a batch of test images
        test_images, test_labels = next(test_generator)
        predictions = self.model.predict(test_images)
        
        plt.figure(figsize=(15, 10))
        
        for i in range(min(num_samples, len(test_images))):
            plt.subplot(2, 3, i + 1)
            plt.imshow(test_images[i])
            
            true_class = self.class_names[np.argmax(test_labels[i])]
            pred_class = self.class_names[np.argmax(predictions[i])]
            confidence = np.max(predictions[i]) * 100
            
            color = 'green' if true_class == pred_class else 'red'
            
            plt.title(f'True: {true_class}\nPred: {pred_class}\nConf: {confidence:.1f}%',
                     color=color, fontsize=10)
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('sample_predictions.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath='medical_image_classifier.h5'):
        """
        Save the trained model
        
        Args:
            filepath (str): Path to save the model
        """
        if self.model is None:
            print("No model to save. Train the model first.")
            return
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
        
        # Save model architecture summary
        with open('model_architecture.txt', 'w') as f:
            self.model.summary(print_fn=lambda x: f.write(x + '\n'))
        print("Model architecture saved to model_architecture.txt")
    
    def load_model(self, filepath):
        """
        Load a pre-trained model
        
        Args:
            filepath (str): Path to the saved model
        """
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")


def main():
    """
    Main function to run the medical image classification pipeline
    """
    print("=== Medical Image Classification Tool ===")
    print("Automated Medical Image Annotation using Deep Learning\n")
    
    # Initialize classifier
    classifier = MedicalImageClassifier(img_height=224, img_width=224)
    
    # Note: You need to provide your dataset path
    # Example dataset structure:
    # dataset/
    #   ├── normal/
    #   │   ├── image1.jpg
    #   │   └── image2.jpg
    #   └── pneumonia/
    #       ├── image1.jpg
    #       └── image2.jpg
    
    data_dir = "dataset"  # Change this to your dataset path
    
    if not os.path.exists(data_dir):
        print(f"Dataset directory '{data_dir}' not found!")
        print("Please create a dataset directory with the following structure:")
        print("dataset/")
        print("  ├── class1/")
        print("  │   ├── image1.jpg")
        print("  │   └── image2.jpg")
        print("  └── class2/")
        print("      ├── image1.jpg")
        print("      └── image2.jpg")
        return
    
    try:
        # Load and preprocess data
        train_gen, val_gen = classifier.load_and_preprocess_data(data_dir)
        
        # Build model
        model = classifier.build_cnn_model()
        print("\nModel Architecture:")
        model.summary()
        
        # Train model
        history = classifier.train_model(train_gen, val_gen, epochs=30)
        
        # Plot training history
        classifier.plot_training_history()
        
        # Evaluate model
        results = classifier.evaluate_model(val_gen)
        
        # Plot confusion matrix
        classifier.plot_confusion_matrix(results['confusion_matrix'])
        
        # Show sample predictions
        classifier.predict_sample_images(val_gen)
        
        # Save model
        classifier.save_model()
        
        print("\n=== Training Complete ===")
        print(f"Final Accuracy: {results['accuracy']:.4f}")
        print("Model and results saved successfully!")
        
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        print("Please check your dataset path and structure.")


if __name__ == "__main__":
    main()