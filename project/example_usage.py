"""
Example Usage of Medical Image Classifier
Demonstrates different ways to use the medical image classification tool
"""

from medical_image_classifier import MedicalImageClassifier
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
import os

def example_1_basic_training():
    """
    Example 1: Basic training pipeline
    """
    print("=== Example 1: Basic Training Pipeline ===")
    
    # Initialize classifier
    classifier = MedicalImageClassifier(img_height=224, img_width=224)
    
    # Check if dataset exists
    if not os.path.exists("dataset"):
        print("Dataset not found. Please run dataset_downloader.py first.")
        return
    
    # Load and preprocess data
    train_gen, val_gen = classifier.load_and_preprocess_data("dataset")
    
    # Build model
    model = classifier.build_cnn_model()
    print("Model built successfully!")
    
    # Train for a few epochs (demo purposes)
    history = classifier.train_model(train_gen, val_gen, epochs=5)
    
    # Quick evaluation
    results = classifier.evaluate_model(val_gen)
    print(f"Demo training completed! Accuracy: {results['accuracy']:.4f}")

def example_2_transfer_learning():
    """
    Example 2: Using transfer learning with pre-trained models
    """
    print("=== Example 2: Transfer Learning Example ===")
    
    from tensorflow.keras.applications import VGG16
    from tensorflow.keras import layers, models
    
    # Load pre-trained VGG16 model
    base_model = VGG16(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Add custom classification head
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(2, activation='softmax')  # Adjust for your classes
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Transfer learning model created!")
    print("This model uses pre-trained ImageNet weights.")
    model.summary()

def example_3_single_image_prediction():
    """
    Example 3: Predict on a single image
    """
    print("=== Example 3: Single Image Prediction ===")
    
    # Initialize classifier
    classifier = MedicalImageClassifier()
    
    # Load pre-trained model (if exists)
    model_path = "medical_image_classifier.h5"
    if os.path.exists(model_path):
        classifier.load_model(model_path)
        
        # Example of predicting on a single image
        def predict_single_image(image_path):
            """
            Predict disease for a single medical image
            """
            if not os.path.exists(image_path):
                print(f"Image {image_path} not found.")
                return
            
            # Load and preprocess image
            img = image.load_img(image_path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array /= 255.0
            
            # Make prediction
            prediction = classifier.model.predict(img_array)
            predicted_class = np.argmax(prediction)
            confidence = np.max(prediction) * 100
            
            # Display results
            plt.figure(figsize=(8, 6))
            plt.imshow(img)
            plt.title(f'Predicted Class: {predicted_class}\nConfidence: {confidence:.2f}%')
            plt.axis('off')
            plt.show()
            
            return predicted_class, confidence
        
        # Example usage (replace with actual image path)
        # predict_single_image("path/to/your/medical_image.jpg")
        print("Single image prediction function ready!")
        print("Use: predict_single_image('path/to/image.jpg')")
    else:
        print(f"Model {model_path} not found. Train a model first.")

def example_4_batch_prediction():
    """
    Example 4: Batch prediction on multiple images
    """
    print("=== Example 4: Batch Prediction ===")
    
    def predict_batch_images(image_folder, model_path="medical_image_classifier.h5"):
        """
        Predict on all images in a folder
        """
        if not os.path.exists(model_path):
            print(f"Model {model_path} not found.")
            return
        
        if not os.path.exists(image_folder):
            print(f"Folder {image_folder} not found.")
            return
        
        # Load model
        classifier = MedicalImageClassifier()
        classifier.load_model(model_path)
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for file in os.listdir(image_folder):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(image_folder, file))
        
        if not image_files:
            print("No image files found in the folder.")
            return
        
        # Process each image
        results = []
        for img_path in image_files:
            try:
                # Load and preprocess
                img = image.load_img(img_path, target_size=(224, 224))
                img_array = image.img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0)
                img_array /= 255.0
                
                # Predict
                prediction = classifier.model.predict(img_array, verbose=0)
                predicted_class = np.argmax(prediction)
                confidence = np.max(prediction) * 100
                
                results.append({
                    'image': os.path.basename(img_path),
                    'predicted_class': predicted_class,
                    'confidence': confidence
                })
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        
        # Display results
        print(f"\nBatch Prediction Results ({len(results)} images):")
        print("-" * 50)
        for result in results:
            print(f"{result['image']}: Class {result['predicted_class']} "
                  f"(Confidence: {result['confidence']:.2f}%)")
        
        return results
    
    print("Batch prediction function ready!")
    print("Use: predict_batch_images('path/to/image/folder')")

def example_5_model_comparison():
    """
    Example 5: Compare different model architectures
    """
    print("=== Example 5: Model Architecture Comparison ===")
    
    def create_simple_cnn():
        """Simple CNN for comparison"""
        from tensorflow.keras import layers, models
        
        model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dense(2, activation='softmax')
        ])
        return model
    
    def create_deeper_cnn():
        """Deeper CNN for comparison"""
        classifier = MedicalImageClassifier()
        return classifier.build_cnn_model()
    
    # Create different models
    simple_model = create_simple_cnn()
    deeper_model = create_deeper_cnn()
    
    print("Simple CNN Parameters:", simple_model.count_params())
    print("Deeper CNN Parameters:", deeper_model.count_params())
    
    print("\nSimple CNN Architecture:")
    simple_model.summary()
    
    print("\nDeeper CNN Architecture:")
    deeper_model.summary()

def example_6_data_augmentation_demo():
    """
    Example 6: Demonstrate data augmentation effects
    """
    print("=== Example 6: Data Augmentation Demo ===")
    
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    import matplotlib.pyplot as plt
    
    # Create data generator with augmentation
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        fill_mode='nearest'
    )
    
    def show_augmentation_examples(image_path):
        """Show augmented versions of an image"""
        if not os.path.exists(image_path):
            print(f"Image {image_path} not found.")
            return
        
        # Load image
        img = image.load_img(image_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Generate augmented images
        plt.figure(figsize=(15, 5))
        
        # Original image
        plt.subplot(1, 6, 1)
        plt.imshow(img)
        plt.title('Original')
        plt.axis('off')
        
        # Augmented versions
        i = 2
        for batch in datagen.flow(img_array, batch_size=1):
            plt.subplot(1, 6, i)
            plt.imshow(batch[0].astype('uint8'))
            plt.title(f'Augmented {i-1}')
            plt.axis('off')
            i += 1
            if i > 6:
                break
        
        plt.tight_layout()
        plt.show()
    
    print("Data augmentation demo ready!")
    print("Use: show_augmentation_examples('path/to/image.jpg')")

def main():
    """
    Run all examples
    """
    print("Medical Image Classifier - Example Usage")
    print("=" * 50)
    
    examples = [
        example_1_basic_training,
        example_2_transfer_learning,
        example_3_single_image_prediction,
        example_4_batch_prediction,
        example_5_model_comparison,
        example_6_data_augmentation_demo
    ]
    
    print("Available examples:")
    for i, example in enumerate(examples, 1):
        print(f"{i}. {example.__doc__.split('Example')[1].split(':')[1].strip()}")
    
    print("\nChoose an example to run (1-6), or 'all' to run all:")
    choice = input("Enter your choice: ").strip().lower()
    
    if choice == 'all':
        for example in examples:
            try:
                example()
                print("\n" + "="*50 + "\n")
            except Exception as e:
                print(f"Error in {example.__name__}: {e}")
    elif choice.isdigit() and 1 <= int(choice) <= len(examples):
        try:
            examples[int(choice) - 1]()
        except Exception as e:
            print(f"Error: {e}")
    else:
        print("Invalid choice. Please run the script again.")

if __name__ == "__main__":
    main()