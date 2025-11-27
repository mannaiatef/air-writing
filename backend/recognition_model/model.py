import tensorflow as tf
import numpy as np
import os

class RecognitionModel:
    def __init__(self, model_path="backend/recognition_model/weights.h5"):
        self.model_path = model_path
        self.model = None
        self.labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" # Simple map
        
        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path):
            try:
                self.model = tf.keras.models.load_model(self.model_path)
                print("Model loaded successfully.")
            except Exception as e:
                print(f"Error loading model: {e}")
        else:
            print(f"Warning: Model file {self.model_path} not found. Predictions will be random.")

    def predict(self, image):
        """
        Predicts character from 28x28 grayscale image.
        """
        if self.model is None:
            # Dummy prediction
            return "?"

        # Preprocess: Normalize and reshape
        img = image.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0) # (1, 28, 28)
        img = np.expand_dims(img, axis=-1) # (1, 28, 28, 1)

        preds = self.model.predict(img, verbose=0)
        idx = np.argmax(preds)
        
        if idx < len(self.labels):
            return self.labels[idx]
        return "?"

def create_model():
    """Defines the CNN architecture."""
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(36, activation='softmax') # 26 letters + 10 digits
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model
