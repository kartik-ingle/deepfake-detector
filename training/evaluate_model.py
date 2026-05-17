import tensorflow as tf
import numpy as np

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input

from sklearn.metrics import classification_report, confusion_matrix

test_dir = "dataset/test"

IMG_SIZE = 224
BATCH_SIZE = 32

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_dataset = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

model = tf.keras.models.load_model(
    "backend/model/best_model.keras"
)

test_loss, test_accuracy = model.evaluate(test_dataset)

print("\nTest Accuracy:", test_accuracy)
print("Test Loss:", test_loss)

predictions = model.predict(test_dataset)

predicted_classes = (predictions > 0.5).astype(int).flatten()

true_classes = test_dataset.classes

cm = confusion_matrix(true_classes, predicted_classes)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(true_classes, predicted_classes))