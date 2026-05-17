import tensorflow as tf
import numpy as np
import cv2
import os

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input

import matplotlib.pyplot as plt

model = load_model(
    "backend/model/best_model.keras"
)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

def predict_deepfake(img_path): 
        original_img = cv2.imread(img_path)

        if original_img is None:
            return {
                "error": "Image could not be loaded"
            }
        
        gray = cv2.cvtColor(
            original_img,
            cv2.COLOR_BGR2GRAY
        )
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )

        if len(faces) == 0: 
              return {
                    "error": "No face detected"
              }
        
        x, y, w, h = faces[0]
        face_crop = original_img[
            y:y+h,
            x:x+w
        ]

        IMG_SIZE = 224
        face_resized = cv2.resize(
            face_crop,
            (IMG_SIZE, IMG_SIZE)
        )
        img_array = image.img_to_array(face_resized)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        prediction = model.predict(img_array)[0][0]

        resnet_model = model.layers[0]

        last_conv_layer = resnet_model.get_layer(
            "conv5_block3_out"
        )

        grad_model = tf.keras.models.Model(
            inputs=resnet_model.input,
            outputs=[
                last_conv_layer.output,
                resnet_model.output
            ]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(
                img_array
            )
            loss = tf.reduce_mean(predictions)

        grads = tape.gradient(
            loss,
            conv_outputs
        )

        pooled_grads = tf.reduce_mean(
            grads,
            axis=(0, 1, 2)
        )

        conv_outputs = conv_outputs[0]

        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

        heatmap = tf.squeeze(heatmap)

        heatmap = np.maximum(
            heatmap,
            0
        )

        heatmap /= np.max(heatmap)

        heatmap = cv2.resize(
              heatmap,
              (IMG_SIZE, IMG_SIZE)
        )

        heatmap = np.uint8(
            255 * heatmap
        )

        heatmap = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        superimposed_img = cv2.addWeighted(
            face_resized,
            0.6,
            heatmap,
            0.4,
            0
        )

        heatmap_path = os.path.join(
            "backend/heatmaps",
            "heatmap.jpg"
        )

        cv2.imwrite(
            heatmap_path,
            superimposed_img
        )

        if prediction > 0.5:
              label = "Real"
              confidence = float(prediction)
        else: 
              label = "Fake"
              confidence = float(1 - prediction)

        explanation = (
            "Red/Yellow regions indicate strong model attention. "
            "Green indicates moderate attention. "
            "Blue/Purple regions contributed less."
        )

        return {
              "prediction": label,
              "confidence": round(confidence * 100, 2),
              "explanation": explanation,
              "heatmap_path": "http://127.0.0.1:5000/heatmaps/heatmap.jpg"
        }