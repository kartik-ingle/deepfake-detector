# AI-Powered Deepfake Image Detector
A full-stack AI web application that detects whether an uploaded face image is **Real** or **Fake (Deepfake)** using Deep Learning and Explainable AI techniques.

The project uses **ResNet50 Transfer Learning, Flask Backend API, React Frontend, OpenCV Face Detection, and Grad-CAM Heatmaps** for explainable predictions.



# Features
* Deepfake image classification (Real vs Fake)
* Face detection and automatic face cropping
* Transfer Learning using ResNet50
* Fine-tuning for improved accuracy
* Explainable AI using Grad-CAM heatmaps
* Confidence score visualization
* Modern React frontend UI
* Flask backend API
* Real-time image upload and prediction
* Heatmap visualization for model explainability



# Tech Stack

## Frontend
* React
* Tailwind CSS

## Backend
* Flask
* Flask-CORS

## Deep Learning / AI
* TensorFlow / Keras
* ResNet50
* Grad-CAM

## Computer Vision
* OpenCV



# Project Architecture

1) React Frontend

2) Flask Backend API
        
3) Face Detection & Cropping

4) ResNet50 Deepfake Detection Model
        
5) Grad-CAM Heatmap Generation
        
6) Prediction + Confidence + Explainability



# Model Details
* Transfer Learning using ResNet50
* Fine-tuning of upper ResNet layers
* Data augmentation used for generalization
* Binary classification:
  * Real Face
  * Fake Face



# Explainable AI (Grad-CAM)
The project uses Grad-CAM heatmaps to visualize which facial regions influenced the prediction most.

Heatmap colors:

* Red / Yellow → High importance
* Green → Moderate importance
* Blue / Purple → Low importance

This improves transparency and interpretability of AI predictions.




# Installation

## Clone Repository
git clone <your-github-repo-link>
cd deepfake-detector



# Backend Setup

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt


Run Flask backend:
python backend/app.py



# Frontend Setup

cd frontend

npm install

npm run dev



# Usage

1. Upload an image
2. Click "Analyze Image"
3. View:

   * Prediction
   * Confidence Score
   * Grad-CAM Heatmap


# Future Improvements
* Video deepfake detection
* Webcam real-time detection
* Multi-face detection
* EfficientNet architecture
* Better datasets



# Screenshots
![Homepage](assets/homepage.png)



# Author
Kartik Ingle

Computer Science Engineering Student
