from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from predictor import predict_deepfake
from flask import send_from_directory

app = Flask(__name__)    #creates backend server

CORS(app)   #allows frontend to access backend resources

UPLOAD_FOLDER = "backend/uploads"   #creates a folder for uploaded files
os.makedirs(UPLOAD_FOLDER, exist_ok=True)   #creates the uploads folder if it doesnot exist

@app.route("/") #defines route for the root URL
def home(): 
    return "Deepfake Detection API is running!" #returns a message when the root URL is accessed

@app.route("/heatmaps/<filename>")
def get_heatmap(filename): 
    return send_from_directory(
        "heatmaps",
        filename
    )


@app.route("/predict", methods=["POST"])
def predict(): 
    if "image" not in request.files: #checks if an image file is included in the request
        return jsonify({"error": "No image uploaded."}) #returns an error message if no image file is provided
    
    file = request.files["image"] #gets the uploaded image file
    if file.filename == "": #checks if the uploaded file has a filename
        return jsonify({
            "error": "Empty filename"
        })
    
    file_path = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(file_path)

    result = predict_deepfake(file_path)

    return jsonify(result)


if __name__ == "__main__": 
    app.run(debug=True) #runs the Flask application in debug mode, allowing for easier development and debugging



