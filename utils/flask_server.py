from flask import Flask, request, jsonify
import requests
import numpy as np
import json
from tensorflow.keras.preprocessing.image import load_img, img_to_array

app = Flask(__name__)

TF_SERVING_URL = "http://localhost:8501/v1/models/brain_tumor:predict" 

@app.route("/")
def home():
    return "Flask API is running "

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    image = load_img(file, target_size=(150, 150))
    image = img_to_array(image) / 255.0
    sample_image = [image.tolist()]
    data = json.dumps({'instances': sample_image})

    headers = {'content-type': 'application/json'}
    response = requests.post(TF_SERVING_URL, data=data, headers=headers)

    if response.status_code == 200:
        predictions = response.json()['predictions']
        result = 'Tumor' if np.argmax(predictions[0]) == 1 else 'No Tumor'
        return jsonify({"prediction": result})
    else:
        return jsonify({"error": response.text}), response.status_code

if __name__ == "__main__":
    app.run(port=5000, debug=True)
