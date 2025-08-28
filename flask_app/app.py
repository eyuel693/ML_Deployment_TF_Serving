from flask import Flask, render_template, request
import os
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import requests
import json

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

API_URL = 'http://localhost:8501/v1/models/brain_tumor:predict'
API_KEY = 'mhJZ8FkBff_JHyHcMiuMj1UpbGaEO3EGlVEzAkwA5Hs'

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        if 'image' not in request.files:
            return render_template('index.html', prediction="No file uploaded")
        file = request.files['image']
        if file.filename == '':
            return render_template('index.html', prediction="No file selected")
        

        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)
        image = load_img(filepath, target_size=(150, 150))
        image = img_to_array(image) / 255.0
        sample_image = [image.tolist()]
        data = json.dumps({'instances': sample_image})
        headers = {'content-type': 'application/json', 'X-API-Key': API_KEY}

        response = requests.post(API_URL, data=data, headers=headers)
        if response.status_code == 200:
            preds = response.json()['predictions']
            prediction = 'Tumor' if np.argmax(preds[0]) == 1 else 'No Tumor'
        else:
            prediction = f"Error: {response.status_code}"

    return render_template('index.html', prediction=prediction)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
