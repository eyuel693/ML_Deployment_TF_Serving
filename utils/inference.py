import requests
import numpy as np
import json
from tensorflow.keras.preprocessing.image import load_img, img_to_array

def predict_rest(image_path, url='http://localhost:8501/v1/models/brain_tumor:predict'):
    image = load_img(image_path, target_size=(150, 150))
    image = img_to_array(image) / 255.0
    sample_image = [image.tolist()]


    data = json.dumps({'instances': sample_image})
    headers = {'content-type': 'application/json'}

    response = requests.post(url, data=data, headers=headers)
    if response.status_code == 200:
        predictions = response.json()['predictions']
        print('Predicted class:', 'Tumor' if np.argmax(predictions[0]) == 1 else 'No Tumor')
    else:
        print(f'Error: {response.status_code}, {response.text}')

if __name__ == '__main__':
    predict_rest('data/brain_tumor_dataset/yes/Y1.jpg')
