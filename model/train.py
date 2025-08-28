import os
import sys
import tensorflow as tf
from tensorflow import keras


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'


from utils.preprocess import load_dataset
from model import build_model


def train_and_evaluate(
    data_dir='data/brain_tumor_dataset',
    export_path='model/saved_models/model_versions'
):
    """Train model, evaluate, and export if accuracy >= 80%."""

    train_dataset, val_dataset = load_dataset(
        data_dir, img_size=(150, 150), batch_size=32
    )

    model = build_model(input_shape=(150, 150, 3), num_classes=2)

    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"]
    )

    model.fit(train_dataset, epochs=10, validation_data=val_dataset)

    _, accuracy = model.evaluate(val_dataset)
    print(f'Validation accuracy: {accuracy:.4f}')

    if accuracy >= 0.80:
        os.makedirs(export_path, exist_ok=True)
        existing_versions = [int(d) for d in os.listdir(export_path) if d.isdigit()]
        version = str(max(existing_versions) + 1 if existing_versions else 1)
        version_path = os.path.join(export_path, version)
        os.makedirs(version_path, exist_ok=True)
        model.export(version_path)
        print(f' New model version {version} saved to {version_path}')

        current_model_path = 'model/saved_models/current_model'
        os.makedirs(current_model_path, exist_ok=True)
        model.export(current_model_path)
        print(f' Current model updated at {current_model_path}')

    else:
        print('Accuracy below 80%, keeping previous model.')
        with open('retrain_log.txt', 'a') as f:
            f.write(f'Accuracy {accuracy:.4f} below 80%, model not promoted.\n')


if __name__ == '__main__':
    train_and_evaluate()
