import tensorflow as tf
from tensorflow import keras

def load_dataset(data_dir, img_size=(224, 224), batch_size=32):
    train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='binary',
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        validation_split=0.2,
        subset='training',
        seed=123
    )
    val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='binary',
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        validation_split=0.2,
        subset='validation',
        seed=123
    )

    data_augmentation = keras.Sequential([
        keras.layers.RandomFlip('horizontal'),
        keras.layers.RandomRotation(0.1),
        keras.layers.RandomZoom(0.1)
    ])

    def preprocess(image, label):
        image = image / 255.0  
        return image, label

    train_dataset = train_dataset.map(preprocess).map(lambda x, y: (data_augmentation(x, training=True), y))
    val_dataset = val_dataset.map(preprocess)
    return train_dataset, val_dataset