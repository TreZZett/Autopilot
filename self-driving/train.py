import os
import ntpath
import random

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

from imgaug import augmenters as iaa

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam


# =============================
# Проверка среды
# =============================
import tensorflow as tf
print("NumPy:", np.__version__)
print("TensorFlow:", tf.__version__)


# =============================
# Загрузка данных
# =============================
DATADIR = "track"
IMGDIR = os.path.join(DATADIR, "IMG")

COLUMNS = ['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed']
data = pd.read_csv(os.path.join(DATADIR, 'driving_log.csv'), names=COLUMNS)


def path_leaf(path):
    head, tail = ntpath.split(path)
    return tail


data['center'] = data['center'].apply(path_leaf)
data['left'] = data['left'].apply(path_leaf)
data['right'] = data['right'].apply(path_leaf)


# =============================
# Балансировка steering
# =============================
num_bins = 25
samples_per_bin = 400

hist, bins = np.histogram(data['steering'], num_bins)
remove_list = []

for j in range(num_bins):
    bin_data = []
    for i in range(len(data)):
        if bins[j] <= data['steering'][i] <= bins[j + 1]:
            bin_data.append(i)

    bin_data = shuffle(bin_data)
    bin_data = bin_data[samples_per_bin:]
    remove_list.extend(bin_data)

data.drop(data.index[remove_list], inplace=True)
print("Remaining samples:", len(data))


# =============================
# Загрузка изображений
# =============================
def load_img_steering(datadir, df):
    image_paths = []
    steerings = []

    for i in range(len(df)):
        row = df.iloc[i]
        center, left, right = row[0], row[1], row[2]
        steering = float(row[3])

        image_paths.append(os.path.join(datadir, center))
        steerings.append(steering)

        image_paths.append(os.path.join(datadir, left))
        steerings.append(steering + 0.15)

        image_paths.append(os.path.join(datadir, right))
        steerings.append(steering - 0.15)

    return np.array(image_paths), np.array(steerings)


image_paths, steerings = load_img_steering(IMGDIR, data)

X_train, X_valid, y_train, y_valid = train_test_split(
    image_paths, steerings, test_size=0.2, random_state=6
)

print("Train:", len(X_train), "Valid:", len(X_valid))


# =============================
# Аугментации
# =============================
def pan(image):
    return iaa.Affine(translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)}).augment_image(image)


def zoom(image):
    return iaa.Affine(scale=(1, 1.3)).augment_image(image)


def random_brightness(image):
    return iaa.Multiply((0.2, 1.2)).augment_image(image)


def random_flip(image, steering):
    image = cv2.flip(image, 1)
    steering = -steering
    return image, steering


def random_augment(image_path, steering):
    image = plt.imread(image_path)

    if random.random() < 0.5:
        image = pan(image)
    if random.random() < 0.5:
        image = zoom(image)
    if random.random() < 0.5:
        image = random_brightness(image)
    if random.random() < 0.5:
        image, steering = random_flip(image, steering)

    return image, steering


# =============================
# Предобработка
# =============================
def img_preprocess(img):
    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255.0
    return img


# =============================
# Генератор батчей
# =============================
def batch_generator(image_paths, steering_angles, batch_size, is_training):
    while True:
        batch_images = []
        batch_steerings = []

        for _ in range(batch_size):
            idx = random.randint(0, len(image_paths) - 1)

            if is_training:
                image, steering = random_augment(image_paths[idx], steering_angles[idx])
            else:
                image = plt.imread(image_paths[idx])
                steering = steering_angles[idx]

            image = img_preprocess(image)
            batch_images.append(image)
            batch_steerings.append(steering)

        yield np.array(batch_images), np.array(batch_steerings)


# =============================
# Модель NVIDIA
# =============================
def nvidia_model():
    model = Sequential()

    model.add(Conv2D(24, (5, 5), strides=(2, 2),
                     activation='elu',
                     input_shape=(66, 200, 3)))
    model.add(Conv2D(36, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Conv2D(48, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Conv2D(64, (3, 3), activation='elu'))
    model.add(Conv2D(64, (3, 3), activation='elu'))

    model.add(Flatten())
    model.add(Dense(100, activation='elu'))
    model.add(Dense(50, activation='elu'))
    model.add(Dense(10, activation='elu'))
    model.add(Dense(1))

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='mse'
    )

    return model


# =============================
# Обучение
# =============================
model = nvidia_model()
model.summary()

history = model.fit(
    batch_generator(X_train, y_train, batch_size=64, is_training=True),
    steps_per_epoch=300,
    epochs=10,
    validation_data=batch_generator(X_valid, y_valid, batch_size=64, is_training=False),
    validation_steps=200,
    shuffle=True
)

# =============================
# График ошибки
# =============================
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.legend(['train', 'validation'])
plt.title('Loss')
plt.xlabel('Epoch')
plt.show()


# =============================
# Сохранение модели
# =============================
model.save("model.h5")
print("Model saved as model.h5")
