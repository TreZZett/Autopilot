import base64
from io import BytesIO

import cv2
import eventlet
import numpy as np
import socketio
from flask import Flask
from keras.models import load_model
from PIL import Image

sio = socketio.Server()
app = Flask(__name__)

speed_limit = 20


def img_preprocess(img):
    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255.0
    return img

@app.route("/")
def index():
    return "OK, socket server is running", 200


@sio.on('telemetry')
def telemetry(sid, data):
    speed = float(data['speed'])

    image = Image.open(BytesIO(base64.b64decode(data['image'])))
    image = np.asarray(image)
    image = img_preprocess(image)
    image = np.expand_dims(image, axis=0)  # shape (1, 66, 200, 3)

    pred = model.predict(image, verbose=0)
    steering_angle = float(pred.squeeze())  # из массива -> число

    throttle = 1.0 - speed / speed_limit
    print(f"{steering_angle} {throttle} {speed}")

    send_control(steering_angle, throttle)


@sio.on('connect')
def connect(sid, environ):
    print('Connected')
    send_control(0, 0)


def send_control(steering_angle, throttle):
    sio.emit('steer', data={
        'steering_angle': str(steering_angle),
        'throttle': str(throttle)
    })


if __name__ == '__main__':
    model = load_model('model.h5')
    app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('127.0.0.1', 4567)), app)

