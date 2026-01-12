import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

MODEL_PATH = "../models/crop_resnet_model_highacc.h5"
IMG_PATH = "../sample_images/test.jpg"

CLASS_NAMES = ["healthy", "powdery", "rusty"]

model = tf.keras.models.load_model(MODEL_PATH)

img = image.load_img(IMG_PATH, target_size=(224,224))
img = image.img_to_array(img) / 255.0
img = np.expand_dims(img, axis=0)

pred = model.predict(img)
predicted_class = CLASS_NAMES[np.argmax(pred)]
confidence = np.max(pred) * 100

print(f"Prediction: {predicted_class}")
print(f"Confidence: {confidence:.2f}%")
