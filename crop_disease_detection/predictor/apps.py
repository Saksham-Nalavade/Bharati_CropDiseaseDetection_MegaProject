from django.apps import AppConfig
import tensorflow as tf
import os

class PredictorConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'predictor'

    def ready(self):
        global model

        BASE_DIR = os.path.dirname(
            os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))
            )
        )

        model_path = os.path.join(
            BASE_DIR,
            'models',
            'crop_resnet_model_highacc.h5'
        )

        print("Loading model from:", model_path)

        model = tf.keras.models.load_model(model_path)
