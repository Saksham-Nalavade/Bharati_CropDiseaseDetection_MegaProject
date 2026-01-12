import os
from django.conf import settings
from tensorflow.keras.models import load_model# type: ignore
from tensorflow.keras.preprocessing import image# type: ignore
import numpy as np
from django.shortcuts import render
from .models import Disease


MODEL_PATH = os.path.join(
    settings.BASE_DIR.parent,   # 👈 THIS IS THE KEY
    "models",
    "crop_resnet_model_highacc.h5"
)

print("Loading model from:", MODEL_PATH)

model = None

def get_model():
    global model
    if model is None:
        model = load_model(MODEL_PATH)
    return model

def predict_disease(request):
    prediction = None
    confidence = None

    if request.method == "POST" and request.FILES.get("image"):
        uploaded_file = request.FILES["image"]
        file_path = os.path.join(settings.MEDIA_ROOT, uploaded_file.name)

        os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
        with open(file_path, "wb+") as f:
            for chunk in uploaded_file.chunks():
                f.write(chunk)

        img = image.load_img(file_path, target_size=(224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = x / 255.0

        model = get_model()
        preds = model.predict(x)[0]   # 👈 important

        CLASS_NAMES = ["healthy", "powdery", "rusty"]
        index = np.argmax(preds)

        prediction = CLASS_NAMES[index]
        confidence = round(float(preds[index]) * 100, 2)  # %

    return render(
        request,
        "predict.html",
        {
            "prediction": prediction,
            "confidence": confidence
        }
    )


def chatbot_solution(request, disease):
    try:
        # Case-insensitive match so "Powdery" or "powdery" both work
        disease_obj = Disease.objects.get(name__iexact=disease)
        solution = disease_obj.solution
    except Disease.DoesNotExist:
        solution = "Solution not found."

    return render(request, "chatbot.html", {"disease": disease, "solution": solution})
