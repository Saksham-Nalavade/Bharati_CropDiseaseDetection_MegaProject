from django.urls import path
from . import views

urlpatterns = [
    path('', views.predict_disease, name='predict'),
    path('solution/<str:disease>/', views.chatbot_solution, name='chatbot'),
]
