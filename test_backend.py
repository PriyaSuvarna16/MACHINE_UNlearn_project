from PIL import Image
from predict_backend import predict_face


image = Image.open(
    "dataset/lfw_subset/George_W_Bush/George_W_Bush_0001.jpg"
)


person, confidence = predict_face(image)


print("---------------------------------------------")
print("Predicted Person :", person)
print("Confidence       :", round(confidence, 2), "%")
print("---------------------------------------------")