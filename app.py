from flask import Flask, render_template, request
import numpy as np
import cv2
from PIL import Image
from tensorflow.keras.models import load_model
import os
import base64
from io import BytesIO

app = Flask(__name__)


model = load_model("model/enumerate.keras")


label_map = {}
for i in range(10): label_map[i] = str(i)
for i in range(26): label_map[10 + i] = chr(ord('A') + i)
for i in range(26): label_map[36 + i] = chr(ord('a') + i)

def preprocess_image(image):
    
    image = image.convert("L")
    image = image.resize((28, 28))
    image = np.array(image)

   
    if np.mean(image) > 127:
        image = cv2.bitwise_not(image)

 
    image = image.astype('float32') / 255.0
    image = image.reshape(1, 28, 28, 1)
    return image

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    img_data = None

    if request.method == "POST":
        file = request.files.get("image")
        if file:
            # Read image for prediction
            img = Image.open(file)
            processed_img = preprocess_image(img)
            
            # Get model prediction
            pred_probs = model.predict(processed_img)
            prediction = label_map[np.argmax(pred_probs)]

            # Convert image to base64 to show it back on the page
            buffered = BytesIO()
            img.save(buffered, format="PNG")
            img_data = base64.b64encode(buffered.getvalue()).decode()

    return render_template("index.html", prediction=prediction, img_data=img_data)

if __name__ == "__main__":
    app.run(debug=True)