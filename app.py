from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename
import numpy as np
import os

app = Flask(__name__)

# Upload folder
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER



# Create uploads folder if not exists
if not os.path.isdir(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load model
model = load_model("garbage_model.h5")

classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    img_path = None

    if request.method == "POST":

        file = request.files["file"]

        if file.filename == "":
            return render_template("index.html", prediction="No file selected")

        filename = secure_filename(file.filename)

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

        file.save(filepath)

        # Image preprocessing
        img = image.load_img(filepath, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        pred = model.predict(img_array)
        prediction = classes[np.argmax(pred)]

        img_path = filepath

    return render_template("index.html", prediction=prediction, img_path=img_path)


if __name__ == "__main__":
    app.run(debug=True)