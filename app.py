import os

from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from src.predict import predict_result

ALLOWED_FORMATS = ("PNG", "JPEG", "WEBP")
MAX_UPLOAD_MB = 10

app = Flask(
    __name__,
    template_folder="web/templates",
    static_folder="web/static"
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


def show_error(message, status):
    return render_template("index.html", error=message), status


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(_error):
    return show_error(f"The image must be smaller than {MAX_UPLOAD_MB} MB.", 413)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def upload_image():
    file = request.files.get("image")
    if file is None or not file.filename:
        return show_error("Please choose an image first.", 400)

    # The upload is read from the request and never saved under its own name,
    # so a crafted filename cannot overwrite files on the server.
    try:
        with Image.open(file.stream, formats=ALLOWED_FORMATS) as uploaded:
            image = uploaded.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            Image.DecompressionBombError):
        return show_error("This file is not a valid PNG, JPG or WEBP image.", 400)

    fruit, freshness, fruit_conf, freshness_conf = predict_result(image)

    return render_template(
        "index.html",
        fruit=fruit,
        freshness=freshness,
        fruit_conf=fruit_conf,
        freshness_conf=freshness_conf
    )


if __name__ == "__main__":
    # Debug mode lets visitors run code on the server, so it is off by default.
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
