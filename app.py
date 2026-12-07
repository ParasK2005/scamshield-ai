from flask import Flask, jsonify, request
from flask_cors import CORS
from modules.image_fraud_analyzer import analyze_image_fraud

app = Flask(__name__)
CORS(app)


@app.route("/api/scan-image", methods=["POST"])
def scan_image():
    if "image" not in request.files:
        return jsonify({
            "status": "error",
            "message": "Upload an image file under form field 'image'."
        }), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({
            "status": "error",
            "message": "Filename is empty."
        }), 400

    image_bytes = file.read()
    result = analyze_image_fraud(image_bytes)
    status_code = 200 if result.get("status") == "success" else 400
    return jsonify(result), status_code


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)