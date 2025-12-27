from flask import Flask, render_template, request
from PIL import Image
import numpy as np
import pickle, os

# ---------------------------------------------------
#  LOAD MODEL
# ---------------------------------------------------
MODEL_PATH = "leaf_model_rf.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ Model file 'leaf_model_rf.pkl' NOT found!")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# ---------------------------------------------------
#  CLASS NAMES (order must match your model)
# ---------------------------------------------------
CLASS_NAMES = [
    "American Bollworm on Cotton",
    "Anthracnose on Cotton",
    "Army Worm",
    "Bacterial Blight in Cotton",
    "Bacterial Wilt",
    "Black Arm Disease",
    "Cotton Leaf Curl Virus",
    "Fusarium Wilt",
    "Healthy Leaf",
    "Leaf Reddening",
    "Root Rot",
    "Stem Rot",
    "Becterial Blight in Rice",
    "Yellow Rust Sugarcane"
]

# ---------------------------------------------------
#  DISEASE INFO (Plant + Fertilizer)
# ---------------------------------------------------
DISEASE_INFO = {
    "American Bollworm on Cotton": ("Cotton", "Neem Oil 3% weekly spray + Chlorpyrifos 20 EC @ 2ml/L"),
    "Anthracnose on Cotton": ("Cotton", "Copper oxychloride 0.3% spray + remove infected leaves"),
    "Army Worm": ("Cotton", "Emamectin benzoate 5 SG @ 0.3 g/L"),
    "Bacterial Blight in Cotton": ("Cotton", "Bordeaux mixture 1% + avoid excess nitrogen"),
    "Bacterial Wilt": ("Cotton", "Carbendazim 1% soil drench + Trichoderma biofertilizer"),
    "Black Arm Disease": ("Cotton", "Copper oxychloride 3g/L + seed treatment before sowing"),
    "Cotton Leaf Curl Virus": ("Cotton", "Imidacloprid 17.8 SL @ 0.3 ml/L + potash rich fertilizer"),
    "Fusarium Wilt": ("Cotton", "Carbendazim 1% root drench + Trichoderma powder"),
    "Healthy Leaf": ("No Disease", "🌿 No treatment required — plant is healthy!"),
    "Leaf Reddening": ("Cotton", "Magnesium sulphate foliar spray + proper NPK balance"),
    "Root Rot": ("Cotton", "Trichoderma 5kg/acre + drainage improvement"),
    "Stem Rot": ("Cotton", "Carbendazim 0.1% spray"),
    "Becterial Blight in Rice": ("Rice", "Copper hydroxide @ 2g/L + Potash fertilizer"),
    "Yellow Rust Sugarcane": ("Sugarcane", "Mancozeb 2.5g/L + Urea & Potash to strengthen immunity")
}

# ---------------------------------------------------
#  ENVIRONMENT CHECK RULES
# ---------------------------------------------------
ENV_RULES = {
    "Becterial Blight in Rice": {"temp": (25, 35), "humidity": (70, 100), "soil": ["Clay", "Loamy"]},
    "Yellow Rust Sugarcane": {"temp": (15, 23), "humidity": (60, 90), "soil": ["Loamy"]},
    "Army Worm": {"temp": (18, 32), "humidity": (50, 80), "soil": ["Sandy", "Loamy"]},
    "Fusarium Wilt": {"temp": (20, 30), "humidity": (50, 70), "soil": ["Clay", "Red Soil"]},
}

# ---------------------------------------------------
#  FLASK APP
# ---------------------------------------------------
app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

# ---------------------------------------------------
#  PREDICT ROUTE
# ---------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "❌ Please upload an image!"

    file = request.files["file"]
    soil = request.form.get("soil")
    temperature = request.form.get("temperature")
    humidity = request.form.get("humidity")

    # Convert blank input to None instead of crash
    temperature = float(temperature) if temperature else None
    humidity = float(humidity) if humidity else None

    # IMAGE PROCESS
    img = Image.open(file).convert("RGB").resize((128, 128))
    img_arr = np.array(img).flatten().reshape(1, -1) / 255.0

    prediction = model.predict(img_arr)[0]
    disease = CLASS_NAMES[prediction] if isinstance(prediction, (int, np.integer)) else prediction

    plant, fertilizer = DISEASE_INFO[disease]

    #  ENV CHECK
    env_status = "❔ Not enough data to check environment"
    if disease in ENV_RULES and temperature and humidity and soil:
        rule = ENV_RULES[disease]
        temp_ok = rule["temp"][0] <= temperature <= rule["temp"][1]
        hum_ok = rule["humidity"][0] <= humidity <= rule["humidity"][1]
        soil_ok = soil in rule["soil"]

        if temp_ok and hum_ok and soil_ok:
            env_status = "⚠️ HIGH RISK: Environment supports disease spread!"
        else:
            env_status = "✔️ LOW RISK: Environment does NOT support the disease."

    return render_template(
        "result.html",
        disease=disease,
        plant=plant,
        fertilizer=fertilizer,
        soil=soil,
        temperature=temperature,
        humidity=humidity,
        status=env_status
    )

# ---------------------------------------------------
#  RUN APP
# ---------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
