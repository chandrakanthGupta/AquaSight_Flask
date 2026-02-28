from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("water_potability.pkl", "rb"))

def calculate_wqi(ph, solids, turbidity, conductivity, organic):
    score = 0
    score += 20 if 6.5 <= ph <= 8.5 else 5
    score += 20 if solids <= 500 else 5
    score += 20 if turbidity <= 5 else 5
    score += 20 if conductivity <= 400 else 5
    score += 20 if organic <= 10 else 5
    return score

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    ph = float(request.form["ph"])
    solids = float(request.form["solids"])
    turbidity = float(request.form["turbidity"])
    conductivity = float(request.form["conductivity"])
    organic = float(request.form["organic"])

    # Dummy values for remaining features
    hardness = 150
    chloramines = 7
    sulfate = 300
    trihalomethanes = 60

    features = [ph, hardness, solids, chloramines,
                sulfate, conductivity, organic,
                trihalomethanes, turbidity]

    input_array = np.array(features).reshape(1, -1)

    prob = model.predict_proba(input_array)[0][0] * 100

    wqi = calculate_wqi(ph, solids, turbidity, conductivity, organic)

    hybrid_risk = (prob * 0.6) + ((100 - wqi) * 0.4)

    if hybrid_risk < 40:
        status = "Safe"
    elif hybrid_risk < 70:
        status = "Moderate Risk"
    else:
        status = "High Risk"

    return render_template("result.html",
                           risk=round(hybrid_risk,2),
                           wqi=wqi,
                           ml=round(prob,2),
                           status=status)

@app.route("/guide")
def guide():
    return render_template("guide.html")

@app.route("/contaminants")
def contaminants():
    return render_template("contaminants.html")   

@app.route("/about_water")
def about_water():
    return render_template("about_water.html")

if __name__ == "__main__":
    import os

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))