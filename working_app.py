import json, os, pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string
from sklearn.linear_model import LinearRegression

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COLUMNS_PATH = os.path.join(BASE_DIR, "datafiles", "columns.json")
MODEL_PATH = os.path.join(BASE_DIR, "datafiles", "model")
CSV_PATH = os.path.join(BASE_DIR, "datafiles", "processed.csv")

with open(COLUMNS_PATH, "r") as f:
    data_columns = json.load(f)["data"]
locations = data_columns[3:]

def load_or_train_model():
    try:
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        print("Pickle load failed, training LinearRegression fallback:", e)
        df = pd.read_csv(CSV_PATH)
        df.columns = [c.lower() for c in df.columns]
        X = df[data_columns].values
        y = df["price"].values
        m = LinearRegression()
        m.fit(X, y)
        return m

model = load_or_train_model()

HTML = """<!DOCTYPE html>
<html lang=en>
<head>
<meta charset=UTF-8>
<meta name=viewport content=width=device-width,initial-scale=1.0>
<title>Bengaluru House Price Prediction</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;background:#f4f7f9;color:#1f2937;margin:0;padding:40px 16px;display:flex;justify-content:center}
.card{background:#fff;border-radius:12px;box-shadow:0 4px 20px rgba(0,0,0,.08);padding:32px;max-width:440px;width:100%}
h1{font-size:1.5rem;margin:0 0 8px;color:#111827;text-align:center}
.sub{font-size:.9rem;color:#6b7280;text-align:center;margin:0 0 24px}
label{display:block;font-weight:600;font-size:.9rem;margin-bottom:6px;color:#374151}
input,select{width:100%;padding:10px 12px;border:1px solid #d1d5db;border-radius:8px;font-size:1rem;margin-bottom:16px;box-sizing:border-box}
button{width:100%;padding:12px;background:#2563eb;color:#fff;border:none;border-radius:8px;font-size:1rem;font-weight:600;cursor:pointer}
button:hover{background:#1d4ed8}
#result{margin-top:20px;padding:14px;border-radius:8px;background:#ecfdf5;color:#065f46;font-weight:700;font-size:1.15rem;text-align:center;display:none}
#error{margin-top:20px;padding:14px;border-radius:8px;background:#fef2f2;color:#991b1b;font-size:.95rem;text-align:center;display:none}
</style>
</head>
<body>
<div class=card>
<h1>Bengaluru House Price Prediction</h1>
<p class=sub>Enter property details to estimate price</p>
<label for=sqft>Square Feet</label>
<input type=number id=sqft value=1200 min=300 step=50>
<label for=bhk>BHK</label>
<input type=number id=bhk value=2 min=1 max=16>
<label for=bath>Bath</label>
<input type=number id=bath value=2 min=1 max=16>
<label for=location>Location</label>
<select id=location>{% for loc in locations %}<option value="{{ loc }}">{{ loc.title() }}</option>{% endfor %}</select>
<button id=estimateBtn onclick=estimatePrice()>Estimate Price</button>
<div id=result></div>
<div id=error></div>
</div>
<script>
async function estimatePrice(){
const resDiv=document.getElementById("result"),errDiv=document.getElementById("error");
resDiv.style.display="none";errDiv.style.display="none";
const payload={total_sqft:parseFloat(document.getElementById("sqft").value),bhk:parseInt(document.getElementById("bhk").value),bath:parseInt(document.getElementById("bath").value),location:document.getElementById("location").value};
try{
const resp=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
const data=await resp.json();
if(!resp.ok)throw new Error(data.error||"Prediction failed");
resDiv.textContent="Estimated Price: "+data.estimated_price+" Lakhs";
resDiv.style.display="block";
}catch(err){errDiv.textContent=err.message;errDiv.style.display="block";}
}
</script>
</body>
</html>"""

@app.route("/")
def home():
    return render_template_string(HTML, locations=locations)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    x = np.zeros(len(data_columns))
    x[0] = float(data["total_sqft"])
    x[1] = int(data["bath"])
    x[2] = int(data["bhk"])
    loc = str(data.get("location", "")).lower()
    if loc in data_columns:
        x[data_columns.index(loc)] = 1
    pred = round(float(model.predict([x])[0]), 2)
    return jsonify({"estimated_price": pred})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
