from flask import Flask, request, render_template, Response
import pandas as pd
import joblib
import io
import os  # Used to check for existing file paths
from datetime import datetime

app = Flask(__name__)

# Load model and preprocessor artifacts
model = joblib.load("artifacts/model.pkl")
preprocessor = joblib.load("artifacts/preprocessor.pkl")

severity_map = {
    "P0": "Critical",
    "P1": "High",
    "P2": "Medium",
    "P3": "Low"
}

# Name of the master CSV file where all logs are permanently appended
MASTER_CSV_FILE = "all_predictions.csv"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Extract form values with default fallbacks
    service = request.form.get("service", "payment-service")
    error = request.form.get("error", "timeout")
    root = request.form.get("root", "database")
    lang = request.form.get("lang", "python")
    trace = request.form.get("trace", "yes")
    recovery = request.form.get("recovery", "restart")
    affected = int(request.form.get("affected", 5000))
    ttrs = int(request.form.get("ttrs", 240))

    # Structure data into a DataFrame for the preprocessing pipeline
    sample = pd.DataFrame({
        "service": [service],
        "error": [error],
        "root": [root],
        "lang": [lang],
        "trace": [trace],
        "recovery": [recovery],
        "affected": [affected],
        "ttrs": [ttrs]
    })

    # Transform inputs and run model inference
    transformed = preprocessor.transform(sample)
    prediction = model.predict(transformed)[0]
    probs = model.predict_proba(transformed)[0]

    # Structure class probabilities for confidence bar rendering
    confidence = [
        {"class": cls, "prob": round(prob * 100, 2)}
        for cls, prob in zip(model.classes_, probs)
    ]

    severity_label = severity_map.get(prediction, "Unknown")

    # ------------------ FEATURE: LOCAL AUTOMATIC DATA LOGGING ------------------
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    new_record = {
        "Prediction_Timestamp": current_time,
        "Service": service,
        "Error": error,
        "Root_Cause": root.title(),
        "Language": lang.title(),
        "Trace_Available": trace.title(),
        "Recovery_Action": recovery,
        "Affected_Users": affected,
        "TTRS_Minutes": ttrs,
        "Predicted_Severity": prediction.upper(),
        "Severity_Label": severity_label.title()
    }
    
    df_new = pd.DataFrame([new_record])
    
    # If the file doesn't exist, create it with headers; otherwise, append records without re-writing headers
    if not os.path.exists(MASTER_CSV_FILE):
        df_new.to_csv(MASTER_CSV_FILE, index=False)
    else:
        df_new.to_csv(MASTER_CSV_FILE, mode='a', header=False, index=False)
    # ---------------------------------------------------------------------------

    return render_template(
        "result.html",
        prediction=prediction,
        severity_label=severity_label,
        confidence=confidence,
        inputs=sample.to_dict(orient="records")[0]
    )

@app.route("/download_csv", methods=["POST"])
def download_csv():
    # Generate on-demand CSV stream for direct browser downloads
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    data = {
        "Prediction_Timestamp": [current_time],
        "Service": [str(request.form.get("service"))],
        "Error": [str(request.form.get("error"))],
        "Root_Cause": [str(request.form.get("root")).title()],
        "Language": [str(request.form.get("lang")).title()],
        "Trace_Available": [str(request.form.get("trace")).title()],
        "Recovery_Action": [str(request.form.get("recovery"))],
        "Affected_Users": [int(request.form.get("affected", 0))],
        "TTRS_Minutes": [int(request.form.get("ttrs", 0))],
        "Predicted_Severity": [str(request.form.get("prediction")).upper()],
        "Severity_Label": [str(request.form.get("severity_label")).title()]
    }
    
    df = pd.DataFrame(data)
    
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-disposition": "attachment; filename=incident_prediction.csv"}
    )

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)