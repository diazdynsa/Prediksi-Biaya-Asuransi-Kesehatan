from flask import Flask, render_template, request
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load Model dan 2 Scaler (X dan y) yang dibikin dari train.py
model = load_model('model/bp_model.keras')
scaler_X = joblib.load('model/scaler_X.pkl')
scaler_y = joblib.load('model/scaler_y.pkl')

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil data input dari HTML Form
        features = [
            float(request.form['age']),
            float(request.form['sex']),
            float(request.form['bmi']),
            float(request.form['children']),
            float(request.form['smoker'])
        ]
        
        # Proses input untuk prediksi
        input_data = np.array([features])
        input_scaled = scaler_X.transform(input_data)
        
        predicted_scaled = model.predict(input_scaled)
        
        # Kembalikan tebakan yang kena scaling jadi angka normal (Dollar USD)
        predicted_actual = scaler_y.inverse_transform(predicted_scaled)[0][0]
        
        # Konversi ke mata uang biar rapi
        harga_usd = round(predicted_actual, 2)
        harga_idr = "{:,.0f}".format(harga_usd * 15500).replace(',', '.') # Asumsi kurs Rp 15.500
            
        return render_template('index.html', usd=harga_usd, idr=harga_idr, inputs=features)
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)