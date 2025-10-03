from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
from datetime import datetime

app = Flask(__name__)

# Load your trained model
model = pickle.load(open('Car_Price_Predicted_trained_model.pkl', 'rb'))


@app.route('/', methods=['GET'])
def Home():
    return render_template('index.html')


@app.route("/predict", methods=['POST'])
def predict():
    """
    Unified endpoint:
    - If called from HTML form, return render_template
    - If called from JSON (API), return JSON
    """
    try:
        # Detect whether this is a JSON API call or a form submit
        if request.is_json:
            # JSON input
            input_data = request.get_json()

            Year = int(input_data['Year'])
            Present_Price = float(input_data['Present_Price'])
            Kms_Driven = float(input_data['Kms_Driven'])
            Owner = int(input_data['Owner'])
            Fuel = input_data['Fuel_Type']
            Seller = input_data['Seller_Type']
            Transmission = input_data['Transmission']

        else:
            # Form input
            Year = int(request.form['Year'])
            Present_Price = float(request.form['Present_Price'])
            Kms_Driven = float(request.form['Kms_Driven'])
            Owner = int(request.form['Owner'])
            Fuel = request.form['Fuel_Type_Petrol']
            Seller = request.form['Seller_Type_Individual']
            Transmission = request.form['Transmission_Mannual']

        # --- Feature Engineering exactly as training ---
        # (no log transform of Kms_Driven)
        Kms_Driven2 = Kms_Driven

        # Fuel Type (model has Fuel_Type_Diesel and Fuel_Type_Petrol)
        Fuel_Type_Diesel = 1 if Fuel == 'Diesel' else 0
        Fuel_Type_Petrol = 1 if Fuel == 'Petrol' else 0

        # Car age (model trained on 'no_year')
        current_year = datetime.now().year
        no_year = current_year - Year

        # Seller Type
        Seller_Type_Individual = 1 if Seller == 'Individual' else 0

        # Transmission
        Transmission_Manual = 1 if Transmission == 'Manual' else 0

        # Features order must match training dataset exactly
        features = [[
            Present_Price,
            Kms_Driven2,
            Owner,
            no_year,
            Fuel_Type_Diesel,
            Fuel_Type_Petrol,
            Seller_Type_Individual,
            Transmission_Manual
        ]]

        prediction = model.predict(features)
        output = round(prediction[0], 2)

        # Response
        if request.is_json:
            return jsonify({
                "prediction": output,
                "status": "approved" if output > 0 else "rejected"
            })
        else:
            if output < 0:
                return render_template('index.html', prediction_text="Sorry you cannot sell this car")
            else:
                # Only pass the numeric value to template
                return render_template('index.html', prediction_text=f"{output}")

    except Exception as e:
        if request.is_json:
            return jsonify({"error": str(e)}), 400
        else:
            return render_template('index.html', prediction_text=f"Error: {str(e)}")


if __name__ == "__main__":
    print("🚀 Flask app running on http://127.0.0.1:5001")
    app.run(host="0.0.0.0", port=5001, debug=True)
