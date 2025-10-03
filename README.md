# 🚗 Car Price Prediction - Flask Web App

This is a Flask web application that predicts the selling price of a car using a trained machine learning model.  
It supports both a **web interface** and a **JSON API endpoint**.

---

## 📂 Project Structure

```
CarPricePrediction/
│
├── app.py                             # Flask app (main entry point)
├── car data.csv                       # Raw data file
├── Car_Price_Predicted_trained_model.pkl  # Trained ML model (pickle)
├── requirements.txt                   # Python dependencies
├── Procfile                           # (for Render) Gunicorn start command
├── README.md                          # Project documentation
│
└── templates/
    └── index.html                     # Web UI template
```

---

## ⚙️ Setup (Local Development)

1. **Clone the repository**:

```bash
git clone https://github.com/Bharath-BVR/Car-Price-Prediction.git
cd CarPricePrediction
```

2. **Create and activate a virtual environment** (recommended):

```bash
python -m venv venv
# Activate:
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate
```

3. **Install dependencies**:

```bash
pip install -r requirements.txt
```

4. **Run the app locally**:

```bash
python app.py
```

Open your browser at: `http://127.0.0.1:5000`

---

## 🖥️ Web Interface Usage

- Fill in the form fields (Year, Price, Kms, Owner, Fuel Type, Seller Type, Transmission).
- Click **Calculate Price**.
- The predicted selling price will appear below the form.

---

## 📝 JSON API Usage

You can also call the model directly via JSON.  
Endpoint: `POST /predict`

### Example Python client (`model.py`):

```python
import requests

url = "http://127.0.0.1:5000/predict"  # or your deployed URL on Render
data = {
    "Year": 2017,
    "Present_Price": 5.59,
    "Kms_Driven": 27000,
    "Owner": 0,
    "Fuel_Type": "Petrol",
    "Seller_Type": "Dealer",
    "Transmission": "Manual"
}

resp = requests.post(url, json=data)
print(resp.json())
```

### Example response:

```json
{
  "prediction": 4.55,
  "status": "approved"
}
```

- `prediction`: predicted selling price (in lakhs)
- `status`: `"approved"` if price > 0 else `"rejected"`

---

## ⚡ Deploying to Render

1. Push your code to GitHub.
2. Create a new **Web Service** on [Render](https://render.com/).
3. Connect your GitHub repo.
4. Add these files to your repo (if not already):
   - `requirements.txt`  
   - `Procfile` with content:
     ```
     web: gunicorn app:app
     ```
5. Set the Start Command in Render to `gunicorn app:app`.
6. Deploy — Render will build and run your app automatically.
7. Once live, your API endpoint will be `https://your-service-name.onrender.com/predict`.

---

## 🧑‍💻 Development Notes

- The trained model file `Car_Price_Predicted_trained_model.pkl` must be included in the root folder of the repo.
- In `app.py`, the app will run on the port provided by Render:
  ```python
  port = int(os.environ.get("PORT", 5000))
  app.run(host="0.0.0.0", port=port)
  ```
- The features passed to the model in `/predict` match exactly the order used during training.

---

## 📦 Requirements

```
Flask==2.3.2
requests==2.31.0
numpy==1.26.4
scikit-learn==1.3.2
gunicorn==21.2.0
```

---

## 🔧 Extracting Data from JSON Requests

The `predict` endpoint automatically detects JSON requests:

```python
if request.is_json:
    input_data = request.get_json()
    Year = int(input_data['Year'])
    Present_Price = float(input_data['Present_Price'])
    Kms_Driven = float(input_data['Kms_Driven'])
    Owner = int(input_data['Owner'])
    Fuel = input_data['Fuel_Type']
    Seller = input_data['Seller_Type']
    Transmission = input_data['Transmission']
```

So you don’t need to do anything special on the client side except send `json=data` in your POST request.

---

## ✅ Summary

- Use the **form** at `/` for manual predictions.
- Use the **API** at `/predict` for JSON predictions.
- Works locally with `python app.py` or in production with `gunicorn app:app`.

Enjoy predicting car prices 🚀
