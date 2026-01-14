from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Get base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model and scaler safely
model = pickle.load(open(os.path.join(BASE_DIR, "best_model (2).pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "scaler (3).pkl"), "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    try:
        # Get form values (ALL are numeric now)
        carat = float(request.form['carat'])
        cut = int(request.form['cut'])
        color = int(request.form['color'])
        clarity = int(request.form['clarity'])
        depth = float(request.form['depth'])
        table = float(request.form['table'])
        x = float(request.form['x'])
        y = float(request.form['y'])
        z = float(request.form['z'])

        # Arrange features in correct order
        features = np.array([[carat, cut, color, clarity, depth, table, x, y, z]])

        # Scale features
        scaled_features = scaler.transform(features)

        # Predict price
        prediction = model.predict(scaled_features)[0]

        return render_template(
            'index.html',
            prediction_text=f"Estimated Diamond Price: ₹ {int(prediction)}"
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f"Error: {str(e)}"
        )

if __name__ == "__main__":
    app.run(debug=True)