from flask import Flask, request, jsonify
from flask_cors import CORS  # For development - allow frontend requests
from sklearn.ensemble import RandomForestRegressor
import numpy as np

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Synthetic data for model training
np.random.seed(42)
ages = np.random.randint(2, 12, 200)  # Ages 2-11
error_counts = np.random.randint(1, 6, 200)  # 1-5 errors
frequencies = np.random.randint(1, 6, 200)  # 1-5 sessions/week
X = np.column_stack((ages, error_counts, frequencies))

# Simulated mastery %: higher age/freq = better, more errors = worse
y = 100 * (1 / (1 + np.exp(-(ages/3 - error_counts/2 + frequencies/2 - 3)))) + np.random.normal(0, 5, 200)
y = np.clip(y, 0, 100)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    age = data.get('age', 5)
    errors = len(data.get('errors', []))
    frequency = data.get('frequency', 3)
    
    features = np.array([[age, errors, frequency]])
    prediction = model.predict(features)[0]
    
    return jsonify({
        'mastery_likelihood': round(prediction, 1),
        'message': f'{round(prediction, 1)}% estimated mastery likelihood in next 12 months'
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)