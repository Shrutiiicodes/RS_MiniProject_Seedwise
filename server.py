# import joblib
# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import numpy as np

# app = Flask(__name__)
# CORS(app)

# # After training and fitting models
# with open('best_crop_model.pkl', 'wb') as f:
#     pickle.dump(crop_model, f)
# with open('scaler_crop.pkl', 'wb') as f:
#     pickle.dump(crop_scaler, f)
# with open('labelencoder_crop.pkl', 'wb') as f:
#     pickle.dump(crop_labelenc, f)

# @app.route('/')
# def home():
#     return 'API Server is Running. POST to /predict for predictions.'

# @app.route('/predict', methods=['POST'])
# def predict():
#     data = request.json
#     features = [[
#         data['N'],
#         data['P'],
#         data['K'],
#         data['temperature'],
#         data['humidity'],
#         data['ph'],
#         data['rainfall']
#     ]]

#     features_scaled_crop = crop_scaler.transform(features)
#     crop_pred_encoded = crop_model.predict(features_scaled_crop)
#     crop_pred = crop_label_enc.inverse_transform(crop_pred_encoded)[0]

#     features_scaled_fert = fert_scaler.transform(features)
#     fert_pred_encoded = fert_model.predict(features_scaled_fert)
#     fert_pred = fert_label_enc.inverse_transform(fert_pred_encoded)[0]

#     return jsonify({
#         'recommended_crop': crop_pred,
#         'recommended_fertilizer': fert_pred
#     })

# if __name__ == '__main__':
#     app.run(debug=True)

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load model and label encoder
model = joblib.load('crop_recommendation_nb_model.pkl')
label_encoder = joblib.load('label_encoder.pkl')

# Load fertilizer dataset for recommendation logic
df = pd.read_csv('Crop_with_Nutrient_Status_and_Fertilizer.csv')

# Calculate percentile thresholds for nutrients
N_low, N_high = df['N'].quantile(0.25), df['N'].quantile(0.75)
P_low, P_high = df['P'].quantile(0.25), df['P'].quantile(0.75)
K_low, K_high = df['K'].quantile(0.25), df['K'].quantile(0.75)

fert_dict = {
    'Nlow': ['Urea', 'Ammonium Sulfate'],
    'Nhigh': ['Avoid nitrogen fertilizers'],
    'Plow': ['Single Super Phosphate (SSP)', 'Diammonium Phosphate (DAP)'],
    'Phigh': ['Avoid phosphate fertilizers'],
    'Klow': ['Muriate of Potash (MOP)', 'Sulfate of Potash (SOP)'],
    'Khigh': ['Avoid potash fertilizers']
}

def recommend_fertilizer(N, P, K):
    recs = []
    if N < N_low:
        recs.extend(fert_dict['Nlow'])
    elif N > N_high:
        recs.append(fert_dict['Nhigh'][0])
    if P < P_low:
        recs.extend(fert_dict['Plow'])
    elif P > P_high:
        recs.append(fert_dict['Phigh'][0])
    if K < K_low:
        recs.extend(fert_dict['Klow'])
    elif K > K_high:
        recs.append(fert_dict['Khigh'][0])
    if not recs:
        return ['Nutrient levels are optimal. No additional fertilizers required.']
    return list(set(recs))

@app.route('/')
def home():
    return "API Server is Running. POST to /predict for predictions."

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    features = np.array([
        data.get('N', 0),
        data.get('P', 0),
        data.get('K', 0),
        data.get('temperature', 0),
        data.get('humidity', 0),
        data.get('pH', 0),
        data.get('rainfall', 0)
    ]).reshape(1, -1)

    pred_encoded = model.predict(features)[0]
    predicted_crop = label_encoder.inverse_transform([pred_encoded])[0]

    fertilizer_recs = recommend_fertilizer(data.get('N', 0), data.get('P', 0), data.get('K', 0))

    return jsonify({
        'crop': predicted_crop,
        'fertilizers': fertilizer_recs
    })

if __name__ == '__main__':
    app.run(debug=True)