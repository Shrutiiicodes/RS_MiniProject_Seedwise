import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("Crop_recommendation.csv")
df.head()

# Dataset structure
print(df.info())
print(df.describe())

# Check for missing values
print("\nMissing values:\n", df.isnull().sum())

# Class distribution
print("\nCrop distribution:\n", df['label'].value_counts())

plt.figure(figsize=(6,4))
sns.countplot(data=df, x='label', order=df['label'].value_counts().index)
plt.xticks(rotation=90)
plt.title('Crop Distribution')
plt.show()

# Correlation heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.drop('label', axis=1).corr(), annot=True, cmap="YlGnBu")
plt.title('Feature Correlation Heatmap')
plt.show()

# Boxplots for feature distribution
for feature in df.columns[:-1]:
    plt.figure(figsize=(8,6))
    sns.boxplot(x='label', y=feature, data=df)
    plt.xticks(rotation=90)
    plt.title(f'{feature} Distribution Across Crops')
    plt.show()

# Separate features and target
X = df.drop('label', axis=1)
y = df['label']

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Save label mapping for future use
label_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
print("Label Mapping:", label_mapping)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

print(f"Random Forest Accuracy: {accuracy_score(y_test, y_pred_rf)*100:.2f}%")

# Confusion Matrix
plt.figure(figsize=(10,8))
sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=False, cmap='Blues', cbar=True)
plt.title('Random Forest Confusion Matrix')
plt.show()

# Classification Report
print(classification_report(y_test, y_pred_rf, target_names=le.classes_))

models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Support Vector Machine": SVC(),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Naive Bayes": GaussianNB()
}

results = {}

for model_name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[model_name] = acc
    print(f"\n{model_name} Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

# Accuracy Comparison Plot
plt.figure(figsize=(10,6))
sns.barplot(x=list(results.keys()), y=list(results.values()))
plt.ylabel('Accuracy')
plt.xticks(rotation=45)
plt.title('Model Comparison')
plt.show()

for model_name, model in models.items():
    scores = cross_val_score(model, X, y_encoded, cv=5)
    print(f"{model_name} Cross-Validation Accuracy: {np.mean(scores)*100:.2f}% (+/- {np.std(scores)*100:.2f}%)")

# Train Naive Bayes Model
from sklearn.naive_bayes import GaussianNB

nb_model = GaussianNB()
nb_model.fit(X_train, y_train)

# Predict on test data
y_pred_nb = nb_model.predict(X_test)

# Evaluate performance
print(f"Naive Bayes Accuracy: {accuracy_score(y_test, y_pred_nb)*100:.2f}%")

# Confusion Matrix
plt.figure(figsize=(10,8))
sns.heatmap(confusion_matrix(y_test, y_pred_nb), annot=False, cmap='Blues', cbar=True)
plt.title('Naive Bayes Confusion Matrix')
plt.show()

# Classification Report
print(classification_report(y_test, y_pred_nb, target_names=le.classes_))

# Save the model
joblib.dump(nb_model, 'crop_recommendation_nb_model.pkl')
joblib.dump(le, 'label_encoder.pkl')

# Load model and label encoder
loaded_model = joblib.load('crop_recommendation_nb_model.pkl')
loaded_encoder = joblib.load('label_encoder.pkl')

def recommend_crop(input_data):
    input_array = np.array(input_data).reshape(1, -1)

    # If using scaling:
    # input_array = loaded_scaler.transform(input_array)

    prediction = loaded_model.predict(input_array)
    crop = loaded_encoder.inverse_transform(prediction)[0]
    return crop

# Calculate nutrient thresholds using percentiles
N_threshold_low = df['N'].quantile(0.25)
N_threshold_high = df['N'].quantile(0.75)

P_threshold_low = df['P'].quantile(0.25)
P_threshold_high = df['P'].quantile(0.75)

K_threshold_low = df['K'].quantile(0.25)
K_threshold_high = df['K'].quantile(0.75)

print(f"N thresholds: Low < {N_threshold_low}, High > {N_threshold_high}")
print(f"P thresholds: Low < {P_threshold_low}, High > {P_threshold_high}")
print(f"K thresholds: Low < {K_threshold_low}, High > {K_threshold_high}")

fertilizer_dict = {
    'N': {
        'low': 'Urea, Ammonium Sulfate',
        'high': 'Avoid nitrogen fertilizers'
    },
    'P': {
        'low': 'Single Super Phosphate (SSP), Diammonium Phosphate (DAP)',
        'high': 'Avoid phosphate fertilizers'
    },
    'K': {
        'low': 'Muriate of Potash (MOP), Sulfate of Potash (SOP)',
        'high': 'Avoid potash fertilizers'
    }
}

def recommend_fertilizer(N, P, K):
    recommendations = []

    if N < N_threshold_low:
        recommendations.append(f'Nitrogen is low: {fertilizer_dict["N"]["low"]}')
    elif N > N_threshold_high:
        recommendations.append(f'Nitrogen is high: {fertilizer_dict["N"]["high"]}')

    if P < P_threshold_low:
        recommendations.append(f'Phosphorus is low: {fertilizer_dict["P"]["low"]}')
    elif P > P_threshold_high:
        recommendations.append(f'Phosphorus is high: {fertilizer_dict["P"]["high"]}')

    if K < K_threshold_low:
        recommendations.append(f'Potassium is low: {fertilizer_dict["K"]["low"]}')
    elif K > K_threshold_high:
        recommendations.append(f'Potassium is high: {fertilizer_dict["K"]["high"]}')

    if not recommendations:
        return 'Nutrient levels are optimal. No additional fertilizers required.'

    return '\n'.join(recommendations)