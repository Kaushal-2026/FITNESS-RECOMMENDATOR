import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib

# Load dataset
df = pd.read_csv("fitness_dataset.csv")

# Features (X) and Labels (y)
X = df[["age", "height", "weight", "gender", "activity", "goal"]]
y_diet = df["diet"]
y_workout = df["workout"]

# One-hot encode categorical variables (gender, activity, goal)
X_encoded = pd.get_dummies(X)

# Split dataset
X_train, X_test, y_train_d, y_test_d = train_test_split(X_encoded, y_diet, test_size=0.2, random_state=42)
_, _, y_train_w, y_test_w = train_test_split(X_encoded, y_workout, test_size=0.2, random_state=42)

# Train diet model
diet_model = DecisionTreeClassifier()
diet_model.fit(X_train, y_train_d)

# Train workout model
workout_model = DecisionTreeClassifier()
workout_model.fit(X_train, y_train_w)

# Save models and columns
joblib.dump(diet_model, "diet_model.pkl")
joblib.dump(workout_model, "workout_model.pkl")
joblib.dump(X_encoded.columns, "model_columns.pkl")

print("✅ Models trained and saved successfully!")
