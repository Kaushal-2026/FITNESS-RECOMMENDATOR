from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load models & columns
diet_model = joblib.load("diet_model.pkl")
workout_model = joblib.load("workout_model.pkl")
model_columns = joblib.load("model_columns.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    diet_plan = None
    workout_plan = None

    if request.method == "POST":
        try:
            # Get form inputs
            age = int(request.form["age"])
            height = int(request.form["height"])
            weight = int(request.form["weight"])
            gender = request.form["gender"]
            activity = request.form["activity"]
            goal = request.form["goal"]

            # Convert to dataframe
            input_df = pd.DataFrame([{
                "age": age,
                "height": height,
                "weight": weight,
                "gender": gender,
                "activity": activity,
                "goal": goal
            }])

            # One-hot encode
            input_encoded = pd.get_dummies(input_df)
            input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)

            # Predict
            diet_raw = diet_model.predict(input_encoded)[0]
            workout_raw = workout_model.predict(input_encoded)[0]

            # Full-day diet plan
            meals = diet_raw.split('|')
            diet_plan = [
                f"Morning (7-9 AM): {meals[0].strip()} + 1 glass water",
                f"Mid-morning (10-11 AM): {meals[1].strip()} + 5 almonds",
                f"Lunch (12-2 PM): {meals[2].strip()} + salad",
                f"Evening (4-5 PM): {meals[3].strip()} + green tea",
                f"Dinner (7-9 PM): {meals[4].strip()} + 1 cup soup",
                f"Before bed (9-10 PM): Optional warm milk or herbal tea"
            ]

            # Full-day workout plan with time-based schedule
            workouts = workout_raw.split('+')
            workout_plan = [
                f"Morning (6-7 AM): {workouts[0].strip()} for warm-up",
                f"Late Morning (10-11 AM): Light stretching/core exercises",
                f"Afternoon (2-3 PM): Optional cardio if energy permits",
                f"Evening (5-6 PM): {workouts[1].strip()} for strength & flexibility",
                f"Night (8-9 PM): Cool-down stretching & relaxation"
            ]

        except Exception as e:
            return f"Error: {e}"

    return render_template("index.html", diet=diet_plan, workout=workout_plan)

if __name__ == "__main__":
    app.run(debug=True)
