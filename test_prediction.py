import joblib

from src.predictor import create_features


# =========================================================
# LOAD MODEL
# =========================================================

model = joblib.load(
    "models/random_forest_model.pkl"
)


# =========================================================
# TEST INPUT
# =========================================================

age = 25
gender = "Male"
weight = 70.0
height = 1.70

max_bpm = 180
avg_bpm = 140
resting_bpm = 70

duration = 1.0

workout_type = "Cardio"

fat = 20.0
water = 2.5
frequency = 3

experience = "Beginner"


# =========================================================
# AUTOMATIC FEATURES
# =========================================================

bmi = weight / (height ** 2)

hr_intensity = avg_bpm / max_bpm

met_map = {
    "Cardio": 7.0,
    "HIIT": 9.5,
    "Strength": 6.0,
    "Yoga": 3.0
}

base_met = met_map[workout_type]

effective_met = base_met * hr_intensity

hrr = max_bpm - resting_bpm

workout_efficiency = effective_met * duration

hydration_efficiency = water / duration


# =========================================================
# BMI CATEGORY
# =========================================================

if bmi < 18.5:
    bmi_category = "Underweight"

elif bmi < 25:
    bmi_category = "Normal"

elif bmi < 30:
    bmi_category = "Overweight"

else:
    bmi_category = "Obese"


# =========================================================
# AGE GROUP
# =========================================================

if age < 30:
    age_group = "Young"

elif age < 60:
    age_group = "Adult"

else:
    age_group = "Senior"


# =========================================================
# CREATE FEATURES
# =========================================================

input_data = create_features(

    age,
    gender,
    weight,
    height,
    max_bpm,
    avg_bpm,
    resting_bpm,
    duration,
    workout_type,
    fat,
    water,
    frequency,
    experience,
    bmi,
    base_met,
    hr_intensity,
    effective_met,
    hrr,
    workout_efficiency,
    hydration_efficiency,
    bmi_category,
    age_group
)


# =========================================================
# VALIDATION
# =========================================================

print("=" * 60)
print("PREDICTION FEATURE VALIDATION")
print("=" * 60)

print("\nFeature count:")
print(len(input_data.columns))

print("\nFeature names:")
for i, column in enumerate(input_data.columns, 1):
    print(f"{i}. {column}")


# =========================================================
# MODEL PREDICTION
# =========================================================

prediction = model.predict(input_data)

predicted_calories = float(prediction[0])


# =========================================================
# RESULT
# =========================================================

print("\n" + "=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

print(
    f"\n🔥 Predicted Calories Burned: "
    f"{predicted_calories:.2f} kcal"
)

print("\n✅ Prediction pipeline completed successfully.")