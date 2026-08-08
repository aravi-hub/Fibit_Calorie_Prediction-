import pandas as pd


def create_features(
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
):

    # Gender
    gender = 1 if gender == "Male" else 0

    # Workout Type
    workout_map = {
        "Cardio": 0,
        "HIIT": 1,
        "Strength": 2,
        "Yoga": 3
    }

    workout_type = workout_map[workout_type]

    # Experience Level
    exp_map = {
        "Beginner": 0,
        "Intermediate": 1,
        "Advanced": 2
    }

    experience = exp_map[experience]

    # BMI Category
    bmi_map = {
        "Underweight": 0,
        "Normal": 1,
        "Overweight": 2,
        "Obese": 3
    }

    bmi_category = bmi_map[bmi_category]

    # Age Group
    age_map = {
        "Young": 0,
        "Adult": 1,
        "Senior": 2
    }

    age_group = age_map[age_group]

    data = [[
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
    ]]

    columns = [
        "Age",
        "Gender",
        "Weight (kg)",
        "Height (m)",
        "Max_BPM",
        "Avg_BPM",
        "Resting_BPM",
        "Session_Duration (hours)",
        "Workout_Type",
        "Fat_Percentage",
        "Water_Intake (liters)",
        "Workout_Frequency (days/week)",
        "Experience_Level",
        "BMI",
        "Base_MET",
        "HR_Intensity",
        "Effective_MET",
        "Heart_Rate_Reserve",
        "Workout_Efficiency",
        "Hydration_Efficiency",
        "BMI_Category",
        "Age_Group"
    ]

    return pd.DataFrame(
        data,
        columns=columns
    )