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
    fat_percentage,
    water,
    frequency,
    experience
):

    data = {
        "Age": [age],
        "Gender": [gender],
        "Weight (kg)": [weight],
        "Height (m)": [height],
        "Max_BPM": [max_bpm],
        "Avg_BPM": [avg_bpm],
        "Resting_BPM": [resting_bpm],
        "Session_Duration (hours)": [duration],
        "Workout_Type": [workout_type],
        "Fat_Percentage": [fat_percentage],
        "Water_Intake (liters)": [water],
        "Workout_Frequency (days/week)": [frequency],
        "Experience_Level": [experience]
    }


    df = pd.DataFrame(data)


    # Convert categorical values
    df = pd.get_dummies(df)


    return df