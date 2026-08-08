def calculate_fitness_score(calories, bmi, duration, water, hr_intensity):

    score = 0

    # Calories (30 Marks)
    if calories >= 500:
        score += 30
    elif calories >= 350:
        score += 25
    elif calories >= 200:
        score += 18
    else:
        score += 10

    # BMI (20 Marks)
    if 18.5 <= bmi <= 24.9:
        score += 20
    elif 25 <= bmi <= 29.9:
        score += 15
    elif bmi < 18.5:
        score += 12
    else:
        score += 8

    # Workout Duration (20 Marks)
    if duration >= 1:
        score += 20
    elif duration >= 0.75:
        score += 15
    else:
        score += 10

    # Water Intake (15 Marks)
    if water >= 3:
        score += 15
    elif water >= 2:
        score += 10
    else:
        score += 5

    # Heart Rate Intensity (15 Marks)
    if hr_intensity >= 0.75:
        score += 15
    elif hr_intensity >= 0.60:
        score += 10
    else:
        score += 5

    score = min(score, 100)

    if score >= 90:
        status = "🏆 Excellent"
    elif score >= 75:
        status = "💪 Good"
    elif score >= 60:
        status = "🙂 Average"
    else:
        status = "⚠ Needs Improvement"

    return score, status