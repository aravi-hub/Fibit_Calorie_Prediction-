def generate_ai_coach(
    calories,
    bmi,
    duration,
    water,
    experience,
    cluster_name
):
    """
    Generate personalized fitness advice.
    """

    advice = []

    # Workout Performance
    if calories >= 500:
        advice.append("🔥 Excellent workout! You burned a high number of calories.")
    elif calories >= 300:
        advice.append("✅ Good workout. Keep maintaining your consistency.")
    else:
        advice.append("⚠ Try increasing workout duration or intensity.")

    # BMI Advice
    if bmi >= 30:
        advice.append("⚠ Your BMI is high. Focus on gradual weight reduction.")
    elif bmi < 18.5:
        advice.append("⚠ Your BMI is low. Increase healthy calorie intake.")
    else:
        advice.append("✅ Your BMI is within the healthy range.")

    # Hydration Advice
    if water < 2.5:
        advice.append("💧 Drink at least 3 litres of water today.")
    else:
        advice.append("💧 Great hydration level. Keep it up.")

    # Workout Duration
    if duration < 0.5:
        advice.append("🏃 Increase workout duration to improve calorie burn.")
    else:
        advice.append("🏃 Your workout duration is good.")

    # Experience Level
    if experience == 0:
        advice.append("🌱 Beginner: Focus on consistency before increasing intensity.")
    elif experience == 1:
        advice.append("💪 Intermediate: Add strength training twice a week.")
    else:
        advice.append("🏆 Advanced: Include recovery and mobility sessions.")

    # Cluster-based Advice
    advice.append(f"📊 Workout Category: {cluster_name}")

    return advice
