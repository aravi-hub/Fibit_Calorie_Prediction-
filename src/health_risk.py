def health_risk_detector(bmi, hr_intensity, water):

    if bmi >= 30:
        risk = "High"
        color = "error"
        advice = "Reduce body weight through regular exercise and a balanced diet."

    elif bmi >= 25:
        risk = "Moderate"
        color = "warning"
        advice = "Maintain regular workouts and monitor your calorie intake."

    else:
        risk = "Low"
        color = "success"
        advice = "Great! Continue maintaining your healthy lifestyle."

    if water < 2.5:
        advice += "\n\n💧 Increase your daily water intake."

    if hr_intensity > 0.90:
        advice += "\n\n❤️ High workout intensity detected. Ensure adequate recovery."

    return risk, color, advice