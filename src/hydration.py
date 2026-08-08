def hydration_recommendation(weight, duration, water):

    recommended = round((weight * 0.035) + (duration * 0.5), 1)

    remaining = max(0, recommended - water)

    return recommended, remaining