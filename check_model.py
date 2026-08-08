import joblib

model = joblib.load("models/random_forest_model.pkl")

print("Model type:", type(model))
print("Number of trees:", len(model.estimators_))
print("Number of features:", model.n_features_in_)
print("Feature names:", getattr(model, "feature_names_in_", "Not available"))