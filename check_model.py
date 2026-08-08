import joblib

model = joblib.load(
    "models/random_forest_model.pkl"
)

print("=" * 50)
print("MODEL FEATURE VALIDATION")
print("=" * 50)

# Number of features expected by model
print(
    "Number of features expected:",
    model.n_features_in_
)

# Feature names, if available
if hasattr(model, "feature_names_in_"):

    print("\nFeature names used during training:")

    for i, feature in enumerate(
        model.feature_names_in_,
        start=1
    ):
        print(f"{i}. {feature}")

else:

    print(
        "\n⚠️ Model does not contain "
        "feature_names_in_."
    )

print("=" * 50)