import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


# =========================================================
# PERFORM K-MEANS CLUSTERING + PCA
# =========================================================

def perform_clustering(df, n_clusters=4):

    # -----------------------------------------------------
    # Features used for workout pattern clustering
    # -----------------------------------------------------

    features = [
        "Calories_Burned (kcal)",
        "BMI",
        "Avg_BPM",
        "Session_Duration (hours)",
        "Water_Intake (liters)",
        "Base_MET",
        "Effective_MET",
        "HR_Intensity"
    ]

    # -----------------------------------------------------
    # Check required columns
    # -----------------------------------------------------

    missing_columns = [
        column for column in features
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing clustering columns: {missing_columns}"
        )

    # -----------------------------------------------------
    # Select clustering features
    # -----------------------------------------------------

    clustering_data = df[features].copy()

    # -----------------------------------------------------
    # Handle missing values
    # -----------------------------------------------------

    clustering_data = clustering_data.fillna(
        clustering_data.median(numeric_only=True)
    )

    # -----------------------------------------------------
    # Standardization
    # -----------------------------------------------------

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(
        clustering_data
    )

    # -----------------------------------------------------
    # K-Means Clustering
    # -----------------------------------------------------

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    clusters = kmeans.fit_predict(
        scaled_data
    )

    # -----------------------------------------------------
    # Create clustered dataframe
    # -----------------------------------------------------

    clustered_df = df.copy()

    clustered_df["Workout_Cluster"] = clusters

    # -----------------------------------------------------
    # PCA - Reduce features to 2 dimensions
    # -----------------------------------------------------

    pca = PCA(
        n_components=2
    )

    pca_result = pca.fit_transform(
        scaled_data
    )

    # -----------------------------------------------------
    # Add PCA components
    # -----------------------------------------------------

    clustered_df["PCA1"] = pca_result[:, 0]

    clustered_df["PCA2"] = pca_result[:, 1]

    # -----------------------------------------------------
    # Explained variance
    # -----------------------------------------------------

    explained_variance = (
        pca.explained_variance_ratio_
    )

    # -----------------------------------------------------
    # Return ONLY TWO values
    # -----------------------------------------------------

    return (
        clustered_df,
        explained_variance
    )


# =========================================================
# GET CLUSTER SUMMARY
# =========================================================

def get_cluster_summary(clustered_df):

    summary = (
        clustered_df
        .groupby("Workout_Cluster")
        .agg(

            Workout_Sessions=(
                "Workout_Cluster",
                "count"
            ),

            Avg_Calories=(
                "Calories_Burned (kcal)",
                "mean"
            ),

            Avg_BMI=(
                "BMI",
                "mean"
            ),

            Avg_BPM=(
                "Avg_BPM",
                "mean"
            ),

            Avg_Duration=(
                "Session_Duration (hours)",
                "mean"
            ),

            Avg_Water=(
                "Water_Intake (liters)",
                "mean"
            ),

            Avg_MET=(
                "Effective_MET",
                "mean"
            )
        )
        .reset_index()
    )

    return summary


# =========================================================
# ASSIGN HUMAN-READABLE CLUSTER NAMES
# =========================================================

def assign_cluster_names(cluster_summary):

    cluster_names = {}

    # -----------------------------------------------------
    # Sort clusters based on average calories
    # -----------------------------------------------------

    sorted_clusters = (
        cluster_summary
        .sort_values("Avg_Calories")
        ["Workout_Cluster"]
        .tolist()
    )

    # -----------------------------------------------------
    # Assign names based on workout intensity
    # -----------------------------------------------------

    if len(sorted_clusters) >= 1:

        cluster_names[
            sorted_clusters[0]
        ] = "Light Activity"


    if len(sorted_clusters) >= 2:

        cluster_names[
            sorted_clusters[1]
        ] = "Balanced Fitness"


    if len(sorted_clusters) >= 3:

        cluster_names[
            sorted_clusters[2]
        ] = "Endurance Performer"


    if len(sorted_clusters) >= 4:

        cluster_names[
            sorted_clusters[3]
        ] = "High Intensity Athlete"


    return cluster_names


# =========================================================
# CLUSTER-WISE FITNESS RECOMMENDATIONS
# =========================================================

def get_cluster_recommendation(pattern):

    recommendations = {

        # -------------------------------------------------
        # High Intensity Athlete
        # -------------------------------------------------

        "High Intensity Athlete": {

            "title":
                "High Intensity Training Pattern",

            "advice": [

                "🔥 Maintain proper recovery after intense workouts.",

                "💧 Increase hydration during longer sessions.",

                "🛌 Include sufficient recovery periods.",

                "❤️ Monitor heart-rate intensity."
            ]
        },

        # -------------------------------------------------
        # Endurance Performer
        # -------------------------------------------------

        "Endurance Performer": {

            "title":
                "Endurance Training Pattern",

            "advice": [

                "🏃 Continue endurance-based workouts.",

                "💧 Maintain consistent hydration.",

                "🍎 Maintain adequate nutrition.",

                "🛌 Prioritize recovery."
            ]
        },

        # -------------------------------------------------
        # Light Activity
        # -------------------------------------------------

        "Light Activity": {

            "title":
                "Light Activity Pattern",

            "advice": [

                "🚶 Gradually increase workout duration.",

                "🔥 Add moderate-intensity workouts.",

                "💪 Improve workout consistency.",

                "📈 Progress gradually."
            ]
        },

        # -------------------------------------------------
        # Balanced Fitness
        # -------------------------------------------------

        "Balanced Fitness": {

            "title":
                "Balanced Fitness Pattern",

            "advice": [

                "⚖️ Maintain your current workout balance.",

                "🏋️ Include strength and cardio training.",

                "💧 Maintain proper hydration.",

                "📈 Continue consistent training."
            ]
        }
    }

    # -----------------------------------------------------
    # Return matching recommendation
    # -----------------------------------------------------

    return recommendations.get(

        pattern,

        {

            "title":
                "General Fitness",

            "advice": [

                "💪 Maintain regular physical activity.",

                "💧 Stay hydrated.",

                "🛌 Get adequate recovery."
            ]
        }
    )