import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

from streamlit_option_menu import option_menu

from src.predictor import create_features
from src.ai_coach import generate_ai_coach
from src.fitness_score import calculate_fitness_score
from src.health_risk import health_risk_detector
from src.hydration import hydration_recommendation

from src.clustering import (
    perform_clustering,
    get_cluster_summary,
    assign_cluster_names,
    get_cluster_recommendation
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="FitAI - Intelligent Fitness Analytics",
    page_icon="🏋️",
    layout="wide"
)


# =========================================================
# LOAD DATASET
# =========================================================

@st.cache_data
def load_dataset():

    return pd.read_csv(
        "dataset/Fitbit_Preprocessed.csv"
    )


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():

    return joblib.load(
        "models/random_forest_model.pkl"
    )


# =========================================================
# LOAD DATA
# =========================================================

try:

    df = load_dataset()

except Exception as e:

    st.error(
        f"❌ Dataset loading failed: {e}"
    )

    st.stop()


# =========================================================
# LOAD MODEL
# =========================================================

try:

    model = load_model()

except Exception as e:

    st.error(
        f"❌ Model loading failed: {e}"
    )

    st.stop()


# =========================================================
# DATASET VALIDATION
# =========================================================

required_columns = [

    "Calories_Burned (kcal)",
    "BMI",
    "Avg_BPM",
    "Session_Duration (hours)",
    "Water_Intake (liters)",
    "Base_MET",
    "Effective_MET",
    "HR_Intensity",
    "Workout_Type"
]


missing_columns = [

    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    st.error(
        "❌ Required dataset columns are missing:"
    )

    st.write(
        missing_columns
    )

    st.stop()


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .main {
        background-color: #F8F9FA;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    selected = option_menu(

        menu_title="🏋️ FitAI",

        options=[
            "Dashboard",
            "Analytics",
            "Prediction",
            "AI Coach",
            "About"
        ],

        icons=[
            "house",
            "bar-chart",
            "activity",
            "robot",
            "info-circle"
        ],

        default_index=0
    )


# =========================================================
# DASHBOARD
# =========================================================

if selected == "Dashboard":

    st.title(
        "🏋️ FitAI - Intelligent Fitness Analytics Platform"
    )

    st.write(
        "AI-powered calorie prediction and workout "
        "intelligence system."
    )

    st.markdown("---")


    # =====================================================
    # TOP METRICS
    # =====================================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Dataset Size",
        len(df)
    )

    c2.metric(
        "Features",
        len(df.columns)
    )

    c3.metric(
        "Regression Model",
        "Random Forest"
    )

    c4.metric(
        "Clusters",
        "4"
    )


    st.markdown("---")


    # =====================================================
    # MODEL PERFORMANCE
    # =====================================================

    st.subheader(
        "🎯 Model Performance"
    )

    p1, p2, p3 = st.columns(3)

    p1.metric(
        "Best Model",
        "Random Forest"
    )

    p2.metric(
        "R² Score",
        "0.99946"
    )

    p3.metric(
        "Model Type",
        "Regression"
    )


    st.markdown("---")


    # =====================================================
    # DATASET PREVIEW
    # =====================================================

    st.subheader(
        "📄 Dataset Preview"
    )

    st.dataframe(
        df.head(),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# ANALYTICS
# =========================================================

elif selected == "Analytics":

    st.title(
        "📊 Fitness Analytics Dashboard"
    )

    st.write(
        "Explore fitness statistics, workout patterns, "
        "K-Means clustering and PCA visualization."
    )


    # =====================================================
    # BASIC ANALYTICS
    # =====================================================

    st.markdown("---")

    st.subheader(
        "🔥 Calories Burned Distribution"
    )

    fig1 = px.histogram(

        df,

        x="Calories_Burned (kcal)",

        nbins=30,

        title="Calories Burned Distribution"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )


    # =====================================================
    # BMI DISTRIBUTION
    # =====================================================

    st.markdown("---")

    st.subheader(
        "⚖️ BMI Distribution"
    )

    fig2 = px.histogram(

        df,

        x="BMI",

        nbins=20,

        title="BMI Distribution"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )


    # =====================================================
    # HEART RATE VS CALORIES
    # =====================================================

    st.markdown("---")

    st.subheader(
        "❤️ Heart Rate vs Calories"
    )

    fig3 = px.scatter(

        df,

        x="Avg_BPM",

        y="Calories_Burned (kcal)",

        color="Workout_Type",

        title="Average Heart Rate vs Calories Burned",

        hover_data=[
            "BMI",
            "Session_Duration (hours)",
            "Water_Intake (liters)"
        ]
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )


    # =====================================================
    # K-MEANS CLUSTERING
    # =====================================================

    st.markdown("---")

    st.header(
        "🏋️ Workout Pattern Clustering"
    )

    st.write(
        """
        K-Means clustering groups workout sessions into
        different fitness patterns based on calories,
        BMI, heart rate, workout duration, hydration
        and MET-related features.
        """
    )


    # =====================================================
    # PERFORM CLUSTERING
    # =====================================================

    try:

        clustered_df, explained_variance = (
            perform_clustering(
                df,
                n_clusters=4
            )
        )

    except Exception as e:

        st.error(
            f"❌ Clustering Error: {e}"
        )

        st.info(
            "Please check the clustering features and "
            "dataset values."
        )

        st.stop()


    # =====================================================
    # VALIDATE CLUSTER OUTPUT
    # =====================================================

    if "Workout_Cluster" not in clustered_df.columns:

        st.error(
            "❌ Workout_Cluster column is missing."
        )

        st.stop()


    if (
        "PCA1" not in clustered_df.columns
        or
        "PCA2" not in clustered_df.columns
    ):

        st.error(
            "❌ PCA1 / PCA2 columns are missing."
        )

        st.stop()


    # =====================================================
    # CLUSTER SUMMARY
    # =====================================================

    try:

        cluster_summary = get_cluster_summary(
            clustered_df
        )

    except Exception as e:

        st.error(
            f"❌ Cluster Summary Error: {e}"
        )

        st.stop()


    # =====================================================
    # ASSIGN CLUSTER NAMES
    # =====================================================

    try:

        cluster_names = assign_cluster_names(
            cluster_summary
        )

        cluster_summary["Pattern"] = (

            cluster_summary[
                "Workout_Cluster"
            ]
            .map(cluster_names)
            .fillna("🏋️ Workout Pattern")
        )

    except Exception:

        cluster_summary["Pattern"] = (
            "🏋️ Workout Pattern"
        )


    # =====================================================
    # CLUSTER OVERVIEW
    # =====================================================

    st.subheader(
        "📊 Cluster Overview"
    )

    counts = (

        clustered_df[
            "Workout_Cluster"
        ]
        .value_counts()
        .sort_index()
    )


    number_of_clusters = (
        len(cluster_summary)
    )


    cluster_columns = st.columns(
        max(number_of_clusters, 1)
    )


    for i in range(number_of_clusters):

        cluster_columns[i].metric(

            f"Cluster {i}",

            int(
                counts.get(i, 0)
            )
        )


    # =====================================================
    # PCA VISUALIZATION
    # =====================================================

    st.markdown("---")

    st.subheader(
        "🔬 PCA Workout Pattern Visualization"
    )

    st.write(
        """
        PCA reduces multiple workout features into
        two principal components. This allows the
        K-Means workout clusters to be visualized
        in a 2D space.
        """
    )


    hover_columns = [

        column

        for column in [

            "Workout_Type",

            "Calories_Burned (kcal)",

            "BMI",

            "Avg_BPM",

            "Session_Duration (hours)",

            "Water_Intake (liters)"

        ]

        if column in clustered_df.columns
    ]


    fig_pca = px.scatter(

        clustered_df,

        x="PCA1",

        y="PCA2",

        color="Workout_Cluster",

        hover_data=hover_columns,

        title="K-Means Workout Clusters using PCA"
    )


    st.plotly_chart(

        fig_pca,

        use_container_width=True
    )


    # =====================================================
    # PCA EXPLAINED VARIANCE
    # =====================================================

    st.subheader(
        "📐 PCA Explained Variance"
    )


    if len(explained_variance) >= 2:

        variance_1 = float(
            explained_variance[0]
        )

        variance_2 = float(
            explained_variance[1]
        )

    else:

        variance_1 = 0.0
        variance_2 = 0.0


    total_variance = (
        variance_1 +
        variance_2
    )


    p1, p2, p3 = st.columns(3)


    p1.metric(

        "PCA Component 1",

        f"{variance_1 * 100:.2f}%"
    )


    p2.metric(

        "PCA Component 2",

        f"{variance_2 * 100:.2f}%"
    )


    p3.metric(

        "Total Explained",

        f"{total_variance * 100:.2f}%"
    )


    # =====================================================
    # CLUSTER PERFORMANCE
    # =====================================================

    st.markdown("---")

    st.subheader(
        "🔥 Cluster Performance"
    )


    if "Avg_Calories" in cluster_summary.columns:

        fig_cluster = px.bar(

            cluster_summary,

            x="Workout_Cluster",

            y="Avg_Calories",

            color="Workout_Cluster",

            title=(
                "Average Calories Burned "
                "by Workout Cluster"
            ),

            labels={

                "Workout_Cluster":
                    "Workout Cluster",

                "Avg_Calories":
                    "Average Calories Burned (kcal)"
            }
        )


        st.plotly_chart(

            fig_cluster,

            use_container_width=True
        )


    else:

        st.warning(
            "Average calorie information is unavailable."
        )


    # =====================================================
    # WORKOUT PATTERN INTERPRETATION
    # =====================================================

    st.markdown("---")

    st.subheader(
        "🧠 Workout Pattern Interpretation"
    )


    required_summary_columns = [

        "Workout_Cluster",

        "Pattern",

        "Workout_Sessions",

        "Avg_Calories",

        "Avg_BMI",

        "Avg_BPM",

        "Avg_Duration",

        "Avg_Water",

        "Avg_MET"
    ]


    available_summary_columns = [

        column

        for column in required_summary_columns

        if column in cluster_summary.columns
    ]


    display_summary = (

        cluster_summary[
            available_summary_columns
        ]
        .copy()
    )


    rename_map = {

        "Workout_Cluster":
            "Cluster",

        "Pattern":
            "Workout Pattern",

        "Workout_Sessions":
            "Sessions",

        "Avg_Calories":
            "Avg Calories",

        "Avg_BMI":
            "Avg BMI",

        "Avg_BPM":
            "Avg BPM",

        "Avg_Duration":
            "Avg Duration",

        "Avg_Water":
            "Avg Water",

        "Avg_MET":
            "Avg MET"
    }


    display_summary = (
        display_summary.rename(
            columns=rename_map
        )
    )


    st.dataframe(

        display_summary.round(2),

        use_container_width=True,

        hide_index=True
    )


    # =====================================================
    # PERSONALIZED RECOMMENDATIONS
    # =====================================================

    st.markdown("---")

    st.subheader(
        "💡 Cluster-wise Fitness Recommendations"
    )


    # -----------------------------------------------------
    # MAP UI PATTERN NAMES TO RECOMMENDATION NAMES
    # -----------------------------------------------------

    recommendation_pattern_map = {

        "🔥 High Intensity":
            "High Intensity Athlete",

        "🏃 Endurance":
            "Endurance Performer",

        "🌱 Light / Recovery":
            "Light Activity",

        "💪 Moderate Fitness":
            "Balanced Fitness"
    }


    for _, row in cluster_summary.iterrows():

        cluster_number = int(
            row["Workout_Cluster"]
        )


        pattern = row.get(

            "Pattern",

            "🏋️ Workout Pattern"
        )


        recommendation_pattern = (

            recommendation_pattern_map.get(

                pattern,

                pattern
            )
        )


        try:

            recommendation = (
                get_cluster_recommendation(
                    recommendation_pattern
                )
            )

        except Exception:

            recommendation = {

                "title":
                    "General Fitness Recommendation",

                "advice": [

                    "💪 Maintain consistent workouts.",

                    "💧 Stay properly hydrated.",

                    "🛌 Allow adequate recovery.",

                    "📈 Gradually improve workout intensity."
                ]
            }


        with st.expander(

            f"Cluster {cluster_number} — {pattern}"

        ):

            st.write(
                f"### {recommendation['title']}"
            )


            if "Avg_Calories" in row:

                st.write(

                    f"🔥 Average Calories: "
                    f"{row['Avg_Calories']:.2f} kcal"
                )


            if "Avg_BMI" in row:

                st.write(

                    f"⚖️ Average BMI: "
                    f"{row['Avg_BMI']:.2f}"
                )


            if "Avg_BPM" in row:

                st.write(

                    f"❤️ Average Heart Rate: "
                    f"{row['Avg_BPM']:.2f} BPM"
                )


            if "Avg_Duration" in row:

                st.write(

                    f"⏱️ Average Duration: "
                    f"{row['Avg_Duration']:.2f} hours"
                )


            if "Avg_Water" in row:

                st.write(

                    f"💧 Average Water: "
                    f"{row['Avg_Water']:.2f} L"
                )


            st.markdown(
                "#### 🎯 Recommendations"
            )


            for advice in recommendation["advice"]:

                st.write(
                    advice
                )


# =========================================================
# PREDICTION
# =========================================================

elif selected == "Prediction":

    st.title(
        "🔥 Calorie Burn Prediction"
    )

    st.write(
        "Enter your personal and workout details "
        "to estimate calories burned."
    )

    st.markdown("---")


    # =====================================================
    # USER INPUTS
    # =====================================================

    col1, col2 = st.columns(2)


    # =====================================================
    # PERSONAL INFORMATION
    # =====================================================

    with col1:

        st.subheader(
            "👤 Personal Information"
        )


        age = st.number_input(

            "Age",

            min_value=18,

            max_value=80,

            value=25
        )


        gender = st.selectbox(

            "Gender",

            [
                "Female",
                "Male"
            ]
        )


        weight = st.number_input(

            "Weight (kg)",

            min_value=30.0,

            max_value=150.0,

            value=70.0,

            step=0.5
        )


        height = st.number_input(

            "Height (m)",

            min_value=1.20,

            max_value=2.20,

            value=1.70,

            step=0.01
        )


        fat = st.number_input(

            "Body Fat Percentage",

            min_value=5.0,

            max_value=50.0,

            value=20.0,

            step=0.5
        )


        experience = st.selectbox(

            "Experience Level",

            [
                "Beginner",
                "Intermediate",
                "Advanced"
            ]
        )


    # =====================================================
    # WORKOUT INFORMATION
    # =====================================================

    with col2:

        st.subheader(
            "🏋️ Workout Information"
        )


        workout_type = st.selectbox(

            "Workout Type",

            [
                "Cardio",
                "HIIT",
                "Strength",
                "Yoga"
            ]
        )


        duration = st.number_input(

            "Workout Duration (Hours)",

            min_value=0.25,

            max_value=4.00,

            value=1.00,

            step=0.25
        )


        max_bpm = st.number_input(

            "Maximum BPM",

            min_value=100,

            max_value=220,

            value=180
        )


        avg_bpm = st.number_input(

            "Average BPM",

            min_value=60,

            max_value=220,

            value=140
        )


        resting_bpm = st.number_input(

            "Resting BPM",

            min_value=40,

            max_value=120,

            value=70
        )


        water = st.number_input(

            "Water Intake (Liters)",

            min_value=0.5,

            max_value=6.0,

            value=2.5,

            step=0.1
        )


        frequency = st.number_input(

            "Workout Frequency (days/week)",

            min_value=1,

            max_value=7,

            value=3
        )


    st.markdown("---")


    st.info(
        """
        💡 BMI, MET, Heart Rate Intensity,
        Effective MET, Heart Rate Reserve,
        Workout Efficiency, Hydration Efficiency
        and other derived features are calculated
        automatically.
        """
    )


    # =====================================================
    # AUTOMATIC FEATURE ENGINEERING
    # =====================================================

    st.subheader(
        "⚙️ Automatic Feature Engineering"
    )


    # =====================================================
    # BMI
    # =====================================================

    bmi = (
        weight /
        (height ** 2)
    )


    # =====================================================
    # HEART RATE INTENSITY
    # =====================================================

    hr_intensity = (

        avg_bpm /
        max_bpm
    )


    # =====================================================
    # BASE MET
    # =====================================================

    met_map = {

        "Cardio": 7.0,

        "HIIT": 9.5,

        "Strength": 6.0,

        "Yoga": 3.0
    }


    base_met = met_map[
        workout_type
    ]


    # =====================================================
    # EFFECTIVE MET
    # =====================================================

    effective_met = (

        base_met *
        hr_intensity
    )


    # =====================================================
    # HEART RATE RESERVE
    # =====================================================

    hrr = (

        max_bpm -
        resting_bpm
    )


    # =====================================================
    # WORKOUT EFFICIENCY
    # =====================================================

    workout_efficiency = (

        effective_met *
        duration
    )


    # =====================================================
    # HYDRATION EFFICIENCY
    # =====================================================

    hydration_efficiency = (

        water /
        duration
    )


    # =====================================================
    # BMI CATEGORY
    # =====================================================

    if bmi < 18.5:

        bmi_category = "Underweight"

    elif bmi < 25:

        bmi_category = "Normal"

    elif bmi < 30:

        bmi_category = "Overweight"

    else:

        bmi_category = "Obese"


    # =====================================================
    # AGE GROUP
    # =====================================================

    if age < 30:

        age_group = "Young"

    elif age < 60:

        age_group = "Adult"

    else:

        age_group = "Senior"


    # =====================================================
    # DISPLAY CALCULATED FEATURES
    # =====================================================

    st.markdown(
        "### 📊 Calculated Features"
    )


    f1, f2, f3, f4 = st.columns(4)


    f1.metric(
        "BMI",
        f"{bmi:.2f}"
    )


    f2.metric(
        "HR Intensity",
        f"{hr_intensity:.2f}"
    )


    f3.metric(
        "Base MET",
        f"{base_met:.1f}"
    )


    f4.metric(
        "Effective MET",
        f"{effective_met:.2f}"
    )


    f5, f6, f7, f8 = st.columns(4)


    f5.metric(
        "Heart Rate Reserve",
        f"{hrr:.0f}"
    )


    f6.metric(
        "Workout Efficiency",
        f"{workout_efficiency:.2f}"
    )


    f7.metric(
        "Hydration Efficiency",
        f"{hydration_efficiency:.2f}"
    )


    f8.metric(
        "BMI Category",
        bmi_category
    )


    st.caption(
        f"Age Group: {age_group}"
    )


    # =====================================================
    # PREDICTION
    # =====================================================

    st.markdown("---")


    if st.button(

        "🔥 Predict Calories",

        use_container_width=True
    ):

        try:

            # =============================================
            # CREATE MODEL FEATURES
            # =============================================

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


            # =============================================
            # MODEL PREDICTION
            # =============================================

            prediction = model.predict(
                input_data
            )


            predicted_calories = float(
                prediction[0]
            )


            # =============================================
            # RESULT
            # =============================================

            st.success(

                f"🔥 Estimated Calories Burned: "
                f"{predicted_calories:.2f} kcal"
            )


            st.balloons()


            # =============================================
            # AI FITNESS COACH
            # =============================================

            st.markdown("---")

            st.subheader(
                "🤖 AI Fitness Coach"
            )


            coach = generate_ai_coach(

                calories=predicted_calories,

                bmi=bmi,

                duration=duration,

                water=water,

                experience=experience,

                cluster_name="High Intensity Athlete"
            )


            for tip in coach:

                st.write(
                    tip
                )


            # =============================================
            # FITNESS SCORE
            # =============================================

            st.markdown("---")

            st.subheader(
                "🏆 Overall Fitness Score"
            )


            fitness_score, fitness_status = (
                calculate_fitness_score(

                    calories=predicted_calories,

                    bmi=bmi,

                    duration=duration,

                    water=water,

                    hr_intensity=hr_intensity
                )
            )


            score_col1, score_col2 = (
                st.columns(2)
            )


            with score_col1:

                st.metric(

                    "Fitness Score",

                    f"{fitness_score}/100"
                )


            with score_col2:

                st.metric(

                    "Fitness Status",

                    fitness_status
                )


            # =============================================
            # HEALTH RISK ANALYSIS
            # =============================================

            st.markdown("---")

            st.subheader(
                "⚠️ Health Risk Analysis"
            )


            risk, risk_color, advice = (
                health_risk_detector(

                    bmi,

                    hr_intensity,

                    water
                )
            )


            if risk_color == "success":

                st.success(
                    f"Risk Level: {risk}"
                )

            elif risk_color == "warning":

                st.warning(
                    f"Risk Level: {risk}"
                )

            else:

                st.error(
                    f"Risk Level: {risk}"
                )


            st.info(
                advice
            )


            # =============================================
            # SMART HYDRATION
            # =============================================

            st.markdown("---")

            st.subheader(
                "💧 Smart Hydration Recommendation"
            )


            recommended, remaining = (
                hydration_recommendation(

                    weight,

                    duration,

                    water
                )
            )


            water_col1, water_col2 = (
                st.columns(2)
            )


            with water_col1:

                st.metric(

                    "Recommended Intake",

                    f"{recommended:.1f} L"
                )


            with water_col2:

                st.metric(

                    "Additional Water Needed",

                    f"{remaining:.1f} L"
                )


            # =============================================
            # FINAL WORKOUT SUMMARY
            # =============================================

            st.markdown("---")

            st.subheader(
                "📋 Workout Summary"
            )


            summary_col1, summary_col2, summary_col3 = (
                st.columns(3)
            )


            with summary_col1:

                st.write(
                    "🔥 **Calories Burned**"
                )

                st.write(
                    f"{predicted_calories:.2f} kcal"
                )


            with summary_col2:

                st.write(
                    "⚖️ **BMI**"
                )

                st.write(
                    f"{bmi:.2f} ({bmi_category})"
                )


            with summary_col3:

                st.write(
                    "💧 **Water Intake**"
                )

                st.write(
                    f"{water:.1f} L"
                )


            st.success(
                "✅ Workout analysis completed successfully!"
            )


        except Exception as e:

            st.error(
                f"❌ Prediction Error: {e}"
            )

            st.info(
                """
                Check whether the feature order and
                feature count used by create_features()
                match the Random Forest model used during training.
                """
            )


# =========================================================
# AI COACH PAGE
# =========================================================

elif selected == "AI Coach":

    st.title(
        "🤖 AI Fitness Coach"
    )


    st.write(
        "Your intelligent fitness guidance system for "
        "workout performance, hydration and recovery."
    )


    st.markdown("---")


    # =====================================================
    # HOW AI COACH WORKS
    # =====================================================

    st.subheader(
        "🧠 How AI Coach Works"
    )


    st.write(
        "The AI Fitness Coach analyses workout and fitness "
        "parameters and generates personalized recommendations."
    )


    st.markdown(
        "### 🔄 Analysis Process"
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.info(
            """
            **1️⃣ Input Analysis**

            • Calories Burned
            • BMI
            • Workout Duration
            • Water Intake
            • Experience Level
            """
        )


    with col2:

        st.info(
            """
            **2️⃣ Fitness Evaluation**

            • Workout Performance
            • BMI Status
            • Hydration Status
            • Training Level
            """
        )


    with col3:

        st.info(
            """
            **3️⃣ Personalized Advice**

            • Workout Tips
            • Hydration Advice
            • Recovery Guidance
            • Fitness Improvement
            """
        )


    st.markdown("---")


    # =====================================================
    # AI COACH FEATURES
    # =====================================================

    st.subheader(
        "✨ AI Coach Features"
    )


    features = [

        "🔥 Calorie Burn Performance Analysis",

        "⚖️ BMI-based Fitness Guidance",

        "💧 Hydration Recommendations",

        "🏃 Workout Duration Analysis",

        "💪 Experience-based Training Advice",

        "🛌 Recovery Recommendations",

        "📊 Workout Category Analysis"
    ]


    for feature in features:

        st.write(
            feature
        )


    st.markdown("---")


    # =====================================================
    # EXAMPLE
    # =====================================================

    st.subheader(
        "💡 Example AI Recommendation"
    )


    st.success(
        """
        🔥 Excellent workout performance!

        💧 Maintain proper hydration throughout the day.

        🏃 Your workout duration is good. Continue
        maintaining consistency.

        💪 Focus on progressive training based on your
        experience level.

        🛌 Include sufficient recovery between intense workouts.
        """
    )


    st.markdown("---")


    st.caption(
        "FitAI AI Coach provides fitness guidance based on "
        "available workout data and should not be considered "
        "a medical diagnosis."
    )


# =========================================================
# ABOUT PAGE
# =========================================================

elif selected == "About":

    st.title(
        "📘 About FitAI"
    )


    st.write(
        "FitAI is an Intelligent Fitness Analytics System "
        "designed for calorie prediction and workout intelligence."
    )


    st.markdown("---")


    # =====================================================
    # PROJECT OVERVIEW
    # =====================================================

    st.subheader(
        "🎯 Project Overview"
    )


    st.write(
        """
        This project uses Fitbit workout data and Machine
        Learning techniques to predict calories burned during
        a workout session.

        The system also provides fitness scoring, health risk
        analysis, hydration recommendations, and personalized
        workout guidance.
        """
    )


    # =====================================================
    # TECHNOLOGIES
    # =====================================================

    st.subheader(
        "🛠️ Technologies Used"
    )


    tech1, tech2, tech3, tech4 = st.columns(4)


    tech1.info(
        "🐍 Python"
    )

    tech2.info(
        "🎨 Streamlit"
    )

    tech3.info(
        "🤖 Scikit-Learn"
    )

    tech4.info(
        "📊 Plotly"
    )


    # =====================================================
    # MACHINE LEARNING
    # =====================================================

    st.subheader(
        "🧠 Machine Learning"
    )


    st.markdown(
        """
        - **Random Forest Regression** – Predicts calories burned.
        - **K-Means Clustering** – Identifies workout patterns.
        - **PCA** – Supports dimensionality reduction.
        - **Feature Engineering** – Creates meaningful fitness features.
        """
    )


    # =====================================================
    # KEY FEATURES
    # =====================================================

    st.subheader(
        "🚀 Key Features"
    )


    f1, f2 = st.columns(2)


    with f1:

        st.success(
            "🔥 Calorie Burn Prediction"
        )

        st.info(
            "🤖 AI Fitness Coach"
        )

        st.warning(
            "⚠️ Health Risk Detection"
        )

        st.success(
            "💧 Smart Hydration Recommendation"
        )


    with f2:

        st.info(
            "🏆 Overall Fitness Score"
        )

        st.success(
            "📊 Interactive Fitness Analytics"
        )

        st.info(
            "📈 Workout Pattern Analysis"
        )

        st.warning(
            "⚙️ Automatic Feature Engineering"
        )


    # =====================================================
    # INNOVATIONS
    # =====================================================

    st.subheader(
        "💡 Project Innovations"
    )


    st.markdown(
        """
        ### 1. 🤖 AI Fitness Coach

        Provides personalized workout suggestions based on
        workout performance and fitness indicators.


        ### 2. 🏆 Fitness Score

        Calculates an overall fitness score using workout,
        BMI, hydration, duration, and heart-rate information.


        ### 3. ⚠️ Health Risk Detection

        Analyses fitness indicators and provides a risk level.


        ### 4. 💧 Smart Hydration

        Calculates recommended water intake based on workout
        conditions and current water consumption.


        ### 5. ⚙️ Automatic Feature Engineering

        Automatically calculates BMI, Base MET, HR Intensity,
        Effective MET, Heart Rate Reserve, Workout Efficiency,
        and Hydration Efficiency.
        """
    )


    # =====================================================
    # SYSTEM WORKFLOW
    # =====================================================

    st.subheader(
        "🏗️ System Workflow"
    )


    st.code(
        """
User Workout Details
        ↓
Automatic Feature Engineering
        ↓
22 ML Features
        ↓
Random Forest Regression
        ↓
Calories Burned Prediction
        ↓
Fitness Intelligence
        ├── AI Fitness Coach
        ├── Fitness Score
        ├── Health Risk Detection
        └── Smart Hydration
        """,
        language="text"
    )


    st.markdown("---")


    st.success(
        "🏋️ FitAI — Intelligent Fitness Analytics Platform"
    )


    st.caption(
        "Machine Learning + Fitness Analytics + "
        "Intelligent Recommendations"
    )