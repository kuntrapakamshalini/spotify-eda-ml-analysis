"""
Spotify Track Popularity Prediction & Data Analysis
Phase 2 - Streamlit Dashboard (Person 2)

Fundamentals of Data Science Project
"""

import os
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# 0. PATH CONFIGURATION & RESILIENT IMPORTS
# ==============================================================================
# Determine project root directory (parent folder of 'dashboard')
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Ensure project root and src/ directory are on sys.path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Ensure current working directory is project root so prediction.py can load
# 'models/spotify_popularity_model.pkl' via its relative path seamlessly
try:
    os.chdir(PROJECT_ROOT)
except Exception:
    pass

# Safely import Person 1's exact prediction function
predict_popularity = None
MODEL_LOAD_ERROR = None

try:
    from src.prediction import predict_popularity
except Exception as e1:
    try:
        from prediction import predict_popularity
    except Exception as e2:
        MODEL_LOAD_ERROR = f"Could not load prediction module: {e1} | {e2}"

# ==============================================================================
# PAGE CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Spotify Popularity Dashboard",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Spotify-themed CSS styling
st.markdown(
    """
    <style>
    /* Global Spotify accents */
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1DB954;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #B3B3B3;
        margin-bottom: 1.5rem;
    }
    /* Metric Card Styling */
    div[data-testid="stMetric"] {
        background-color: rgba(29, 185, 84, 0.08);
        border: 1px solid rgba(29, 185, 84, 0.25);
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.15);
    }
    div[data-testid="stMetric"]:hover {
        border-color: #1DB954;
        transition: border-color 0.3s ease-in-out;
    }
    .badge-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
        background-color: #1DB954;
        color: white;
        margin-right: 6px;
    }
    .callout-box {
        background-color: rgba(255, 255, 255, 0.04);
        border-left: 4px solid #1DB954;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 12px 0;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==============================================================================
# DATA LOADING FUNCTION
# ==============================================================================
@st.cache_data
def load_data():
    """Load and cache the cleaned Spotify dataset."""
    csv_candidates = [
        PROJECT_ROOT / "data" / "spotify_tracks_cleaned.csv",
        Path("data/spotify_tracks_cleaned.csv"),
        Path("../data/spotify_tracks_cleaned.csv")
    ]
    for path in csv_candidates:
        if path.exists():
            try:
                df = pd.read_csv(path)
                return df
            except Exception as e:
                st.error(f"Error reading dataset at {path}: {e}")
                return None
    st.error(
        "⚠️ Dataset not found! Please verify that 'data/spotify_tracks_cleaned.csv' exists "
        "in the project directory."
    )
    return None

# ==============================================================================
# 1. HEADER SECTION
# ==============================================================================
def render_header():
    """Render the dashboard header and project description."""
    st.markdown('<div class="main-header">🎵 Spotify Track Popularity Prediction & Data Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">'
        'College Fundamentals of Data Science — Phase 2 Project Dashboard<br>'
        'This interactive dashboard analyzes 320 cleaned Spotify tracks across multiple musical genres '
        'and predicts track popularity using audio features and machine learning.'
        '</div>',
        unsafe_allow_html=True
    )

# ==============================================================================
# 2. DATASET OVERVIEW SECTION
# ==============================================================================
def render_dataset_overview(df, filtered_df):
    """Render high-level metric cards and optional data table expander."""
    st.header("📊 Dataset Overview")

    if filtered_df.empty:
        st.warning("⚠️ No tracks match the active sidebar filters. Metric calculations cannot be displayed.")
        return

    # Calculate overall / filtered metrics
    total_tracks = len(filtered_df)
    avg_popularity = filtered_df["popularity"].mean()
    avg_energy = filtered_df["energy"].mean()
    avg_danceability = filtered_df["danceability"].mean()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Total Tracks",
            value=f"{total_tracks:,}",
            help="Number of tracks currently matching selected filters"
        )
    with col2:
        st.metric(
            label="Avg Popularity",
            value=f"{avg_popularity:.1f} / 100",
            help="Mean popularity score (0 to 100)"
        )
    with col3:
        st.metric(
            label="Avg Energy",
            value=f"{avg_energy:.2f}",
            help="Perceptual measure of intensity (0.0 to 1.0)"
        )
    with col4:
        st.metric(
            label="Avg Danceability",
            value=f"{avg_danceability:.2f}",
            help="Suitability for dancing based on tempo, rhythm stability (0.0 to 1.0)"
        )

    with st.expander("🔍 View Raw / Filtered Track Data Table"):
        st.write(f"Showing **{len(filtered_df)}** of **{len(df)}** tracks in cleaned dataset:")
        st.dataframe(
            filtered_df[
                ["track_id", "track_name", "artist", "genre", "release_year", "popularity",
                 "danceability", "energy", "loudness", "valence", "tempo", "duration_min"]
            ],
            use_container_width=True,
            height=260
        )

# ==============================================================================
# 3. SIDEBAR FILTERS
# ==============================================================================
def apply_sidebar_filters(df):
    """Render sidebar filters and return the filtered DataFrame."""
    st.sidebar.image(
        "https://upload.wikimedia.org/wikipedia/commons/1/19/Spotify_logo_without_text.svg",
        width=50
    )
    st.sidebar.title("Filter Options")
    st.sidebar.markdown("Customize the data view across charts and tables:")

    # 1. Genre filter
    all_genres = sorted(df["genre"].dropna().unique().tolist())
    selected_genres = st.sidebar.multiselect(
        "Select Genre(s):",
        options=all_genres,
        default=all_genres,
        help="Select one or more musical genres to filter the dataset"
    )

    # 2. Release Year filter
    min_year = int(df["release_year"].min())
    max_year = int(df["release_year"].max())
    selected_years = st.sidebar.slider(
        "Release Year Range:",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year),
        step=1,
        help="Filter tracks by their release year"
    )

    # 3. Popularity range filter
    min_pop = int(df["popularity"].min())
    max_pop = int(df["popularity"].max())
    selected_popularity = st.sidebar.slider(
        "Popularity Range (0–100):",
        min_value=min_pop,
        max_value=max_pop,
        value=(min_pop, max_pop),
        step=1,
        help="Filter tracks by their popularity score"
    )

    # Apply filters
    filtered_df = df[
        (df["genre"].isin(selected_genres)) &
        (df["release_year"] >= selected_years[0]) &
        (df["release_year"] <= selected_years[1]) &
        (df["popularity"] >= selected_popularity[0]) &
        (df["popularity"] <= selected_popularity[1])
    ]

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Filtered Tracks: **{len(filtered_df)}** / {len(df)}\n\n"
        "Phase 2 • Person 2 Streamlit App"
    )

    return filtered_df

# ==============================================================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
def render_eda_visualizations(filtered_df):
    """Render interactive Plotly charts for EDA."""
    st.header("📈 Exploratory Data Analysis (EDA)")

    if filtered_df.empty:
        st.warning("⚠️ No data available to display charts. Please broaden your sidebar filters.")
        return

    # Chart 1: Average popularity by genre
    st.subheader("1. Average Popularity by Genre")
    genre_pop = (
        filtered_df.groupby("genre", as_index=False)["popularity"]
        .agg(mean_popularity="mean", count="count")
        .sort_values(by="mean_popularity", ascending=False)
    )

    fig_genre = px.bar(
        genre_pop,
        x="genre",
        y="mean_popularity",
        text=genre_pop["mean_popularity"].apply(lambda v: f"{v:.1f}"),
        color="mean_popularity",
        color_continuous_scale="Greens",
        labels={"genre": "Music Genre", "mean_popularity": "Average Popularity (0-100)"},
        title="Mean Track Popularity across Genres",
        hover_data={"count": True, "mean_popularity": ":.2f"}
    )
    fig_genre.update_layout(
        xaxis_title="Genre",
        yaxis_title="Average Popularity",
        coloraxis_showscale=False,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig_genre, use_container_width=True)

    # Row with Chart 2 & Chart 3: Energy vs Popularity and Danceability vs Popularity
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("2. Energy vs Popularity")
        fig_energy = px.scatter(
            filtered_df,
            x="energy",
            y="popularity",
            color="genre",
            hover_name="track_name",
            hover_data={"artist": True, "genre": True, "release_year": True, "energy": ":.2f", "popularity": True},
            title="Track Energy vs Popularity Score",
            labels={"energy": "Energy Level (0 to 1)", "popularity": "Popularity (0-100)"}
        )
        fig_energy.update_layout(margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_energy, use_container_width=True)

    with col_right:
        st.subheader("3. Danceability vs Popularity")
        fig_dance = px.scatter(
            filtered_df,
            x="danceability",
            y="popularity",
            color="genre",
            hover_name="track_name",
            hover_data={"artist": True, "genre": True, "release_year": True, "danceability": ":.2f", "popularity": True},
            title="Track Danceability vs Popularity Score",
            labels={"danceability": "Danceability (0 to 1)", "popularity": "Popularity (0-100)"}
        )
        fig_dance.update_layout(margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_dance, use_container_width=True)

    # Chart 4: Average popularity by release year
    st.subheader("4. Average Popularity by Release Year")
    year_pop = (
        filtered_df.groupby("release_year", as_index=False)["popularity"]
        .agg(mean_popularity="mean", track_count="count")
        .sort_values(by="release_year")
    )

    fig_year = px.line(
        year_pop,
        x="release_year",
        y="mean_popularity",
        markers=True,
        title="Popularity Trend Across Release Years",
        labels={"release_year": "Release Year", "mean_popularity": "Average Popularity"},
        hover_data={"track_count": True, "mean_popularity": ":.2f"}
    )
    fig_year.update_traces(line_color="#1DB954", line_width=3, marker=dict(size=8, color="#1ed760"))
    fig_year.update_layout(
        xaxis=dict(tickmode="linear", dtick=1),
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig_year, use_container_width=True)

    # Chart 5: Correlation Heatmap of numerical audio features
    st.subheader("5. Correlation Heatmap of Numerical Audio Features")
    numeric_cols = [
        "popularity", "danceability", "energy", "loudness", "speechiness",
        "acousticness", "instrumentalness", "liveness", "valence", "tempo", "duration_min"
    ]
    available_numeric = [col for col in numeric_cols if col in filtered_df.columns]

    if len(filtered_df) > 1 and len(available_numeric) > 1:
        corr_matrix = filtered_df[available_numeric].corr().round(2)
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Pearson Correlation Matrix (Audio Features & Popularity)",
            labels=dict(color="Correlation")
        )
        fig_corr.update_layout(margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("Not enough data points selected to compute a correlation heatmap.")

# ==============================================================================
# 5. MACHINE LEARNING RESULTS SECTION
# ==============================================================================
def render_ml_results():
    """Render documented ML model evaluation and cross-validation results."""
    st.header("🤖 Machine Learning Model Evaluation")

    st.markdown(
        """
        In Phase 1 of this project, Person 1 conducted machine learning experimentation to predict 
        track popularity from audio features and genre information.
        
        ### Evaluated Approaches:
        Four predictive approaches were systematically trained and evaluated:
        1. **Baseline Model**: Mean popularity prediction baseline.
        2. **Linear Regression**: Standard parametric linear regression.
        3. **Random Forest Regressor**: Non-linear ensemble model with bagging (**Selected Final Model**).
        4. **Gradient Boosting Regressor**: Sequential boosting ensemble model.
        """
    )

    # Cross-validation metric cards
    st.subheader("Documented 5-Fold Cross-Validation Results")
    st.caption("Results for the selected Random Forest Regressor as reported in README_PERSON1.md:")

    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.metric(
            label="5-Fold CV Mean Absolute Error (MAE)",
            value="16.2411",
            help="Average absolute difference between actual and predicted popularity"
        )
    with m_col2:
        st.metric(
            label="5-Fold CV Root Mean Squared Error (RMSE)",
            value="20.0594",
            help="Root mean squared error across the 5 cross-validation folds"
        )
    with m_col3:
        st.metric(
            label="5-Fold CV R² Score",
            value="-0.0789",
            help="Coefficient of determination across the 5 cross-validation folds"
        )

    # Explanation of model selection
    st.markdown(
        """
        <div class="callout-box">
            <strong>🎯 Model Selection Decision:</strong><br>
            The <strong>Random Forest Regressor</strong> was chosen as the final model because it achieved 
            the <strong>lowest average cross-validation RMSE</strong> among all tested machine learning models. 
            Following cross-validation model selection, the final model was trained on the complete cleaned 
            dataset (320 tracks) and serialized to <code>models/spotify_popularity_model.pkl</code>.
        </div>
        """,
        unsafe_allow_html=True
    )

# ==============================================================================
# 6. POPULARITY PREDICTION SECTION
# ==============================================================================
def render_prediction_form(df):
    """Render the interactive form and execute prediction via existing function."""
    st.header("🔮 Track Popularity Predictor")
    st.markdown(
        "Enter the audio attributes and genre of a track below to predict its expected "
        "popularity score (0–100) using Person 1's saved Random Forest model."
    )

    if MODEL_LOAD_ERROR is not None or predict_popularity is None:
        st.error(
            f"⚠️ Prediction function is currently unavailable: {MODEL_LOAD_ERROR}. "
            "Please check that 'models/spotify_popularity_model.pkl' and 'src/prediction.py' are accessible."
        )
        return

    # Extract available genres from dataset for the dropdown
    available_genres = sorted(df["genre"].dropna().unique().tolist()) if df is not None else [
        "Acoustic", "Classical", "Edm", "Hip-Hop", "Latin", "Pop", "R&B", "Rock"
    ]

    with st.form("popularity_prediction_form"):
        st.subheader("Track Characteristics")

        # Row 1: High-level track info
        r1_col1, r1_col2, r1_col3 = st.columns(3)
        with r1_col1:
            input_genre = st.selectbox(
                "Genre",
                options=available_genres,
                index=0,
                help="Music genre category"
            )
        with r1_col2:
            input_year = st.slider(
                "Release Year",
                min_value=2010,
                max_value=2026,
                value=2024,
                step=1,
                help="Year the track was or will be released"
            )
        with r1_col3:
            input_duration_min = st.slider(
                "Duration (minutes)",
                min_value=1.0,
                max_value=10.0,
                value=3.5,
                step=0.05,
                help="Length of the song in minutes"
            )

        st.subheader("Audio Energy & Dynamics")
        # Row 2: Rhythmic & Dynamic attributes
        r2_col1, r2_col2, r2_col3 = st.columns(3)
        with r2_col1:
            input_danceability = st.slider(
                "Danceability",
                min_value=0.00,
                max_value=1.00,
                value=0.65,
                step=0.01,
                help="How suitable a track is for dancing (0.0 to 1.0)"
            )
        with r2_col2:
            input_energy = st.slider(
                "Energy",
                min_value=0.00,
                max_value=1.00,
                value=0.70,
                step=0.01,
                help="Perceptual measure of intensity and activity (0.0 to 1.0)"
            )
        with r2_col3:
            input_loudness = st.slider(
                "Loudness (dB)",
                min_value=-25.0,
                max_value=0.0,
                value=-6.0,
                step=0.1,
                help="Overall track loudness in decibels (dB)"
            )

        st.subheader("Acoustic & Structural Properties")
        # Row 3: Acoustic / Vocal properties
        r3_col1, r3_col2, r3_col3 = st.columns(3)
        with r3_col1:
            input_speechiness = st.slider(
                "Speechiness",
                min_value=0.00,
                max_value=1.00,
                value=0.08,
                step=0.01,
                help="Presence of spoken words (rap, spoken word, etc.)"
            )
        with r3_col2:
            input_acousticness = st.slider(
                "Acousticness",
                min_value=0.00,
                max_value=1.00,
                value=0.20,
                step=0.01,
                help="Confidence measure of whether track is acoustic"
            )
        with r3_col3:
            input_instrumentalness = st.slider(
                "Instrumentalness",
                min_value=0.00,
                max_value=1.00,
                value=0.05,
                step=0.01,
                help="Predicts whether a track contains no vocals"
            )

        st.subheader("Mood & Performance Attributes")
        # Row 4: Mood and Performance
        r4_col1, r4_col2, r4_col3 = st.columns(3)
        with r4_col1:
            input_liveness = st.slider(
                "Liveness",
                min_value=0.00,
                max_value=1.00,
                value=0.15,
                step=0.01,
                help="Detects presence of an audience in the recording"
            )
        with r4_col2:
            input_valence = st.slider(
                "Valence (Mood)",
                min_value=0.00,
                max_value=1.00,
                value=0.55,
                step=0.01,
                help="Musical positiveness conveyed by track (0 = sad/negative, 1 = happy/euphoric)"
            )
        with r4_col3:
            input_tempo = st.slider(
                "Tempo (BPM)",
                min_value=50.0,
                max_value=220.0,
                value=120.0,
                step=0.5,
                help="Overall estimated tempo in beats per minute (BPM)"
            )

        submit_prediction = st.form_submit_button(
            "🚀 Predict Track Popularity",
            use_container_width=True
        )

    if submit_prediction:
        try:
            # Call existing prediction function exactly as provided by Person 1
            predicted_score = predict_popularity(
                genre=input_genre,
                release_year=int(input_year),
                danceability=float(input_danceability),
                energy=float(input_energy),
                loudness=float(input_loudness),
                speechiness=float(input_speechiness),
                acousticness=float(input_acousticness),
                instrumentalness=float(input_instrumentalness),
                liveness=float(input_liveness),
                valence=float(input_valence),
                tempo=float(input_tempo),
                duration_min=float(input_duration_min)
            )

            # Display prediction results cleanly
            st.markdown("---")
            st.subheader("🎯 Prediction Result")

            res_col1, res_col2 = st.columns([1, 2])
            with res_col1:
                st.metric(
                    label="Predicted Popularity Score",
                    value=f"{predicted_score:.2f} / 100"
                )
                # Popularity Tier Classification
                if predicted_score >= 70:
                    tier_label = "🔥 High Potential Track"
                    tier_color = "#1DB954"
                elif predicted_score >= 40:
                    tier_label = "⚡ Moderate Popularity Track"
                    tier_color = "#FFA500"
                else:
                    tier_label = "🎧 Niche / Low Popularity Track"
                    tier_color = "#888888"

                st.markdown(
                    f'<div style="background-color: {tier_color}22; border-left: 4px solid {tier_color}; '
                    f'padding: 8px 12px; border-radius: 4px; font-weight: 600; color: {tier_color};">'
                    f'{tier_label}</div>',
                    unsafe_allow_html=True
                )

            with res_col2:
                st.write("**Popularity Scale (0 to 100):**")
                # Normalize to 0.0 - 1.0 for Streamlit progress bar
                st.progress(min(1.0, max(0.0, float(predicted_score) / 100.0)))
                st.caption(
                    f"Prediction generated using the trained Random Forest model with input genre "
                    f"**{input_genre}**, tempo **{input_tempo:.1f} BPM**, and energy **{input_energy:.2f}**."
                )

        except Exception as pred_err:
            st.error(f"⚠️ Prediction execution failed: {pred_err}")

# ==============================================================================
# MAIN APPLICATION CONTROLLER
# ==============================================================================
def main():
    """Main orchestration function for the Streamlit dashboard."""
    # 1. Header
    render_header()

    # 2. Data Loading
    df = load_data()
    if df is None:
        st.stop()

    # 3. Sidebar Filters
    filtered_df = apply_sidebar_filters(df)

    # 4. Dataset Overview Cards
    render_dataset_overview(df, filtered_df)

    st.markdown("---")

    # 5. Exploratory Data Analysis
    render_eda_visualizations(filtered_df)

    st.markdown("---")

    # 6. Machine Learning Results
    render_ml_results()

    st.markdown("---")

    # 7. Popularity Prediction Form
    render_prediction_form(df)

    # Footer
    st.markdown("---")
    st.caption("Spotify Data Science Phase 2 Project • Built with Streamlit & Plotly")

if __name__ == "__main__":
    main()
