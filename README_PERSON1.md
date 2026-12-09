An Exploratory Data Analysis of Spotify Audio Features and Track Trends Using Machine Learning

Project Overview

This project is a two-phase analysis of Spotify track data, combining Data Analytics, Exploratory Data Analysis, Data Visualization, Machine Learning, and an Interactive Dashboard.

The project begins by analyzing Spotify audio features and track trends and is extended in Phase 2 by developing machine learning models to predict track popularity and integrating the selected model into an interactive Streamlit dashboard.

Objectives

- Analyze Spotify track and audio-feature data.
- Perform data cleaning and preprocessing.
- Explore relationships between audio characteristics and track popularity.
- Create meaningful data visualizations.
- Build and compare machine learning regression models.
- Predict the popularity of Spotify tracks.
- Develop an interactive dashboard for users to experiment with predictions.
- Deploy the interactive dashboard to make the application accessible online.


Phase 1 — Data Analytics & Visualization

Phase 1 focuses on understanding and analyzing the Spotify dataset through data preprocessing, exploratory data analysis, and visualization.

Key Activities

- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Analysis of Spotify audio features.
- Examination of relationships between audio features and popularity.
- Data visualization.
- Identification of patterns and trends in Spotify tracks.

Features Analyzed

- Danceability
- Energy
- Loudness
- Speechiness
- Acousticness
- Instrumentalness
- Liveness
- Valence
- Tempo
- Track duration
- Release year
- Genre
- Popularity


Phase 2 — Machine Learning & Interactive Dashboard

Phase 2 extends the project into a machine learning pipeline.

The main objective is to predict a track's Spotify popularity score (0–100) based on its characteristics.

Dataset

The cleaned dataset contains:

- 320 tracks
- 17 columns
- 8 genres
- Popularity scores ranging from 0–100

Input Features

The machine learning models use features such as:

- Genre
- Release year
- Danceability
- Energy
- Loudness
- Speechiness
- Acousticness
- Instrumentalness
- Liveness
- Valence
- Tempo
- Duration

Models Implemented

Three regression models were evaluated:

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

A baseline model using mean popularity was also considered for comparison.

Model Evaluation

The models were evaluated using 5-fold cross-validation.

The model with the lowest average cross-validation RMSE was selected for the final prediction system.

The selected model is integrated into the Streamlit dashboard for real-time popularity predictions.

---

Interactive Dashboard

The Phase 2 dashboard was developed using Streamlit.

Users can enter track characteristics and receive a predicted popularity score.

Dashboard Features

- Interactive input fields.
- Track feature selection.
- Machine learning-based popularity prediction.
- Interactive visualizations.
- Easy-to-use interface.
- Real-time predictions using the trained model.



Deployment

The interactive dashboard is intended to be deployed using Streamlit Community Cloud, making the Spotify popularity prediction system accessible through a public web application.

Deployment Process

1. Upload the project source code to GitHub.
2. Configure project dependencies using `requirements.txt`.
3. Connect the GitHub repository to Streamlit Community Cloud.
4. Configure the main application file as `dashboard/app.py`.
5. Deploy the application and generate a public URL.

Users will be able to interact with the dashboard, explore Spotify track features, and obtain machine learning-based popularity predictions directly through their browsers.

Deployment Platform: Streamlit Community Cloud  
Source Code: GitHub  
Deployment Status: Deployed

Technologies Used

Programming & Data Analysis
- Python
- Pandas
- NumPy

Data Visualization
- Matplotlib
- Seaborn
- Plotly

Machine Learning
- Scikit-learn
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

Dashboard
- Streamlit

Model Management
- Joblib

Development & Deployment
- Jupyter Notebook
- VS Code
- Git
- GitHub
- Streamlit Community Cloud


Project Structure

spotify-eda-ml-analysis/
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── spotify_tracks_cleaned.csv
│
├── models/
│   └── spotify_popularity_model.pkl
│
├── src/
│   └── prediction.py
│
├── README.md
└── requirements.txt

Project Contribution

Phase 1 — Data Analytics & Visualization

Data preprocessing.

Exploratory data analysis.

Data visualization.

Spotify audio-feature analysis.

Identification of track trends and patterns.

Phase 2 — Machine Learning & Interactive Dashboard

Machine learning model development.

Model comparison and evaluation.

Popularity prediction pipeline.

Streamlit dashboard development.

Interactive visualization and prediction interface.

Future Improvements

Use a larger Spotify dataset for improved generalization.

Experiment with additional machine learning algorithms.

Add hyperparameter tuning.

Improve prediction accuracy.

Add more interactive visualizations.

Complete deployment using Streamlit Community Cloud.

Incorporate additional Spotify metadata and features.

Project Summary

This project demonstrates an end-to-end workflow, from data analysis and visualization to machine learning, interactive application development, and cloud deployment using Spotify track data.

Phase 1 → Data Analytics & Visualization

Phase 2 → Machine Learning & Interactive Dashboard

Final Stage → Deployment & Public Accessibility

Author

Shalini Kuntrapakam

GitHub: kuntrapakamshalini
