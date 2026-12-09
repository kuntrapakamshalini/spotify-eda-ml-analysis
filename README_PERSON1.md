# Spotify Phase 2 — Person 1 ML/Data Science

## Objective

Predict Spotify track popularity using audio features and genre information.

## Dataset

Cleaned dataset:

`data/spotify_tracks_cleaned.csv`

Dataset size:

- 320 tracks
- 17 columns
- 8 genres
- Popularity range: 0–100

## Target Variable

`popularity`

## Features Used

The ML model uses:

- genre
- release_year
- danceability
- energy
- loudness
- speechiness
- acousticness
- instrumentalness
- liveness
- valence
- tempo
- duration_min

The following columns were NOT used as ML features:

- track_id
- track_name
- artist
- duration_ms

## Models Tested

Three regression models were tested:

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

A baseline model using mean popularity was also evaluated.

## Cross-Validation

5-fold cross-validation was performed.

Random Forest was selected as the final model because it had the lowest average cross-validation RMSE among the three ML models.

Random Forest CV results:

- MAE: 16.2411
- RMSE: 20.0594
- R²: -0.0789

## Final Model

Final model:

`Random Forest Regressor`

Saved model:

`models/spotify_popularity_model.pkl`

The model was trained on the complete cleaned dataset after model selection.

## Prediction Function

Person 2 can use:

`src/prediction.py`

Function:

`predict_popularity()`

Example:

```python
from prediction import predict_popularity

prediction = predict_popularity(
    genre="Edm",
    release_year=2015,
    danceability=0.75,
    energy=0.80,
    loudness=-5.0,
    speechiness=0.05,
    acousticness=0.10,
    instrumentalness=0.00,
    liveness=0.15,
    valence=0.70,
    tempo=125.98,
    duration_min=3.70
)

print(prediction)