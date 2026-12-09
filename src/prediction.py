import pandas as pd
import joblib

# Load the trained model
model = joblib.load("models/spotify_popularity_model.pkl")


def predict_popularity(
    genre,
    release_year,
    danceability,
    energy,
    loudness,
    speechiness,
    acousticness,
    instrumentalness,
    liveness,
    valence,
    tempo,
    duration_min
):
    # Create input data
    input_data = pd.DataFrame([{
        "genre": genre,
        "release_year": release_year,
        "danceability": danceability,
        "energy": energy,
        "loudness": loudness,
        "speechiness": speechiness,
        "acousticness": acousticness,
        "instrumentalness": instrumentalness,
        "liveness": liveness,
        "valence": valence,
        "tempo": tempo,
        "duration_min": duration_min
    }])

    # Generate prediction
    prediction = model.predict(input_data)[0]

    # Keep prediction between 0 and 100
    prediction = max(0, min(100, prediction))

    return round(prediction, 2)