import streamlit as st
import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from collections import defaultdict

# Load dataset
@st.cache_data
def load_data():
    url_data = "http://files.grouplens.org/datasets/movielens/ml-100k/u.data"
    url_item = "http://files.grouplens.org/datasets/movielens/ml-100k/u.item"
    df = pd.read_csv(url_data, sep="\t", names=["user_id", "item_id", "rating", "timestamp"])
    movie_columns = [
        "item_id", "title", "release_date", "video_release_date", "IMDb_URL",
        "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
        "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
        "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
    ]
    df_movies = pd.read_csv(url_item, sep="|", names=movie_columns, encoding="latin-1")
    return df, df_movies

df, df_movies = load_data()
movie_titles = dict(zip(df_movies["item_id"], df_movies["title"]))

# Train model
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(df[["user_id", "item_id", "rating"]], reader)
trainset, testset = train_test_split(data, test_size=0.2)
model = SVD()
model.fit(trainset)

# Recommend function
def recommend(user_id, num_recommendations=5):
    all_items = df["item_id"].unique()
    predicted_ratings = [model.predict(user_id, item_id).est for item_id in all_items]
    item_ratings = list(zip(all_items, predicted_ratings))
    item_ratings.sort(key=lambda x: x[1], reverse=True)
    top_items = item_ratings[:num_recommendations]
    return [(movie_titles[item_id], rating) for item_id, rating in top_items]

# UI
st.title("🎬 Movie Recommendation System")
user_ids = sorted(df["user_id"].unique())
selected_user = st.selectbox("Select a User ID", user_ids)
if st.button("Recommend Movies"):
    try:
        results = recommend(selected_user, 5)
        st.subheader(f"Top 5 Movie Recommendations for User {selected_user}")
        st.table(pd.DataFrame(results, columns=["Movie Title", "Predicted Rating"]))
    except Exception as e:
        st.error(str(e))