[README_movie_recommender.md](https://github.com/user-attachments/files/21554519/README_movie_recommender.md)
# 🎬 Movie Recommendation System (SVD-based)

This Python project demonstrates how to build a collaborative filtering movie recommendation system using the **MovieLens 100k dataset** and **Singular Value Decomposition (SVD)** via the `surprise` library.

---

## 🔍 Features

- Loads and preprocesses MovieLens ratings and movie metadata
- Trains an SVD model to predict unseen ratings
- Evaluates model accuracy with RMSE and MAE
- Implements hit-rate analysis (confusion matrix style) using top-N ranking
- Generates top-N movie recommendations per user

---

## 📊 Model Evaluation

```python
accuracy.rmse(predictions)
accuracy.mae(predictions)
print(hit_rate(top_n, predictions))
```

- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **Hit Rate**: % of left-out test items found in the top-N predicted list

---

## 🛠 Installation

```bash
pip install pandas scikit-surprise
```

---

## 🧪 Example Usage

```python
user_id = 196
recommend(user_id, 5)
```

---

## 📁 Dataset

- `u.data` — user_id, item_id, rating, timestamp
- `u.item` — movie metadata and genres

Dataset source: [MovieLens 100k](https://grouplens.org/datasets/movielens/100k/)

---

## 🧠 Algorithms Used

- **SVD (Singular Value Decomposition)** via `surprise`
- Top-N filtering and ranked evaluation

---

© 2025 Brandon B. Gibbs | [@LilBDataGuy](https://github.com/lilbdataguy)
