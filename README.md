# 🎬 AI Movie Recommendation System

An intelligent and personalized movie recommendation system built using **Machine Learning, Google Gemini AI, TMDB API, and Streamlit**.

The system combines content-based filtering, collaborative filtering, and personalized user preferences to generate relevant movie recommendations. Google Gemini provides natural-language explanations, while TMDB provides movie information such as posters, ratings, release dates, and descriptions.

---

## 🌐 Live Demo

🚀 **Live Application:**

PASTE_YOUR_STREAMLIT_APP_URL_HERE

---

## 📌 GitHub Repository

🔗 https://github.com/ujwalachetpally/AI-Movie-Recommendation-System

---

# 🎯 Project Objective

The goal of this project is to build an intelligent movie recommendation system that can provide personalized movie suggestions based on:

- Movie similarity
- User ratings
- User preferences
- Movie genres
- Collaborative user behavior
- Personalized recommendation scores

The system also provides additional movie information using the TMDB API and generates explanations using Google Gemini.

---

# 🧠 What Makes This System Smart?

The recommendation system combines multiple approaches instead of relying on a single recommendation technique.

### 1. 🎬 Content-Based Filtering

Content-based filtering recommends movies that are similar to the movie selected by the user.

The system uses movie genres and **TF-IDF** to represent movie information and calculates similarity using **cosine similarity**.

Example:

```text
Toy Story (1995)
        ↓
Content Similarity
        ↓
Toy Story 2
A Bug's Life
Mulan
Tarzan
...