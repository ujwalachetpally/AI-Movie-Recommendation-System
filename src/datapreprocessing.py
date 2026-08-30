import pandas as pd
from pathlib import Path

# Project root folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load datasets
movies = pd.read_csv(BASE_DIR / "data" / "movies.csv")
ratings = pd.read_csv(BASE_DIR / "data" / "ratings.csv")
recommendations = pd.read_csv(BASE_DIR / "data" / "recommendations.csv")

# Display dataset information
print("========== MOVIES DATA ==========")
print("Shape:", movies.shape)
print("Columns:", movies.columns.tolist())
print(movies.head())

print("\n========== RATINGS DATA ==========")
print("Shape:", ratings.shape)
print("Columns:", ratings.columns.tolist())
print(ratings.head())

print("\n========== RECOMMENDATIONS DATA ==========")
print("Shape:", recommendations.shape)
print("Columns:", recommendations.columns.tolist())
print(recommendations.head())

print("\n========== DATA QUALITY CHECK ==========")

print("\nMissing values in movies:")
print(movies.isnull().sum())

print("\nMissing values in ratings:")
print(ratings.isnull().sum())

print("\nDuplicate rows in movies:", movies.duplicated().sum())
print("Duplicate rows in ratings:", ratings.duplicated().sum())

print("\nNumber of unique users:", ratings["userId"].nunique())
print("Number of unique movies:", movies["movieId"].nunique())

print("\nRating range:")
print("Minimum rating:", ratings["rating"].min())
print("Maximum rating:", ratings["rating"].max())

# ==========================================
# STEP 5: CLEAN MOVIE GENRES
# ==========================================

# Replace "|" with spaces
movies["genres"] = movies["genres"].str.replace("|", " ", regex=False)

print("\n========== CLEANED GENRES ==========")
print(movies[["movieId", "title", "genres"]].head(10))

# ==========================================
# STEP 6: TF-IDF CONTENT-BASED MODEL
# ==========================================

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Create TF-IDF vectorizer
tfidf = TfidfVectorizer()

# Convert movie genres into TF-IDF vectors
tfidf_matrix = tfidf.fit_transform(movies["genres"])

print("\n========== TF-IDF MODEL ==========")
print("TF-IDF matrix shape:", tfidf_matrix.shape)

# Calculate similarity between movies
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

print("Cosine similarity matrix shape:", cosine_sim.shape)

# ==========================================
# ==========================================
# STEP 7: MOVIE RECOMMENDATION FUNCTION
# ==========================================

movie_indices = pd.Series(
    movies.index,
    index=movies["title"]
).drop_duplicates()


def recommend_movies(movie_title, num_recommendations=10):

    if movie_title not in movie_indices:
        print("Movie not found:", movie_title)
        return

    idx = movie_indices[movie_title]

    similarity_scores = list(enumerate(cosine_sim[idx]))

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = similarity_scores[
        1:num_recommendations + 1
    ]

    recommended_indices = [
        i[0] for i in similarity_scores
    ]

    print("\n========== RECOMMENDATIONS ==========")
    print("Movies similar to:", movie_title)

    for i, movie_index in enumerate(
        recommended_indices,
        start=1
    ):
        print(
            i,
            "-",
            movies.iloc[movie_index]["title"]
        )


# Test recommendation
recommend_movies("Toy Story (1995)")

# ==========================================
# STEP 8: COLLABORATIVE FILTERING
# ==========================================

# Create User-Movie Rating Matrix
user_movie_matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
)

print("\n========== COLLABORATIVE FILTERING ==========")
print("User-Movie Matrix Shape:", user_movie_matrix.shape)

print("\nFirst 5 rows:")
print(user_movie_matrix.head())

# ==========================================
# STEP 9: FIND SIMILAR USERS
# ==========================================

from sklearn.metrics.pairwise import cosine_similarity

# Fill missing ratings with 0
user_movie_filled = user_movie_matrix.fillna(0)

# Calculate similarity between users
user_similarity = cosine_similarity(user_movie_filled)

print("\n========== USER SIMILARITY ==========")
print("User similarity matrix shape:", user_similarity.shape)

# ==========================================
# STEP 10: COLLABORATIVE RECOMMENDATIONS
# ==========================================

def collaborative_recommend(user_id, num_recommendations=10):

    # Check if user exists
    if user_id not in user_movie_matrix.index:
        print("User not found:", user_id)
        return

    # Get user's index
    user_index = user_movie_matrix.index.get_loc(user_id)

    # Get similarity scores for this user
    similarity_scores = user_similarity[user_index]

    # Sort users by similarity
    similar_users = similarity_scores.argsort()[::-1]

    # Remove the user itself
    similar_users = similar_users[similar_users != user_index]

    # Select top similar users
    top_users = similar_users[:10]

    # Movies already rated by the user
    user_ratings = user_movie_matrix.iloc[user_index]

    rated_movies = user_ratings.dropna().index

    # Collect movie scores
    movie_scores = {}

    for similar_user_index in top_users:

        similar_user_ratings = user_movie_matrix.iloc[
            similar_user_index
        ]

        for movie_id, rating in similar_user_ratings.dropna().items():

            # Don't recommend movies already rated
            if movie_id not in rated_movies:

                if movie_id not in movie_scores:
                    movie_scores[movie_id] = []

                movie_scores[movie_id].append(rating)

    # Calculate average rating
    movie_average_scores = {
        movie_id: sum(scores) / len(scores)
        for movie_id, scores in movie_scores.items()
    }

    # Sort movies by predicted rating
    recommended_movies = sorted(
        movie_average_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:num_recommendations]

    print("\n========== COLLABORATIVE RECOMMENDATIONS ==========")
    print("Recommendations for User:", user_id)

    for i, (movie_id, score) in enumerate(
        recommended_movies,
        start=1
    ):

        movie_title = movies.loc[
            movies["movieId"] == movie_id,
            "title"
        ].iloc[0]

        print(
            i,
            "-",
            movie_title,
            "| Predicted Rating:",
            round(score, 2)
        )


# Test collaborative recommendation
collaborative_recommend(1)

# ==========================================
# STEP 11: HYBRID RECOMMENDER
# ==========================================

def hybrid_recommend(user_id, movie_title, num_recommendations=10):

    # Check movie
    if movie_title not in movie_indices:
        print("Movie not found:", movie_title)
        return

    # -----------------------------
    # CONTENT-BASED SCORES
    # -----------------------------

    movie_index = movie_indices[movie_title]

    content_scores = cosine_sim[movie_index]

    # -----------------------------
    # COLLABORATIVE SCORES
    # -----------------------------

    collaborative_scores = pd.Series(
        0.0,
        index=movies["movieId"]
    )

    if user_id in user_movie_matrix.index:

        user_index = user_movie_matrix.index.get_loc(user_id)

        similarity_scores = user_similarity[user_index]

        similar_users = similarity_scores.argsort()[::-1]

        similar_users = similar_users[
            similar_users != user_index
        ]

        top_users = similar_users[:10]

        for similar_user_index in top_users:

            similar_user_ratings = user_movie_matrix.iloc[
                similar_user_index
            ]

            for movie_id, rating in similar_user_ratings.dropna().items():

                if movie_id in collaborative_scores.index:
                    collaborative_scores[movie_id] += rating

    # Normalize collaborative scores
    if collaborative_scores.max() > 0:
        collaborative_scores = (
            collaborative_scores /
            collaborative_scores.max()
        )

    # -----------------------------
    # COMBINE SCORES
    # -----------------------------

    hybrid_scores = []

    for index, row in movies.iterrows():

        movie_id = row["movieId"]

        content_score = content_scores[index]

        collaborative_score = collaborative_scores.get(
            movie_id,
            0
        )

        final_score = (
            0.6 * content_score
            + 0.4 * collaborative_score
        )

        hybrid_scores.append(
            (movie_id, row["title"], final_score)
        )

    # Sort recommendations
    hybrid_scores = sorted(
        hybrid_scores,
        key=lambda x: x[2],
        reverse=True
    )

    # Remove selected movie
    hybrid_scores = [
        movie for movie in hybrid_scores
        if movie[1] != movie_title
    ]

    # Top recommendations
    recommendations = hybrid_scores[
        :num_recommendations
    ]

    # Display
    print("\n========== HYBRID RECOMMENDATIONS ==========")
    print("User:", user_id)
    print("Based on:", movie_title)

    for i, (movie_id, title, score) in enumerate(
        recommendations,
        start=1
    ):

        print(
            i,
            "-",
            title,
            "| Hybrid Score:",
            round(score, 4)
        )


# Test Hybrid Recommendation
hybrid_recommend(
    user_id=1,
    movie_title="Toy Story (1995)"
)

# ==========================================
# STEP 12: USER PREFERENCE LEARNING
# ==========================================

def get_user_preferences(user_id):

    # Check whether user exists
    if user_id not in ratings["userId"].values:
        print("User not found:", user_id)
        return None

    # Get user's ratings
    user_ratings = ratings[
        ratings["userId"] == user_id
    ]

    # Keep only highly rated movies
    liked_movies = user_ratings[
        user_ratings["rating"] >= 4
    ]

    # Merge ratings with movie information
    liked_movies = liked_movies.merge(
        movies,
        on="movieId",
        how="left"
    )

    # Count genres
    genre_counts = {}

    for genres in liked_movies["genres"]:

        for genre in genres.split():

            if genre not in genre_counts:
                genre_counts[genre] = 0

            genre_counts[genre] += 1

    # Sort genres by preference
    preferred_genres = sorted(
        genre_counts.items(),
        key=lambda x: x[1],
        reverse=True
    )

    print("\n========== USER PREFERENCE PROFILE ==========")
    print("User:", user_id)

    print("\nPreferred Genres:")

    for genre, count in preferred_genres[:10]:

        print(
            genre,
            "->",
            count,
            "liked movies"
        )

    return preferred_genres


# Test User Preference Learning
get_user_preferences(1)

# ==========================================
# STEP 13: USER FEEDBACK LEARNING
# ==========================================

def update_user_feedback(user_id, movie_title, user_rating):

    # Find movie
    movie_data = movies[
        movies["title"] == movie_title
    ]

    if movie_data.empty:
        print("Movie not found:", movie_title)
        return

    movie_id = movie_data.iloc[0]["movieId"]

    # Get movie genres
    movie_genres = movie_data.iloc[0]["genres"]

    print("\n========== USER FEEDBACK ==========")
    print("User:", user_id)
    print("Movie:", movie_title)
    print("Rating:", user_rating)

    # Display feedback interpretation
    if user_rating >= 4:
        print("Feedback: User LIKES this movie")

    elif user_rating <= 2:
        print("Feedback: User DISLIKES this movie")

    else:
        print("Feedback: User is NEUTRAL")

    print("Movie Genres:", movie_genres)

    # Show preference impact
    if user_rating >= 4:

        print("\nPreference updated positively for:")

        for genre in movie_genres.split():
            print("+", genre)

    elif user_rating <= 2:

        print("\nPreference updated negatively for:")

        for genre in movie_genres.split():
            print("-", genre)

    return movie_genres


# Test feedback
update_user_feedback(
    user_id=1,
    movie_title="Toy Story (1995)",
    user_rating=5
)

# ==========================================
# STEP 14: PERSISTENT PREFERENCE LEARNING
# ==========================================

def build_user_preference_profile(user_id):

    # Get user's ratings
    user_ratings = ratings[
        ratings["userId"] == user_id
    ]

    # Merge with movie genres
    user_data = user_ratings.merge(
        movies[["movieId", "genres"]],
        on="movieId",
        how="left"
    )

    genre_scores = {}

    # Process every rated movie
    for _, row in user_data.iterrows():

        rating = row["rating"]
        genres = row["genres"]

        # Convert rating into preference signal
        if rating >= 4:
            score = 1

        elif rating <= 2:
            score = -1

        else:
            score = 0

        # Update each genre
        for genre in genres.split():

            if genre not in genre_scores:
                genre_scores[genre] = 0

            genre_scores[genre] += score

    # Sort genres by preference score
    sorted_preferences = sorted(
        genre_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    # ==========================================
# STEP 14: PERSISTENT PREFERENCE LEARNING
# ==========================================

def build_user_preference_profile(user_id):

    # Get user's ratings
    user_ratings = ratings[
        ratings["userId"] == user_id
    ]

    # Merge with movie genres
    user_data = user_ratings.merge(
        movies[["movieId", "genres"]],
        on="movieId",
        how="left"
    )

    genre_scores = {}

    # Process every rated movie
    for _, row in user_data.iterrows():

        rating = row["rating"]
        genres = row["genres"]

        # Convert rating into preference signal
        if rating >= 4:
            score = 1

        elif rating <= 2:
            score = -1

        else:
            score = 0

        # Update each genre
        for genre in genres.split():

            if genre not in genre_scores:
                genre_scores[genre] = 0

            genre_scores[genre] += score

    # Sort genres by preference score
    sorted_preferences = sorted(
        genre_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    print("\n========== LEARNED USER PREFERENCES ==========")
    print("User:", user_id)

    for genre, score in sorted_preferences:
        print(
            genre,
            "->",
            score
        )

    return genre_scores


# Test preference learning
#user_preferences = build_user_preference_profile(1)

# ==========================================
# STEP 15: PERSONALIZED HYBRID RECOMMENDER
# ==========================================

def personalized_hybrid_recommend(
    user_id,
    movie_title,
    num_recommendations=10
):

    # Check movie
    if movie_title not in movie_indices:
        print("Movie not found:", movie_title)
        return

    # Build user preference profile
    user_preferences = build_user_preference_profile(
        user_id
    )

    # Get selected movie index
    movie_index = movie_indices[movie_title]

    # Content scores
    content_scores = cosine_sim[movie_index]

    # Collaborative scores
    collaborative_scores = pd.Series(
        0.0,
        index=movies["movieId"]
    )

    if user_id in user_movie_matrix.index:

        user_index = user_movie_matrix.index.get_loc(
            user_id
        )

        similarity_scores = user_similarity[user_index]

        similar_users = similarity_scores.argsort()[::-1]

        similar_users = similar_users[
            similar_users != user_index
        ]

        top_users = similar_users[:10]

        for similar_user_index in top_users:

            similar_user_ratings = user_movie_matrix.iloc[
                similar_user_index
            ]

            for movie_id, rating in (
                similar_user_ratings.dropna().items()
            ):

                if movie_id in collaborative_scores.index:

                    collaborative_scores[movie_id] += rating

    # Normalize collaborative scores
    if collaborative_scores.max() > 0:

        collaborative_scores = (
            collaborative_scores
            / collaborative_scores.max()
        )

    # Calculate final scores
    hybrid_scores = []

    for index, row in movies.iterrows():

        movie_id = row["movieId"]
        genres = row["genres"]

        # Content score
        content_score = content_scores[index]

        # Collaborative score
        collaborative_score = collaborative_scores.get(
            movie_id,
            0
        )

        # User preference score
        preference_score = 0

        for genre in genres.split():

            preference_score += user_preferences.get(
                genre,
                0
            )

        # Normalize preference score
        if preference_score > 0:

            preference_score = min(
                preference_score / 20,
                1
            )

        else:
            preference_score = 0

        # Final score
        final_score = (
            0.40 * content_score
            + 0.30 * collaborative_score
            + 0.30 * preference_score
        )

        hybrid_scores.append(
            (
                movie_id,
                row["title"],
                final_score
            )
        )

    # Sort
    hybrid_scores = sorted(
        hybrid_scores,
        key=lambda x: x[2],
        reverse=True
    )

    # Remove selected movie
    hybrid_scores = [
        movie
        for movie in hybrid_scores
        if movie[1] != movie_title
    ]

    # Top recommendations
    recommendations = hybrid_scores[
        :num_recommendations
    ]

    print(
        "\n========== PERSONALIZED HYBRID =========="
    )

    print("User:", user_id)
    print("Based on:", movie_title)

    for i, (movie_id, title, score) in enumerate(
        recommendations,
        start=1
    ):

        print(
            i,
            "-",
            title,
            "| Final Score:",
            round(score, 4)
        )


# Test personalized recommender
personalized_hybrid_recommend(
    user_id=1,
    movie_title="Toy Story (1995)"
)