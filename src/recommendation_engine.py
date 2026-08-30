# ==========================================
# AI MOVIE RECOMMENDATION ENGINE
# ==========================================

import sys
from pathlib import Path

# ==========================================
# PROJECT PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))


# ==========================================
# IMPORT DATA AND MODELS
# ==========================================

from datapreprocessing import (
    movies,
    cosine_sim,
    user_movie_matrix,
    user_similarity,
    build_user_preference_profile
)

from gemini_explanation import (
    explain_recommendation
)


# ==========================================
# GENERATE RECOMMENDATIONS
# ==========================================

def generate_recommendations(
    user_id,
    movie_title,
    num_recommendations=5
):

    # --------------------------------------
    # Check movie
    # --------------------------------------

    if movie_title not in movies["title"].values:

        return {
            "error": f"Movie not found: {movie_title}",
            "results": []
        }


    # --------------------------------------
    # Get user preferences
    # --------------------------------------

    user_preferences = build_user_preference_profile(
        user_id
    )

    preferred_genres = sorted(
        user_preferences.items(),
        key=lambda x: x[1],
        reverse=True
    )[:5]

    preferred_genres = [
        genre
        for genre, score in preferred_genres
    ]


    # --------------------------------------
    # Get selected movie index
    # --------------------------------------

    movie_index = movies[
        movies["title"] == movie_title
    ].index[0]


    # --------------------------------------
    # Content-Based Scores
    # --------------------------------------

    content_scores = cosine_sim[movie_index]


    # --------------------------------------
    # Collaborative Filtering Scores
    # --------------------------------------

    collaborative_scores = {}


    if user_id in user_movie_matrix.index:

        user_index = user_movie_matrix.index.get_loc(
            user_id
        )

        similarity_scores = user_similarity[user_index]

        similar_users = similarity_scores.argsort()[::-1]

        # Remove current user
        similar_users = [
            index
            for index in similar_users
            if index != user_index
        ]

        # Use top 10 similar users
        similar_users = similar_users[:10]


        # Collect ratings from similar users
        for similar_user_index in similar_users:

            similar_ratings = user_movie_matrix.iloc[
                similar_user_index
            ]

            for movie_id, rating in (
                similar_ratings.dropna().items()
            ):

                collaborative_scores[movie_id] = (
                    collaborative_scores.get(
                        movie_id,
                        0
                    )
                    + rating
                )


    # --------------------------------------
    # Normalize Collaborative Scores
    # --------------------------------------

    if collaborative_scores:

        max_score = max(
            collaborative_scores.values()
        )

        if max_score > 0:

            collaborative_scores = {

                movie_id: score / max_score

                for movie_id, score
                in collaborative_scores.items()

            }


    # --------------------------------------
    # Calculate Hybrid Scores
    # --------------------------------------

    recommendations = []


    for index, row in movies.iterrows():

        # Don't recommend the movie
        # the user already selected

        if row["title"] == movie_title:
            continue


        movie_id = row["movieId"]

        genres = row["genres"]


        # ----------------------------------
        # Content Score
        # ----------------------------------

        content_score = content_scores[index]


        # ----------------------------------
        # Collaborative Score
        # ----------------------------------

        collaborative_score = (
            collaborative_scores.get(
                movie_id,
                0
            )
        )


        # ----------------------------------
        # User Preference Score
        # ----------------------------------

        preference_score = 0


        for genre in genres.split():

            preference_score += (
                user_preferences.get(
                    genre,
                    0
                )
            )


        # Normalize preference
        if preference_score > 0:

            preference_score = min(
                preference_score / 20,
                1
            )

        else:

            preference_score = 0


        # ----------------------------------
        # Final Hybrid Score
        # ----------------------------------

        final_score = (

            0.40 * content_score

            + 0.30 * collaborative_score

            + 0.30 * preference_score

        )


        recommendations.append({

            "movie": row["title"],

            "score": float(final_score)

        })


    # --------------------------------------
    # Sort Recommendations
    # --------------------------------------

    recommendations.sort(
        key=lambda x: x["score"],
        reverse=True
    )


    # Get top recommendations

    recommendations = recommendations[
        :num_recommendations
    ]


    # --------------------------------------
    # Add Gemini Explanations
    # --------------------------------------

    results = []


    for recommendation in recommendations:

        recommended_movie = (
            recommendation["movie"]
        )

        score = round(
            recommendation["score"],
            4
        )


        # Generate explanation

        explanation = explain_recommendation(

            user_id=user_id,

            selected_movie=movie_title,

            recommended_movie=recommended_movie,

            score=score,

            preferred_genres=preferred_genres

        )


        results.append({

            "movie": recommended_movie,

            "score": score,

            "explanation": explanation

        })


    # --------------------------------------
    # Return Final Results
    # --------------------------------------

    return {

        "error": None,

        "results": results

    }


# ==========================================
# TESTING
# ==========================================

if __name__ == "__main__":

    output = generate_recommendations(

        user_id=1,

        movie_title="Toy Story (1995)",

        num_recommendations=5

    )


    print("\n========================================")

    print("       AI MOVIE RECOMMENDATION")

    print("========================================")


    if output["error"]:

        print(output["error"])

    else:

        for i, result in enumerate(

            output["results"],

            start=1

        ):

            print(
                f"\n{i}. {result['movie']}"
            )

            print(
                f"Score: {result['score']}"
            )

            print(
                "Why recommended:"
            )

            print(
                result["explanation"]
            )