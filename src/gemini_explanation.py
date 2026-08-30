# ==========================================
# GEMINI EXPLANATION MODULE
# ==========================================

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


# ==========================================
# PROJECT PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

env_path = BASE_DIR / ".env"

load_dotenv(env_path)


# ==========================================
# GEMINI API KEY
# ==========================================

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found in .env"
    )


# ==========================================
# GEMINI CLIENT
# ==========================================

client = genai.Client(
    api_key=api_key
)


# ==========================================
# EXPLANATION FUNCTION
# ==========================================

def explain_recommendation(
    user_id,
    selected_movie,
    recommended_movie,
    score,
    preferred_genres
):

    prompt = f"""
You are an AI movie recommendation assistant.

Explain why a movie was recommended to a user.

User ID:
{user_id}

Selected movie:
{selected_movie}

Recommended movie:
{recommended_movie}

Recommendation score:
{score}

User preferred genres:
{", ".join(preferred_genres)}

Write a short explanation in 2 or 3 sentences.

Explain:
1. The relationship between the selected movie
   and recommended movie.
2. How the recommendation matches the user's
   preferred genres.

Do not invent facts that are not provided.
"""


    # ======================================
    # TRY GEMINI REQUEST
    # ======================================

    try:

        response = client.models.generate_content(

            model="gemini-3.6-flash",

            contents=prompt

        )


        # ==================================
        # CHECK RESPONSE
        # ==================================

        if response is not None:

            if response.text:

                return response.text.strip()


        return (
            f"{recommended_movie} was recommended "
            f"because it received a high hybrid "
            f"recommendation score of {score} and "
            f"matches the user's preferred genres."
        )


    # ======================================
    # HANDLE API CONNECTION ERRORS
    # ======================================

    except Exception as e:

        print(
            "\nGemini API error:"
        )

        print(e)


        # Do NOT crash the application.
        # Return a fallback explanation.

        return (
            f"{recommended_movie} was recommended "
            f"because it has a strong recommendation "
            f"score of {score} and matches the user's "
            f"movie preferences."
        )


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    explanation = explain_recommendation(

        user_id=1,

        selected_movie="Toy Story (1995)",

        recommended_movie="Toy Story 2 (1999)",

        score=0.9694,

        preferred_genres=[
            "Drama",
            "Children's",
            "Animation",
            "Musical",
            "Comedy"
        ]

    )

    print(
        "\n========== AI EXPLANATION =========="
    )

    print(explanation)