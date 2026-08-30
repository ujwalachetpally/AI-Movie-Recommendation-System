import os
import json
import subprocess
import re
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv


# ==========================================
# PROJECT PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"

load_dotenv(ENV_FILE)


# ==========================================
# TMDB CONFIGURATION
# ==========================================

TMDB_ACCESS_TOKEN = os.getenv("TMDB_ACCESS_TOKEN")

BASE_URL = "https://api.themoviedb.org/3"

POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"


# ==========================================
# CLEAN MOVIE TITLE
# ==========================================

def clean_movie_title(movie_title):

    if not movie_title:
        return ""

    title = str(movie_title).strip()

    # Remove year
    title = re.sub(
        r"\s*\(\d{4}\)\s*$",
        "",
        title
    )

    title = title.strip()

    # MovieLens format:
    # "Bug's Life, A"
    #
    # TMDB:
    # "A Bug's Life"

    match = re.match(
        r"^(.*),\s*(A|An|The)$",
        title,
        re.IGNORECASE
    )

    if match:

        main_title = match.group(1).strip()
        article = match.group(2).strip()

        title = (
            article
            + " "
            + main_title
        )

    return title


# ==========================================
# CURL REQUEST
# ==========================================

def tmdb_request(url):

    if not TMDB_ACCESS_TOKEN:
        print("ERROR: TMDB_ACCESS_TOKEN not found.")
        return None

    for attempt in range(1, 4):

        print(
            f"TMDB request attempt {attempt}/3..."
        )

        try:

            command = [
                "curl.exe",
                "--http1.1",
                "-s",
                "-S",

                "--connect-timeout",
                "15",

                "--max-time",
                "45",

                "-H",
                f"Authorization: Bearer {TMDB_ACCESS_TOKEN}",

                "-H",
                "accept: application/json",

                url
            ]

            process = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=60
            )

            # IMPORTANT:
            # TMDB sends UTF-8.
            # Decode manually instead of allowing
            # Windows cp1252 decoding.

            response_bytes = process.stdout

            response_text = response_bytes.decode(
                "utf-8",
                errors="replace"
            ).strip()

            stderr_text = process.stderr.decode(
                "utf-8",
                errors="replace"
            ).strip()

            # ----------------------------------
            # CURL FAILED
            # ----------------------------------

            if process.returncode != 0:

                print(
                    "TMDB CURL ERROR:",
                    stderr_text
                )

                continue

            # ----------------------------------
            # EMPTY RESPONSE
            # ----------------------------------

            if not response_text:

                print(
                    "TMDB returned an empty response."
                )

                continue

            # ----------------------------------
            # JSON
            # ----------------------------------

            try:

                data = json.loads(
                    response_text
                )

            except json.JSONDecodeError as e:

                print(
                    "TMDB JSON ERROR:",
                    str(e)
                )

                print(
                    "Response:",
                    response_text[:500]
                )

                continue

            # ----------------------------------
            # TMDB API ERROR
            # ----------------------------------

            if data.get("success") is False:

                print(
                    "TMDB API ERROR:",
                    data.get(
                        "status_message"
                    )
                )

                return None

            # ----------------------------------
            # SUCCESS
            # ----------------------------------

            return data

        except subprocess.TimeoutExpired:

            print(
                "TMDB request timed out."
            )

        except Exception as e:

            print(
                "TMDB REQUEST ERROR:",
                type(e).__name__,
                str(e)
            )

    print(
        "TMDB request failed after 3 attempts."
    )

    return None
# ==========================================
# SEARCH MOVIE
# ==========================================

def search_movie(movie_title):

    if not movie_title:

        return None

    cleaned_title = clean_movie_title(
        movie_title
    )

    encoded_title = quote(
        cleaned_title
    )

    url = (
        f"{BASE_URL}/search/movie"
        f"?query={encoded_title}"
        f"&language=en-US"
        f"&include_adult=false"
    )

    data = tmdb_request(url)

    if not data:

        return None

    results = data.get(
        "results",
        []
    )

    if not results:

        print(
            f"TMDB movie not found: "
            f"{cleaned_title}"
        )

        return None

    # ======================================
    # FIND BEST MATCH
    # ======================================

    search_title = cleaned_title.lower()

    for movie in results:

        tmdb_title = (
            movie.get("title", "")
            .lower()
        )

        original_title = (
            movie.get(
                "original_title",
                ""
            )
            .lower()
        )

        if (
            tmdb_title == search_title
            or original_title == search_title
        ):

            return movie

    # If exact match is unavailable,
    # use the first result.

    return results[0]


# ==========================================
# GET MOVIE DETAILS
# ==========================================

def get_movie_details(movie_title):

    movie = search_movie(
        movie_title
    )

    if not movie:

        return None

    poster_path = movie.get(
        "poster_path"
    )

    backdrop_path = movie.get(
        "backdrop_path"
    )

    poster_url = None

    backdrop_url = None

    if poster_path:

        poster_url = (
            POSTER_BASE_URL
            + poster_path
        )

    if backdrop_path:

        backdrop_url = (
            "https://image.tmdb.org/t/p/w1280"
            + backdrop_path
        )

    return {

        "id":
            movie.get("id"),

        "title":
            movie.get("title"),

        "original_title":
            movie.get(
                "original_title"
            ),

        "overview":
            movie.get("overview"),

        "release_date":
            movie.get(
                "release_date"
            ),

        "rating":
            movie.get(
                "vote_average"
            ),

        "vote_count":
            movie.get(
                "vote_count"
            ),

        "poster":
            poster_url,

        "backdrop":
            backdrop_url

    }


# ==========================================
# GET MOVIE POSTER
# ==========================================

def get_movie_poster(movie_title):

    details = get_movie_details(
        movie_title
    )

    if not details:

        return None

    return details.get(
        "poster"
    )


# ==========================================
# TEST MULTIPLE MOVIES
# ==========================================

def test_movie(movie_title):

    print()
    print(
        "Testing:",
        movie_title
    )

    details = get_movie_details(
        movie_title
    )

    if details:

        print(
            "SUCCESS"
        )

        print(
            "TMDB Title:",
            details["title"]
        )

        print(
            "TMDB ID:",
            details["id"]
        )

        print(
            "Rating:",
            details["rating"]
        )

        print(
            "Poster:",
            details["poster"]
        )

    else:

        print(
            "FAILED"
        )


# ==========================================
# MAIN TEST
# ==========================================

if __name__ == "__main__":

    print()
    print(
        "======================================"
    )

    print(
        "       TMDB MOVIE TEST"
    )

    print(
        "======================================"
    )

    print()

    print(
        ".env exists:",
        ENV_FILE.exists()
    )

    print()

    print(
        "TMDB token found:",
        bool(TMDB_ACCESS_TOKEN)
    )

    print()

    # Test the exact movie names
    # coming from your recommendation system.

    test_movie(
        "Toy Story 2 (1999)"
    )

    test_movie(
        "Bug's Life, A (1998)"
    )

    test_movie(
        "Mulan (1998)"
    )

    test_movie(
        "Tarzan (1999)"
    )

    test_movie(
        "Aladdin (1992)"
    )

    print()
    print(
        "======================================"
    )

    print(
        "             TEST COMPLETE"
    )

    print(
        "======================================"
    )