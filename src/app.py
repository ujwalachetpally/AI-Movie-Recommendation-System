import streamlit as st
import sys
import re
from pathlib import Path
from html import unescape


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ============================================================
# IMPORT RECOMMENDATION ENGINE
# ============================================================

try:
    from recommendation_engine import generate_recommendations
except ImportError as error:
    st.error("❌ Could not import recommendation_engine.py")
    st.code(str(error))
    st.stop()


# ============================================================
# OPTIONAL TMDB IMPORT
# ============================================================

try:
    from tmdb_api import get_movie_details
    TMDB_AVAILABLE = True
except Exception:
    TMDB_AVAILABLE = False


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clean_html_text(text):
    """
    Removes HTML tags from text.

    This prevents Gemini or another component from displaying
    HTML code such as <div>, <p>, <h2>, etc. on the page.
    """

    if text is None:
        return ""

    text = str(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Convert HTML entities
    text = unescape(text)

    # Clean excessive whitespace
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def format_genres(genres):
    """
    Converts genre strings such as:

    Animation|Children's|Comedy

    into:

    Animation • Children's • Comedy
    """

    if not genres:
        return "Not available"

    genres = str(genres)

    genres = genres.replace("|", " • ")
    genres = genres.replace(",", " • ")

    return genres


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_tmdb_data(movie_name):
    """
    Gets TMDB information.

    Results are cached for one hour to reduce repeated API calls.
    """

    if not TMDB_AVAILABLE:
        return None

    try:
        data = get_movie_details(movie_name)

        if data:
            return data

    except Exception:
        pass

    return None


def get_poster_url(data):
    """
    Safely extracts the poster URL from TMDB data.
    """

    if not data:
        return None

    poster = (
        data.get("poster")
        or data.get("poster_url")
        or data.get("poster_path")
    )

    if not poster:
        return None

    poster = str(poster).strip()

    if poster.startswith("/"):
        poster = "https://image.tmdb.org/t/p/w500" + poster

    return poster


def display_movie_details(movie_name):
    """
    Displays TMDB movie information using only native Streamlit.

    No HTML is used.
    """

    data = get_cached_tmdb_data(movie_name)

    if not data:
        st.info("🎬 TMDB information is temporarily unavailable.")
        return

    # --------------------------------------------------------
    # POSTER
    # --------------------------------------------------------

    poster = get_poster_url(data)

    if poster:
        try:
            st.image(
                poster,
                width=240
            )
        except Exception:
            st.info("🎬 Poster unavailable.")
    else:
        st.info("🎬 Poster unavailable.")

    # --------------------------------------------------------
    # TITLE
    # --------------------------------------------------------

    tmdb_title = (
        data.get("title")
        or data.get("name")
    )

    if tmdb_title:
        st.write(f"**TMDB Title:** {tmdb_title}")

    # --------------------------------------------------------
    # RATING
    # --------------------------------------------------------

    rating = (
        data.get("rating")
        if data.get("rating") is not None
        else data.get("vote_average")
    )

    if rating is not None:

        try:
            rating_value = float(rating)

            st.metric(
                "⭐ TMDB Rating",
                f"{rating_value:.1f}/10"
            )

        except Exception:
            pass

    # --------------------------------------------------------
    # RELEASE DATE
    # --------------------------------------------------------

    release_date = (
        data.get("release_date")
        or data.get("release")
    )

    if release_date:
        st.write(f"📅 **Release Date:** {release_date}")

    # --------------------------------------------------------
    # OVERVIEW
    # --------------------------------------------------------

    overview = data.get("overview")

    if overview:
        st.write("📖 **Overview**")
        st.write(clean_html_text(overview))


# ============================================================
# CUSTOM STREAMLIT STYLING
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 20px;
        color: #777777;
        margin-bottom: 25px;
    }

    .recommendation-box {
        padding: 20px;
        border-radius: 15px;
        border: 1px solid rgba(128,128,128,0.25);
        margin-bottom: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🎬 Movie Explorer")

    st.write(
        "AI-powered personalized movie recommendations."
    )

    st.divider()

    st.header("👤 User Information")

    user_id = st.number_input(
        "Enter User ID",
        min_value=1,
        max_value=6040,
        value=1,
        step=1
    )

    st.divider()

    st.header("🧠 Recommendation Engine")

    st.write("🧠 Content-Based Filtering")
    st.write("👥 Collaborative Filtering")
    st.write("🎯 User Preferences")
    st.write("🤖 Google Gemini")
    st.write("🎬 TMDB")

    st.divider()

    st.caption(
        "Dataset: MovieLens\n\n"
        "Movies: 3,883\n\n"
        "Users: 6,040"
    )


# ============================================================
# HERO SECTION
# ============================================================

st.markdown(
    '<div class="main-title">🎬 AI Movie Recommendation System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover movies you\'ll love using Machine Learning + Generative AI'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    "Get personalized movie recommendations using "
    "**content-based filtering**, **collaborative filtering**, "
    "**user preferences**, **Google Gemini**, and **TMDB**."
)


# ============================================================
# FEATURES
# ============================================================

st.header("✨ What Makes This System Smart?")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.subheader("🧠 Hybrid ML")
    st.write(
        "Combines content similarity, collaborative filtering "
        "and user preferences."
    )

with col2:
    st.subheader("🎯 Personalized")
    st.write(
        "Learns from individual user preferences to improve "
        "recommendations."
    )

with col3:
    st.subheader("🤖 Gemini AI")
    st.write(
        "Generates natural-language explanations for "
        "recommended movies."
    )

with col4:
    st.subheader("🎬 TMDB")
    st.write(
        "Provides posters, ratings, release dates and "
        "movie information."
    )


st.divider()


# ============================================================
# MOVIE INPUT
# ============================================================

st.header("🎥 Choose a Movie")

st.write(
    "Enter the movie you like and our recommendation engine "
    "will find movies that match your interests."
)

movie_title = st.text_input(
    "Movie title",
    value="Toy Story (1995)",
    placeholder="Example: Toy Story (1995)"
)


# ============================================================
# RECOMMENDATION BUTTON
# ============================================================

get_recommendations = st.button(
    "🎯 Get My Recommendations",
    type="primary",
    use_container_width=True
)


# ============================================================
# RECOMMENDATION PROCESS
# ============================================================

if get_recommendations:

    # --------------------------------------------------------
    # VALIDATE MOVIE
    # --------------------------------------------------------

    if not movie_title.strip():

        st.warning(
            "⚠️ Please enter a movie title."
        )

        st.stop()

    # --------------------------------------------------------
    # RECOMMENDATION HEADER
    # --------------------------------------------------------

    st.header("🍿 Your Recommendations")

    st.info(
        f"Finding recommendations for User {int(user_id)} "
        f"based on **{movie_title.strip()}**..."
    )

    # --------------------------------------------------------
    # GENERATE RECOMMENDATIONS
    # --------------------------------------------------------

    with st.spinner(
        "🤖 Running Hybrid ML + Gemini..."
    ):

        try:

            output = generate_recommendations(
                user_id=int(user_id),
                movie_title=movie_title.strip(),
                num_recommendations=5
            )

        except Exception as error:

            output = {
                "error": str(error),
                "results": []
            }

    # --------------------------------------------------------
    # CHECK OUTPUT
    # --------------------------------------------------------

    if not isinstance(output, dict):

        st.error(
            "❌ The recommendation engine returned "
            "an unexpected result."
        )

        st.stop()

    error_message = output.get("error")

    if error_message:

        st.error(
            f"❌ Recommendation Error: {error_message}"
        )

        st.stop()

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    results = output.get("results", [])

    if not results:

        st.warning(
            "No recommendations were found."
        )

        st.stop()

    # --------------------------------------------------------
    # SUCCESS
    # --------------------------------------------------------

    st.success(
        "✅ Recommendations generated successfully!"
    )

    st.subheader("⭐ Top Recommendations")

    # ========================================================
    # DISPLAY RECOMMENDATIONS
    # ========================================================

    for i, result in enumerate(results, start=1):

        # ----------------------------------------------------
        # GET VALUES
        # ----------------------------------------------------

        movie_name = result.get(
            "movie",
            "Unknown Movie"
        )

        score = result.get(
            "score",
            0
        )

        genres = result.get(
            "genres",
            ""
        )

        explanation = result.get(
            "explanation",
            ""
        )

        # ----------------------------------------------------
        # CLEAN EXPLANATION
        # ----------------------------------------------------

        explanation = clean_html_text(explanation)

        if not explanation:

            explanation = (
                "This movie was recommended because it matches "
                "your selected movie and your learned preferences."
            )

        # ----------------------------------------------------
        # SCORE
        # ----------------------------------------------------

        try:
            score = float(score)

        except Exception:
            score = 0.0

        score = max(
            0.0,
            min(score, 1.0)
        )

        percentage = int(
            round(score * 100)
        )

        # ----------------------------------------------------
        # MOVIE SEPARATOR
        # ----------------------------------------------------

        st.divider()

        # ----------------------------------------------------
        # MOVIE TITLE
        # ----------------------------------------------------

        st.subheader(
            f"{i}. 🎬 {movie_name}"
        )

        # ----------------------------------------------------
        # MOVIE CONTENT
        # ----------------------------------------------------

        poster_column, information_column = st.columns(
            [1, 2]
        )

        # ====================================================
        # LEFT COLUMN
        # ====================================================

        with poster_column:

            st.write("### 🎬 Movie")

            display_movie_details(
                movie_name
            )

        # ====================================================
        # RIGHT COLUMN
        # ====================================================

        with information_column:

            st.write("### 🎯 Recommendation Match")

            # Match percentage
            st.metric(
                "Match",
                f"{percentage}%"
            )

            # Native Streamlit progress bar
            st.progress(
                percentage
            )

            st.write(
                f"**Recommendation Score:** {score:.4f}"
            )

            # ------------------------------------------------
            # GENRES
            # ------------------------------------------------

            if genres:

                st.write(
                    f"🎭 **Genres:** {format_genres(genres)}"
                )

            # ------------------------------------------------
            # GEMINI EXPLANATION
            # ------------------------------------------------

            st.write(
                "### 🤖 Why was this recommended?"
            )

            st.info(
                explanation
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🎬 AI Movie Recommendation System | "
    "Machine Learning + Hybrid Recommendation + "
    "Google Gemini + TMDB"
)