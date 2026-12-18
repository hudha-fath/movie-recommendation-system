
import streamlit as st
import requests
import pandas as pd

from recommender import (
    load_data,
    build_similarity_model,
    recommend_movies
)


# ===================================
# PAGE CONFIGURATION
# ===================================

st.set_page_config(
    page_title="CineMatch | Movie Recommendations",
    page_icon="🎬",
    layout="wide"
)


# ===================================
# CUSTOM CSS
# ===================================

st.markdown("""
<style>

.stApp {
    background-color: #101014;
    color: white;
}

.main-title {
    font-size: 48px;
    font-weight: bold;
    color: #E50914;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #BDBDBD;
    font-size: 17px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #1C1C24;
    border-radius: 12px;
}

.stButton button {
    background-color: #E50914;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #B20710;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ===================================
# TMDB POSTER FUNCTION
# ===================================

@st.cache_data(show_spinner=False)
def get_movie_poster(tmdb_id):

    if pd.isna(tmdb_id):
        return None

    try:
        api_key = st.secrets["TMDB_API_KEY"]

        url = (
            f"https://api.themoviedb.org/3/movie/"
            f"{int(tmdb_id)}"
        )

        response = requests.get(
            url,
            params={"api_key": api_key},
            timeout=10
        )

        if response.status_code == 200:

            poster_path = response.json().get("poster_path")

            if poster_path:
                return (
                    "https://image.tmdb.org/t/p/w500"
                    + poster_path
                )

    except (
        KeyError,
        requests.RequestException,
        ValueError
    ):
        return None

    return None


# ===================================
# TMDB MOVIE DETAILS FUNCTION
# ===================================

@st.cache_data(show_spinner=False)
def get_movie_details(tmdb_id):

    if pd.isna(tmdb_id):
        return None

    try:
        api_key = st.secrets["TMDB_API_KEY"]

        url = (
            f"https://api.themoviedb.org/3/movie/"
            f"{int(tmdb_id)}"
        )

        response = requests.get(
            url,
            params={
                "api_key": api_key,
                "language": "en-US"
            },
            timeout=10
        )

        if response.status_code == 200:

            data = response.json()

            return {
                "title": data.get("title"),
                "overview": data.get("overview"),
                "backdrop": data.get("backdrop_path"),
                "rating": data.get("vote_average")
            }

    except (
        KeyError,
        requests.RequestException,
        ValueError
    ):
        return None

    return None


# ===================================
# LOAD MOVIE DATA
# ===================================

@st.cache_data
def get_movies():
    return load_data()


# ===================================
# BUILD ML MODEL
# ===================================

@st.cache_resource
def get_model():

    movies = get_movies()

    return build_similarity_model(movies)


# ===================================
# HEADER
# ===================================

st.markdown(
    '<div class="main-title">🎬 CineMatch</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover your next favourite movie with Machine Learning!'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# ===================================
# LOAD APPLICATION
# ===================================

try:

    movies = get_movies()

    tfidf_matrix = get_model()

    movie_list = sorted(
        movies["title"].dropna().unique()
    )

except Exception as e:

    st.error(
        "Unable to load the movie dataset. "
        "Check movies.csv, tags.csv and links.csv "
        "inside the data folder."
    )

    st.exception(e)

    st.stop()


# ===================================
# PROJECT INFORMATION
# ===================================

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "🎥 Total Movies",
        len(movies)
    )

with col2:

    st.metric(
        "🤖 Recommendation Method",
        "Content-Based Filtering"
    )


st.divider()


# ===================================
# FEATURED MOVIE
# ===================================

st.subheader("🌟 Featured Movie")

featured_movie = st.selectbox(
    "Choose a movie to feature",
    movie_list,
    key="featured_movie",
    placeholder="Select a featured movie..."
)

if featured_movie:

    featured_row = movies[
        movies["title"] == featured_movie
    ].iloc[0]

    details = get_movie_details(
        featured_row["tmdbId"]
    )

    if details:

        if details["backdrop"]:

            backdrop_url = (
                "https://image.tmdb.org/t/p/w1280"
                + details["backdrop"]
            )

            st.image(
                backdrop_url,
                use_container_width=True
            )

        st.markdown(
            f"## {details['title']}"
        )

        st.write(
            details["overview"]
            or "No movie description available."
        )

        if details["rating"] is not None:

            st.caption(
                f"⭐ TMDB Rating: "
                f"{details['rating']:.1f}/10"
            )

    else:

        st.info(
            "Featured movie details are unavailable."
        )


st.divider()


# ===================================
# MOVIE SEARCH
# ===================================

st.subheader("🍿 Find Your Next Movie")

selected_movie = st.selectbox(
    "Search for a movie",
    movie_list,
    index=None,
    placeholder="Type a movie name...",
    key="recommendation_movie"
)

number_of_movies = st.slider(
    "Number of recommendations",
    min_value=3,
    max_value=10,
    value=8
)


# ===================================
# RECOMMENDATION BUTTON
# ===================================

if st.button(
    "✨ Recommend Movies",
    type="primary"
):

    if selected_movie is None:

        st.warning(
            "Please select a movie first."
        )

    else:

        results = recommend_movies(
            selected_movie,
            movies,
            tfidf_matrix,
            n=number_of_movies
        )

        if results.empty:

            st.warning(
                "No recommendations found."
            )

        else:

            st.success(
                f"Movies similar to {selected_movie}"
            )

            st.subheader(
                "🎞️ Your Recommendations"
            )

            # ===================================
            # FOUR-COLUMN MOVIE POSTER GRID
            # ===================================

            columns = st.columns(4)

            for index, (_, row) in enumerate(results.iterrows()):

                with columns[index % 4]:

                    with st.container(border=True):

                        # Movie poster
                        poster_url = get_movie_poster(
                            row["tmdbId"]
                        )

                        if poster_url:

                            st.image(
                                poster_url,
                                use_container_width=True
                            )

                        else:

                            st.markdown(
                                """
                                <div style="
                                    height: 250px;
                                    background: linear-gradient(135deg, #252530, #111118);
                                    display: flex;
                                    align-items: center;
                                    justify-content: center;
                                    border-radius: 8px;
                                    color: #E50914;
                                    font-size: 45px;
                                ">
                                    🎬
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                        # Movie title
                        st.markdown(
                            f"**{row['title']}**"
                        )

                        # Format genres
                        genres = str(
                            row["genres"]
                        ).replace("|", " | ")

                        st.caption(
                            f"🎭 {genres}"
                        )

                        # Similarity score
                        similarity = float(
                            row["similarity_score"]
                        )

                        st.progress(
                            max(
                                0.0,
                                min(1.0, similarity / 100)
                            )
                        )

                        st.caption(
                            f"⭐ Similarity: {similarity:.2f}%"
                        )


# ===================================
# FOOTER
# ===================================

st.divider()

st.markdown(
    """
    <center>
        <p style="color: #999;">
            Made with ❤️ using Python, Pandas,
            Scikit-learn, Streamlit and TMDB.
        </p>
        <p style="color: #777; font-size: 12px;">
            Movie data and images provided by TMDB.
            This product uses the TMDB API but is not
            endorsed or certified by TMDB.
        </p>
    </center>
    """,
    unsafe_allow_html=True
)
