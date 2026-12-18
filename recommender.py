
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ===================================
# BUILD MOVIE FEATURES
# ===================================

def build_movie_features(movies):

    titles = (
        movies["title"].fillna("").astype(str)
        if "title" in movies.columns
        else pd.Series("", index=movies.index)
    )

    genres = (
        movies["genres"]
        .fillna("")
        .astype(str)
        .str.replace("|", " ", regex=False)
        if "genres" in movies.columns
        else pd.Series("", index=movies.index)
    )

    tags = (
        movies["tag"].fillna("").astype(str)
        if "tag" in movies.columns
        else pd.Series("", index=movies.index)
    )

    # Genres and tags are more important than titles
    combined_features = (
        (genres + " ") * 3
        + (tags + " ") * 2
        + titles
    )

    return combined_features


# ===================================
# LOAD MOVIE DATA
# ===================================

def load_data():

    movies = pd.read_csv("data/movies.csv")
    tags = pd.read_csv("data/tags.csv")
    links = pd.read_csv("data/links.csv")

    # Remove missing tags
    tags = tags.dropna(subset=["tag"])

    # Combine tags for each movie
    movie_tags = (
        tags.groupby("movieId")["tag"]
        .apply(lambda x: " ".join(x.astype(str)))
        .reset_index()
    )

    movies = movies.merge(
        movie_tags,
        on="movieId",
        how="left"
    )

    movies["tag"] = movies["tag"].fillna("")

    # Add TMDB IDs for posters
    movies = movies.merge(
        links[["movieId", "tmdbId"]],
        on="movieId",
        how="left"
    )

    movies = movies.reset_index(drop=True)

    # Prepare recommendation features
    movies["combined_features"] = build_movie_features(movies)

    return movies


# ===================================
# BUILD SIMILARITY MODEL
# ===================================

def build_similarity_model(movies):

    features = build_movie_features(movies)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    tfidf_matrix = vectorizer.fit_transform(features)

    return tfidf_matrix


# ===================================
# RECOMMEND SIMILAR MOVIES
# ===================================

def recommend_movies(
    movie_title,
    movies,
    tfidf_matrix,
    n=5
):

    if not isinstance(movie_title, str) or not movie_title.strip():
        return pd.DataFrame()

    # Find selected movie
    matches = (
        movies["title"]
        .fillna("")
        .astype(str)
        .str.casefold()
        == movie_title.strip().casefold()
    )

    if not matches.any():
        return pd.DataFrame()

    # Get the selected movie's row position
    movie_position = matches.to_numpy().argmax()

    # Calculate cosine similarity
    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_position],
        tfidf_matrix
    ).flatten()

    # Sort by similarity
    similar_indices = similarity_scores.argsort()[::-1]

    recommendations = []

    for index in similar_indices:

        # Do not recommend the selected movie itself
        if index == movie_position:
            continue

        movie = movies.iloc[index]

        recommendations.append({

            "title": movie["title"],

            "genres": movie.get("genres", ""),

            "tmdbId": (
                movie["tmdbId"]
                if "tmdbId" in movies.columns
                else None
            ),

            "similarity_score": round(
                float(similarity_scores[index]) * 100,
                2
            )
        })

        if len(recommendations) >= n:
            break

    return pd.DataFrame(recommendations)
