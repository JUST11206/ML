
from flask import Flask, jsonify, request, render_template

from recommender import recommend_movie
from collaborative import recommend_for_user
from hybrid import hybrid_recommend


app = Flask(__name__)


# --------------------------------
# 1. Home Page
# --------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------
# 2. Content-Based API
# --------------------------------

@app.route("/api/recommend/movie")
def content_recommend():

    movie_name = request.args.get("movie")

    if not movie_name:
        return jsonify({
            "error": "Please enter a movie name"
        }), 400

    try:
        limit = int(request.args.get("limit", 8))
        limit = max(1, min(limit, 20))
    except ValueError:
        return jsonify({
            "error": "Invalid limit"
        }), 400

    result = recommend_movie(movie_name, limit)

    if result is None:
        return jsonify({
            "error": "Movie not found"
        }), 404

    return jsonify(result)


# --------------------------------
# 3. Collaborative API
# --------------------------------

@app.route("/api/recommend/user/<int:user_id>")
def collaborative_recommend(user_id):

    try:
        limit = int(request.args.get("limit", 8))
        limit = max(1, min(limit, 20))
    except ValueError:
        return jsonify({
            "error": "Invalid limit"
        }), 400

    result = recommend_for_user(
        user_id,
        top_n=limit
    )

    if result is None:
        return jsonify({
            "error": "User not found"
        }), 404

    return jsonify(result)


# --------------------------------
# 4. Hybrid Recommendation API
# --------------------------------

@app.route("/api/recommend/hybrid")
def hybrid_api():

    movie_name = request.args.get("movie")
    user_id = request.args.get("user_id")

    if not movie_name or not user_id:
        return jsonify({
            "error": "Movie name and user_id are required"
        }), 400

    try:
        user_id = int(user_id)
        limit = int(request.args.get("limit", 8))

        if not 1 <= limit <= 20:
            raise ValueError

    except ValueError:
        return jsonify({
            "error": "Invalid user_id or limit"
        }), 400

    result = hybrid_recommend(
        movie_name=movie_name,
        user_id=user_id,
        top_n=limit
    )

    if result is None:
        return jsonify({
            "error": "Movie not found"
        }), 404

    return jsonify(result)


# --------------------------------
# 5. Movie Search API
# --------------------------------

@app.route("/api/search")
def search_movies():

    from pathlib import Path
    import pandas as pd

    query = request.args.get("q", "").strip()

    if not query:
        return jsonify({
            "error": "Please enter a search query"
        }), 400

    base_dir = Path(__file__).resolve().parent

    movies = pd.read_csv(
        base_dir / "data" / "movies.csv"
    )

    matched = movies[
        movies["title"].str.contains(
            query,
            case=False,
            regex=False,
            na=False
        )
    ]

    results = matched.head(20)

    return jsonify(
        results.to_dict(orient="records")
    )


# --------------------------------
# 6. Run Flask Application
# --------------------------------

if __name__ == "__main__":
    app.run(debug=True)
