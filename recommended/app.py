
from flask import Flask, jsonify, request, render_template
from recommender import recommend_movie

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/recommend")
def recommend():

    movie = request.args.get("movie")

    if not movie:
        return jsonify({"error": "Please enter a movie name"}), 400

    try:
        limit = int(request.args.get("limit", 8))
        limit = max(1, min(limit, 20))
    except ValueError:
        return jsonify({"error": "Invalid limit"}), 400

    result = recommend_movie(movie, limit)

    if result is None:
        return jsonify({"error": "Movie not found"}), 404

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)
