
const movieInput = document.getElementById("movieInput");
const searchButton = document.getElementById("searchButton");
const movieGrid = document.getElementById("movieGrid");
const message = document.getElementById("message");
const resultTitle = document.getElementById("resultTitle");
const resultCount = document.getElementById("resultCount");


async function searchMovies() {

    const movie = movieInput.value.trim();

    if (!movie) {
        message.textContent = "Please enter a movie name.";
        return;
    }

    movieGrid.innerHTML = "";
    message.textContent = "Finding similar movies...";
    resultCount.textContent = "";
    searchButton.disabled = true;
    searchButton.textContent = "Searching...";

    try {

        const response = await fetch(
            `/api/recommend?movie=${encodeURIComponent(movie)}&limit=8`
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Something went wrong.");
        }

        resultTitle.textContent =
            `Movies similar to ${data.searched_movie}`;

        resultCount.textContent =
            `${data.recommendations.length} movies found`;

        displayMovies(data.recommendations);

    } catch (error) {

        message.textContent = error.message;
        resultTitle.textContent = "Discover similar movies";

    } finally {

        searchButton.disabled = false;
        searchButton.textContent = "Discover";

    }
}


function displayMovies(movies) {

    movieGrid.innerHTML = "";

    if (movies.length === 0) {
        message.textContent = "No recommendations found.";
        return;
    }

    message.textContent = "";

    movies.forEach((movie, index) => {

        const card = document.createElement("article");
        card.className = "movie-card";

        const genres = movie.genres
            ? movie.genres.replaceAll("|", " · ")
            : "Movie recommendation";

        const firstLetter = movie.title.charAt(0);

        card.innerHTML = `
            <div class="movie-poster">
                <span class="poster-label">MOVIEMIND ORIGINAL</span>
                <span class="poster-letter"></span>
            </div>

            <div class="movie-info">
                <h3 class="movie-title"></h3>
                <p class="genre"></p>
                <span class="similarity">
                    Similarity: ${Number(movie.similarity).toFixed(3)}
                </span>
            </div>
        `;

        card.querySelector(".poster-letter").textContent = firstLetter;
        card.querySelector(".movie-title").textContent = movie.title;
        card.querySelector(".genre").textContent = genres;

        movieGrid.appendChild(card);

    });
}


searchButton.addEventListener("click", searchMovies);

movieInput.addEventListener("keydown", function(event) {

    if (event.key === "Enter") {
        searchMovies();
    }

});
