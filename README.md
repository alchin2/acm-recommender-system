# Spotify Recommender System

A recommender system built with PyTorch, analyzing user listening history to suggest new tracks. The project combines Matrix Factorization (AI) and Popularity-based metrics for robust, diverse song recommendations.

## Structure 

* `src/data_processing.py`: Data cleaning, loading, and formatting for PyTorch models.
* `src/models.py`: Defines the `NeuralFactorizer` PyTorch Module and `MusicDataset`.
* `src/train.py`: The main training loop setup.
* `src/recommend.py`: Implementations for Jaccard similarity and AI/Matrix hybrid methods for song retrieval.
* `src/app.py`: A Gradio interface bringing it all together and serving the model with an interactive UI.

## Getting Started

1. Place your data files in the root folder (e.g., `User Listening History.csv` and `Music Info.csv`).
2. Optionally, create a virtual environment (`python -m venv venv`, `source venv/bin/activate`).
3. Install dependencies: `pip install -r requirements.txt`.
4. Run the app: `python src/app.py`.

## Data Notes

This model filters the listening data to focus on recurring behavior (users with 15+ listens, tracks with 50+ listens) to help model performance.

