🎬 Movie Recommendation System

A content-based Movie Recommendation System built using Python, Machine Learning and Streamlit. This application recommends movies similar to a user's selected movie by analyzing movie titles, genres and tags.

 🚀 Project Overview

The Movie Recommendation System uses **Content-Based Filtering** to identify movies with similar features.

It applies TF-IDF (Term Frequency-Inverse Document Frequency) to convert movie information into numerical vectors and Cosine Similarity to measure similarity between movies.

✨ Features

- Search and select movies.
- Get recommendations for similar movies.
- Choose the number of recommendations.
- View movie genres.
- View similarity scores.
- Interactive Streamlit web interface.

🛠️ Technologies Used

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Text Vectorization:** TF-IDF
- **Similarity Measurement:** Cosine Similarity
- **Web Application:** Streamlit
- **Testing:** Pytest

📂 Project Structure

```text
movie-recommendation-system/
│
├── data/
│   ├── movies.csv
│   └── tags.csv
│
├── tests/
│   └── test_recommender.py
│
├── app.py
├── recommender.py
├── requirements.txt
├── .gitignore
└── README.md
```

📊 Dataset

This project uses the **MovieLens Latest Small Dataset** provided by GroupLens.

Dataset: https://www.kaggle.com/datasets/grouplens/movielens-latest-small

The project uses:

- `movies.csv` – Movie titles and genres.
- `tags.csv` – User-generated movie tags.

Download and extract the dataset. Place `movies.csv` and `tags.csv` inside the `data` folder.

Note: The dataset CSV files are excluded from this GitHub repository through `.gitignore`.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/movie-recommendation-system.git
```

### 2. Open the project folder

```bash
cd movie-recommendation-system
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Add the dataset

Place `movies.csv` and `tags.csv` inside the `data` folder.

### 7. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🧠 How It Works

1. **Data Loading:** Loads movie information and tags from CSV files.
2. **Feature Combination:** Combines movie titles, genres and tags.
3. **TF-IDF Vectorization:** Converts text information into numerical vectors.
4. **Cosine Similarity:** Measures similarity between movie feature vectors.
5. **Recommendation:** Returns movies with the highest similarity scores.

## 🧪 Testing

This project includes unit tests using Pytest.

Run the tests:

```bash
python -m pytest -v
```

Current test results: 3 tests passed.

## 📌 Recommendation Approach

**Content-Based Filtering**

The system recommends movies based on their content features rather than user rating patterns.

Similarity scores indicate feature similarity. They do not represent the probability that a user will enjoy a movie.

## 🔮 Future Improvements

- Add movie posters.
- Improve the recommendation interface.
- Add movie search filters.
- Compare different recommendation techniques.
- Evaluate recommendation quality using additional metrics.
- Deploy the application online.

## 🎓 Learning Outcomes

Through this project, I learned:

- Data preprocessing using Pandas.
- Text feature extraction using TF-IDF.
- Similarity measurement using Cosine Similarity.
- Building a content-based recommendation system.
- Developing interactive applications using Streamlit.
- Writing and running unit tests using Pytest.
- Organizing a Python project for GitHub.

## 👩‍💻 Author

**Fathima Hudha K**

