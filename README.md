
# 🎵 Mood-Based Song Grouping Using Machine Learning

## 📌 Project Overview

Mood-Based Song Grouping is a Machine Learning project that automatically groups songs based on their audio characteristics and creates mood-based playlists.

The project uses **K-Means Clustering**, an unsupervised machine learning algorithm, to identify groups of songs with similar audio features such as energy, tempo, valence, danceability, and acousticness.

The Elbow Method is used to help determine the optimal number of clusters, while Principal Component Analysis (PCA) is used to reduce the feature dimensions and visualize the song clusters.

The main objective is to make music discovery easier by organizing songs into different mood categories.

---

## 🎯 Project Objectives

- To analyse Spotify songs using their audio features.
- To group similar songs using K-Means clustering.
- To determine the optimal number of clusters using the Elbow Method.
- To visualize song clusters using PCA.
- To interpret clusters and assign suitable mood descriptions.
- To generate automatic mood-based playlists.
- To provide a simple interface for exploring and downloading playlists.

---

## 📂 Dataset Description

The project uses a Spotify songs dataset containing **114,000 records and 21 columns**.

### Important Dataset Features

| Feature | Description |
|---|---|
| track_name | Name of the song |
| artists | Name of the artist |
| album_name | Album name |
| energy | Measures the intensity and activity of a song |
| tempo | Speed of the song measured in BPM |
| valence | Measures the musical positivity of a song |
| danceability | Measures how suitable a song is for dancing |
| acousticness | Measures the acoustic characteristics of a song |
| loudness | Overall loudness of the song |
| popularity | Popularity score of the song |
| track_genre | Genre of the song |

### Features Used for Clustering

The following five audio features are selected:

1. Energy
2. Tempo
3. Valence
4. Danceability
5. Acousticness

Song names and artist information are retained for displaying the generated playlists.

---

## 🛠️ Technologies Used

- **Python** – Programming language.
- **Pandas** – Data loading and manipulation.
- **NumPy** – Numerical operations.
- **Matplotlib** – Data visualization.
- **Seaborn** – Statistical visualization.
- **Scikit-learn** – Machine learning algorithms.
- **Streamlit** – Web application development.

---

## 🤖 Machine Learning Algorithms

### 1. K-Means Clustering

K-Means is an unsupervised machine learning algorithm used to group similar songs into clusters based on their audio features.

### 2. Elbow Method

The Elbow Method is used to determine a suitable number of clusters by analysing the Within-Cluster Sum of Squares (WCSS).

### 3. Principal Component Analysis (PCA)

PCA reduces the selected audio features into two principal components to visualize the clusters in a two-dimensional graph.

---

## ⚙️ Project Workflow

1. Load the Spotify dataset.
2. Explore and understand the dataset.
3. Perform data cleaning and remove duplicate records.
4. Select relevant audio features.
5. Apply feature scaling using StandardScaler.
6. Use the Elbow Method to select the number of clusters.
7. Apply K-Means clustering.
8. Apply PCA for dimensionality reduction.
9. Visualize the clusters.
10. Analyse cluster characteristics and assign mood descriptions.
11. Generate mood-based playlists.
12. Deploy the application using Streamlit.

---

## 🎧 Mood-Based Playlist Generation

After clustering, songs are grouped according to their audio characteristics.

Example mood categories include:

- Happy and Energetic
- Sad and Calm
- Relaxed and Acoustic
- High Energy
- Balanced Mood

These categories are assigned by analysing the average audio features of each cluster.

The mood descriptions are interpretations of the clusters, not predefined labels in the dataset.

---

## 📊 Expected Visualizations

The project generates the following visualizations:

- Elbow Method graph for selecting K.
- PCA scatter plot for visualizing song clusters.
- Cluster feature analysis.
- Average energy, tempo, valence, danceability and acousticness for each cluster.

---

## ✨ Application Features

- Automatic song clustering.
- Mood-based playlist generation.
- Selection of different moods.
- Display of song names and artists.
- Audio feature analysis.
- PCA cluster visualization.
- Downloadable playlists in CSV format.

---

## 📁 Project Structure

```text
Mood-Based-Song-Grouping/
│
├── app.py
│
├── dataset.csv
│
├── requirements.txt
│
├── README.md
│
└── Mood_Based_Song_Playlists.csv
```

### File Description

- `app.py` – Main Streamlit application.
- `dataset.csv` – Original Spotify song dataset.
- `requirements.txt` – Required Python libraries.
- `README.md` – Project documentation.
- `Mood_Based_Song_Playlists.csv` – Generated clustering results (created after running the model).

---

## 💻 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd Mood-Based-Song-Grouping
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

### Step 5: Open the Application

Open the local URL provided by Streamlit in your browser.

---

## 🚀 Deployment

The application can be deployed using **Streamlit Community Cloud**.

Deployment steps:

1. Upload the project files to GitHub.
2. Connect the GitHub repository to Streamlit Community Cloud.
3. Select `app.py` as the main application file.
4. Click Deploy.
5. Access the application using its public URL.

---

## 🔮 Future Enhancements

- Integrate Spotify API for retrieving updated music information.
- Add more audio features for improved clustering.
- Develop personalized song recommendations.
- Add interactive mood selection.
- Improve playlist generation using similarity-based recommendations.
- Integrate music previews and streaming links.

---

## 🎯 Conclusion

This project demonstrates how unsupervised machine learning can be used to organize music according to audio characteristics.

By combining K-Means clustering, the Elbow Method and PCA, the system identifies groups of similar songs and interprets them as mood-based playlists.

The project provides a practical application of machine learning in the music recommendation domain.

---

## 👨‍💻 Project Information

**Project Title:** Mood-Based Song Grouping Using Machine Learning

**Domain:** Machine Learning

**Learning Type:** Unsupervised Learning

**Algorithm:** K-Means Clustering

**Dimensionality Reduction:** PCA

**Application Framework:** Streamlit

**Programming Language:** Python

**Dataset:** Spotify Songs Dataset
