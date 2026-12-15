
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

st.set_page_config(
    page_title="Mood-Based Music",
    page_icon="🎵",
    layout="wide"
)

st.title("🎵 Mood-Based Song Grouping")
st.write("Discover music according to your mood using Machine Learning.")

FEATURES = [
    "energy",
    "tempo",
    "valence",
    "danceability",
    "acousticness"
]

@st.cache_data
def load_data():
    data = pd.read_csv("mlprojectdataset.csv")

    data = data.drop_duplicates(
        subset="track_id"
    )

    data = data.dropna(
        subset=["track_name", "artists"]
    )

    data = data[data["tempo"] > 0]

    return data.reset_index(drop=True)


@st.cache_resource
def train_model(data):
    scaler = StandardScaler()

    X = scaler.fit_transform(data[FEATURES])

    model = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    data = data.copy()
    data["Cluster"] = model.fit_predict(X)

    profile = data.groupby("Cluster")[FEATURES].mean()

    return data, scaler, model, profile, X


def get_mood(row):
    if row["energy"] >= 0.65 and row["valence"] >= 0.60:
        return "Happy & Energetic"

    elif row["energy"] < 0.40 and row["valence"] < 0.40:
        return "Sad & Calm"

    elif row["energy"] < 0.40 and row["acousticness"] >= 0.50:
        return "Relaxed & Acoustic"

    elif row["energy"] >= 0.65 and row["tempo"] >= 120:
        return "High Energy"

    else:
        return "Balanced Mood"


try:
    df = load_data()
    df, scaler, model, profile, X = train_model(df)

    profile["Mood"] = profile.apply(get_mood, axis=1)

    st.success(f"Model trained on {len(df):,} unique songs")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Songs", f"{len(df):,}")
    col2.metric("Clusters", "4")
    col3.metric("Audio Features", "5")

    st.divider()

    st.subheader("🎧 Choose Your Mood")

    moods = profile["Mood"].to_dict()

    selected_mood = st.selectbox(
        "Select a mood",
        list(moods.values())
    )

    selected_cluster = next(
        cluster for cluster, mood in moods.items()
        if mood == selected_mood
    )

    playlist = df[
        df["Cluster"] == selected_cluster
    ]

    st.subheader(f"🎶 {selected_mood} Playlist")

    st.write(f"Found {len(playlist):,} songs")

    number = st.slider(
        "Number of songs",
        5, 50, 20
    )

    st.dataframe(
        playlist[
            ["track_name", "artists",
             "energy", "tempo", "valence"]
        ].head(number),
        use_container_width=True
    )

    csv = playlist.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Playlist",
        data=csv,
        file_name="mood_playlist.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("📊 Cluster Analysis")

    st.dataframe(
        profile.round(3),
        use_container_width=True
    )

    st.subheader("📈 PCA Cluster Visualization")

    pca = PCA(n_components=2)

    # Use a sample for faster visualization
    sample = df.sample(
        n=min(5000, len(df)),
        random_state=42
    )

    sample_X = scaler.transform(sample[FEATURES])
    components = pca.fit_transform(sample_X)

    fig, ax = plt.subplots(figsize=(10, 5))

    scatter = ax.scatter(
        components[:, 0],
        components[:, 1],
        c=sample["Cluster"],
        cmap="viridis",
        s=10,
        alpha=0.6
    )

    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("K-Means Clusters using PCA")

    fig.colorbar(scatter, ax=ax, label="Cluster")

    st.pyplot(fig)
    plt.close(fig)

except Exception as e:
    st.error(f"Application error: {e}")
    st.info("Check that dataset.csv is in the same folder as app.py.")
