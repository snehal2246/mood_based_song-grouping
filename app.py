import html
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="PlayMood | Mood-Based Song Discovery",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_FILE = "mlprojectdataset.csv"
FEATURES = ["energy", "tempo", "valence", "danceability", "acousticness"]

MOOD_DETAILS = {
    "Happy & Energetic": {
        "emoji": "😊",
        "color": "#F6C453",
        "description": "Bright, upbeat tracks to lift your spirits.",
    },
    "Sad & Calm": {
        "emoji": "🌧️",
        "color": "#65A9F3",
        "description": "Gentle sounds for slower, reflective moments.",
    },
    "Relaxed & Acoustic": {
        "emoji": "🌿",
        "color": "#42C99A",
        "description": "Soft and mellow songs for a peaceful vibe.",
    },
    "High Energy": {
        "emoji": "⚡",
        "color": "#FF7272",
        "description": "Fast-paced tracks to keep you moving.",
    },
    "Balanced Mood": {
        "emoji": "🌙",
        "color": "#B18CFF",
        "description": "A mix of sounds for any moment.",
    },
}

# ---------------------------------------------------------
# CUSTOM STYLING
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 10% 0%, rgba(112, 65, 190, .18), transparent 30%),
            radial-gradient(circle at 90% 10%, rgba(50, 115, 190, .12), transparent 28%),
            #0b0b12;
        color: #f7f4ff;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 11, 18, .75);
    }

    [data-testid="stSidebar"] {
        background: #11101a;
        border-right: 1px solid #282337;
    }

    .block-container {
        max-width: 1380px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, p, label, .stMarkdown {
        color: #f7f4ff;
    }

    .hero {
        padding: 32px 34px;
        border: 1px solid rgba(190, 160, 255, .22);
        border-radius: 24px;
        background: linear-gradient(115deg, #211638 0%, #17152b 52%, #10202c 100%);
        box-shadow: 0 18px 55px rgba(0, 0, 0, .24);
        margin-bottom: 22px;
    }

    .hero-kicker {
        color: #c6a7ff;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .hero-title {
        font-size: clamp(30px, 4vw, 48px);
        line-height: 1.1;
        font-weight: 800;
        margin: 0 0 12px 0;
        color: #ffffff;
    }

    .hero-subtitle {
        color: #d1c8e4;
        font-size: 16px;
        margin: 0;
    }

    .section-heading {
        font-size: 23px;
        font-weight: 800;
        margin: 22px 0 4px 0;
        color: #ffffff;
    }

    .muted {
        color: #aaa2bd;
        font-size: 13px;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #1b1828, #151421);
        border: 1px solid #302943;
        border-radius: 17px;
        padding: 17px 18px;
    }

    [data-testid="stMetricLabel"] {
        color: #bdb4d1 !important;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 800;
    }

    div.stButton > button {
        width: 100%;
        min-height: 48px;
        border-radius: 13px;
        border: 1px solid #39304e;
        background: #1b1828;
        color: #f7f4ff;
        font-weight: 700;
        transition: all .2s ease;
    }

    div.stButton > button:hover {
        border-color: #a77aff;
        background: #302345;
        color: #ffffff;
        transform: translateY(-2px);
    }

    .song-card {
        background: linear-gradient(145deg, #1d1a2a, #151421);
        border: 1px solid #302943;
        border-radius: 17px;
        padding: 17px;
        min-height: 150px;
        margin-bottom: 8px;
    }

    .song-number {
        color: #a98af4;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.3px;
        text-transform: uppercase;
    }

    .song-title {
        color: #ffffff;
        font-size: 17px;
        font-weight: 800;
        margin: 7px 0 3px 0;
        overflow-wrap: anywhere;
    }

    .song-artist {
        color: #b7afc8;
        font-size: 13px;
        overflow-wrap: anywhere;
    }

    .song-link {
        display: inline-block;
        margin-top: 13px;
        color: #c7a8ff !important;
        text-decoration: none;
        font-size: 13px;
        font-weight: 700;
    }

    .mood-banner {
        border-radius: 18px;
        padding: 18px 22px;
        background: #1c1929;
        border: 1px solid #39304e;
        margin: 12px 0 18px 0;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #302943;
        border-radius: 14px;
        overflow: hidden;
    }

    .stDownloadButton button, .stLinkButton a {
        border-radius: 12px !important;
        font-weight: 700 !important;
    }

    hr {
        border-color: #302943;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# DATA + MODEL
# ---------------------------------------------------------
@st.cache_data(show_spinner="Loading and preparing your music library...")
def load_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)

    required = FEATURES + ["track_name", "artists"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            "Your CSV is missing required columns: " + ", ".join(missing)
        )

    if "track_id" in data.columns:
        data = data.drop_duplicates(subset="track_id")
    else:
        data = data.drop_duplicates()

    data = data.dropna(subset=["track_name", "artists"]).copy()

    for column in FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    data.dropna(subset=FEATURES, inplace=True)
    data = data[data["tempo"] > 0].copy()

    if len(data) < 4:
        raise ValueError("At least four valid songs are required for 4-cluster K-Means.")

    return data.reset_index(drop=True)


@st.cache_data(show_spinner="Training the K-Means music model...")
def prepare_model(data: pd.DataFrame):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data[FEATURES])

    model = KMeans(n_clusters=4, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)

    result = data.copy()
    result["Cluster"] = labels

    profile = result.groupby("Cluster")[FEATURES].mean()
    profile["Mood"] = profile.apply(get_mood, axis=1)

    return result, profile


def get_mood(row: pd.Series) -> str:
    # Retains the mood rules used in the original project notebook/app.
    if row["energy"] >= 0.65 and row["valence"] >= 0.60:
        return "Happy & Energetic"
    elif row["energy"] < 0.40 and row["valence"] < 0.40:
        return "Sad & Calm"
    elif row["energy"] < 0.40 and row["acousticness"] >= 0.50:
        return "Relaxed & Acoustic"
    elif row["energy"] >= 0.65 and row["tempo"] >= 120:
        return "High Energy"
    return "Balanced Mood"


def safe_text(value) -> str:
    if pd.isna(value):
        return ""
    return html.escape(str(value))


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎧 PlayMood")
    st.caption("MUSIC DISCOVERY • POWERED BY ML")
    st.divider()
    st.markdown("### Explore")
    page = st.radio(
        "Navigate",
        ["Discover Music", "ML Analytics", "About Project"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Your music, your mood.**")
    st.caption("Songs are grouped using K-Means clustering and five audio features.")
    st.caption("Model: K-Means • Clusters: 4")


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Your personal music discovery space</div>
        <div class="hero-title">Feel the music.<br>Match your mood. 🎧</div>
        <p class="hero-subtitle">
            Discover songs grouped by their audio characteristics using Machine Learning.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# LOAD APP DATA
# ---------------------------------------------------------
try:
    df = load_data(DATA_FILE)
    df, profile = prepare_model(df)

except FileNotFoundError:
    st.error(f"Dataset not found: `{DATA_FILE}`")
    st.info(
        "Place `mlprojectdataset.csv` in the same folder as `app.py`, "
        "then restart the Streamlit app."
    )
    st.stop()
except Exception as error:
    st.error(f"Unable to prepare the music dataset: {error}")
    st.stop()

# Dataset summary
m1, m2, m3, m4 = st.columns(4)
m1.metric("Songs in library", f"{len(df):,}")
m2.metric("ML clusters", "4")
m3.metric("Audio features", "5")
m4.metric("Artists", f"{df['artists'].nunique():,}")

# ---------------------------------------------------------
# DISCOVER MUSIC
# ---------------------------------------------------------
if page == "Discover Music":
    st.markdown('<div class="section-heading">Choose your mood</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Select a vibe and explore songs from its K-Means cluster.</div>',
        unsafe_allow_html=True,
    )

    mood_to_cluster = {
        str(row["Mood"]): int(cluster)
        for cluster, row in profile.iterrows()
    }

    available_moods = list(dict.fromkeys(mood_to_cluster.keys()))
    if "selected_mood" not in st.session_state or st.session_state.selected_mood not in available_moods:
        st.session_state.selected_mood = available_moods[0]

    mood_columns = st.columns(len(available_moods))
    for index, mood in enumerate(available_moods):
        detail = MOOD_DETAILS.get(mood, {"emoji": "🎵", "color": "#B18CFF"})
        with mood_columns[index]:
            button_label = f"{detail['emoji']}  {mood}"
            if st.button(
                button_label,
                key=f"mood_{index}",
                type="primary" if st.session_state.selected_mood == mood else "secondary",
            ):
                st.session_state.selected_mood = mood

    selected_mood = st.session_state.selected_mood
    selected_cluster = mood_to_cluster[selected_mood]
    playlist = df[df["Cluster"] == selected_cluster].copy()

    detail = MOOD_DETAILS.get(
        selected_mood,
        {"emoji": "🎵", "color": "#B18CFF", "description": "Songs selected for this mood."},
    )

    st.markdown(
        f"""
        <div class="mood-banner">
            <div style="font-size:13px;color:#b7afc8;font-weight:700;letter-spacing:1px;">
                YOUR CURRENT VIBE
            </div>
            <div style="font-size:27px;font-weight:800;color:{detail['color']};margin-top:4px;">
                {detail['emoji']} {html.escape(selected_mood)}
            </div>
            <div style="color:#c5bdd3;font-size:14px;margin-top:4px;">
                {html.escape(detail.get('description', 'Discover songs for this mood.'))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([2, 1])
    with left:
        st.markdown("### 🎶 Recommended songs")
        st.caption(f"{len(playlist):,} songs found in this cluster")
    with right:
        number = st.select_slider(
            "Songs to display",
            options=[8, 12, 16, 20, 30, 50],
            value=12,
        )

    search = st.text_input(
        "🔎 Search within this playlist",
        placeholder="Search by song title or artist...",
    )
    if search.strip():
        query = search.strip().lower()
        playlist = playlist[
            playlist["track_name"].astype(str).str.lower().str.contains(query, na=False)
            | playlist["artists"].astype(str).str.lower().str.contains(query, na=False)
        ]

    if playlist.empty:
        st.warning("No songs match that search. Try another song or artist.")
    else:
        display_songs = playlist.head(number)
        song_columns = st.columns(3)
        for index, (_, song) in enumerate(display_songs.iterrows()):
            title = safe_text(song["track_name"])
            artist = safe_text(song["artists"])
            search_text = quote_plus(f"{song['track_name']} {song['artists']}")
            spotify_url = f"https://open.spotify.com/search/{search_text}"
            youtube_url = f"https://www.youtube.com/results?search_query={search_text}"

            with song_columns[index % 3]:
                st.markdown(
                    f"""
                    <div class="song-card">
                        <div class="song-number">PLAYMOOD PICK • {index + 1:02d}</div>
                        <div class="song-title">🎵 {title}</div>
                        <div class="song-artist">{artist}</div>
                        <a class="song-link" href="{spotify_url}" target="_blank">Spotify ↗</a>
                        &nbsp;&nbsp;
                        <a class="song-link" href="{youtube_url}" target="_blank">YouTube ↗</a>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.divider()
    st.markdown("### 📥 Take your playlist with you")
    export_columns = [
        column for column in
        ["track_name", "artists", "Cluster"] + FEATURES
        if column in playlist.columns
    ]
    csv_data = playlist[export_columns].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download this mood playlist (CSV)",
        data=csv_data,
        file_name=f"{selected_mood.lower().replace(' ', '_').replace('&', 'and')}_playlist.csv",
        mime="text/csv",
        use_container_width=True,
    )

# ---------------------------------------------------------
# ML ANALYTICS
# ---------------------------------------------------------
elif page == "ML Analytics":
    st.markdown('<div class="section-heading">Inside the music model 📊</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Explore how the five audio features describe the four song clusters.</div>',
        unsafe_allow_html=True,
    )

    profile_display = profile.copy()
    profile_display.index.name = "Cluster"
    st.markdown("### Cluster profiles")
    st.dataframe(profile_display.round(3), use_container_width=True)

    cluster_counts = (
        df.groupby(["Cluster"])
        .size()
        .reset_index(name="Songs")
    )
    cluster_counts["Mood"] = cluster_counts["Cluster"].map(profile["Mood"].to_dict())

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig_count = px.bar(
            cluster_counts,
            x="Mood",
            y="Songs",
            color="Mood",
            title="Songs in each mood cluster",
            template="plotly_dark",
            color_discrete_sequence=["#A78BFA", "#60A5FA", "#34D399", "#FB7185", "#FBBF24"],
        )
        fig_count.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            xaxis_title="Mood",
            yaxis_title="Number of songs",
        )
        st.plotly_chart(fig_count, use_container_width=True)

    with chart_col2:
        feature_means = df[FEATURES].mean().reset_index()
        feature_means.columns = ["Audio feature", "Average value"]
        fig_features = px.bar(
            feature_means,
            x="Audio feature",
            y="Average value",
            title="Average audio feature values",
            template="plotly_dark",
            color="Audio feature",
        )
        fig_features.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            yaxis_range=[0, 1],
        )
        st.plotly_chart(fig_features, use_container_width=True)

    st.markdown("### PCA cluster visualization")
    st.caption("A 2D projection of a sample of songs. Each colour represents a K-Means cluster.")
    sample = df.sample(n=min(4000, len(df)), random_state=42)
    scaler = StandardScaler()
    sample_scaled = scaler.fit_transform(sample[FEATURES])
    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(sample_scaled)

    pca_df = pd.DataFrame(
        {
            "PCA 1": components[:, 0],
            "PCA 2": components[:, 1],
            "Cluster": sample["Cluster"].astype(str).values,
            "Mood": sample["Cluster"].map(profile["Mood"].to_dict()).values,
        }
    )
    fig_pca = px.scatter(
        pca_df,
        x="PCA 1",
        y="PCA 2",
        color="Mood",
        hover_data=["Cluster"],
        title="K-Means clusters projected with PCA",
        template="plotly_dark",
        opacity=0.65,
        color_discrete_sequence=["#A78BFA", "#60A5FA", "#34D399", "#FB7185", "#FBBF24"],
    )
    fig_pca.update_traces(marker={"size": 5})
    fig_pca.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_pca, use_container_width=True)
    st.caption(
        "Explained variance by the two PCA components: "
        f"{pca.explained_variance_ratio_.sum():.1%}"
    )

# ---------------------------------------------------------
# ABOUT
# ---------------------------------------------------------
else:
    st.markdown('<div class="section-heading">About PlayMood</div>', unsafe_allow_html=True)
    st.markdown(
        """
        PlayMood is a Machine Learning project that groups songs according to
        their audio characteristics and helps users discover music for a
        selected mood.

        **How it works**
        1. The Spotify-style song dataset is loaded and cleaned.
        2. Five audio features are selected: energy, tempo, valence,
           danceability and acousticness.
        3. StandardScaler brings the features onto a comparable scale.
        4. K-Means groups the songs into four clusters.
        5. Cluster averages are used to assign descriptive mood labels.
        6. Users explore and download songs from the selected cluster.

        **Algorithms and tools**
        - K-Means clustering
        - StandardScaler
        - Principal Component Analysis (PCA)
        - Python, Pandas, NumPy, Scikit-learn, Plotly and Streamlit

        **Important:** Mood labels are descriptive interpretations of cluster
        averages. They are not a psychological assessment of a listener.
        """
    )
    st.info(
        "Listening links open Spotify or YouTube search results for each song. "
        "They do not stream audio inside this application."
    )

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.divider()
st.markdown(
    """
    <div style="text-align:center;color:#8e879f;font-size:12px;padding:8px 0;">
        🎧 PLAYMOOD · Machine Learning Music Discovery · Built with Python & Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
