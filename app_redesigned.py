import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Mood-Based Music",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# CUSTOM DESIGN
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #090d12;
    --panel: #121a22;
    --panel2: #17232b;
    --green: #1ed760;
    --purple: #a78bfa;
    --muted: #9aa8b5;
    --white: #f5f7fa;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(30,215,96,.13), transparent 34%),
        radial-gradient(ellipse at 95% 8%, rgba(167,139,250,.13), transparent 30%),
        var(--bg);
    color: var(--white);
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1250px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--white) !important;
}

p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
    color: #c3ccd5;
}

.hero {
    padding: 2rem 2.2rem;
    border: 1px solid rgba(255,255,255,.09);
    border-radius: 24px;
    background: linear-gradient(115deg, rgba(30,215,96,.16), rgba(167,139,250,.12) 58%, rgba(18,26,34,.92));
    margin-bottom: 1.25rem;
}
.eyebrow {
    color: var(--green);
    font-size: .78rem;
    font-weight: 700;
    letter-spacing: .16em;
    text-transform: uppercase;
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2rem, 4vw, 3.25rem);
    line-height: 1.08;
    font-weight: 700;
    color: #fff;
    margin: .55rem 0 .7rem;
}
.hero-subtitle {
    color: #c3ccd5;
    font-size: 1.05rem;
    margin: 0;
}
.metric-card {
    background: linear-gradient(145deg, #17232b, #10171e);
    border: 1px solid rgba(255,255,255,.08);
    border-radius: 18px;
    padding: 1.15rem 1.25rem;
    min-height: 120px;
}
.metric-label {
    color: #9aa8b5;
    font-size: .88rem;
    margin-bottom: .5rem;
}
.metric-value {
    color: #fff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2rem;
    font-weight: 700;
}
.metric-accent {
    color: var(--green);
}
.section-card {
    background: rgba(18,26,34,.88);
    border: 1px solid rgba(255,255,255,.08);
    border-radius: 20px;
    padding: 1.25rem 1.4rem;
}
.mood-banner {
    border-radius: 18px;
    border: 1px solid rgba(30,215,96,.25);
    background: linear-gradient(110deg, rgba(30,215,96,.12), rgba(167,139,250,.10));
    padding: 1.1rem 1.3rem;
    margin: .5rem 0 1rem;
}
.small-muted {
    color: #9aa8b5;
    font-size: .9rem;
}
div[data-testid="stSelectbox"] > div > div,
div[data-testid="stSlider"] {
    background-color: #17232b;
}
.stButton > button, .stDownloadButton > button {
    border: 0;
    border-radius: 12px;
    background: linear-gradient(90deg, #1ed760, #16b85a);
    color: #07110a;
    font-weight: 700;
}
.stDownloadButton > button:hover, .stButton > button:hover {
    background: #72f09b;
    color: #07110a;
}
[data-testid="stDataFrame"] {
    border: 1px solid rgba(255,255,255,.08);
    border-radius: 14px;
    overflow: hidden;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    background: #121a22;
    border-radius: 10px 10px 0 0;
    padding: 10px 18px;
}
.stTabs [aria-selected="true"] {
    color: #1ed760 !important;
}
hr {
    border-color: rgba(255,255,255,.10);
}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# MODEL SETTINGS - ORIGINAL MODEL LOGIC PRESERVED
# ---------------------------------------------------------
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
    data = data.drop_duplicates(subset="track_id")
    data = data.dropna(subset=["track_name", "artists"])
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

# ---------------------------------------------------------
# MAIN APPLICATION
# ---------------------------------------------------------
try:
    df = load_data()
    df, scaler, model, profile, X = train_model(df)
    profile["Mood"] = profile.apply(get_mood, axis=1)

    # Hero header
    st.markdown("""
    <div class="hero">
        <div class="eyebrow">MACHINE LEARNING • PERSONALIZED DISCOVERY</div>
        <div class="hero-title">🎧 Find the music<br>that feels like you.</div>
        <p class="hero-subtitle">Discover songs that match your mood, powered by audio features and K-Means clustering.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        f'<p class="small-muted">✦ Model trained on <b>{len(df):,}</b> unique songs</p>',
        unsafe_allow_html=True
    )

    # Dashboard metric cards
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">🎵 TOTAL SONGS</div>
            <div class="metric-value">{len(df):,}</div>
            <div class="small-muted">Unique tracks in dataset</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">🧩 CLUSTERS</div>
            <div class="metric-value metric-accent">4</div>
            <div class="small-muted">K-Means music groups</div>
        </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">🎚️ AUDIO FEATURES</div>
            <div class="metric-value">5</div>
            <div class="small-muted">Energy, tempo, valence, danceability, acousticness</div>
        </div>""", unsafe_allow_html=True)

    st.write("")
    st.write("")

    # Mood selection
    st.markdown("## 🎧 Choose your mood")
    st.markdown(
        '<p class="small-muted">Select how you feel and explore songs grouped by their audio characteristics.</p>',
        unsafe_allow_html=True
    )

    moods = profile["Mood"].to_dict()
    selected_mood = st.selectbox("How are you feeling today?", list(moods.values()))
    selected_cluster = next(
        cluster for cluster, mood in moods.items()
        if mood == selected_mood
    )

    playlist = df[df["Cluster"] == selected_cluster]

    mood_emojis = {
        "Happy & Energetic": "☀️",
        "Sad & Calm": "🌧️",
        "Relaxed & Acoustic": "🌿",
        "High Energy": "⚡",
        "Balanced Mood": "🌙"
    }
    mood_emoji = mood_emojis.get(selected_mood, "🎶")

    st.markdown(f"""
    <div class="mood-banner">
        <div class="eyebrow">YOUR SELECTED VIBE</div>
        <h2 style="margin:.35rem 0;color:white!important;">{mood_emoji} {selected_mood}</h2>
        <div class="small-muted">We found <b>{len(playlist):,}</b> songs in this music group.</div>
    </div>
    """, unsafe_allow_html=True)

    # Main content tabs
    tab_playlist, tab_analysis, tab_about = st.tabs(
        ["🎶 Your playlist", "📊 Explore clusters", "ℹ️ About the model"]
    )

    with tab_playlist:
        st.subheader("Songs picked for your mood")
        number = st.slider("Number of songs to display", 5, 50, 20)
        display_columns = [
            "track_name", "artists", "energy", "tempo", "valence"
        ]
        st.dataframe(
            playlist[display_columns].head(number),
            use_container_width=True,
            hide_index=True
        )

        csv = playlist.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download your playlist",
            data=csv,
            file_name="mood_playlist.csv",
            mime="text/csv",
            use_container_width=False
        )

        st.write("")
        st.markdown("#### 🎚️ Audio profile of this mood")
        feature_profile = playlist[FEATURES].mean().rename("Average value")
        st.bar_chart(feature_profile, height=260)

    with tab_analysis:
        st.subheader("Cluster mood profiles")
        st.markdown(
            '<p class="small-muted">Average audio-feature values for each K-Means cluster.</p>',
            unsafe_allow_html=True
        )
        st.dataframe(profile.round(3), use_container_width=True)

        st.write("")
        st.subheader("PCA cluster visualization")

        # Use a sample for faster visualization, as in the original app
        sample = df.sample(
            n=min(5000, len(df)),
            random_state=42
        )
        sample_X = scaler.transform(sample[FEATURES])
        pca = PCA(n_components=2)
        components = pca.fit_transform(sample_X)

        fig, ax = plt.subplots(figsize=(11, 5.5))
        fig.patch.set_facecolor("#121a22")
        ax.set_facecolor("#121a22")

        scatter = ax.scatter(
            components[:, 0],
            components[:, 1],
            c=sample["Cluster"],
            cmap="viridis",
            s=12,
            alpha=0.68
        )
        ax.set_xlabel("Principal Component 1", color="#c3ccd5")
        ax.set_ylabel("Principal Component 2", color="#c3ccd5")
        ax.set_title("K-Means clusters using PCA", color="white", pad=14, fontsize=14)
        ax.tick_params(colors="#9aa8b5")
        for spine in ax.spines.values():
            spine.set_color("#34414c")
        colorbar = fig.colorbar(scatter, ax=ax)
        colorbar.set_label("Cluster", color="#c3ccd5")
        colorbar.ax.yaxis.set_tick_params(color="#c3ccd5")
        plt.setp(colorbar.ax.get_yticklabels(), color="#c3ccd5")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with tab_about:
        st.subheader("How the music grouping works")
        st.markdown("""
        1. **Data preparation:** The dataset is cleaned by removing duplicate tracks, missing song details, and invalid tempo values.
        2. **Feature selection:** The model uses energy, tempo, valence, danceability, and acousticness.
        3. **Feature scaling:** StandardScaler brings the selected features onto a comparable scale.
        4. **K-Means clustering:** Songs are grouped into four clusters based on their audio features.
        5. **Mood labels:** Each cluster receives a mood label using the project's existing rule-based mood function.
        6. **PCA visualization:** PCA reduces the five audio features to two dimensions so the clusters can be visualized.
        """)

    st.markdown("---")
    st.markdown(
        '<p style="text-align:center;color:#788794;font-size:.85rem;">Made with Python, Streamlit & Machine Learning 🎵</p>',
        unsafe_allow_html=True
    )

except Exception as e:
    st.error(f"Application error: {e}")
    st.info("Check that mlprojectdataset.csv is in the same folder as app.py and that the dataset contains the required columns.")
