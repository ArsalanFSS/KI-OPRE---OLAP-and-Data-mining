"""
Spotify OLAP analyza – DuckDB + K-Means
Prerekvizity: pip install duckdb pandas matplotlib scikit-learn
Data: spotify_tracks.csv ve stejne slozce jako tento skript.
"""
import os, sys
import duckdb
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

CSV_FILE = "spotify_tracks.csv"
DB_FILE  = "spotify_dwh.db"
GRAF_DIR = "grafy"
PALETTE  = ["#1DB954","#191414","#535353","#B3B3B3","#E8115B","#FF6437","#509BF5","#C39687"]

os.makedirs(GRAF_DIR, exist_ok=True)

if not os.path.exists(CSV_FILE):
    print("CSV nenalezeno!")
    sys.exit(1)

print("CSV nalezeno – spoustim pipeline...")

if os.path.exists(DB_FILE):
    os.remove(DB_FILE)
con = duckdb.connect(DB_FILE)

# ── STAR SCHEMA
print("Vytvarim Star Schema...")

con.execute("""CREATE TABLE dim_artist (
    artist_id   VARCHAR PRIMARY KEY,
    artist_name VARCHAR(200),
    main_genre  VARCHAR(100)
)""")

con.execute("""CREATE TABLE dim_album (
    album_id   VARCHAR PRIMARY KEY,
    album_name VARCHAR(300)
)""")

con.execute("""CREATE TABLE dim_genre (
    genre_id    INTEGER PRIMARY KEY,
    genre_name  VARCHAR(100),
    genre_group VARCHAR(50)
)""")

con.execute("""CREATE TABLE fact_tracks (
    track_id         VARCHAR PRIMARY KEY,
    artist_id        VARCHAR REFERENCES dim_artist(artist_id),
    album_id         VARCHAR REFERENCES dim_album(album_id),
    genre_id         INTEGER REFERENCES dim_genre(genre_id),
    track_name       VARCHAR(300),
    popularity       INTEGER,
    duration_ms      INTEGER,
    explicit         BOOLEAN,
    danceability     FLOAT,
    energy           FLOAT,
    loudness         FLOAT,
    speechiness      FLOAT,
    acousticness     FLOAT,
    instrumentalness FLOAT,
    liveness         FLOAT,
    valence          FLOAT,
    tempo            FLOAT
)""")

# ── ETL ──────────────────────────────────────────────────
print("Nacitam CSV...")
con.execute("CREATE TEMPORARY TABLE raw AS SELECT * FROM read_csv_auto('spotify_tracks.csv', ignore_errors=true)")
n_raw = con.execute("SELECT COUNT(*) FROM raw").fetchone()[0]
print(f"  Radku v CSV: {n_raw:,}")

con.execute("""
INSERT INTO dim_genre
SELECT ROW_NUMBER() OVER () AS genre_id, genre_name,
    CASE
        WHEN genre_name ILIKE '%pop%' OR genre_name ILIKE '%k-pop%' OR genre_name ILIKE '%latin%' THEN 'Pop'
        WHEN genre_name ILIKE '%hip%' OR genre_name ILIKE '%rap%' OR genre_name ILIKE '%trap%'    THEN 'Hip-Hop'
        WHEN genre_name ILIKE '%rock%' OR genre_name ILIKE '%metal%' OR genre_name ILIKE '%punk%' THEN 'Rock'
        WHEN genre_name ILIKE '%electro%' OR genre_name ILIKE '%dance%' OR genre_name ILIKE '%edm%'
             OR genre_name ILIKE '%techno%' OR genre_name ILIKE '%house%'                         THEN 'Electronic'
        WHEN genre_name ILIKE '%jazz%' OR genre_name ILIKE '%blues%' OR genre_name ILIKE '%soul%'
             OR genre_name ILIKE '%r&b%' OR genre_name ILIKE '%rnb%'                              THEN 'Jazz/Soul/R&B'
        WHEN genre_name ILIKE '%classic%' OR genre_name ILIKE '%opera%'                           THEN 'Classical'
        WHEN genre_name ILIKE '%country%' OR genre_name ILIKE '%folk%'                            THEN 'Country/Folk'
        ELSE 'Ostatni'
    END AS genre_group
FROM (SELECT DISTINCT track_genre AS genre_name FROM raw WHERE track_genre IS NOT NULL)
""")

con.execute("""
INSERT OR IGNORE INTO dim_artist
SELECT DISTINCT md5(artists), artists, track_genre FROM raw WHERE artists IS NOT NULL
""")

con.execute("""
INSERT OR IGNORE INTO dim_album
SELECT DISTINCT md5(album_name), album_name FROM raw WHERE album_name IS NOT NULL
""")

con.execute("""
INSERT INTO fact_tracks
SELECT DISTINCT ON (r.track_id)
    r.track_id,
    md5(r.artists),
    md5(r.album_name),
    g.genre_id,
    r.track_name,
    TRY_CAST(r.popularity        AS INTEGER),
    TRY_CAST(r.duration_ms       AS INTEGER),
    TRY_CAST(r.explicit          AS BOOLEAN),
    TRY_CAST(r.danceability      AS FLOAT),
    TRY_CAST(r.energy            AS FLOAT),
    TRY_CAST(r.loudness          AS FLOAT),
    TRY_CAST(r.speechiness       AS FLOAT),
    TRY_CAST(r.acousticness      AS FLOAT),
    TRY_CAST(r.instrumentalness  AS FLOAT),
    TRY_CAST(r.liveness          AS FLOAT),
    TRY_CAST(r.valence           AS FLOAT),
    TRY_CAST(r.tempo             AS FLOAT)
FROM raw r
JOIN dim_genre g ON g.genre_name = r.track_genre
WHERE r.track_id IS NOT NULL
""")

n = con.execute("SELECT COUNT(*) FROM fact_tracks").fetchone()[0]
print(f"  {n:,} skladeb nacteno")

# ── HELPER ───────────────────────────────────────────────
def save(fig, name):
    path = os.path.join(GRAF_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Graf: {path}")

# ── REZ 1 – Top zanry ────────────────────────────────────
print("Rez 1 – Top zanry...")
rez1 = con.execute("""
SELECT g.genre_group AS Zanrova_skupina, g.genre_name AS Zanr,
    COUNT(f.track_id)            AS Pocet_skladeb,
    ROUND(AVG(f.popularity),2)   AS Avg_popularita,
    ROUND(AVG(f.danceability),3) AS Avg_tanecnost,
    ROUND(AVG(f.energy),3)       AS Avg_energie
FROM fact_tracks f
JOIN dim_genre g ON f.genre_id = g.genre_id
WHERE f.popularity > 0
GROUP BY g.genre_group, g.genre_name
ORDER BY Avg_popularita DESC LIMIT 20
""").df()
print(rez1.to_string(index=False))

fig, ax = plt.subplots(figsize=(10,6))
groups = rez1['Zanrova_skupina'].unique()
cmap = {g: PALETTE[i % len(PALETTE)] for i,g in enumerate(groups)}
ax.scatter(rez1['Avg_tanecnost'], rez1['Avg_energie'],
           s=rez1['Pocet_skladeb']/20,
           c=[cmap[g] for g in rez1['Zanrova_skupina']],
           alpha=0.75, edgecolors='white')
for _, r in rez1.head(10).iterrows():
    ax.annotate(r['Zanr'], (r['Avg_tanecnost'], r['Avg_energie']), fontsize=7, ha='center', va='bottom')
handles = [plt.Line2D([0],[0],marker='o',color='w',markerfacecolor=cmap[g],markersize=9,label=g) for g in groups]
ax.legend(handles=handles, title="Zanrova skupina", fontsize=8)
ax.set_xlabel("Prumerna tanecnost"); ax.set_ylabel("Prumerna energie")
ax.set_title("Rez 1 – Top 20 zanru: tanecnost vs energie (velikost = pocet skladeb)")
ax.grid(True, alpha=0.3); fig.tight_layout()
save(fig, "rez1_zanry.png")

# ── REZ 2 – Audio profily skupin ─────────────────────────
print("Rez 2 – Audio profily skupin...")
rez2 = con.execute("""
SELECT g.genre_group AS Skupina,
    COUNT(*)                     AS Pocet,
    ROUND(AVG(f.energy),3)       AS Avg_energie,
    ROUND(AVG(f.danceability),3) AS Avg_tanecnost,
    ROUND(AVG(f.valence),3)      AS Avg_valence,
    ROUND(AVG(f.tempo),1)        AS Avg_tempo,
    ROUND(AVG(f.popularity),1)   AS Avg_popularita
FROM fact_tracks f
JOIN dim_genre g ON f.genre_id = g.genre_id
WHERE f.popularity > 0
GROUP BY g.genre_group
ORDER BY Avg_popularita DESC
""").df()
print(rez2.to_string(index=False))

x = np.arange(len(rez2))
fig, ax = plt.subplots(figsize=(10,5))
w = 0.25
ax.bar(x-w,  rez2['Avg_energie'],   w, label='Energie',   color=PALETTE[0])
ax.bar(x,    rez2['Avg_tanecnost'], w, label='Tanecnost', color=PALETTE[4])
ax.bar(x+w,  rez2['Avg_valence'],   w, label='Valence',   color=PALETTE[6])
ax.set_xticks(x); ax.set_xticklabels(rez2['Skupina'], rotation=25, ha='right', fontsize=9)
ax.set_ylabel("Prumerna hodnota (0-1)")
ax.set_title("Rez 2 – Audio profily zanrovych skupin")
ax.legend(); ax.grid(True, axis='y', alpha=0.3); fig.tight_layout()
save(fig, "rez2_audio_profily.png")

# ── REZ 3 – Top 15 umelcu ────────────────────────────────
print("Rez 3 – Top umelci...")
rez3 = con.execute("""
SELECT a.artist_name AS Umelec, a.main_genre AS Zanr,
    COUNT(f.track_id)            AS Pocet_skladeb,
    ROUND(AVG(f.popularity),1)   AS Avg_popularita,
    ROUND(AVG(f.danceability),3) AS Avg_tanecnost,
    ROUND(AVG(f.energy),3)       AS Avg_energie,
    ROUND(AVG(f.valence),3)      AS Avg_valence
FROM fact_tracks f
JOIN dim_artist a ON f.artist_id = a.artist_id
WHERE f.popularity > 0
GROUP BY a.artist_name, a.main_genre
HAVING COUNT(f.track_id) >= 5
ORDER BY Avg_popularita DESC LIMIT 15
""").df()
print(rez3.to_string(index=False))

fig, ax = plt.subplots(figsize=(10,6))
ax.barh(rez3['Umelec'][::-1], rez3['Avg_popularita'][::-1], color=PALETTE[0], height=0.7)
for i, val in enumerate(rez3['Avg_popularita'][::-1]):
    ax.text(val+0.3, i, f"{val:.1f}", va='center', fontsize=9)
ax.set_xlabel("Prumerna popularita (0-100)")
ax.set_title("Rez 3 – Top 15 nejpopularnejsich umelcu")
ax.set_xlim(0, rez3['Avg_popularita'].max()+8)
ax.grid(True, axis='x', alpha=0.3); fig.tight_layout()
save(fig, "rez3_umelci.png")

# ── REZ 4 – Korelace ─────────────────────────────────────
print("Rez 4 – Korelace...")
rez4 = con.execute("""
SELECT g.genre_name AS Zanr,
    ROUND(CORR(f.danceability, f.popularity),3) AS Kor_tanecnost,
    ROUND(CORR(f.energy,       f.popularity),3) AS Kor_energie,
    ROUND(CORR(f.valence,      f.popularity),3) AS Kor_valence,
    ROUND(CORR(f.tempo,        f.popularity),3) AS Kor_tempo,
    ROUND(CORR(f.loudness,     f.popularity),3) AS Kor_hlasitost
FROM fact_tracks f
JOIN dim_genre g ON f.genre_id = g.genre_id
WHERE f.popularity > 0
GROUP BY g.genre_name HAVING COUNT(*) > 100
ORDER BY Kor_tanecnost DESC LIMIT 15
""").df()
print(rez4.to_string(index=False))

heat = rez4.set_index('Zanr')[['Kor_tanecnost','Kor_energie','Kor_valence','Kor_tempo','Kor_hlasitost']]
fig, ax = plt.subplots(figsize=(9, max(5, len(heat)*0.45+1)))
im = ax.imshow(heat.values.astype(float), cmap='RdYlGn', aspect='auto', vmin=-0.5, vmax=0.5)
ax.set_xticks(range(5)); ax.set_xticklabels(['Tanecnost','Energie','Valence','Tempo','Hlasitost'], fontsize=9)
ax.set_yticks(range(len(heat))); ax.set_yticklabels(heat.index, fontsize=8)
plt.colorbar(im, ax=ax, label="Pearsonuv koef.")
for i in range(len(heat)):
    for j in range(5):
        v = heat.values[i,j]
        ax.text(j, i, f"{v:.3f}", ha='center', va='center', fontsize=7,
                color='white' if abs(v)>0.3 else 'black')
ax.set_title("Rez 4 – Korelace audio parametru s popularitou dle zanru")
fig.tight_layout(); save(fig, "rez4_korelace.png")

# ── REZ 5 – Explicitni obsah ─────────────────────────────
print("Rez 5 – Explicitni obsah...")
rez5 = con.execute("""
SELECT g.genre_group AS Zanr_skupina,
    COUNT(*) AS Celkem,
    SUM(CASE WHEN f.explicit THEN 1 ELSE 0 END) AS Explicitnich,
    ROUND(100.0 * SUM(CASE WHEN f.explicit THEN 1 ELSE 0 END) / COUNT(*), 1) AS Podil_pct,
    ROUND(AVG(CASE WHEN f.explicit     THEN f.popularity END), 1) AS Avg_pop_expl,
    ROUND(AVG(CASE WHEN NOT f.explicit THEN f.popularity END), 1) AS Avg_pop_clean
FROM fact_tracks f
JOIN dim_genre g ON f.genre_id = g.genre_id
WHERE f.popularity > 0 AND f.explicit IS NOT NULL
GROUP BY g.genre_group
ORDER BY Podil_pct DESC
""").df()
print(rez5.to_string(index=False))

fig, ax = plt.subplots(figsize=(10,5))
x = np.arange(len(rez5)); w = 0.35
ax.bar(x-w/2, rez5['Avg_pop_expl'],  w, label='Explicitni', color=PALETTE[4])
ax.bar(x+w/2, rez5['Avg_pop_clean'], w, label='Clean',      color=PALETTE[0])
ax2 = ax.twinx()
ax2.plot(x, rez5['Podil_pct'], 'o--', color='black', label='Podil explic. (%)', linewidth=1.5)
ax2.set_ylabel("Podil explicitnich (%)")
ax.set_xticks(x); ax.set_xticklabels(rez5['Zanr_skupina'], rotation=20, ha='right')
ax.set_ylabel("Prumerna popularita")
ax.set_title("Rez 5 – Explicitni obsah: popularita vs podil")
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, labels1+labels2, fontsize=8)
ax.grid(True, axis='y', alpha=0.3); fig.tight_layout()
save(fig, "rez5_explicitni.png")

# ── DATA MINING – K-Means ────────────────────────────────
print("Data Mining – K-Means...")

df = con.execute("""
SELECT track_id, track_name,
    danceability, energy, loudness, speechiness,
    acousticness, instrumentalness, liveness, valence, tempo, popularity
FROM fact_tracks
WHERE popularity > 0 AND danceability IS NOT NULL
""").df()

features = ['danceability','energy','loudness','speechiness','acousticness','valence','tempo']
X = StandardScaler().fit_transform(df[features])

inertias = []
for k in range(2, 11):
    inertias.append(KMeans(n_clusters=k, random_state=42, n_init=10).fit(X).inertia_)

fig, ax = plt.subplots(figsize=(7,4))
ax.plot(range(2,11), inertias, 'o-', color=PALETTE[0], linewidth=2)
ax.axvline(x=5, color='red', linestyle='--', alpha=0.7, label='Zvolene k=5')
ax.set_xlabel("k"); ax.set_ylabel("Inertia")
ax.set_title("Elbow metoda – vyber optimalniho k")
ax.legend(); ax.grid(True, alpha=0.3); fig.tight_layout()
save(fig, "mining_elbow.png")

km = KMeans(n_clusters=5, random_state=42, n_init=10)
df['cluster'] = km.fit_predict(X)
score = silhouette_score(X, df['cluster'], sample_size=10000, random_state=42)
print(f"  Silhouette Score: {score:.3f}")

stats = df.groupby('cluster')[features].mean()
clabels = {}
for idx, row in stats.iterrows():
    if row['danceability'] > 0.7 and row['energy'] > 0.65:
        clabels[idx] = f"Shluk {idx}: Tanecni hity"
    elif row['energy'] < 0.4 and row['acousticness'] > 0.5:
        clabels[idx] = f"Shluk {idx}: Klida akustika"
    elif row['energy'] > 0.75 and row['valence'] < 0.4:
        clabels[idx] = f"Shluk {idx}: Intenzivni elektro/rock"
    elif row['valence'] < 0.35 and row['energy'] < 0.6:
        clabels[idx] = f"Shluk {idx}: Emotivni balady"
    elif row['energy'] > 0.75 and row['tempo'] > 130:
        clabels[idx] = f"Shluk {idx}: Agresivni metal/punk"
    else:
        clabels[idx] = f"Shluk {idx}: Smiseny"

sample = df.sample(min(15000, len(df)), random_state=42)
coords = PCA(n_components=2, random_state=42).fit_transform(
    StandardScaler().fit_transform(sample[features]))
fig, ax = plt.subplots(figsize=(9,7))
for c in range(5):
    m = sample['cluster'].values == c
    ax.scatter(coords[m,0], coords[m,1], s=4, alpha=0.3, color=PALETTE[c], label=clabels[c])
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.set_title(f"K-Means (k=5) vizualizovany PCA  –  Silhouette = {score:.3f}")
ax.legend(fontsize=8, markerscale=4); ax.grid(True, alpha=0.2)
fig.tight_layout(); save(fig, "mining_pca.png")

con.execute("ALTER TABLE fact_tracks ADD COLUMN IF NOT EXISTS cluster INTEGER")
con.register('cl', df[['track_id','cluster']])
con.execute("UPDATE fact_tracks SET cluster = cl.cluster FROM cl WHERE fact_tracks.track_id = cl.track_id")

shluk = con.execute("""
SELECT cluster AS Shluk, COUNT(*) AS Pocet,
    ROUND(AVG(danceability),3) AS Tanecnost,
    ROUND(AVG(energy),3) AS Energie,
    ROUND(AVG(valence),3) AS Valence,
    ROUND(AVG(tempo),1) AS Tempo,
    ROUND(AVG(popularity),1) AS Popularita
FROM fact_tracks WHERE cluster IS NOT NULL
GROUP BY cluster ORDER BY cluster
""").df()
print("Vysledne shluky:")
print(shluk.to_string(index=False))

print("=" * 50)
print("HOTOVO!")
print(f"  Databaze: {DB_FILE}")
print(f"  Grafy ve slozce: {GRAF_DIR}/")
for f in sorted(os.listdir(GRAF_DIR)):
    print(f"    {f}")
print("=" * 50)
con.close()
