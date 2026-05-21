import os
import pickle
import asyncio
import logging
from typing import Optional, List, Dict, Any, Tuple, Set
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# =========================
# LOGGING SETUP
# =========================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("recommender_api")


# =========================
# ENV
# =========================
load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_500 = "https://image.tmdb.org/t/p/w500"

if not TMDB_API_KEY:
    # Don't crash import-time in production if you prefer; but for you better fail early:
    raise RuntimeError(
        "TMDB_API_KEY missing. Put it in .env as TMDB_API_KEY=xxxx")


# =========================
# FASTAPI APP
# =========================
app = FastAPI(title="Movie Recommender API", version="3.0", description="Production-ready FastAPI backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Optimize API responses with gzip compression
app.add_middleware(GZipMiddleware, minimum_size=1000)

# =========================
# ERROR HANDLING
# =========================
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception at {request.url}: {repr(exc)}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})


# =========================
# PICKLE GLOBALS
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DF_PATH = os.path.join(BASE_DIR, "df.pkl")
INDICES_PATH = os.path.join(BASE_DIR, "indices.pkl")
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "tfidf_matrix.pkl")
TFIDF_PATH = os.path.join(BASE_DIR, "tfidf.pkl")
ITEM_FACTORS_PATH = os.path.join(BASE_DIR, "item_factors.pkl")

df: Optional[pd.DataFrame] = None
indices_obj: Any = None
tfidf_matrix: Any = None
tfidf_obj: Any = None
item_factors_obj: Any = None
dense_matrix: Any = None
embedding_model: Any = None
TITLE_TO_IDX: Optional[Dict[str, int]] = None

# Global HTTPX Client for connection pooling
http_client: Optional[httpx.AsyncClient] = None

# In-memory user database mapping user_id to liked movie indices
users_db: Dict[str, Set[int]] = {}


# =========================
# MODELS
# =========================
class LikeRequest(BaseModel):
    title: str

class TMDBMovieCard(BaseModel):
    tmdb_id: int
    title: str
    poster_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None


class TMDBMovieDetails(BaseModel):
    tmdb_id: int
    title: str
    overview: Optional[str] = None
    release_date: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    genres: List[dict] = []


class TFIDFRecItem(BaseModel):
    title: str
    score: float
    tmdb: Optional[TMDBMovieCard] = None


class SearchBundleResponse(BaseModel):
    query: str
    movie_details: TMDBMovieDetails
    tfidf_recommendations: List[TFIDFRecItem]
    genre_recommendations: List[TMDBMovieCard]


# =========================
# UTILS
# =========================
def _norm_title(t: str) -> str:
    return str(t).strip().lower()


def make_img_url(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return f"{TMDB_IMG_500}{path}"


async def tmdb_get(path: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Safe TMDB GET using a global connection pool.
    """
    global http_client
    if http_client is None:
        logger.warning("http_client is None. Falling back to temporary client.")
        client_to_use = httpx.AsyncClient()
    else:
        client_to_use = http_client
        
    q = dict(params)
    q["api_key"] = TMDB_API_KEY

    try:
        r = await client_to_use.get(f"{TMDB_BASE}{path}", params=q)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        logger.error(f"TMDB HTTP error {e.response.status_code} for url {e.request.url}")
        raise HTTPException(
            status_code=502, detail=f"TMDB error: {e.response.status_code}"
        )
    except httpx.RequestError as e:
        logger.error(f"TMDB Request error: {repr(e)}")
        raise HTTPException(
            status_code=502, detail="Failed to connect to TMDB API"
        )


async def tmdb_cards_from_results(
    results: List[dict], limit: int = 20
) -> List[TMDBMovieCard]:
    out: List[TMDBMovieCard] = []
    for m in (results or [])[:limit]:
        out.append(
            TMDBMovieCard(
                tmdb_id=int(m["id"]),
                title=m.get("title") or m.get("name") or "",
                poster_url=make_img_url(m.get("poster_path")),
                release_date=m.get("release_date"),
                vote_average=m.get("vote_average"),
            )
        )
    return out


_movie_details_cache: Dict[int, TMDBMovieDetails] = {}

async def tmdb_movie_details(movie_id: int) -> TMDBMovieDetails:
    if movie_id in _movie_details_cache:
        return _movie_details_cache[movie_id]
        
    data = await tmdb_get(f"/movie/{movie_id}", {"language": "en-US"})
    details = TMDBMovieDetails(
        tmdb_id=int(data["id"]),
        title=data.get("title") or "",
        overview=data.get("overview"),
        release_date=data.get("release_date"),
        poster_url=make_img_url(data.get("poster_path")),
        backdrop_url=make_img_url(data.get("backdrop_path")),
        genres=data.get("genres", []) or [],
    )
    _movie_details_cache[movie_id] = details
    return details


async def tmdb_search_movies(query: str, page: int = 1) -> Dict[str, Any]:
    """
    Raw TMDB response for keyword search (MULTIPLE results).
    Streamlit will use this for suggestions and grid.
    """
    return await tmdb_get(
        "/search/movie",
        {
            "query": query,
            "include_adult": "false",
            "language": "en-US",
            "page": page,
        },
    )


_tmdb_search_first_cache: Dict[str, Optional[dict]] = {}

async def tmdb_search_first(query: str) -> Optional[dict]:
    query_lower = query.strip().lower()
    if query_lower in _tmdb_search_first_cache:
        return _tmdb_search_first_cache[query_lower]
        
    data = await tmdb_search_movies(query=query, page=1)
    results = data.get("results", [])
    best_match = results[0] if results else None
    
    _tmdb_search_first_cache[query_lower] = best_match
    return best_match


# =========================
# TF-IDF Helpers
# =========================
def build_title_to_idx_map(indices: Any) -> Dict[str, int]:
    """
    indices.pkl can be:
    - dict(title -> index)
    - pandas Series (index=title, value=index)
    We normalize into TITLE_TO_IDX.
    """
    title_to_idx: Dict[str, int] = {}

    if isinstance(indices, dict):
        for k, v in indices.items():
            title_to_idx[_norm_title(k)] = int(v)
        return title_to_idx

    # pandas Series or similar mapping
    try:
        for k, v in indices.items():
            title_to_idx[_norm_title(k)] = int(v)
        return title_to_idx
    except Exception:
        # last resort: if it's a list-like etc.
        raise RuntimeError(
            "indices.pkl must be dict or pandas Series-like (with .items())"
        )


def get_local_idx_by_title(title: str) -> int:
    global TITLE_TO_IDX
    if TITLE_TO_IDX is None:
        raise HTTPException(
            status_code=500, detail="TF-IDF index map not initialized")
    key = _norm_title(title)
    if key in TITLE_TO_IDX:
        return int(TITLE_TO_IDX[key])
    raise HTTPException(
        status_code=404, detail=f"Title not found in local dataset: '{title}'"
    )


_tfidf_cache: Dict[str, List[Tuple[str, float]]] = {}

def tfidf_recommend_titles(
    query_title: str, top_n: int = 10
) -> List[Tuple[str, float]]:
    """
    Returns list of (title, score) from local df using cosine similarity on TF-IDF matrix.
    Safe against missing columns/rows.
    """
    global df, tfidf_matrix
    if df is None or tfidf_matrix is None:
        raise HTTPException(
            status_code=500, detail="TF-IDF resources not loaded")

    cache_key = f"{query_title}_{top_n}"
    if cache_key in _tfidf_cache:
        return _tfidf_cache[cache_key]

    idx = get_local_idx_by_title(query_title)

    # query vector
    qv = tfidf_matrix[idx]
    scores = (tfidf_matrix @ qv.T).toarray().ravel()

    # sort descending
    order = np.argsort(-scores)

    out: List[Tuple[str, float]] = []
    for i in order:
        if int(i) == int(idx):
            continue
        try:
            title_i = str(df.iloc[int(i)]["title"])
        except Exception:
            continue
        out.append((title_i, float(scores[int(i)])))
        if len(out) >= top_n:
            break
            
    _tfidf_cache[cache_key] = out
    return out

_hybrid_cache: Dict[str, List[Tuple[str, float]]] = {}

def hybrid_recommend_titles(
    query_title: str, top_n: int = 10,
    w_content: float = 0.5, w_collab: float = 0.3, w_quality: float = 0.2
) -> List[Tuple[str, float]]:
    """
    Returns list of (title, score) using Hybrid approach:
    TF-IDF (Content) + SVD (Collaborative) + Weighted Rating (Quality)
    """
    global df, tfidf_matrix, item_factors_obj
    if df is None or tfidf_matrix is None or item_factors_obj is None:
        # Fallback to TFIDF if hybrid resources not loaded
        return tfidf_recommend_titles(query_title, top_n)

    cache_key = f"{query_title}_{top_n}"
    if cache_key in _hybrid_cache:
        return _hybrid_cache[cache_key]

    idx = get_local_idx_by_title(query_title)

    # 1. Content-Based Score
    qv = tfidf_matrix[idx]
    cbf_scores = (tfidf_matrix @ qv.T).toarray().ravel()
    
    # 2. Collaborative Filtering Score
    idx_factors = item_factors_obj[idx]
    norm_all = np.linalg.norm(item_factors_obj, axis=1)
    norm_idx = np.linalg.norm(idx_factors)
    norm_all[norm_all == 0] = 1e-9
    norm_idx = norm_idx if norm_idx != 0 else 1e-9
    
    cf_scores = (item_factors_obj @ idx_factors) / (norm_all * norm_idx)
    cf_scores = (cf_scores + 1) / 2.0 # Normalize -1 to 1 into 0 to 1

    # 3. Quality Score
    quality_scores = df['weighted_score_norm'].values

    # 4. Final Hybrid Score
    hybrid_scores = (w_content * cbf_scores) + (w_collab * cf_scores) + (w_quality * quality_scores)

    order = np.argsort(-hybrid_scores)

    out: List[Tuple[str, float]] = []
    for i in order:
        if int(i) == int(idx):
            continue
        try:
            title_i = str(df.iloc[int(i)]["title"])
        except Exception:
            continue
        out.append((title_i, float(hybrid_scores[int(i)])))
        if len(out) >= top_n:
            break
            
    _hybrid_cache[cache_key] = out
    return out

_enhanced_cache: Dict[str, List[Tuple[str, float]]] = {}

def enhanced_recommend_titles(
    query_title: str, top_n: int = 10,
    w_sim: float = 0.6, w_vote: float = 0.2, w_pop: float = 0.2,
    max_same_genre: int = 3
) -> List[Tuple[str, float]]:
    """
    Ranks recommendations using custom weights: similarity + vote_average + popularity.
    Includes diversity filtering to prevent genre flooding.
    """
    global df, tfidf_matrix
    if df is None or tfidf_matrix is None:
        raise HTTPException(status_code=500, detail="Resources not loaded")

    cache_key = f"{query_title}_{top_n}_{max_same_genre}"
    if cache_key in _enhanced_cache:
        return _enhanced_cache[cache_key]

    idx = get_local_idx_by_title(query_title)

    # 1. Similarity Score
    qv = tfidf_matrix[idx]
    sim_scores = (tfidf_matrix @ qv.T).toarray().ravel()

    # 2. Normalize Vote Average (assume max 10)
    votes = pd.to_numeric(df['vote_average'], errors='coerce').fillna(0).values
    norm_votes = votes / 10.0

    # 3. Normalize Popularity (using max)
    pops = pd.to_numeric(df['popularity'], errors='coerce').fillna(0).values
    max_pop = pops.max() if pops.max() > 0 else 1.0
    norm_pops = pops / max_pop

    # Final weighted score
    final_scores = (w_sim * sim_scores) + (w_vote * norm_votes) + (w_pop * norm_pops)

    # Sort descending
    order = np.argsort(-final_scores)

    out: List[Tuple[str, float]] = []
    genre_counts: Dict[str, int] = {}

    for i in order:
        if int(i) == int(idx):
            continue
            
        row = df.iloc[int(i)]
        title_i = str(row["title"])
        genre_str = str(row.get("genres", ""))
        
        # Determine primary genre (first word)
        primary_genre = genre_str.split()[0] if genre_str else "Unknown"
        
        # Diversity check: skip if we already have too many of this genre
        if genre_counts.get(primary_genre, 0) >= max_same_genre:
            continue
            
        genre_counts[primary_genre] = genre_counts.get(primary_genre, 0) + 1
        out.append((title_i, float(final_scores[int(i)])))
        
        if len(out) >= top_n:
            break
            
    _enhanced_cache[cache_key] = out
    return out

def semantic_search(
    query_text: str, top_n: int = 10,
    w_sim: float = 0.6, w_vote: float = 0.2, w_pop: float = 0.2
) -> List[Tuple[str, float]]:
    """
    Performs Natural Language Semantic Search using dense embeddings.
    """
    global df, dense_matrix, embedding_model
    if df is None or dense_matrix is None or embedding_model is None:
        raise HTTPException(status_code=500, detail="Semantic AI resources not loaded")

    # Embed the query
    query_vector = embedding_model.encode([query_text])
    
    # Cosine Similarity (assuming all-MiniLM-L6-v2 vectors are normalized)
    sim_scores = (dense_matrix @ query_vector.T).ravel()
    
    # Normalize Vote Average
    votes = pd.to_numeric(df['vote_average'], errors='coerce').fillna(0).values
    norm_votes = votes / 10.0

    # Normalize Popularity
    pops = pd.to_numeric(df['popularity'], errors='coerce').fillna(0).values
    max_pop = pops.max() if pops.max() > 0 else 1.0
    norm_pops = pops / max_pop

    # Final hybrid score
    final_scores = (w_sim * sim_scores) + (w_vote * norm_votes) + (w_pop * norm_pops)

    order = np.argsort(-final_scores)

    out: List[Tuple[str, float]] = []
    
    for i in order:
        title_i = str(df.iloc[int(i)]["title"])
        out.append((title_i, float(final_scores[int(i)])))
        if len(out) >= top_n:
            break
            
    return out

def personalized_recommend_titles(
    user_id: str, top_n: int = 10,
    w_sim: float = 0.6, w_vote: float = 0.2, w_pop: float = 0.2,
    max_same_genre: int = 3
) -> List[Tuple[str, float]]:
    """
    Builds a User Profile Vector based on liked movies and returns personalized recommendations.
    """
    global df, tfidf_matrix
    if df is None or tfidf_matrix is None:
        raise HTTPException(status_code=500, detail="Resources not loaded")

    liked_indices = users_db.get(user_id, set())
    if not liked_indices:
        return []

    # 1. Build User Profile Vector (Average TF-IDF)
    liked_list = list(liked_indices)
    user_vector = tfidf_matrix[liked_list].mean(axis=0)

    if hasattr(user_vector, "A1"):
        user_vector = np.squeeze(np.asarray(user_vector))
    else:
        user_vector = np.squeeze(np.asarray(user_vector))

    # Calculate similarity scores
    sim_scores = (tfidf_matrix @ user_vector.T).toarray().ravel()

    # 2. Normalize Vote Average
    votes = pd.to_numeric(df['vote_average'], errors='coerce').fillna(0).values
    norm_votes = votes / 10.0

    # 3. Normalize Popularity
    pops = pd.to_numeric(df['popularity'], errors='coerce').fillna(0).values
    max_pop = pops.max() if pops.max() > 0 else 1.0
    norm_pops = pops / max_pop

    # Final weighted score
    final_scores = (w_sim * sim_scores) + (w_vote * norm_votes) + (w_pop * norm_pops)

    order = np.argsort(-final_scores)

    out: List[Tuple[str, float]] = []
    genre_counts: Dict[str, int] = {}

    for i in order:
        if i in liked_indices:
            continue
            
        row = df.iloc[int(i)]
        title_i = str(row["title"])
        genre_str = str(row.get("genres", ""))
        
        primary_genre = genre_str.split()[0] if genre_str else "Unknown"
        
        if genre_counts.get(primary_genre, 0) >= max_same_genre:
            continue
            
        genre_counts[primary_genre] = genre_counts.get(primary_genre, 0) + 1
        out.append((title_i, float(final_scores[int(i)])))
        
        if len(out) >= top_n:
            break
            
    return out


async def attach_tmdb_card_by_title(title: str) -> Optional[TMDBMovieCard]:
    """
    Uses TMDB search by title to fetch poster for a local title.
    If not found, returns None (never crashes the endpoint).
    """
    try:
        m = await tmdb_search_first(title)
        if not m:
            return None
        return TMDBMovieCard(
            tmdb_id=int(m["id"]),
            title=m.get("title") or title,
            poster_url=make_img_url(m.get("poster_path")),
            release_date=m.get("release_date"),
            vote_average=m.get("vote_average"),
        )
    except Exception:
        return None


# =========================
# STARTUP & SHUTDOWN
# =========================
@app.on_event("startup")
async def startup_event():
    global df, indices_obj, tfidf_matrix, tfidf_obj, TITLE_TO_IDX, item_factors_obj, http_client

    logger.info("Initializing HTTP connection pool...")
    http_client = httpx.AsyncClient(
        timeout=30.0,
        limits=httpx.Limits(max_keepalive_connections=20, max_connections=50)
    )

    logger.info("Loading Machine Learning artifacts into memory...")

    # Load df
    with open(DF_PATH, "rb") as f:
        df = pickle.load(f)

    # Load indices
    with open(INDICES_PATH, "rb") as f:
        indices_obj = pickle.load(f)

    # Load TF-IDF matrix (usually scipy sparse)
    with open(TFIDF_MATRIX_PATH, "rb") as f:
        tfidf_matrix = pickle.load(f)

    # Load tfidf vectorizer (optional, not used directly here)
    with open(TFIDF_PATH, "rb") as f:
        tfidf_obj = pickle.load(f)

    if os.path.exists(ITEM_FACTORS_PATH):
        with open(ITEM_FACTORS_PATH, "rb") as f:
            item_factors_obj = pickle.load(f)

    # Build normalized map
    TITLE_TO_IDX = build_title_to_idx_map(indices_obj)

    try:
        from sentence_transformers import SentenceTransformer
        DENSE_EMBEDDINGS_PATH = os.path.join(BASE_DIR, "dense_embeddings.pkl")
        if os.path.exists(DENSE_EMBEDDINGS_PATH):
            logger.info("Loading dense embeddings for semantic search...")
            with open(DENSE_EMBEDDINGS_PATH, "rb") as f:
                dense_matrix = pickle.load(f)
            logger.info("Loading SentenceTransformer model...")
            embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Semantic AI loaded successfully.")
    except Exception as e:
        logger.warning(f"Could not load AI Semantic Search resources: {e}")

    if df is None or "title" not in df.columns:
        logger.error("df.pkl must contain a DataFrame with a 'title' column")
        raise RuntimeError("Missing title column in DataFrame")
        
    logger.info("Startup complete. Application is ready.")

@app.on_event("shutdown")
async def shutdown_event():
    global http_client
    if http_client:
        logger.info("Closing HTTP connection pool...")
        await http_client.aclose()


# =========================
# ROUTES
# =========================
@app.get("/health")
def health():
    return {"status": "ok"}


# ---------- HOME FEED (TMDB) ----------
@app.get("/home", response_model=List[TMDBMovieCard], response_model_exclude_none=True)
async def home(
    category: str = Query("popular"),
    limit: int = Query(24, ge=1, le=50),
):
    """
    Home feed for Streamlit (posters).
    category:
      - trending (trending/movie/day)
      - popular, top_rated, upcoming, now_playing  (movie/{category})
    """
    try:
        if category == "trending":
            data = await tmdb_get("/trending/movie/day", {"language": "en-US"})
            return await tmdb_cards_from_results(data.get("results", []), limit=limit)

        if category not in {"popular", "top_rated", "upcoming", "now_playing"}:
            raise HTTPException(status_code=400, detail="Invalid category")

        data = await tmdb_get(f"/movie/{category}", {"language": "en-US", "page": 1})
        return await tmdb_cards_from_results(data.get("results", []), limit=limit)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Home route failed: {e}")


# ---------- TMDB KEYWORD SEARCH (MULTIPLE RESULTS) ----------
@app.get("/tmdb/search")
async def tmdb_search(
    query: str = Query(..., min_length=1),
    page: int = Query(1, ge=1, le=10),
):
    """
    Returns RAW TMDB shape with 'results' list.
    Streamlit will use it for:
      - dropdown suggestions
      - grid results
    """
    return await tmdb_search_movies(query=query, page=page)


# ---------- MOVIE DETAILS (SAFE ROUTE) ----------
@app.get("/movie/id/{tmdb_id}", response_model=TMDBMovieDetails, response_model_exclude_none=True)
async def movie_details_route(tmdb_id: int):
    return await tmdb_movie_details(tmdb_id)


# ---------- GENRE RECOMMENDATIONS ----------
@app.get("/recommend/genre", response_model=List[TMDBMovieCard], response_model_exclude_none=True)
async def recommend_genre(
    tmdb_id: int = Query(...),
    limit: int = Query(18, ge=1, le=50),
):
    """
    Given a TMDB movie ID:
    - fetch details
    - pick first genre
    - discover movies in that genre (popular)
    """
    details = await tmdb_movie_details(tmdb_id)
    if not details.genres:
        return []

    genre_id = details.genres[0]["id"]
    discover = await tmdb_get(
        "/discover/movie",
        {
            "with_genres": genre_id,
            "language": "en-US",
            "sort_by": "popularity.desc",
            "page": 1,
        },
    )
    cards = await tmdb_cards_from_results(discover.get("results", []), limit=limit)
    return [c for c in cards if c.tmdb_id != tmdb_id]


# ---------- TF-IDF ONLY (debug/useful) ----------
@app.get("/recommend/tfidf")
async def recommend_tfidf(
    title: str = Query(..., min_length=1),
    top_n: int = Query(10, ge=1, le=50),
):
    recs = tfidf_recommend_titles(title, top_n=top_n)
    return [{"title": t, "score": s} for t, s in recs]


# ---------- HYBRID ROUTE ----------
@app.get("/recommend/hybrid")
async def recommend_hybrid_route(
    title: str = Query(..., min_length=1),
    top_n: int = Query(10, ge=1, le=50),
    w_content: float = Query(0.5, ge=0.0, le=1.0),
    w_collab: float = Query(0.3, ge=0.0, le=1.0),
    w_quality: float = Query(0.2, ge=0.0, le=1.0),
):
    recs = hybrid_recommend_titles(
        title, top_n=top_n, w_content=w_content, w_collab=w_collab, w_quality=w_quality
    )
    return [{"title": t, "hybrid_score": s} for t, s in recs]


# ---------- SEMANTIC SEARCH ROUTE ----------
@app.get("/search/semantic", response_model_exclude_none=True)
async def search_semantic_route(
    query: str = Query(..., min_length=1, description="Natural language search query e.g. 'sad romantic movie'"),
    top_n: int = Query(10, ge=1, le=50),
    w_sim: float = Query(0.6, ge=0.0, le=1.0),
    w_vote: float = Query(0.2, ge=0.0, le=1.0),
    w_pop: float = Query(0.2, ge=0.0, le=1.0),
):
    """
    Search movies using AI Dense Embeddings and Natural Language.
    """
    recs = semantic_search(
        query, top_n=top_n, w_sim=w_sim, w_vote=w_vote, w_pop=w_pop
    )
    return [{"title": t, "semantic_score": s} for t, s in recs]


# ---------- USER PERSONALIZATION ----------
@app.post("/users/{user_id}/like")
async def user_like_movie(user_id: str, payload: LikeRequest):
    """Adds a movie to the user's liked history."""
    try:
        idx = get_local_idx_by_title(payload.title)
    except HTTPException:
        raise HTTPException(status_code=404, detail=f"Movie not found: {payload.title}")

    if user_id not in users_db:
        users_db[user_id] = set()
    users_db[user_id].add(idx)
    return {"status": "success", "user_id": user_id, "liked_count": len(users_db[user_id])}

@app.get("/users/{user_id}/history")
async def get_user_history(user_id: str):
    """Returns the titles of all movies a user has liked."""
    liked_indices = users_db.get(user_id, set())
    liked_titles = [str(df.iloc[i]["title"]) for i in liked_indices]
    return {"user_id": user_id, "history": liked_titles}

@app.get("/users/{user_id}/recommend")
async def recommend_for_user(
    user_id: str,
    top_n: int = Query(10, ge=1, le=50)
):
    """Returns personalized recommendations based on the User Profile Vector."""
    recs = personalized_recommend_titles(user_id, top_n=top_n)
    if not recs:
        return {"user_id": user_id, "recommendations": [], "message": "No history found or no recommendations"}
    return {"user_id": user_id, "recommendations": [{"title": t, "score": s} for t, s in recs]}


# ---------- BUNDLE: Details + TF-IDF recs + Genre recs ----------
@app.get("/movie/search", response_model=SearchBundleResponse, response_model_exclude_none=True)
async def search_bundle(
    query: str = Query(..., min_length=1),
    tfidf_top_n: int = Query(12, ge=1, le=30),
    genre_limit: int = Query(12, ge=1, le=30),
):
    """
    This endpoint is for when you have a selected movie and want:
      - movie details
      - TF-IDF recommendations (local) + posters
      - Genre recommendations (TMDB) + posters

    NOTE:
    - It selects the BEST match from TMDB for the given query.
    - If you want MULTIPLE matches, use /tmdb/search
    """
    best = await tmdb_search_first(query)
    if not best:
        raise HTTPException(
            status_code=404, detail=f"No TMDB movie found for query: {query}"
        )

    tmdb_id = int(best["id"])
    details = await tmdb_movie_details(tmdb_id)

    # 1) TF-IDF recommendations (never crash endpoint)
    tfidf_items: List[TFIDFRecItem] = []

    recs: List[Tuple[str, float]] = []
    try:
        # try local dataset by TMDB title
        recs = enhanced_recommend_titles(details.title, top_n=tfidf_top_n)
    except Exception:
        # fallback to user query
        try:
            recs = enhanced_recommend_titles(query, top_n=tfidf_top_n)
        except Exception:
            recs = []

    async def _fetch_and_build(t: str, s: float) -> TFIDFRecItem:
        card = await attach_tmdb_card_by_title(t)
        return TFIDFRecItem(title=t, score=s, tmdb=card)

    # Fetch all cards concurrently
    tfidf_items = await asyncio.gather(*[_fetch_and_build(title, score) for title, score in recs])

    # 2) Genre recommendations (TMDB discover by first genre)
    genre_recs: List[TMDBMovieCard] = []
    if details.genres:
        genre_id = details.genres[0]["id"]
        discover = await tmdb_get(
            "/discover/movie",
            {
                "with_genres": genre_id,
                "language": "en-US",
                "sort_by": "popularity.desc",
                "page": 1,
            },
        )
        cards = await tmdb_cards_from_results(
            discover.get("results", []), limit=genre_limit
        )
        genre_recs = [c for c in cards if c.tmdb_id != details.tmdb_id]

    return SearchBundleResponse(
        query=query,
        movie_details=details,
        tfidf_recommendations=tfidf_items,
        genre_recommendations=genre_recs,
    )
