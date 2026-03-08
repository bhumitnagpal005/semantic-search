# 🔍 Semantic Search System
### Trademarkia AI/ML Engineer Task

A lightweight semantic search system built on the 20 Newsgroups dataset (~20,000 news posts across 20 categories). The system combines vector embeddings, fuzzy clustering, a from-scratch semantic cache, and a FastAPI service into a fully functional search pipeline.

---

## 📌 Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the Project](#running-the-project)
- [API Endpoints](#api-endpoints)
- [Design Decisions](#design-decisions)
- [Threshold Analysis](#threshold-analysis)
- [Cluster Analysis](#cluster-analysis)
- [Tech Stack](#tech-stack)

---

## 🧠 Overview

The system is built in 4 parts:

| Part | Component | Description |
|------|-----------|-------------|
| 1 | Embedding & Vector DB | Clean corpus, generate embeddings, store in ChromaDB |
| 2 | Fuzzy Clustering | Soft cluster assignments using Fuzzy C-Means + UMAP |
| 3 | Semantic Cache | From-scratch cache with cluster-partitioned lookup |
| 4 | FastAPI Service | REST API with query, stats, and cache management |

---

## 📁 Project Structure
```
semantic-search-system/
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI service — all 3 endpoints
│   ├── cache.py           # Semantic cache built from scratch
│   ├── search.py          # ChromaDB retrieval logic
│   ├── embedder.py        # Sentence transformer embeddings
│   ├── data_loader.py     # Dataset loading and cleaning
│   ├── clustering.py      # UMAP + Fuzzy C-Means clustering
│   ├── vector_store.py    # ChromaDB vector store setup
│   └── test_cache.py      # Cache testing script
├── embeddings/
│   └── cluster_viz.png    # 2D UMAP cluster visualization
├── data/                  # Place 20 Newsgroups dataset here
│   └── 20_newsgroups/
│       ├── alt.atheism/
│       ├── sci.space/
│       ├── talk.politics.guns/
│       └── ...            # 20 category folders total
├── requirements.txt
└── README.md
```

> **Note:** Large files (`embeddings/*.npy`, `chroma_db/`) are excluded from the repository.
> Run the setup steps below to regenerate them locally.

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.9 or higher
- 4GB+ RAM recommended
- Internet connection (for downloading embedding model on first run)

### 1. Clone the repository
```bash
git clone https://github.com/bhumitnagpal005/semantic-search-system.git
cd semantic-search-system
```

### 2. Create virtual environment
```bash
python -m venv venv
```

### 3. Activate virtual environment
```bash
# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Download the dataset
Download the 20 Newsgroups dataset from:
```
https://archive.ics.uci.edu/dataset/113/twenty+newsgroups
```
Extract and place it at:
```
data/20_newsgroups/
```
Each subfolder should be a category folder (e.g. `alt.atheism`, `sci.space` etc.)

---

## 🚀 Running the Project

Run each step in order. Each step saves its output so it never needs to be rerun.

### Step 1 — Clean the dataset
```bash
python app/data_loader.py
```
Cleans ~18,000 posts — removes quoted replies, emails, URLs, and posts under 50 words.
Outputs ~15,000 clean documents across 20 categories.

### Step 2 — Generate embeddings
```bash
python app/embedder.py
```
Generates 384-dim sentence embeddings using `all-MiniLM-L6-v2`.
Saves to `embeddings/embeddings.npy`.
> ⏱️ Takes 5–10 minutes on CPU. Only runs once — cached after first run.

### Step 3 — Build vector store
```bash
python app/vector_store.py
```
Stores all documents and embeddings in ChromaDB with category metadata.
Saves to `embeddings/chroma_db/`.

### Step 4 — Run fuzzy clustering
```bash
python app/clustering.py
```
Reduces embeddings to 50 dims with UMAP, then runs Fuzzy C-Means with k=15.
Saves soft labels, cluster centers, and a 2D visualization.
> ⏱️ Takes 10–20 minutes on CPU. Only runs once — cached after first run.

### Step 5 — Start the API service
```bash
uvicorn app.main:app --reload --port 8000
```
Service starts at:
```
http://127.0.0.1:8000
```

### Step 6 — Open interactive API docs
```
http://127.0.0.1:8000/docs
```

---

## 📡 API Endpoints

### POST `/query`
Embeds the query, checks semantic cache, returns results.
On a cache miss, queries ChromaDB and stores result for future use.

**Request:**
```json
{
  "query": "What is the NASA space shuttle program?"
}
```

**Response — Cache Hit:**
```json
{
  "query": "What is the NASA space shuttle program?",
  "cache_hit": true,
  "matched_query": "What is the NASA space shuttle program?",
  "similarity_score": 1.0,
  "result": "[1] Category: sci.space\n...",
  "dominant_cluster": 3
}
```

**Response — Cache Miss:**
```json
{
  "query": "Tell me about rocket launches",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": 0.61,
  "result": "[1] Category: sci.space\n...",
  "dominant_cluster": 3
}
```

---

### GET `/cache/stats`
Returns current cache performance metrics.

**Response:**
```json
{
  "total_entries": 42,
  "hit_count": 17,
  "miss_count": 25,
  "hit_rate": 0.405,
  "threshold": 0.75,
  "clusters_in_cache": [3, 7, 10, 14]
}
```

---

### DELETE `/cache`
Flushes the entire cache and resets all stats.

**Response:**
```json
{
  "message": "Cache cleared successfully",
  "status": "ok"
}
```

---

## 🎯 Design Decisions

### Data Cleaning
- Removed posts shorter than **50 words** — too noisy to embed meaningfully
- Stripped **quoted reply lines** starting with `>` — redundant, add noise
- Removed **email addresses and URLs** — not semantically useful
- Removed **non-ASCII characters** — ensures clean tokenization
- Result: ~15,000 clean documents from ~18,000 raw posts

### Embedding Model — `all-MiniLM-L6-v2`
- **384-dimensional vectors** — compact and fast
- **Strong semantic quality** for short to medium length text
- **Runs efficiently on CPU** — no GPU required
- Embeddings **L2-normalized** for cosine similarity

### Vector Database — ChromaDB
- **Persistent storage** — embeddings never recomputed after first run
- **Cosine distance metric** for semantic similarity
- **Metadata stored** per document (category, label index)
- **Batch inserts** of 500 documents to avoid memory issues

### Fuzzy Clustering — Fuzzy C-Means
- Hard clustering rejected — a document about gun legislation belongs
  to both politics **and** firearms to varying degrees
- Each document gets a **probability distribution** over all 15 clusters
- **k=15** chosen because the 20 labeled categories have significant
  semantic overlap (e.g. religion/atheism, politics/guns, hardware/software)
- **UMAP** reduces 384-dim to 50-dim before clustering for stability
- **Boundary documents** (max probability < 0.4) reveal genuine topic overlap

### Semantic Cache — Built from Scratch
- **No Redis, Memcached, or caching libraries** — implemented entirely from scratch
- Cache **partitioned by cluster ID** — lookup is O(cluster size) not O(total cache)
- **Cosine similarity** used for query matching (dot product on normalized embeddings)
- New queries only compared against cached entries **in the same cluster**
- As cache grows, lookup stays efficient due to cluster partitioning

---

## 📊 Threshold Analysis

The similarity threshold is the single most important tunable parameter in the cache.

| Threshold | Behaviour | Use Case |
|-----------|-----------|----------|
| 0.70 | Aggressive — catches paraphrases, risks false hits | High traffic, speed priority |
| 0.75 | Balanced — good precision and recall tradeoff | **Default — used in this system** |
| 0.85 | Conservative — only clearly similar queries match | Precision critical systems |
| 0.95 | Strict — near exact matches only | Near-exact duplicate detection |

**Key insight:** The interesting question is not which threshold performs
best — it is what each value **reveals about the system**. A low threshold
shows how semantically rich the embedding space is. A high threshold
shows how precise the model needs to be to avoid false cache hits.

---

## 🗺️ Cluster Analysis

The 2D UMAP visualization below shows the fuzzy cluster assignments across the corpus:

![Cluster Visualization](embeddings/cluster_viz.png)

**Key observations:**
- Most clusters are **well separated** — semantically distinct topics
- Some clusters **overlap** — e.g. religion/atheism, politics/guns
- **Scattered boundary points** between clusters represent genuinely uncertain documents
- The fuzzy assignments capture this uncertainty better than hard labels

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` |
| Vector Database | `ChromaDB` |
| Dimensionality Reduction | `UMAP` |
| Fuzzy Clustering | `scikit-fuzzy` — Fuzzy C-Means |
| API Framework | `FastAPI` |
| Server | `Uvicorn` |
| Dataset | 20 Newsgroups (~20,000 posts, 20 categories) |

---

## 👤 Author
**Bhumi Nagpal**
GitHub: https://github.com/bhumitnagpal005