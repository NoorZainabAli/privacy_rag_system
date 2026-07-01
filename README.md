"""
query_processing/recommender.py
---------------------------------
Query recommendation module using embedding-based similarity.

Maintains a history of past queries (with their embeddings) and 
recommends similar queries when a new query is submitted.

The approach:
1. Load pre-seeded query history from data/documents.py
2. Embed all seed queries at startup
3. For each new query, compute cosine similarity against all historical embeddings
4. Return the top-3 most similar queries (excluding exact matches)
5. Save new queries to history for future recommendations
"""

import json
import os
import numpy as np
from typing import List, Tuple

from data.documents import SEED_QUERIES


class QueryRecommender:
    """
    Recommends similar queries based on embedding cosine similarity.
    
    This is a simple but effective collaborative-filtering-style system:
    users who asked similar questions found certain other queries useful.
    """

    def __init__(self, embedder, history_path: str = "data/query_history.json"):
        """
        Initialize the recommender with an embedder and history file.
        
        Args:
            embedder: An Embedder instance (from retrieval/embedder.py) for encoding queries.
            history_path: Path to persist the query history JSON file.
        """
        self.embedder = embedder
        self.history_path = history_path

        # In-memory storage: list of {"query": str, "embedding": List[float]}
        self.history: List[dict] = []

        # Load or initialize query history
        self._initialize_history()

    def _initialize_history(self):
        """
        Load existing history from disk, or seed from SEED_QUERIES if new.
        
        On first run, we pre-populate with diverse seed queries so
        recommendations work immediately without waiting for user history.
        """
        if os.path.exists(self.history_path):
            # Load existing history from disk
            with open(self.history_path, "r") as f:
                self.history = json.load(f)
        else:
            # First run: encode all seed queries and save to disk
            self._seed_history()

    def _seed_history(self):
        """
        Embed all seed queries and save to the history file.
        This runs once on first launch and provides immediate recommendations.
        """
        embeddings = self.embedder.encode(SEED_QUERIES)

        self.history = [
            {
                "query": query,
                "embedding": embedding.tolist(),  # numpy array → JSON-serializable list
            }
            for query, embedding in zip(SEED_QUERIES, embeddings)
        ]

        self._save_history()

    def _save_history(self):
        """Persist the current history to disk."""
        os.makedirs(os.path.dirname(self.history_path), exist_ok=True)
        with open(self.history_path, "w") as f:
            json.dump(self.history, f, indent=2)

    def recommend(self, query: str, top_k: int = 3) -> List[str]:
        """
        Recommend the top-k most similar past queries to the current query.
        
        Algorithm:
        1. Encode the current query
        2. Compute cosine similarity with all historical query embeddings
        3. Filter out the current query (exact match) and near-duplicates
        4. Return top-k by similarity score
        
        Args:
            query: The current user query (spell-corrected).
            top_k: Number of recommendations to return.
            
        Returns:
            List of recommended query strings, ordered by similarity (highest first).
        """
        if not self.history:
            return []

        # Encode the current query
        query_embedding = self.embedder.encode([query])[0]  # shape: (dim,)

        # Stack all historical embeddings into a matrix for batch computation
        # shape: (num_history, dim)
        history_embeddings = np.array([item["embedding"] for item in self.history])
        history_queries = [item["query"] for item in self.history]

        # Compute cosine similarity using matrix multiplication
        # Normalize embeddings to unit vectors first
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        history_norms = history_embeddings / (
            np.linalg.norm(history_embeddings, axis=1, keepdims=True) + 1e-10
        )

        # Dot product of unit vectors = cosine similarity
        similarities = history_norms @ query_norm  # shape: (num_history,)

        # Sort by similarity descending
        sorted_indices = np.argsort(similarities)[::-1]

        # Collect top-k results, skipping near-duplicates of the current query
        recommendations = []
        current_query_lower = query.lower().strip()

        for idx in sorted_indices:
            candidate = history_queries[idx]
            similarity = similarities[idx]

            # Skip if this is essentially the same query (similarity > 0.95)
            if similarity > 0.95:
                continue
            # Skip if very low similarity (not relevant)
            if similarity < 0.3:
                continue

            recommendations.append((candidate, float(similarity)))

            if len(recommendations) >= top_k:
                break

        return [rec[0] for rec in recommendations]

    def add_query(self, query: str):
        """
        Add a new query to the history for future recommendations.
        
        Avoids adding duplicate queries (same text already in history).
        
        Args:
            query: The query to add to history.
        """
        # Check for duplicate
        existing_queries = [item["query"].lower() for item in self.history]
        if query.lower() in existing_queries:
            return

        # Encode and add
        embedding = self.embedder.encode([query])[0]
        self.history.append({
            "query": query,
            "embedding": embedding.tolist(),
        })

        # Keep history bounded to avoid unbounded growth
        MAX_HISTORY = 500
        if len(self.history) > MAX_HISTORY:
            # Keep most recent entries
            self.history = self.history[-MAX_HISTORY:]

        self._save_history()
