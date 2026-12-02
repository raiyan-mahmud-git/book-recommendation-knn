"""Unified recommender interface and model implementations."""

from __future__ import annotations

import difflib
from abc import ABC, abstractmethod

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from bookrec.matrix import BookUserMatrix, center_by_user


class BookNotFoundError(LookupError):
    """Raised when a queried book title is not present in the catalog."""

    def __init__(self, book: str, suggestions: list[str] | None = None) -> None:
        self.book = book
        self.suggestions = suggestions or []
        msg = f"Book '{book}' not found in dataset."
        if self.suggestions:
            msg += f" Did you mean: {', '.join(repr(s) for s in self.suggestions)}?"
        super().__init__(msg)


class BaseRecommender(ABC):
    """Common interface for all Stage 3+ book recommenders."""

    name: str = "base"

    def __init__(
        self,
        titles: list[str] | None = None,
        authors: list[str] | None = None,
    ) -> None:
        self.titles: list[str] = titles or []
        self.authors: list[str] = authors or []
        self.title_to_idx: dict[str, int] = {t: i for i, t in enumerate(self.titles)}
        self.matrix_: csr_matrix | None = None

    def _unpack_matrix(self, data: csr_matrix | BookUserMatrix) -> csr_matrix:
        if isinstance(data, BookUserMatrix):
            self.titles = data.titles
            self.title_to_idx = data.title_to_idx
            self.authors = data.authors or [""] * len(data.titles)
            return data.matrix
        if not self.titles:
            self.titles = [str(i) for i in range(data.shape[0])]
            self.title_to_idx = {t: i for i, t in enumerate(self.titles)}
        if not self.authors:
            self.authors = [""] * data.shape[0]
        return data

    def _resolve_index(self, book: str | int) -> int:
        if isinstance(book, (int, np.integer)):
            idx = int(book)
            if self.matrix_ is None or not (0 <= idx < self.matrix_.shape[0]):
                raise IndexError(f"Book index {idx} out of range.")
            return idx
        if book not in self.title_to_idx:
            suggestions = difflib.get_close_matches(book, self.titles, n=3, cutoff=0.5)
            raise BookNotFoundError(book, suggestions=suggestions)
        return self.title_to_idx[book]

    @abstractmethod
    def fit(self, matrix: csr_matrix | BookUserMatrix) -> BaseRecommender:
        """Fit the recommender on a book-by-user sparse matrix."""

    @abstractmethod
    def similar_items(self, book: str | int, k: int = 5) -> list[tuple[str, float]]:
        """Return top-``k`` recommendations as ``[(title, similarity_score), ...]``."""

    def similar_to_profile(
        self,
        books: list[str | int],
        k: int = 5,
    ) -> list[tuple[str, float]]:
        """Recommend top-``k`` books by averaging vectors of multiple liked books."""
        if not books:
            raise ValueError("At least one book must be provided.")
        if len(books) == 1:
            return self.similar_items(books[0], k=k)
        raise NotImplementedError(f"{self.name} does not implement multi-book profile queries.")


class PopularityRecommender(BaseRecommender):
    """Non-personalized baseline ranking books by rating count."""

    name = "popularity"

    def fit(self, matrix: csr_matrix | BookUserMatrix) -> PopularityRecommender:
        mat = self._unpack_matrix(matrix)
        self.matrix_ = mat
        counts = np.diff(mat.indptr).astype(np.float32)
        max_count = float(counts.max()) if counts.size > 0 and counts.max() > 0 else 1.0
        self.scores_ = counts / max_count
        self.ranked_indices_ = np.argsort(-self.scores_, kind="mergesort")
        return self

    def similar_items(self, book: str | int, k: int = 5) -> list[tuple[str, float]]:
        query_idx = self._resolve_index(book)
        results: list[tuple[str, float]] = []
        for idx in self.ranked_indices_:
            i = int(idx)
            if i == query_idx:
                continue
            results.append((self.titles[i], float(self.scores_[i])))
            if len(results) == k:
                break
        return results

    def similar_to_profile(
        self,
        books: list[str | int],
        k: int = 5,
    ) -> list[tuple[str, float]]:
        if not books:
            raise ValueError("At least one book must be provided.")
        exclude = {self._resolve_index(b) for b in books}
        results: list[tuple[str, float]] = []
        for idx in self.ranked_indices_:
            i = int(idx)
            if i in exclude:
                continue
            results.append((self.titles[i], float(self.scores_[i])))
            if len(results) == k:
                break
        return results


class ItemKNNRecommender(BaseRecommender):
    """Item-item collaborative filtering using brute-force cosine KNN."""

    name = "knn_cosine"

    def fit(self, matrix: csr_matrix | BookUserMatrix) -> ItemKNNRecommender:
        mat = self._unpack_matrix(matrix)
        self.matrix_ = mat
        self.nn_ = NearestNeighbors(metric="cosine", algorithm="brute")
        self.nn_.fit(mat)
        return self

    def similar_items(self, book: str | int, k: int = 5) -> list[tuple[str, float]]:
        query_idx = self._resolve_index(book)
        assert self.matrix_ is not None
        n_query = min(k + 1, self.matrix_.shape[0])
        distances, indices = self.nn_.kneighbors(self.matrix_[query_idx], n_neighbors=n_query)

        results: list[tuple[str, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            i = int(idx)
            if i == query_idx:
                continue
            results.append((self.titles[i], float(1.0 - dist)))
            if len(results) == k:
                break
        return results

    def similar_to_profile(
        self,
        books: list[str | int],
        k: int = 5,
    ) -> list[tuple[str, float]]:
        if not books:
            raise ValueError("At least one book must be provided.")
        if len(books) == 1:
            return self.similar_items(books[0], k=k)
        assert self.matrix_ is not None
        indices_list = [self._resolve_index(b) for b in books]
        exclude = set(indices_list)
        sub_norm = normalize(self.matrix_[indices_list], norm="l2", axis=1)
        profile_vec = csr_matrix(sub_norm.mean(axis=0))

        n_query = min(k + len(exclude), self.matrix_.shape[0])
        distances, indices = self.nn_.kneighbors(profile_vec, n_neighbors=n_query)

        results: list[tuple[str, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            i = int(idx)
            if i in exclude:
                continue
            results.append((self.titles[i], float(1.0 - dist)))
            if len(results) == k:
                break
        return results


class AdjustedCosineRecommender(ItemKNNRecommender):
    """Item-item KNN after mean-centering each user's ratings."""

    name = "adjusted_cosine"

    def fit(self, matrix: csr_matrix | BookUserMatrix) -> AdjustedCosineRecommender:
        mat = self._unpack_matrix(matrix)
        centered = center_by_user(mat)
        self.matrix_ = centered
        self.nn_ = NearestNeighbors(metric="cosine", algorithm="brute")
        self.nn_.fit(centered)
        return self


class SVDKNNRecommender(BaseRecommender):
    """Low-rank TruncatedSVD item embeddings paired with cosine KNN."""

    name = "svd_knn"

    def __init__(
        self,
        n_components: int = 50,
        random_state: int = 42,
        titles: list[str] | None = None,
        authors: list[str] | None = None,
    ) -> None:
        super().__init__(titles=titles, authors=authors)
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, matrix: csr_matrix | BookUserMatrix) -> SVDKNNRecommender:
        mat = self._unpack_matrix(matrix)
        self.matrix_ = mat
        n_comp = min(self.n_components, max(1, min(mat.shape) - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        raw_embeddings = svd.fit_transform(mat).astype(np.float32)
        self.embeddings_ = normalize(raw_embeddings, norm="l2", axis=1)
        self.nn_ = NearestNeighbors(metric="cosine", algorithm="brute")
        self.nn_.fit(self.embeddings_)
        return self

    def similar_items(self, book: str | int, k: int = 5) -> list[tuple[str, float]]:
        query_idx = self._resolve_index(book)
        n_query = min(k + 1, self.embeddings_.shape[0])
        distances, indices = self.nn_.kneighbors(
            self.embeddings_[query_idx : query_idx + 1], n_neighbors=n_query
        )

        results: list[tuple[str, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            i = int(idx)
            if i == query_idx:
                continue
            results.append((self.titles[i], float(1.0 - dist)))
            if len(results) == k:
                break
        return results

    def similar_to_profile(
        self,
        books: list[str | int],
        k: int = 5,
    ) -> list[tuple[str, float]]:
        if not books:
            raise ValueError("At least one book must be provided.")
        if len(books) == 1:
            return self.similar_items(books[0], k=k)
        indices_list = [self._resolve_index(b) for b in books]
        exclude = set(indices_list)
        profile_vec = self.embeddings_[indices_list].mean(axis=0, keepdims=True)
        profile_vec = normalize(profile_vec, norm="l2", axis=1)

        n_query = min(k + len(exclude), self.embeddings_.shape[0])
        distances, indices = self.nn_.kneighbors(profile_vec, n_neighbors=n_query)

        results: list[tuple[str, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            i = int(idx)
            if i in exclude:
                continue
            results.append((self.titles[i], float(1.0 - dist)))
            if len(results) == k:
                break
        return results


class HybridRecommender(BaseRecommender):
    """Blend collaborative cosine similarity with title TF-IDF + same-author signal."""

    name = "hybrid"

    def __init__(
        self,
        collab_weight: float = 0.75,
        titles: list[str] | None = None,
        authors: list[str] | None = None,
    ) -> None:
        super().__init__(titles=titles, authors=authors)
        self.collab_weight = collab_weight

    def fit(self, matrix: csr_matrix | BookUserMatrix) -> HybridRecommender:
        mat = self._unpack_matrix(matrix)
        self.matrix_ = mat
        self.collab_norm_ = normalize(mat, norm="l2", axis=1)

        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.title_tfidf_ = vectorizer.fit_transform(self.titles)
        self.norm_authors_ = np.array(
            [a.strip().casefold() for a in self.authors], dtype=object
        )
        return self

    def similar_items(
        self,
        book: str | int,
        k: int = 5,
        collab_weight: float | None = None,
    ) -> list[tuple[str, float]]:
        query_idx = self._resolve_index(book)
        w = self.collab_weight if collab_weight is None else collab_weight

        collab_sims = (self.collab_norm_[query_idx] @ self.collab_norm_.T).toarray().ravel()
        title_sims = cosine_similarity(
            self.title_tfidf_[query_idx], self.title_tfidf_
        ).ravel()

        q_author = self.norm_authors_[query_idx]
        if q_author:
            author_sims = (self.norm_authors_ == q_author).astype(np.float32)
        else:
            author_sims = np.zeros(len(self.titles), dtype=np.float32)

        content_sims = 0.5 * title_sims + 0.5 * author_sims
        blended = w * collab_sims + (1.0 - w) * content_sims
        blended[query_idx] = -np.inf

        top_indices = np.argpartition(-blended, kth=min(k, len(blended) - 1))[:k]
        top_indices = top_indices[np.argsort(-blended[top_indices], kind="mergesort")]

        return [(self.titles[int(i)], float(blended[int(i)])) for i in top_indices]

    def similar_to_profile(
        self,
        books: list[str | int],
        k: int = 5,
        collab_weight: float | None = None,
    ) -> list[tuple[str, float]]:
        if not books:
            raise ValueError("At least one book must be provided.")
        if len(books) == 1:
            return self.similar_items(books[0], k=k, collab_weight=collab_weight)

        indices_list = [self._resolve_index(b) for b in books]
        exclude = set(indices_list)
        w = self.collab_weight if collab_weight is None else collab_weight

        collab_profile = normalize(
            csr_matrix(self.collab_norm_[indices_list].mean(axis=0)), norm="l2", axis=1
        )
        collab_sims = (collab_profile @ self.collab_norm_.T).toarray().ravel()

        title_profile = csr_matrix(self.title_tfidf_[indices_list].mean(axis=0))
        title_sims = cosine_similarity(title_profile, self.title_tfidf_).ravel()

        liked_authors = {self.norm_authors_[i] for i in indices_list if self.norm_authors_[i]}
        if liked_authors:
            author_sims = np.isin(self.norm_authors_, list(liked_authors)).astype(np.float32)
        else:
            author_sims = np.zeros(len(self.titles), dtype=np.float32)

        content_sims = 0.5 * title_sims + 0.5 * author_sims
        blended = w * collab_sims + (1.0 - w) * content_sims
        for idx in exclude:
            blended[idx] = -np.inf

        top_indices = np.argpartition(-blended, kth=min(k, len(blended) - 1))[:k]
        top_indices = top_indices[np.argsort(-blended[top_indices], kind="mergesort")]

        return [(self.titles[int(i)], float(blended[int(i)])) for i in top_indices]


def fit_knn(
    matrix: csr_matrix,
    metric: str = "cosine",
    algorithm: str = "brute",
) -> NearestNeighbors:
    """Fit a scikit-learn NearestNeighbors model on a sparse book-user matrix."""
    model = NearestNeighbors(metric=metric, algorithm=algorithm)
    model.fit(matrix)
    return model
