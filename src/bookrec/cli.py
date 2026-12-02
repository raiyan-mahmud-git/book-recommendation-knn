"""CLI for fuzzy book search and model-selectable recommendations."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

from bookrec.data import DEFAULT_DATA_DIR, load_books, load_ratings, prepare_ratings
from bookrec.matrix import (
    BookUserMatrix,
    build_book_user_matrix,
    load_matrix_bundle,
    save_matrix_bundle,
)
from bookrec.model import (
    AdjustedCosineRecommender,
    BaseRecommender,
    BookNotFoundError,
    HybridRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
    SVDKNNRecommender,
)
from bookrec.search import resolve_title, search_titles

DEFAULT_CACHE_DIR = DEFAULT_DATA_DIR / "cache" / "weighted_merged"


def _load_or_build_bundle(
    data_dir: Path = DEFAULT_DATA_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> BookUserMatrix:
    if (cache_dir / "matrix.npz").exists() and (cache_dir / "metadata.json").exists():
        return load_matrix_bundle(cache_dir)

    df_books = load_books(data_dir)
    df_ratings = load_ratings(data_dir)
    df_merged = prepare_ratings(
        df_books,
        df_ratings,
        rating_mode="weighted_implicit",
        implicit_weight=2.0,
        merge_editions=True,
    )
    bundle = build_book_user_matrix(df_merged)
    save_matrix_bundle(bundle, cache_dir)
    return bundle


def _build_model(name: str, collab_weight: float = 0.75) -> BaseRecommender:
    registry: dict[str, BaseRecommender] = {
        "popularity": PopularityRecommender(),
        "knn": ItemKNNRecommender(),
        "adjusted": AdjustedCosineRecommender(),
        "svd": SVDKNNRecommender(n_components=50, random_state=42),
        "hybrid": HybridRecommender(collab_weight=collab_weight),
    }
    return registry[name]


def _cmd_recommend(args: argparse.Namespace, console: Console) -> None:
    bundle = _load_or_build_bundle()
    try:
        resolved_titles = [resolve_title(q, bundle.titles) for q in args.books]
    except BookNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(1) from exc

    model = _build_model(args.model, collab_weight=args.collab_weight)
    model.fit(bundle)

    recs = model.similar_to_profile(resolved_titles, k=args.k)

    authors_list = bundle.authors or [""] * len(bundle.titles)
    query_label = " + ".join(f'"{t}"' for t in resolved_titles)
    table = Table(title=f"Recommendations ({model.name}) for {query_label}")
    table.add_column("#", justify="right", style="cyan", no_wrap=True)
    table.add_column("Title", style="bold")
    table.add_column("Author", style="green")
    table.add_column("Similarity", justify="right", style="magenta")

    for rank, (title, sim) in enumerate(recs, start=1):
        idx = bundle.title_to_idx[title]
        author = authors_list[idx]
        table.add_row(str(rank), title, author, f"{sim:.4f}")

    console.print(table)


def _cmd_search(args: argparse.Namespace, console: Console) -> None:
    bundle = _load_or_build_bundle()
    matches = search_titles(args.query, bundle.titles, limit=args.k)
    authors_list = bundle.authors or [""] * len(bundle.titles)

    table = Table(title=f'Title Search: "{args.query}"')
    table.add_column("#", justify="right", style="cyan", no_wrap=True)
    table.add_column("Title", style="bold")
    table.add_column("Author", style="green")
    table.add_column("Match", justify="right", style="magenta")

    for rank, (title, score) in enumerate(matches, start=1):
        idx = bundle.title_to_idx[title]
        table.add_row(str(rank), title, authors_list[idx], f"{score:.2f}")

    console.print(table)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bookrec",
        description="Book Recommendation Engine CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    rec_parser = subparsers.add_parser(
        "recommend",
        help="Recommend books from one or more liked titles",
    )
    rec_parser.add_argument("books", nargs="+", help="One or more book titles (fuzzy-matched)")
    rec_parser.add_argument(
        "-k", type=int, default=5, help="Number of recommendations (default: 5)"
    )
    rec_parser.add_argument(
        "--model",
        choices=["popularity", "knn", "adjusted", "svd", "hybrid"],
        default="hybrid",
        help="Recommender model to use (default: hybrid)",
    )
    rec_parser.add_argument(
        "--collab-weight",
        type=float,
        default=0.75,
        help="Collaborative weight for hybrid model (default: 0.75)",
    )

    search_parser = subparsers.add_parser("search", help="Fuzzy-search catalog titles")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument("-k", type=int, default=5, help="Number of results (default: 5)")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    console = Console()

    if args.command == "recommend":
        _cmd_recommend(args, console)
    elif args.command == "search":
        _cmd_search(args, console)


if __name__ == "__main__":
    main()
