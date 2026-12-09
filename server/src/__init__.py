"""Code Compass backend package."""

__version__ = "1.0.0"

__all__ = [
    "CodeParser",
    "CodebaseRAGSystem",
    "EmbeddingGenerator",
    "QdrantVectorStore",
    "HybridSearchEngine",
    "RepoFetcher",
]


def __getattr__(name):
    module_names = {
        "CodeParser": "code_parser",
        "CodebaseRAGSystem": "rag_system",
        "EmbeddingGenerator": "embeddings",
        "HybridSearchEngine": "hybrid_search",
        "QdrantVectorStore": "vector_store",
        "RepoFetcher": "repo_fetcher",
    }
    module_name = module_names.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    value = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value
