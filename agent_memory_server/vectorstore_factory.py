"""VectorStore factory for creating backend instances.

This module provides a minimal, flexible factory approach where users can specify
their own vectorstore initialization function using Python dotted notation.

The factory function should have signature:
    (embeddings: Embeddings) -> Union[VectorStore, VectorStoreAdapter]

Examples:
    VECTORSTORE_FACTORY="my_module.create_chroma_vectorstore"
    VECTORSTORE_FACTORY="my_package.adapters.CustomAdapter.create"
    VECTORSTORE_FACTORY="agent_memory_server.vectorstore_factory.create_redis_vectorstore"

Benefits:
- No database-specific code in this codebase
- Users have complete flexibility to configure any vectorstore
- Dynamic imports avoid loading unnecessary dependencies
- Supports both VectorStore and VectorStoreAdapter return types
"""

import importlib
import logging

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_redis.config import RedisConfig

from agent_memory_server.config import settings
from agent_memory_server.llm import LLMClient
from agent_memory_server.vectorstore_adapter import (
    LangChainVectorStoreAdapter,
    MemoryRedisVectorStore,
    RedisVectorStoreAdapter,
    VectorStoreAdapter,
)


logger = logging.getLogger(__name__)


def create_embeddings() -> Embeddings:
    """Create an embeddings instance based on configuration.

    Delegates to LLMClient.create_embeddings() which centralizes all
    embedding provider configuration.

    Returns:
        A LangChain Embeddings instance
    """
    return LLMClient.create_embeddings()


def _import_and_call_factory(
    factory_path: str, embeddings: Embeddings
) -> VectorStore | VectorStoreAdapter:
    """Import and call a user-specified factory function.

    Args:
        factory_path: Python dotted path to factory function
        embeddings: Embeddings instance to pass to factory

    Returns:
        VectorStore or VectorStoreAdapter instance

    Raises:
        ImportError: If the module or function cannot be imported
        Exception: If the factory function fails
    """
    try:
        # Split the path into module and function parts
        if "." not in factory_path:
            raise ValueError(
                f"Invalid factory path: {factory_path}. Must be in format 'module.function'"
            )

        module_path, function_name = factory_path.rsplit(".", 1)

        # Import the module
        module = importlib.import_module(module_path)

        # Get the function
        factory_function = getattr(module, function_name)

        # Call the function with embeddings
        result = factory_function(embeddings)

        # Validate return type
        if not isinstance(result, VectorStore | VectorStoreAdapter):
            raise TypeError(
                f"Factory function {factory_path} must return VectorStore or VectorStoreAdapter, "
                f"got {type(result)}"
            )

        return result

    except ImportError as e:
        logger.error(f"Failed to import factory function {factory_path}: {e}")
        raise
    except AttributeError as e:
        logger.error(f"Function {function_name} not found in module {module_path}: {e}")
        raise
    except Exception as e:
        logger.error(f"Error calling factory function {factory_path}: {e}")
        raise


def _get_embedding_dimensions() -> int:
    """Get the embedding dimensions from the configured embedding model.

    Returns the dimensions from the model config if available, otherwise
    falls back to the REDISVL_VECTOR_DIMENSIONS setting.
    """
    embedding_config = settings.embedding_model_config
    if embedding_config and embedding_config.embedding_dimensions:
        logger.info(
            f"Using embedding dimensions {embedding_config.embedding_dimensions} "
            f"from model config for {settings.embedding_model}"
        )
        return embedding_config.embedding_dimensions

    # Fall back to explicit setting
    logger.info(
        f"Using embedding dimensions {settings.redisvl_vector_dimensions} "
        f"from REDISVL_VECTOR_DIMENSIONS setting"
    )
    return int(settings.redisvl_vector_dimensions)


def create_redis_vectorstore(embeddings: Embeddings) -> VectorStore:
    """Create a Redis VectorStore instance using LangChain Redis.

    This is the default factory function for Redis backends.

    Args:
        embeddings: Embeddings instance to use

    Returns:
        A Redis VectorStore instance
    """
    try:
        # Define metadata schema to match our existing schema
        metadata_schema = [
            {"name": "session_id", "type": "tag"},
            {"name": "user_id", "type": "tag"},
            {"name": "namespace", "type": "tag"},
            {"name": "memory_type", "type": "tag"},
            {"name": "topics", "type": "tag"},
            {"name": "entities", "type": "tag"},
            {"name": "memory_hash", "type": "tag"},
            {"name": "discrete_memory_extracted", "type": "tag"},
            {"name": "pinned", "type": "tag"},
            {"name": "access_count", "type": "numeric"},
            {"name": "created_at", "type": "numeric"},
            {"name": "last_accessed", "type": "numeric"},
            {"name": "updated_at", "type": "numeric"},
            {"name": "persisted_at", "type": "numeric"},
            {"name": "event_date", "type": "numeric"},
            {"name": "extracted_from", "type": "tag"},
            {"name": "id_", "type": "tag"},
        ]

        # Get embedding dimensions from model config (auto-detected) or fallback to setting
        embedding_dimensions = _get_embedding_dimensions()

        # Always use MemoryRedisVectorStore for consistency and to fix relevance score issues
        return MemoryRedisVectorStore(
            embeddings=embeddings,
            config=RedisConfig(
                redis_url=settings.redis_url,
                key_prefix=settings.redisvl_index_prefix,
                indexing_algorithm=settings.redisvl_indexing_algorithm,
                index_name=settings.redisvl_index_name,
                metadata_schema=metadata_schema,
                distance_metric=settings.redisvl_distance_metric,
                embedding_dimensions=embedding_dimensions,
            ),
        )
    except ImportError:
        logger.error(
            "langchain-redis not installed. Install with: pip install langchain-redis"
        )
        raise
    except Exception as e:
        logger.error(f"Error creating Redis VectorStore: {e}")
        raise


def create_lancedb_vectorstore(embeddings: Embeddings | None = None) -> VectorStoreAdapter:
    """Create a LanceDB VectorStore adapter.

    This factory function creates a LanceDB adapter for local file-based
    vector storage. LanceDB doesn't use LangChain embeddings - it uses
    sentence-transformers directly.

    Args:
        embeddings: Ignored - LanceDB uses its own embedding model

    Returns:
        A LanceDBVectorStoreAdapter instance
    """
    from agent_memory_server.lancedb_adapter import LanceDBVectorStoreAdapter

    return LanceDBVectorStoreAdapter(
        db_path=settings.lancedb_path,
        embedding_model=settings.lancedb_embedding_model,
    )


def create_markdown_memory_store(embeddings: Embeddings | None = None) -> VectorStoreAdapter:
    """Create a MemoryStore with markdown storage backend.

    This factory function creates a MemoryStore that:
    1. Stores memories as markdown files with YAML frontmatter
    2. Uses LanceDB for semantic vector search
    3. Keeps storage and index automatically in sync

    Args:
        embeddings: Ignored - LanceDB uses its own embedding model

    Returns:
        A MemoryStore instance (which inherits from MemoryVectorStoreBase)
    """
    from agent_memory_server.lancedb_adapter import LanceDBVectorStoreAdapter
    from agent_memory_server.memory_store import MemoryStore
    from agent_memory_server.storage_backend import MarkdownStorageBackend

    # Create storage backend
    storage = MarkdownStorageBackend(
        base_path=settings.markdown_storage_path,
        memories_dir=settings.markdown_memories_dir,
    )

    # Create LanceDB adapter
    lancedb = LanceDBVectorStoreAdapter(
        db_path=settings.lancedb_path,
        embedding_model=settings.lancedb_embedding_model,
    )

    return MemoryStore(storage, lancedb)


def create_vectorstore_adapter() -> VectorStoreAdapter:
    """Create a VectorStore adapter using the configured factory function.

    When storage_backend="markdown", creates a MemoryStore with markdown
    file storage and LanceDB indexing. Otherwise uses the vectorstore_factory
    setting to create the appropriate backend.

    Returns:
        A VectorStoreAdapter instance configured for the selected backend
    """
    # Check if markdown storage backend is configured
    if settings.storage_backend == "markdown":
        logger.info("Creating MemoryStore with markdown storage backend")
        return create_markdown_memory_store()

    # Use the configured factory function for other backends
    embeddings = create_embeddings()
    factory_path = settings.vectorstore_factory

    logger.info(f"Creating VectorStore using factory: {factory_path}")

    # Call user-specified factory function
    result = _import_and_call_factory(factory_path, embeddings)

    # If the result is already a VectorStoreAdapter, use it directly
    if isinstance(result, VectorStoreAdapter):
        logger.info("Factory returned VectorStoreAdapter directly")
        return result

    # If the result is a VectorStore, wrap it in appropriate adapter
    if isinstance(result, VectorStore):
        logger.info("Factory returned VectorStore, wrapping in adapter")

        # Special handling for Redis - use Redis-specific adapter
        if factory_path.endswith("create_redis_vectorstore"):
            # Use the actual Redis VectorStore returned by the factory
            adapter = RedisVectorStoreAdapter(result, embeddings)
        else:
            # For all other backends, use generic LangChain adapter
            adapter = LangChainVectorStoreAdapter(result, embeddings)

        logger.info("VectorStore adapter created successfully")
        return adapter

    # Should never reach here due to type validation in _import_and_call_factory
    raise TypeError(f"Unexpected return type from factory: {type(result)}")


# Global adapter instance
_adapter: VectorStoreAdapter | None = None


async def get_vectorstore_adapter() -> VectorStoreAdapter:
    """Get the global VectorStore adapter instance.

    Returns:
        The global VectorStoreAdapter instance
    """
    global _adapter

    if _adapter is None:
        _adapter = create_vectorstore_adapter()

    return _adapter
