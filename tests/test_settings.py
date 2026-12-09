from app.config.settings import Settings


def test_an_empty_qdrant_api_key_means_no_token() -> None:
    settings = Settings(qdrant_api_key="")

    assert settings.qdrant_api_key is None


def test_a_blank_qdrant_api_key_means_no_token() -> None:
    settings = Settings(qdrant_api_key="   ")

    assert settings.qdrant_api_key is None


def test_a_qdrant_api_key_stays_secret() -> None:
    settings = Settings(qdrant_api_key="s3cr3t-token")

    assert settings.qdrant_api_key is not None
    assert settings.qdrant_api_key.get_secret_value() == "s3cr3t-token"
    assert "s3cr3t-token" not in repr(settings)


def test_the_qdrant_backend_is_opt_in() -> None:
    assert Settings().vector_store_backend == "pgvector"


def test_a_pgvector_dimension_other_than_the_column_width_is_refused() -> None:
    import asyncio

    import pytest

    from app.exceptions import AIModelDimensionMismatchError
    from app.infrastructure.vector_db import factory

    settings = Settings(embeddings_dimension=768)

    with pytest.raises(AIModelDimensionMismatchError):
        asyncio.run(
            factory.build_vector_store(
                engine=None,  # type: ignore[arg-type]
                embeddings=None,  # type: ignore[arg-type]
                settings=settings,
            )
        )


def test_the_matching_pgvector_dimension_is_accepted(monkeypatch) -> None:
    import asyncio

    from app.infrastructure.vector_db import factory

    async def fake_connect(**kwargs):
        return object()

    monkeypatch.setattr(
        "app.infrastructure.vector_db.providers.pgvector.PgVectorStore.connect",
        fake_connect,
    )
    settings = Settings(embeddings_dimension=384)

    store = asyncio.run(
        factory.build_vector_store(
            engine=None,  # type: ignore[arg-type]
            embeddings=None,  # type: ignore[arg-type]
            settings=settings,
        )
    )

    assert store is not None
