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


def test_the_embedding_dimension_is_optional(monkeypatch) -> None:
    monkeypatch.delenv("EMBEDDINGS_DIMENSION", raising=False)
    assert Settings(_env_file=None).embeddings_dimension is None
