import pytest

from app.crud.evaluations.embeddings import calculate_cosine_similarity


class TestCalculateCosineSimilarity:
    """Tests for calculate_cosine_similarity function."""

    def test_calculate_cosine_similarity_identical(self) -> None:
        """Test cosine similarity of identical vectors."""
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [1.0, 0.0, 0.0]

        similarity = calculate_cosine_similarity(vec1, vec2)

        assert similarity == pytest.approx(1.0)

    def test_calculate_cosine_similarity_orthogonal(self) -> None:
        """Test cosine similarity of orthogonal vectors."""
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [0.0, 1.0, 0.0]

        similarity = calculate_cosine_similarity(vec1, vec2)

        assert similarity == pytest.approx(0.0)

    def test_calculate_cosine_similarity_opposite(self) -> None:
        """Test cosine similarity of opposite vectors."""
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [-1.0, 0.0, 0.0]

        similarity = calculate_cosine_similarity(vec1, vec2)

        assert similarity == pytest.approx(-1.0)

    def test_calculate_cosine_similarity_partial(self) -> None:
        """Test cosine similarity of partially similar vectors."""
        vec1 = [1.0, 1.0, 0.0]
        vec2 = [1.0, 0.0, 0.0]

        similarity = calculate_cosine_similarity(vec1, vec2)

        assert similarity == pytest.approx(0.707, abs=0.01)

    def test_calculate_cosine_similarity_zero_vector(self) -> None:
        """Test cosine similarity with zero vector."""
        vec1 = [0.0, 0.0, 0.0]
        vec2 = [1.0, 0.0, 0.0]

        similarity = calculate_cosine_similarity(vec1, vec2)

        assert similarity == 0.0
