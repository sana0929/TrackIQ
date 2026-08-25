from src.hybrid_retriever import min_max_normalize


def test_min_max_normalize():
    scores = {
        "A": 10.0,
        "B": 20.0,
        "C": 30.0,
    }

    result = min_max_normalize(scores)

    assert result["A"] == 0.0
    assert result["B"] == 0.5
    assert result["C"] == 1.0