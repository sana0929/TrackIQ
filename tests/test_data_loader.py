from src.data_loader import load_incidents


def test_load_incidents():
    incidents = load_incidents()

    assert isinstance(incidents, list)
    assert len(incidents) > 0