from src.data_loader import load_incidents
from src.vector_store import VectorStore
from src.embeddings import embed_texts


def main():
    incidents = load_incidents()

    store = VectorStore()

    texts = [
        f"{incident.title} {incident.description}"
        for incident in incidents
    ]

    vectors, _ = embed_texts(texts)

    ids = [
        incident.id
        for incident in incidents
    ]

    store.build(vectors, ids)

    print("Index built successfully!")


if __name__ == "__main__":
    main()