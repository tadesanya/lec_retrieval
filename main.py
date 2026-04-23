from ingest import ingest_directory
from search import search


def main():
    # ingest documents
    ingest_directory(directory="documents", metadata={"source": "course_materials"})

    # example search
    query = "What is Cowboy Bebop?"
    results = search(query, top_k=5)
    print(results)


if __name__ == "__main__":
    main()
