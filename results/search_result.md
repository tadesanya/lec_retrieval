``` python
result = {
    'query': 'What is Cowboy Bebop?',
    'results': [
        {
            'rank': 1,
            'content': 'Well-balanced with high density action and light-hearted comedy, Cowboy Bebop is a space Western classic and an homage to the smooth and improvised music it is named after.Genres : Action, Adventure, Comedy, Drama, Sci-Fi, Space\ncombined_info: Title: Cowboy Bebop: Tengoku no Tobira Overview: other day, another bounty—such is the life of the often unlucky crew of the Bebop. However, this routine is interrupted when Faye, who is chasing a fairly worthless target on Mars, witnesses an oil tanker su',
            'source': 'documents\\anime_updated.csv',
            'metadata': {'source': 'documents\\anime_updated.csv', 'file_type': 'csv'},
            'scores': {'semantic': 0.7419, 'bm25': 0.9468, 'hybrid': 0.8238, 'reranker': 1.0}
        },
        {
            'rank': 2,
            'content': 'Well-balanced with high density action and light-hearted comedy, Cowboy Bebop is a space Western classic and an homage to the smooth and improvised music it is named after. MAL_ID: 5 | Name: Cowboy Bebop: Tengoku no Tobira | Score: 8.39 | Genres: Action, Drama, Mystery, Sci-Fi, Space | sypnopsis: other day, another bounty—such is the life of the often unlucky crew of the Bebop.',
            'source': 'documents\\anime_with_synopsis.csv',
            'metadata': {'source': 'documents\\anime_with_synopsis.csv', 'file_type': 'csv'},
            'scores': {'semantic': 0.7602, 'bm25': 0.9529, 'hybrid': 0.8373, 'reranker': 0.9831}
        },
        {
            'rank': 3,
            'content': "Thrown off course by the addition of new members that they meet in their travels—Ein, a genetically engineered, highly intelligent Welsh Corgi; femme fatale Faye Valentine, an enigmatic trickster with memory loss; and the strange computer whiz kid Edward Wong—the crew embarks on thrilling adventures that unravel each member's dark and mysterious past little by little. Well-balanced with high density action and light-hearted comedy, Cowboy Bebop is a space Western classic and an homage to the smo",
            'source': 'documents\\anime_with_synopsis.csv',
            'metadata': {'source': 'documents\\anime_with_synopsis.csv', 'file_type': 'csv'},
            'scores': {'semantic': 0.7184, 'bm25': 0.6706, 'hybrid': 0.6993, 'reranker': 0.9326}
        },
        {
            'rank': 4,
            'content': "Thrown off course by the addition of new members that they meet in their travels—Ein, a genetically engineered, highly intelligent Welsh Corgi; femme fatale Faye Valentine, an enigmatic trickster with memory loss; and the strange computer whiz kid Edward Wong—the crew embarks on thrilling adventures that unravel each member's dark and mysterious past little by little. Well-balanced with high density action and light-hearted comedy, Cowboy Bebop is a space Western classic and an homage to the smo",
            'source': 'documents\\anime_updated.csv',
            'metadata': {'source': 'documents\\anime_updated.csv', 'file_type': 'csv'},
            'scores': {'semantic': 0.7522, 'bm25': 0.7945, 'hybrid': 0.7691, 'reranker': 0.9242}
        },
        {
            'rank': 5,
            'content': 'MAL_ID: 1 | Name: Cowboy Bebop | Score: 8.78 | Genres: Action, Adventure, Comedy, Drama, Sci-Fi, Space | sypnopsis: In the year 2071, humanity has colonized several of the planets and moons of the solar system leaving the now uninhabitable surface of planet Earth behind. The Inter Solar System Police attempts to keep peace in the galaxy, aided in part by outlaw bounty hunters, referred to as "Cowboys." The ragtag team aboard the spaceship Bebop are two such individuals.',
            'source': 'documents\\anime_with_synopsis.csv',
            'metadata': {'source': 'documents\\anime_with_synopsis.csv', 'file_type': 'csv'},
            'scores': {'semantic': 0.6292, 'bm25': 0.3593, 'hybrid': 0.5213, 'reranker': 0.8311}
        }
    ],
    'latency': {
        'embed_ms': 25801.9,
        'semantic_ms': 12.7,
        'bm25_ms': 0.9,
        'rerank_ms': 355.6,
        'total_ms': 26171.2
    },
    'config': {
        'semantic_weight': 0.6,
        'bm25_weight': 0.4,
        'use_reranker': True
    }
}
```