from src import *
import os

store = EmbeddingStore(collection_name='demo')
docs = []
for fname in os.listdir('data'):
    if fname.endswith('.md') or fname.endswith('.txt'):
        content = open(f'data/{fname}', encoding='utf-8').read()
        docs.append(Document(id=fname, content=content, metadata={'source': fname}))
store.add_documents(docs)

queries = [
    'What is cosine similarity?',
    'How does chunking work in RAG?',
    'What are the steps to handle a customer complaint?',
    'How to choose chunk size for embedding?',
    'What is a vector database?',
]

score = 0
for i, q in enumerate(queries, 1):
    results = store.search(q, top_k=3)
    print(f'Q{i}: {q}')
    for j, r in enumerate(results, 1):
        print(f'  Top-{j} | score={r["score"]:.4f} | {r["metadata"]["source"]}')
    relevant = input('  Top-3 co chunk relevant? (y/n): ')
    score += 2 if relevant == 'y' else 0
    print()

print(f'Retrieval Score: {score}/10')