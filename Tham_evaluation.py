from src.chunking import ChunkingStrategyComparator
import re


# -----------------------------
# Benchmark dataset
# -----------------------------
queries = [
    "What is cosine similarity?",
    "How does chunking work in RAG?",
    "What are the steps to handle a customer complaint?",
    "How to choose chunk size for embedding?",
    "What is a vector database?"
]

gold_answers = [
    "Cosine similarity đo góc giữa hai vector embedding giá trị từ -1 đến 1",
    "Chunking chia tài liệu thành các đoạn nhỏ để embed và lưu vào vector store",
    "Lắng nghe xin lỗi xác nhận vấn đề đề xuất giải pháp theo dõi sau khi giải quyết",
    "Chunk 200 đến 500 ký tự thường hiệu quả",
    "Cơ sở dữ liệu lưu embedding vectors và cho phép tìm kiếm similarity"
]


# -----------------------------
# Text normalization
# -----------------------------
def normalize(text: str):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text


def clean_words(text: str):
    return set(normalize(text).split())


# -----------------------------
# Retrieval (keyword-based baseline)
# -----------------------------
def retrieve_top_k(chunks, query, k=3):
    scored = []

    query_words = clean_words(query)

    for chunk in chunks:
        chunk_words = clean_words(chunk)
        score = len(query_words & chunk_words)
        scored.append((score, chunk))

    scored.sort(reverse=True, key=lambda x: x[0])
    return [chunk for _, chunk in scored[:k]]


# -----------------------------
# Evaluation (0-1-2 scoring)
# -----------------------------
def evaluate_query(top_chunks, query, gold_answer):
    gold_words = clean_words(gold_answer)
    query_words = clean_words(query)

    target_words = gold_words | query_words

    top_words = set()
    for chunk in top_chunks:
        top_words |= clean_words(chunk)

    overlap = len(top_words & target_words)

    # normalize score
    if overlap >= 6:
        return 2
    elif overlap >= 2:
        return 1
    else:
        return 0


# -----------------------------
# Benchmark runner
# -----------------------------
def run_benchmark(strategy_name, chunks, queries, gold_answers):
    total_score = 0

    for q, g in zip(queries, gold_answers):
        top_chunks = retrieve_top_k(chunks, q, k=3)
        score = evaluate_query(top_chunks, q, g)
        total_score += score

    max_score = len(queries) * 2
    final_score = (total_score / max_score) * 10

    print(f"{strategy_name} = {round(final_score, 2)} / 10")
    return final_score


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    comparator = ChunkingStrategyComparator()

    # load data safely
    with open("data/python_intro.txt", "r", encoding="utf-8") as f:
        text = f.read()

    # run chunking comparison
    result = comparator.compare(text, chunk_size=200)

    fixed_chunks = result["fixed_size"]["chunks"]
    sentence_chunks = result["by_sentences"]["chunks"]
    recursive_chunks = result["recursive"]["chunks"]

    print("\n=== RETRIEVAL BENCHMARK RESULTS ===\n")

    run_benchmark("FixedSize", fixed_chunks, queries, gold_answers)
    run_benchmark("SentenceChunker", sentence_chunks, queries, gold_answers)
    run_benchmark("RecursiveChunker", recursive_chunks, queries, gold_answers)