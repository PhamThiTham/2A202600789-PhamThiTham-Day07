# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Phạm Thị Thắm
**Nhóm:** [Tên nhóm]
**Ngày:** 05/06/2026

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
> Cosine similarity thường phản ánh semantic similarity (ý nghĩa), context similarity, topic similarity, intent similarity, chứ không chỉ trùng từ. High cosine similarity nghĩa là hai embeddings có hướng gần giống nhau, giá trị càng gần 1 thì mức độ tương đồng càng cao và ngược lại.

**Ví dụ HIGH similarity:**
- Sentence A: I love playing football on weekends.
- Sentence B: I enjoy playing soccer every weekend.
- Tại sao tương đồng: Cả hai câu đều nói về việc thích chơi bóng đá vào cuối tuần, chỉ khác cách diễn đạt.

**Ví dụ LOW similarity:**
- Sentence A: I love playing football on weekends.
- Sentence B: The stock market closed higher today.
- Tại sao khác: Hai câu nói về các chủ đề hoàn toàn khác nhau (thể thao và tài chính).

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
> Cosine similarity chỉ quan tâm đến hướng của vector (ý nghĩa ngữ nghĩa) mà không bị ảnh hưởng nhiều bởi độ dài vector. Trong khi đó, Euclidean distance nhạy với độ lớn vector nên thường kém phù hợp hơn cho việc so sánh văn bản.

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> Bước nhảy (stride) = 500 − 50 = 450
> Số chunks = ⌈(10,000 − 500) / 450⌉ + 1
> = ⌈9,500 / 450⌉ + 1
> = ⌈21.11⌉ + 1
> = 22 + 1
> = 23

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
> Khi overlap = 100, stride = 500 − 100 = 400 nên số chunks sẽ tăng:
> Số chunks = ⌈(10,000 − 500) / 400⌉ + 1 = ⌈23.75⌉ + 1 = 24 + 1 = 25 chunks.
> Overlap lớn hơn giúp giữ được ngữ cảnh giữa các chunk, giảm nguy cơ thông tin quan trọng bị cắt ở ranh giới chunk, nhưng đổi lại sẽ tạo nhiều chunk hơn và tốn chi phí lưu trữ/tính toán hơn.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Tài liệu kỹ thuật về RAG, Vector Store, và hỗ trợ khách hàng AI

**Tại sao nhóm chọn domain này?**
> Domain này phù hợp trực tiếp với chủ đề của lab — các tài liệu có cấu trúc rõ ràng (headers, sections, Q&A), cho phép thử nghiệm nhiều chiến lược chunking khác nhau. Ngoài ra nội dung kỹ thuật giúp dễ định nghĩa gold answers cho benchmark queries.

### Data Inventory

| # | Tên tài liệu               | Nguồn | Số ký tự | Metadata đã gán |
| - | ----------------------------- | ------ | ----------- | ------------------ |
| 1 | rag_system_design.md          | data/  | ~2,400      | source, type=md    |
| 2 | chunking_experiment_report.md | data/  | ~1,800      | source, type=md    |
| 3 | vector_store_notes.md         | data/  | ~1,200      | source, type=md    |
| 4 | customer_support_playbook.txt | data/  | ~1,690      | source, type=txt   |
| 5 | python_intro.txt              | data/  | ~800        | source, type=txt   |
| 6 | vi_retrieval_notes.md         | data/  | ~900        | source, type=md    |

### Metadata Schema

| Trường metadata | Kiểu  | Ví dụ giá trị          | Tại sao hữu ích cho retrieval?                                                     |
| ----------------- | ------ | -------------------------- | ------------------------------------------------------------------------------------- |
| `source`        | string | `"rag_system_design.md"` | Biết chunk đến từ tài liệu nào, hỗ trợ filter theo nguồn                    |
| `type`          | string | `"md"` hoặc `"txt"`   | Lọc theo định dạng khi cần tìm tài liệu có cấu trúc markdown vs plain text |
| `doc_id`        | string | `"rag_system_design.md"` | Dùng để delete hoặc update toàn bộ document                                     |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu:

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| python_intro.txt | FixedSizeChunker (`fixed_size`) | 13 | 195.69 | Trung bình — cắt ngang câu |
| python_intro.txt | SentenceChunker (`by_sentences`) | 5 | 387.0 | Tốt — giữ nguyên câu hoàn chỉnh |
| python_intro.txt | RecursiveChunker (`recursive`) | 18 | 108.0 | Tốt — tôn trọng cấu trúc văn bản |

### Strategy Của Tôi

**Loại:** SentenceChunker

**Mô tả cách hoạt động:**
> SentenceChunker chia văn bản dựa trên ranh giới câu thay vì cắt theo số ký tự cố định. Strategy này sử dụng regex để phát hiện các dấu kết thúc câu như ., !, ? hoặc xuống dòng sau dấu chấm. Sau khi tách thành các câu riêng lẻ, hệ thống sẽ gom nhiều câu thành một chunk với số lượng câu tối đa được cấu hình trước. Cách tiếp cận này giúp mỗi chunk giữ được ngữ nghĩa hoàn chỉnh và tránh việc cắt giữa câu làm mất context.

**Tại sao tôi chọn strategy này cho domain nhóm?**
> Domain của nhóm chủ yếu là tài liệu mô tả, bài viết kỹ thuật và nội dung dạng prose nên thông tin thường được tổ chức theo câu hoàn chỉnh. SentenceChunker khai thác pattern này bằng cách giữ nguyên semantic meaning của từng câu, giúp embedding và retrieval hoạt động chính xác hơn. Ngoài ra, strategy này đơn giản, dễ kiểm soát và phù hợp cho các hệ thống RAG cơ bản.

**Code snippet (nếu custom):**
```python
class SentenceChunker:
    """
    Split text into chunks of at most max_sentences_per_chunk sentences.

    Sentence detection: split on ". ", "! ", "? " or ".\n".
    Strip extra whitespace from each chunk.
    """

    def __init__(self, max_sentences_per_chunk: int = 3) -> None:
        self.max_sentences_per_chunk = max(1, max_sentences_per_chunk)

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        # Split on ". ", "! ", "? " or ".\n", keeping punctuation with preceding sentence
        sentences = re.split(r'(?<=[.!?]) |(?<=\.)\n', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        chunks = []
        for i in range(0, len(sentences), self.max_sentences_per_chunk):
            group = sentences[i : i + self.max_sentences_per_chunk]
            chunks.append(" ".join(group))
        return chunks
```

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| python_intro.txt | FixedSizeChunker (baseline) | 13 | 195.77 | Trung bình — cắt ngang câu |
| python_intro.txt | **SentenceChunker (của tôi)** | 5 | 387 | Tốt — giữ nguyên câu hoàn chỉnh |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Tôi | SentenceChunker | 5 | Giữ được ranh giới câu nên cải thiện semantic context so với fixed-size chunking; dễ implement và ổn định cho tài liệu dạng văn bản | Chưa thực sự hiểu ngữ nghĩa sâu, vẫn phụ thuộc keyword overlap nên hiệu quả retrieval chưa vượt trội rõ rệt so với recursive chunking|
| Hồ Thành Tiến | HybridChunker (heading → semantic → fixed-size) | 8 | Giữ cấu trúc markdown tốt; chunk coherent trên file .md | Không lợi thế trên .txt; mock embed làm retrieval yếu ở Q1, Q3 |
| Nguyễn Thái Bảo | SentenceChunker (avg length 366.0) | 10 | Mỗi chunk là câu hoàn chỉnh; ranh giới ngữ nghĩa rõ ràng | Chunk dài khi đoạn văn nhiều câu; kém linh hoạt với văn bản phi cấu trúc|
| Trần Mạnh Chánh Quân | RecursiveChunker(300) | 7 | Tôn trọng cấu trúc văn bản, chunk nhỏ, tập trung | Chunk có kích thước không đều, kém hiệu quả so với MockEmbedder|
| Nguyễn Trần Mạnh Thắng | hybridchunk 200 | 8 | Giữ tốt cấu trúc tài liệu, đặc biệt hiệu quả với file markdown (.md) nhờ bảo toàn heading và đoạn nội dung; chunk size 200 giúp cân bằng giữa context và granularity | Vẫn có thể bị chia nhỏ ngữ cảnh khi gặp đoạn dài hoặc cấu trúc phức tạp, chưa xử lý tốt semantic boundary như recursive chunking |

**Strategy nào tốt nhất cho domain này? Tại sao?**
> Strategy tốt nhất cho domain này là HybridChunker, vì nó kết hợp được cả cấu trúc tài liệu và khả năng chia nhỏ hợp lý theo semantic hoặc fixed-size khi cần. Điều này giúp giữ được ngữ cảnh toàn cục đồng thời vẫn đảm bảo các chunk đủ nhỏ để embedding và retrieval hiệu quả. 

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
> SentenceChunker sử dụng regex r'(?<=[.!?]) |(?<=\.)\n' để tách văn bản tại các dấu kết thúc câu như ., !, ? hoặc xuống dòng sau dấu chấm. Sau khi tách, các câu được strip whitespace và loại bỏ phần tử rỗng để đảm bảo dữ liệu sạch. Edge case quan trọng là các trường hợp xuống dòng hoặc dấu câu dính liền, được xử lý bằng cách giữ lại punctuation trong regex lookbehind để không làm mất ngữ nghĩa.

**`RecursiveChunker.chunk` / `_split`** — approach:
> RecursiveChunker hoạt động theo chiến lược chia đệ quy dựa trên danh sách separator theo thứ tự ưu tiên (\n\n, \n, . , space, và cuối cùng là character-level split). Base case là khi độ dài text nhỏ hơn chunk_size, khi đó trả về luôn một chunk. Nếu không còn separator phù hợp, thuật toán sẽ fallback sang cắt theo ký tự để đảm bảo luôn tạo được chunk hợp lệ.

### EmbeddingStore

**`add_documents` + `search`** — approach:
> Các documents được chuyển thành embeddings và lưu cùng metadata (như id, nội dung gốc) trong một in-memory list hoặc vector store đơn giản. Khi search, query cũng được embedding và so sánh với từng document vector bằng cosine similarity để tìm các kết quả gần nhất. Sau đó hệ thống sort theo similarity score và trả về top-k documents phù hợp nhất.

**`search_with_filter` + `delete_document`** — approach:
> Trong search_with_filter, hệ thống thường áp dụng filter trên metadata trước (pre-filtering) để giảm không gian tìm kiếm, sau đó mới tính similarity trên tập đã lọc. Với delete_document, tài liệu được xoá bằng cách loại bỏ entry tương ứng theo document_id trong store, đảm bảo vector và metadata được cập nhật đồng bộ để không ảnh hưởng đến các truy vấn sau.

### KnowledgeBaseAgent

**`answer`** — approach:
> Method answer implement theo mô hình RAG (Retrieval-Augmented Generation). Đầu tiên, hệ thống dùng EmbeddingStore.search() để retrieve top-k chunks liên quan nhất đến câu hỏi dựa trên similarity. Sau đó, các chunk này được ghép lại thành phần context bằng cách nối chuỗi ("\n\n".join(...)) để giữ separation giữa các đoạn thông tin. Cuối cùng, prompt được xây dựng theo format Context → Question → Answer và đưa vào llm_fn để sinh câu trả lời dựa trên ngữ cảnh đã retrieve, giúp giảm hallucination và tăng độ chính xác.

### Test Results

```
======================================= test session starts =======================================
platform win32 -- Python 3.14.5, pytest-9.0.3, pluggy-1.6.0 -- C:\Python314\python.exe
cachedir: .pytest_cache
rootdir: D:\AI_inAction_2026\Day-07-Lab-Data-Foundations-main
plugins: anyio-4.13.0
collected 42 items                                                                                                       

tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED                              [  2%]
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED                                       [  4%]
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED                                [  7%]
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED                                 [  9%]
tests/test_solution.py::TestFixedSizeChunker::test_chunks_respect_size PASSED                                      [ 11%]
tests/test_solution.py::TestFixedSizeChunker::test_correct_number_of_chunks_no_overlap PASSED                      [ 14%]
tests/test_solution.py::TestFixedSizeChunker::test_empty_text_returns_empty_list PASSED                            [ 16%]
tests/test_solution.py::TestFixedSizeChunker::test_no_overlap_no_shared_content PASSED                             [ 19%]
tests/test_solution.py::TestFixedSizeChunker::test_overlap_creates_shared_content PASSED                           [ 21%]
tests/test_solution.py::TestFixedSizeChunker::test_returns_list PASSED                                             [ 23%]
tests/test_solution.py::TestFixedSizeChunker::test_single_chunk_if_text_shorter PASSED                             [ 26%]
tests/test_solution.py::TestSentenceChunker::test_chunks_are_strings PASSED                                        [ 28%]
tests/test_solution.py::TestSentenceChunker::test_respects_max_sentences PASSED                                    [ 30%]
tests/test_solution.py::TestSentenceChunker::test_returns_list PASSED                                              [ 33%]
tests/test_solution.py::TestSentenceChunker::test_single_sentence_max_gives_many_chunks PASSED                     [ 35%]
tests/test_solution.py::TestRecursiveChunker::test_chunks_within_size_when_possible PASSED                         [ 38%]
tests/test_solution.py::TestRecursiveChunker::test_empty_separators_falls_back_gracefully PASSED                   [ 40%]
tests/test_solution.py::TestRecursiveChunker::test_handles_double_newline_separator PASSED                         [ 42%]
tests/test_solution.py::TestRecursiveChunker::test_returns_list PASSED                                             [ 45%]
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size PASSED                               [ 47%]
tests/test_solution.py::TestEmbeddingStore::test_add_more_increases_further PASSED                                 [ 50%]
tests/test_solution.py::TestEmbeddingStore::test_initial_size_is_zero PASSED                                       [ 52%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_content_key PASSED                            [ 54%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_score_key PASSED                              [ 57%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_sorted_by_score_descending PASSED                  [ 59%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_at_most_top_k PASSED                               [ 61%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_list PASSED                                        [ 64%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_non_empty PASSED                                       [ 66%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_returns_string PASSED                                  [ 69%]
tests/test_solution.py::TestComputeSimilarity::test_identical_vectors_return_1 PASSED                              [ 71%]
tests/test_solution.py::TestComputeSimilarity::test_opposite_vectors_return_minus_1 PASSED                         [ 73%]
tests/test_solution.py::TestComputeSimilarity::test_orthogonal_vectors_return_0 PASSED                             [ 76%]
tests/test_solution.py::TestComputeSimilarity::test_zero_vector_returns_0 PASSED                                   [ 78%]
tests/test_solution.py::TestCompareChunkingStrategies::test_counts_are_positive PASSED                             [ 80%]
tests/test_solution.py::TestCompareChunkingStrategies::test_each_strategy_has_count_and_avg_length PASSED          [ 83%]
tests/test_solution.py::TestCompareChunkingStrategies::test_returns_three_strategies PASSED                        [ 85%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_filter_by_department PASSED                       [ 88%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_no_filter_returns_all_candidates PASSED           [ 90%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_returns_at_most_top_k PASSED                      [ 92%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED               [ 95%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED     [ 97%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED         [100%]

======================================= 42 passed in 0.34s =======================================
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

> **Lưu ý:** Scores dưới đây dùng `MockEmbedder` (hash-based, không semantic). Với real embeddings (sentence-transformers), kết quả sẽ phản ánh đúng nghĩa ngữ nghĩa hơn.

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | The cat sat on the mat. | A kitten rested on the rug. | high | 0.0578 | ❌ |
| 2 | Python is a programming language. | Python is used in data science. | high | 0.1156 | ❌ |
| 3 | I love eating pizza. | The stock market crashed today. | low | -0.0517 | ✅ |
| 4 | Machine learning uses neural networks. | Deep learning is a subset of machine learning. | high | -0.1842 | ❌ |
| 5 | The weather is sunny today. | Quantum mechanics governs subatomic particles. | low | 0.1394 | ❌ |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
> Bất ngờ nhất là cặp 4: "Machine learning uses neural networks" và "Deep learning is a subset of machine learning" — hai câu rõ ràng liên quan chặt chẽ nhưng cho ra score âm (-0.1842). Điều này cho thấy hạn chế căn bản của `MockEmbedder`: vì dùng MD5 hash để tạo vector, nó không học được quan hệ ngữ nghĩa — các chuỗi ký tự khác nhau sẽ cho vector gần như ngẫu nhiên. Ngạc nhiên khác là cặp 5 (thời tiết vs. cơ học lượng tử) lại có score dương (0.1394) dù hoàn toàn không liên quan — một lần nữa do bản chất hash-based của MockEmbedder. Với real semantic embeddings (như `sentence-transformers/all-MiniLM-L6-v2`), cặp 4 sẽ có score > 0.7 và cặp 5 gần 0.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`. **5 queries phải trùng với các thành viên cùng nhóm.**

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query | Gold Answer |
|---|-------|-------------|
| 1 | What is RAG and how does it work? | RAG (Retrieval-Augmented Generation) retrieves relevant chunks from a vector store, then passes them as context to an LLM to generate a grounded answer. |
| 2 | How to handle customer complaints? | Acknowledge the issue, retrieve relevant knowledge base articles, provide a clear resolution, and escalate if needed. |
| 3 | What are Python data types? | Python has built-in data types including int, float, str, list, tuple, dict, set, and bool. |
| 4 | How does vector similarity search work? | Vector similarity search embeds both the query and documents into a shared vector space, then ranks documents by cosine similarity (or dot product) to the query vector. |
| 5 | What is chunking strategy in retrieval systems? | Chunking splits documents into smaller pieces before embedding; strategies include fixed-size, sentence-based, and recursive splitting — each affecting retrieval precision differently. |

### Kết Quả Của Tôi

Sử dụng `SentenceChunker(max_sentences_per_chunk=3)` + `EmbeddingStore` + `MockEmbedder`, 32 chunks tổng cộng.

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | What is RAG and how does it work? | "A common best practice is to keep Python projects structured..." (python_intro.txt) | 0.1541 | Không | [MockLLM dựa trên context không liên quan] |
| 2 | How to handle customer complaints? | "It worked reasonably well for long technical documents..." (chunking_experiment_report.md) | 0.2872 | Không | [MockLLM dựa trên context không liên quan] |
| 3 | What are Python data types? | "Sentence-Based Chunking improved readability because..." (chunking_experiment_report.md) | 0.3694 | Không | [MockLLM dựa trên context không liên quan] |
| 4 | How does vector similarity search work? | "Customer Support Playbook for the AI Knowledge Assistant..." (customer_support_playbook.txt) | 0.3663 | Không | [MockLLM dựa trên context không liên quan] |
| 5 | What is chunking strategy in retrieval systems? | "Embed the query and rank stored vectors by similarity..." (vector_store_notes.md) | 0.1600 | Một phần | [MockLLM đề cập retrieval pipeline nhưng không đủ chi tiết về chunking strategy] |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 1 / 5

> **Phân tích:** `MockEmbedder` dùng hash MD5 để tạo vector nên không phản ánh semantic similarity — retrieval thực tế gần như ngẫu nhiên. Nếu dùng real embeddings (sentence-transformers), SentenceChunker với 32 chunks sẽ cho kết quả tốt hơn nhờ mỗi chunk là câu hoàn chỉnh và tập trung ý nghĩa. Ngoài ra số lượng chunks ít hơn (32 so với 73 của RecursiveChunker(300)) giúp coverage mỗi chunk rộng hơn nhưng cũng kém granular hơn.

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**
> Thành viên Trần Mạnh Chánh Quân dùng `RecursiveChunker(chunk_size=300)` và cho thấy rằng với tài liệu Markdown có cấu trúc headers rõ ràng, recursive chunking giữ nguyên đoạn văn hoàn chỉnh tốt hơn — mỗi chunk tập trung vào một ý và ít bị trộn lẫn thông tin từ nhiều section. Điều này dạy tôi rằng việc lựa chọn chunking strategy phải phụ thuộc vào cấu trúc tài liệu: với docs dạng prose thì SentenceChunker ổn, nhưng với docs có section headers thì RecursiveChunker hoặc HybridChunker vượt trội hơn.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**
> Nhóm khác minh họa cách dùng metadata filtering để tăng precision: filter theo `category` trước khi search giúp loại bỏ các chunk không liên quan theo chủ đề, đặc biệt hiệu quả khi corpus đa dạng như nhóm mình (mix giữa support, programming, và AI docs). Kỹ thuật này quan trọng trong production RAG khi corpus lớn và đa domain.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**
> Tôi sẽ dùng real embeddings (`sentence-transformers/all-MiniLM-L6-v2`) thay vì MockEmbedder để kết quả retrieval thực sự phản ánh ngữ nghĩa. Ngoài ra, tôi sẽ thêm metadata `category` (ai, programming, support) và `lang` để thiết kế ít nhất 2 benchmark queries yêu cầu metadata filtering — vừa kiểm tra được retrieval precision, vừa đánh giá khả năng filter theo domain.

**Failure Case (Ex 3.5):**
> Query "What is RAG and how does it work?" với SentenceChunker trả về chunk từ `python_intro.txt` (score 0.1541) thay vì từ `rag_system_design.md` hay `vector_store_notes.md`. Nguyên nhân: MockEmbedder hash-based không nắm được semantic — từ "RAG", "how", "work" bị hash thành vector không liên quan gì đến nội dung RAG thực sự. Hơn nữa, SentenceChunker với `max_sentences_per_chunk=3` tạo ra các chunk dài (avg 387 ký tự), gộp nhiều câu từ cùng một đoạn — chunk nào chứa nhiều từ trùng ký tự với query ngẫu nhiên hơn sẽ thắng, không phải chunk liên quan nhất. Đề xuất cải thiện: (1) dùng real embeddings, (2) giảm `max_sentences_per_chunk` xuống 1-2 để chunk nhỏ và tập trung hơn, (3) thêm metadata `category` và filter khi query về RAG.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 9 / 10 |
| Chunking strategy | Nhóm | 13 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 4 / 5 |
| Results | Cá nhân | 7 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 4 / 5 |
| **Tổng** | | **82 / 100** |
