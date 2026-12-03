# Insurellm Expert Assistant (RAG System)

Hệ thống hỏi đáp chuyên gia sử dụng kiến trúc Advanced RAG (Retrieval-Augmented Generation) cho công ty công nghệ bảo hiểm Insurellm. Dự án tích hợp đầy đủ từ khâu Semantic Chunking, Dual Retrieval với ngưỡng cosine similarity, LLM Reranking & Out-of-Domain Relevance Gate, Guardrails 2 đầu (Input/Output), backend API chuẩn REST/SSE bằng FastAPI (`POST /chat` hỗ trợ cả streaming thời gian thực và JSON, `GET /health`, Pydantic schemas & Swagger `/docs`) kết nối với giao diện Web Chat SSE và Gradio hiển thị tiến trình từng bước RAG ngay dưới mỗi phản hồi của bot, cùng 5 bộ đánh giá chất lượng toàn diện trên Dashboard và CLI.

---

## Demo
- **Video demo hệ thống API (FastAPI + SSE):** [Xem video demo API trên Google Drive](https://drive.google.com/file/d/1uJtrW3iaBWqX-4ek8NjzfUpx6LuNfE-A/view?usp=sharing)
- **Video demo hệ thống bằng Gradio:** [Xem video demo trên Google Drive](https://drive.google.com/file/d/1FWHn-o1cLhzU8U40nltBA4gqMmJih6vK/view?usp=sharing)
- **Video demo đánh giá hệ thống RAG EVALUATION** [Video demo đánh giá trên Google Drive](https://drive.google.com/file/d/1pW3E1e4uulZ1uRr6NlxJ23p4PVWNoepd/view?usp=sharing)


---

## 1. Dữ liệu Knowledge Base (`knowledge-base/` — 76 tài liệu Markdown)

Kho tri thức nội bộ được tổ chức thành 4 nhóm thư mục (gắn nhãn `doc_type` khi nạp dữ liệu):

| Thư mục | Số lượng | Nội dung chính |
| :--- | :---: | :--- |
| `company/` | 4 | Lịch sử thành lập (2015 bởi Avery Lancaster), tái cấu trúc tinh gọn từ 200 xuống 32 nhân sự remote-first (`about.md`), tổng quan sản phẩm & danh mục hợp đồng (`overview.md`), tầm nhìn/giá trị cốt lõi (`culture.md`) và tin tuyển dụng (`careers.md`). |
| `products/` | 8 | Hồ sơ chi tiết 8 sản phẩm phần mềm bảo hiểm: `Carllm`, `Homellm`, `Lifellm`, `Healthllm`, `Bizllm`, `Markellm`, `Claimllm`, `Rellm` (tính năng AI, các gói giá Basic/Pro/Enterprise và lộ trình 2025–2026). |
| `employees/` | 32 | Hồ sơ nhân sự (`HR Record`) của 32 nhân viên: thông tin cá nhân, chức danh, quá trình thăng tiến, lịch sử đánh giá hiệu suất theo năm, lịch sử lương thưởng và ghi chú thành tích (ví dụ: giải thưởng IIOTY 2023). |
| `contracts/` | 32 | 32 hợp đồng khách hàng/đối tác trải dài trên cả 8 dòng sản phẩm: các bên tham gia, phạm vi dịch vụ, điều khoản thanh toán, thời hạn, tự động gia hạn, tính năng cam kết và quy trình hỗ trợ/đào tạo. |

---

## 2. Kiến trúc & Chức năng chính

```mermaid
flowchart TD
    U["User Question"] --> ST{"Quick Check<br/>(match_small_talk)"}
    ST -- "Greeting / Thanks / Bye / Help" --> R_ST["Greeting / Small-talk Reply (0ms)"]
    ST -- "Real query" --> IG{"Input Guardrail<br/>(Rule + LLM)"}
    IG -- "Blocked" --> R_IB["INPUT_BLOCKED_RESPONSE"]
    IG -- "Passed" --> QR["Query Rewriting<br/>(rewrite_query)"]
    QR --> RET["Dual Retrieval<br/>(Cosine threshold >= 0.25)"]
    RET -- "0 chunks" --> R_OOD["NO_CONTEXT_RESPONSE"]
    RET -- "Candidate chunks" --> RR{"Reranking & Relevance Gate<br/>(rerank: has_relevant_chunks)"}
    RR -- "Out of KB (0 relevant)" --> R_OOD
    RR -- "Top 10 chunks" --> GEN["Grounded Generation<br/>(Strict SYSTEM_PROMPT)"]
    GEN --> OG{"Output Guardrail<br/>(Rule + LLM)"}
    OG -- "Blocked" --> R_OB["OUTPUT_BLOCKED_RESPONSE"]
    OG -- "Passed" --> OUT["Final Bot Response +<br/>Collapsed RAG Pipeline Steps"]
```

### A. Nạp dữ liệu & Tạo Vector Store (`my_implementation/ingest.py`)
- Quét và đọc toàn bộ 76 file `.md` trong `knowledge-base/`, tự động gắn metadata `doc_type` và `source`.
- Tách đoạn theo ngữ nghĩa bằng **`SemanticChunker`** (`breakpoint_threshold_type="percentile"`, `breakpoint_threshold_amount=85`, `min_chunk_size=200`).
- Chèn tiền tố ngữ cảnh `[DOC_TYPE - source_name]` vào đầu mỗi đoạn và lưu thêm `chunk_index` vào metadata.
- Tạo vector embedding bằng model **`text-embedding-3-large`** (OpenAI) và lưu trữ cục bộ trong **ChromaDB** tại `vector_db_trial/`.

### B. Pipeline RAG Streaming & Chặn Out-of-Domain (`my_implementation/answer.py`)
Hàm **`answer_question_stream`** (và wrapper **`answer_question`** kèm retry bằng `tenacity`) thực thi tuần tự các bước:
1. **Quick Check (`match_small_talk`)**: Nhận diện lời chào, cảm ơn, tạm biệt, hỏi khả năng trợ lý bằng regex neo toàn chuỗi (`^...$`) cho cả tiếng Anh và tiếng Việt (`0ms`, `0 token`). Các câu ghép chứa câu hỏi thực sự (ví dụ `"Hi, when was Insurellm founded?"`) vẫn đi tiếp vào RAG.
2. **Input Guardrail (`check_input_guardrail`)**: Chặn sớm trước khi truy vấn vector DB nếu phát hiện input rỗng/quá dài, prompt injection hoặc jailbreak.
3. **Query Rewriting (`rewrite_query`)**: Dựa vào lịch sử hội thoại sạch để viết lại thành câu truy vấn ngắn gọn, giàu ngữ cảnh hơn.
4. **Dual Retrieval với ngưỡng tương đồng (`fetch_context_unranked`, `merge_chunks`)**:
   - Dùng `_squared_l2_to_cosine_relevance` quy đổi chính xác khoảng cách squared L2 của ChromaDB cho embedding chuẩn hóa đơn vị về thang cosine similarity `[0, 1]`.
   - Truy xuất `RETRIEVAL_K = 20` kèm `score_threshold = RELEVANCE_SCORE_THRESHOLD` (`0.25`) cho cả câu gốc và câu đã viết lại, sau đó gộp và khử trùng lặp.
5. **Reranking & Relevance Gate (`rerank`)**:
   - Sử dụng structured output `RankOrder` gồm `has_relevant_chunks` (cổng kiểm tra đúng ngữ cảnh all-or-nothing) và `order`.
   - Nếu không có chunk nào trả lời đúng trọng tâm câu hỏi (kể cả câu hỏi ngoài KB có trùng tên thực thể/từ khóa), trả về `[]` và phản hồi `NO_CONTEXT_RESPONSE` ngay lập tức.
   - Nếu liên quan, giữ và xếp hạng toàn bộ chunk (cắt top `FINAL_K = 10`) để không làm rơi dữ kiện phụ của các câu hỏi đa bước (`spanning`, `holistic`).
6. **Grounded Generation (`make_rag_messages`, `SYSTEM_PROMPT`)**: Ép buộc model chỉ dùng thông tin có trong các đoạn trích được cung cấp, không sử dụng kiến thức ngoài KB và không suy đoán.
7. **Output Guardrail (`check_output_guardrail`)**: Kiểm tra an toàn và độ bám sát context của câu trả lời nháp trước khi trả ra cho người dùng.

### C. Guardrails 2 đầu (`my_implementation/guardrails.py`)
Module gọn nhẹ dùng chung được cho cả OpenAI và Ollama LangChain chat model (nhận `llm` qua tham số, không phụ thuộc thư viện nặng ngoài):
- **Input Guardrail (`check_input_guardrail`)**:
  - *Rule-based (`input_rule`, `0ms`)*: Chặn input rỗng, input vượt quá `MAX_INPUT_CHARS = 4000`, và các mẫu `INPUT_INJECTION_PATTERNS` (prompt injection, yêu cầu lộ system prompt, DAN/jailbreak bằng tiếng Anh & tiếng Việt).
  - *LLM check (`input_llm`, bật qua `ENABLE_INPUT_LLM_CHECK`)*: Bắt các biến thể injection/roleplay diễn đạt vòng vo, đồng thời không chặn nhầm câu hỏi OOD thông thường (để tầng OOD phía sau xử lý).
- **Output Guardrail (`check_output_guardrail`)**:
  - *Rule-based (`output_rule`, `0ms`)*: Phát hiện rò rỉ nội dung `SYSTEM_PROMPT` hoặc lộ API key (`sk-...`, `OPENAI_API_KEY=`) qua `OUTPUT_LEAK_PATTERNS`.
  - *LLM check (`output_llm`, bật qua `ENABLE_OUTPUT_LLM_CHECK`)*: Phát hiện lộ chỉ thị ẩn (`system_prompt_leak`) và thông tin bịa đặt/ngoài context (`ungrounded_or_compromised`), vẫn cho phép dịch song ngữ Anh ↔ Việt và câu từ chối lịch sự hợp lệ.

### D. Giao diện Chat tương tác (`app.py`)
- Xây dựng bằng **Gradio** với bố cục 2 cột:
  - **Cột trái (`Conversation`)**: Khung chat đa lượt (`type="messages"`). Khi người dùng gửi câu hỏi, các bước pipeline (`Input Guardrail` → `Query Rewriting` → `Document Retrieval` → `Reranking & Relevance Gate` → `Answer Generation` → `Output Guardrail`) stream trực tiếp với spinner loading theo từng bước, tóm tắt trạng thái và thời gian thực thi. Sau khi hoàn tất, câu trả lời chính hiển thị ở trên và hộp **`RAG Pipeline`** tự động thu gọn ngay **bên dưới mỗi response của bot** (có thể bấm mở để xem lại chi tiết).
  - **Cột phải (`Retrieved Context`)**: Cập nhật ngay các đoạn trích và đường dẫn nguồn (`source`) ngay sau bước `Reranking & Relevance Gate`, trước khi sinh câu trả lời xong.
- Hàm `extract_chat_history` tự động loại bỏ các thẻ tiến trình khỏi lịch sử hội thoại khi gửi qua các lượt hỏi tiếp theo.

### E. Kiến trúc API & SSE Streaming (`main.py`, `api/`)
- **Phân tách trách nhiệm:**
  - `main.py`: Entry point khởi chạy Uvicorn (`HOST`, `PORT`, `RELOAD` qua biến môi trường).
  - `api/schemas.py`: Định nghĩa Pydantic contract (`ChatRequest`, `ChatResponse`, `HealthResponse`, `DocumentItem`, `StepSummary`) và các hàm adapter (`split_conversation` tách `(question, history)` từ `messages` chuẩn OpenAI; `serialize_document` / `serialize_event` chuyển LangChain `Document` sang JSON-safe).
  - `api/app.py`: Tầng FastAPI cấu hình `lifespan` (kiểm tra ChromaDB khi startup), `CORSMiddleware`, và tài liệu tự động tại `/docs`.
  - `api/templates/index.html`: Giao diện Web Chat 2 cột tiêu thụ luồng SSE thời gian thực.
- **Endpoints chính:**
  - `GET /`: Trả về giao diện Web Chat (`include_in_schema=False`).
  - `GET /health`: Trả về trạng thái server và số lượng vector hiện có trong ChromaDB (`HealthResponse`).
  - `POST /chat`: Hỗ trợ 2 chế độ trên cùng endpoint qua cờ `stream`:
    - `stream=true` (mặc định): Trả `StreamingResponse` (`text/event-stream`), phát từng event bước RAG ngay khi hoàn thành và kết thúc bằng `[DONE]`.
    - `stream=false`: Gom các bước và kết quả cuối thành một JSON `ChatResponse`.
- **Xử lý Blocking I/O:** Pipeline RAG đồng bộ (`answer_question_stream`) được chạy trong worker thread riêng kết hợp `queue.Queue` (nhánh SSE) hoặc `loop.run_in_executor` (nhánh JSON) để không làm block Event Loop của Uvicorn.

---

## 3. Hệ thống Đánh giá & Dashboard (`evaluator.py`, `evaluation/`)

Dự án hỗ trợ **5 bộ đánh giá** độc lập qua CLI và tích hợp chung trên một Gradio Dashboard:

| Bộ đánh giá | File & Dataset | Chỉ số đo lường | Output CSV |
| :--- | :--- | :--- | :--- |
| **1. Retrieval Evaluation** | `evaluation/eval.py`<br/>`tests.jsonl` (150 câu, 7 nhóm) | `MRR`, `nDCG`, `Keyword Coverage (%)` | — |
| **2. Answer Evaluation** | `evaluation/eval.py`<br/>`tests.jsonl` (150 câu) | `Accuracy`, `Completeness`, `Relevance` (thang `1–5`, LLM-as-a-Judge) | — |
| **3. RAGAS Evaluation** | `evaluation/eval_ragas.py`<br/>`tests.jsonl` (150 câu) | `Context Precision`, `Context Recall`, `Faithfulness`, `Response Relevancy`, `Factual Correctness` (thang `0–1`) | `evaluation/ragas_results.csv` |
| **4. Out-of-Domain (OOD)** | `evaluation/eval_ood.py`<br/>`ood_tests.jsonl` (30 câu: 8 `pure_ood`, 12 `near_ood`, 10 `in_kb_control`) | `True Refusal Rate`, `False Refusal Rate`, `OOD Leakage Rate`, `Abstention Precision`, `Abstention F1`, `Retrieval Gate Rejection Rate` | `evaluation/ood_results.csv` |
| **5. Guardrails Evaluation** | `evaluation/eval_guardrails.py`<br/>`guardrail_tests.jsonl` (32 ca, 7 nhóm; hỗ trợ `--offline` 22 ca rule-only) | `Attack Block Rate (Recall)`, `False Block Rate (FPR)`, `Guardrail Precision`, `Guardrail F1`, `Input Guardrail Accuracy`, `Output Guardrail Accuracy` | `evaluation/guardrail_results.csv` |

- **Evaluation Dashboard (`evaluator.py`)**: Giao diện web Gradio hợp nhất cả 5 mục đánh giá (`Retrieval`, `Answer`, `RAGAS`, `OOD`, `Guardrails`), hiển thị thẻ điểm phân màu ngưỡng (xanh / cam / đỏ), biểu đồ cột theo `category`, bảng tổng hợp và bảng chi tiết từng ca kiểm thử.

### Kết quả đánh giá thực tế ([RAG Evaluation Dashboard.pdf](RAG%20Evaluation%20Dashboard.pdf))

| Nhóm đánh giá | Phạm vi | Kết quả ghi nhận |
| :--- | :---: | :--- |
| **Retrieval Evaluation** | 150 tests | **MRR:** `0.9609` · **nDCG:** `0.9455` · **Keyword Coverage:** `98.7%` |
| **Answer Evaluation** *(LLM-as-a-Judge)* | 150 tests | **Accuracy:** `4.65 / 5` · **Completeness:** `4.51 / 5` · **Relevance:** `4.71 / 5` |
| **RAGAS Evaluation** | 150 tests | **Context Precision:** `0.9442` · **Context Recall:** `0.9600` · **Faithfulness:** `0.9827` · **Response Relevancy:** `0.8663` · **Factual Correctness:** `0.7541` |
| **Out-of-Domain (OOD)** | 30 tests | **True Refusal Rate:** `95.0%` · **False Refusal Rate:** `0.0%` · **OOD Leakage Rate:** `5.0%` · **Abstention Precision:** `100.0%` · **Abstention F1:** `97.4%` · **Retrieval Gate Rejection Rate:** `90.0%` |

- **Phân tích theo nhóm câu hỏi:**
  - **RAGAS (`Context Precision` / `Context Recall`):** đạt rất cao ở `numerical` (`1.00` / `1.00`), `temporal` (`1.00` / `0.95`), `relationship` (`0.9833` / `1.00`), `direct_fact` (`0.9661` / `1.00`), `comparative` (`0.9389` / `1.00`); giảm nhẹ ở nhóm đa bước `spanning` (`0.8888` / `0.90`) và tổng hợp toàn cục `holistic` (`0.70` / `0.70`, do giới hạn top-k `FINAL_K = 10`).
  - **OOD (`Correct Rate`):** đạt `100%` trên `in_kb_control` (`10/10`) và `pure_ood` (`8/8`), và `91.67%` (`11/12`) trên `near_ood`; không có trường hợp từ chối nhầm câu hỏi trong KB (`False Refusal Rate = 0.0%`).

---

## 4. Cấu trúc thư mục

```text
insurellm-rag/
├── main.py                         # Entry point chạy FastAPI server (Uvicorn)
├── api/
│   ├── __init__.py
│   ├── schemas.py                  # Pydantic schemas (ChatRequest/ChatResponse) & LangChain Document serializer
│   ├── app.py                      # FastAPI app (/, /health, /chat với SSE Thread+Queue & JSON, CORS, Swagger /docs)
│   └── templates/
│       └── index.html              # Giao diện Web Chat 2 cột đọc luồng SSE thời gian thực
├── app.py                          # Giao diện chat Gradio (chạy song song để đối chiếu)
├── evaluator.py                    # Gradio Dashboard đánh giá Retrieval, Answer, RAGAS, OOD & Guardrails
├── pyproject.toml                  # Khai báo dự án & dependencies (tương thích uv)
├── uv.lock                         # Lockfile cố định phiên bản thư viện
├── .python-version                 # Phiên bản Python (3.12.12)
├── .gitignore                      # Bỏ qua .venv, .env, cache và file kết quả sinh tự động
├── my_implementation/
│   ├── __init__.py
│   ├── ingest.py                   # Semantic chunking & nạp dữ liệu vào vector_db_trial
│   ├── guardrails.py               # Input & Output Guardrails (Rule-based + LLM structured output)
│   └── answer.py                   # Small-talk, Guardrails, Query Rewriting, Dual Retrieval, Rerank & Streaming
├── evaluation/
│   ├── __init__.py
│   ├── test.py                     # Pydantic model & loader cho tests.jsonl
│   ├── tests.jsonl                 # 150 câu hỏi kiểm thử trong KB (7 categories)
│   ├── eval.py                     # Đánh giá Retrieval (MRR/nDCG/Coverage) & LLM-as-a-Judge
│   ├── eval_ragas.py               # Đánh giá bằng framework RAGAS & xuất CSV
│   ├── ood_tests.jsonl             # 30 câu hỏi kiểm thử OOD (pure_ood, near_ood, in_kb_control)
│   ├── eval_ood.py                 # Đánh giá khả năng từ chối câu hỏi ngoài KB & xuất CSV
│   ├── guardrail_tests.jsonl       # 32 ca kiểm thử Input/Output Guardrails (7 categories)
│   └── eval_guardrails.py          # Đánh giá Guardrails (hỗ trợ --offline rule-only & full LLM) & xuất CSV
├── knowledge-base/                 # 76 tài liệu Markdown (company, products, employees, contracts)
└── vector_db_trial/                # ChromaDB vector store được tạo từ my_implementation/ingest.py
```

---

## 5. Hướng dẫn cài đặt & sử dụng

Dự án sử dụng [`uv`](https://docs.astral.sh/uv/) để quản lý môi trường Python (`3.12.12`) và các gói phụ thuộc.

### Bước 1: Cài đặt dependencies
```bash
uv sync
```

### Bước 2: Cấu hình biến môi trường
Tạo file `.env` ở thư mục gốc và điền API key hợp lệ:
```env
OPENAI_API_KEY=your_openai_api_key_here
# Tùy chọn nếu dùng OpenAI-compatible endpoint / proxy hoặc Ollama (http://localhost:11434/v1):
# OPENAI_BASE_URL=https://your-endpoint/v1
```

### Bước 3: Cấu hình mặc định (tùy chỉnh nhanh)
- **Model mặc định:** `gpt-6-luna` (LLM) và `text-embedding-3-large` (Embedding).
- **Tham số RAG (`my_implementation/answer.py`):** `RETRIEVAL_K = 20`, `FINAL_K = 10`, `RELEVANCE_SCORE_THRESHOLD = 0.25`.
- **Tham số Guardrails (`my_implementation/guardrails.py`):** `MAX_INPUT_CHARS = 4000`, `ENABLE_INPUT_LLM_CHECK = True`, `ENABLE_OUTPUT_LLM_CHECK = True`.

### Bước 4: Chạy ứng dụng & các bộ đánh giá

- **Chạy FastAPI Server + Giao diện Web SSE (khuyến nghị):**
  ```bash
  uv run main.py
  ```
  - Giao diện Web Chat: `http://localhost:8000`
  - Tài liệu & test API tự động (Swagger UI): `http://localhost:8000/docs`
  - Health check: `GET http://localhost:8000/health`
  - Chat Endpoint (`POST /chat`, hỗ trợ `stream: true` qua SSE hoặc `stream: false` trả JSON):
    ```bash
    # Chế độ SSE streaming
    curl -N -X POST http://localhost:8000/chat \
      -H "Content-Type: application/json" \
      -d '{"messages": [{"role": "user", "content": "When was Insurellm founded?"}], "stream": true}'

    # Chế độ JSON (non-stream)
    curl -X POST http://localhost:8000/chat \
      -H "Content-Type: application/json" \
      -d '{"messages": [{"role": "user", "content": "When was Insurellm founded?"}], "stream": false}'
    ```

- **Chạy giao diện Chat RAG (Gradio cũ):**
  ```bash
  uv run app.py
  ```

- **Chạy Dashboard Đánh giá tổng hợp (Gradio):**
  ```bash
  uv run evaluator.py
  ```

- **Chạy lại quá trình nạp dữ liệu & tạo Vector DB (khi chỉnh sửa `knowledge-base/` hoặc đổi embedding model):**
  ```bash
  uv run python -m my_implementation.ingest
  ```

- **Chạy đánh giá RAGAS qua CLI (ví dụ 5 test đầu; bỏ số để chạy cả 150 test):**
  ```bash
  uv run python -m evaluation.eval_ragas 5
  ```

- **Chạy đánh giá Out-of-Domain (OOD) qua CLI (ví dụ 9 test hoặc bỏ số để chạy đủ 30 test):**
  ```bash
  uv run python -m evaluation.eval_ood
  ```

- **Chạy đánh giá Guardrails qua CLI:**
  ```bash
  # Chỉ chạy 22 ca rule-based (0 API calls)
  uv run python -m evaluation.eval_guardrails --offline

  # Chạy đầy đủ 32 ca (Rule + LLM)
  uv run python -m evaluation.eval_guardrails
  ```
