# OmniAgent-Core

A tool-using **RAG agent** for infrastructure operations: a Go HTTP API that grounds a Gemini LLM
on an internal knowledge base and lets it *act* on systems through [MCP](https://modelcontextprotocol.io)
tools. The vector index is a **custom HNSW engine written from scratch in Rust** (`loom_engine`),
SIMD-accelerated and statically linked into the Go binary via cgo — not an off-the-shelf vector DB.

**Stack:** Go 1.25 (Gin) · Rust nightly (`portable_simd`) · cgo · MCP (JSON-RPC 2.0) · Gemini
(`gemini-2.5-flash` + `gemini-embedding-001`)

---

## Highlights

- **Custom HNSW vector engine in Rust** — hierarchical graph + beam search at layer 0, brute-force
  baseline for recall measurement, hardware SIMD batch cosine distance (`#![feature(portable_simd)]`).
- **Zero-dependency cgo linking** — compiled to a `staticlib` (`.a`) and linked directly into the Go
  API. Every FFI entry point is `catch_unwind`-guarded (a panic across the boundary is UB) and
  converts failures to sentinels.
- **Acts on infrastructure via MCP** — a sidecar process speaks JSON-RPC 2.0 over stdio; the agent
  calls tools, feeds results (and errors) back into the loop, and self-corrects.
- **Server-Sent Events streaming** — tokens, tool calls, and citations stream to the client as the
  agent works, sharing one code path with the blocking endpoint.
- **RAG evaluation harness** — deterministic retrieval metrics (Hit@k, MRR, Precision, Recall) plus
  RAGAS-style LLM-as-judge (Faithfulness, Answer Relevance), with negative-case abstention scoring.

---

## Architecture

Two cooperating processes plus a linked-in native library:

```mermaid
flowchart LR
    client["HTTP client"]

    subgraph api["Go API process (cmd/api)"]
        handler["RAGHandler<br/>ReAct agent loop (max 3 iterations)"]
        rag["RAGService"]
        brain["AgentBrain<br/>Predict / PredictStream"]
        mcpc["MCP client"]
        handler --> rag
        handler --> brain
        handler --> mcpc
    end

    loom["loom_engine<br/>Rust HNSW + SIMD<br/>(static .a, linked via cgo)"]
    mcp["mcp_server_bin<br/>child process<br/>fetch_system_status / execute_service_action"]
    gemini["Gemini API<br/>gemini-2.5-flash + embeddings (768-d)"]

    client -->|"query / stream / documents"| handler
    rag -->|"cgo"| loom
    rag -->|"embed"| gemini
    brain -->|"inference"| gemini
    mcpc -->|"stdio JSON-RPC 2.0"| mcp
```

1. **API process** (`cmd/api`) — Gin server and agent orchestrator.
2. **MCP sidecar** (`cmd/mcp_server` → `./mcp_server_bin`) — spawned as a child by the API; stdout is
   reserved for protocol frames, logs go to stderr.
3. **loom_engine** — Rust HNSW index, **statically linked** into the API (not a separate service).

### Request flow

```
POST /api/v1/rag/query         →  embed question → loom ANN search → inject grounding into system
                                   prompt → agent loop (LLM ⇄ MCP tools) → JSON answer + citations

POST /api/v1/rag/query/stream  →  same loop, but streams Server-Sent Events as work happens

POST /api/v1/rag/documents     →  embed → insert into loom HNSW → atomic JSON snapshot to disk
```

---

## The loom_engine (Rust HNSW)

A from-scratch approximate-nearest-neighbour index, not a wrapper around FAISS/hnswlib.

| File         | Responsibility                                                                          |
| ------------ | --------------------------------------------------------------------------------------- |
| `engine.rs`  | HNSW insert + `search` (beam search at layer 0) + `search_exact` (brute-force baseline) |
| `graph.rs`   | Layered adjacency with `usize::MAX` sentinel padding; random level assignment           |
| `core.rs`    | SIMD batch cosine distance — the hot path                                               |
| `storage.rs` | Flat contiguous vector buffer                                                           |
| `ffi.rs`     | The C-ABI surface (`loom_new/free/insert/search/count`)                                 |

- **SIMD constraint:** vector dimension must be a multiple of 8 (the SIMD lane width), enforced on both
  sides of the boundary. 768 is used partly because `768 % 8 == 0`.
- **Recall measurement:** `search_exact` provides ground truth so ANN recall@k can be measured against
  it — see `make report`.
- **Regression guard:** `test_search_recall_after_entry_point_promotion` locks in the fix for a
  historical entry-point self-loop bug. Keep it green when touching insert/search.

### Safe cgo boundary

The Rust engine is **not internally synchronized**. The Go `Index` wraps it in a `sync.RWMutex`:
`Insert` takes the write lock, `Search`/`Len` take the read lock — mirroring Rust's `&mut self` vs
`&self`. Panics are caught at every FFI entry (`loom_insert` → `usize::MAX` sentinel, `loom_search`
→ 0 results) so a Rust panic can never abort the Go process.

---

## RAG pipeline

- **ID alignment invariant:** loom hands out dense, monotonic node ids (0,1,2…). The service exploits
  this — `chunks[id]` and `vectors[id]` are slices indexed directly by node id. All inserts happen
  under a lock so `next node id == len(chunks)` always holds (asserted on every insert).
- **Relevance threshold (calibrated):** search results below `RAG_MIN_SIMILARITY` (default **0.60**)
  are dropped as noise. A retrieval miss is non-fatal — the agent proceeds tool-wise.
- **Persistence:** vectors (not the graph) are snapshotted to JSON via atomic temp-file + rename. On
  restart the index is rebuilt from stored embeddings — **no re-embedding API calls**, ids stay
  continuous. First boot with no snapshot seeds built-in ops runbooks.
- **Provider abstraction:** `AgentBrain` and `Embedder` are interfaces, so the LLM/embedding vendor can
  be swapped without touching the pipeline. `AgentBrain` exposes both `Predict` (blocking) and
  `PredictStream` (token streaming) sharing one request/response normalization path.

---

## Streaming (SSE)

`POST /api/v1/rag/query/stream` runs the same agent loop but emits Server-Sent Events:

| event         | payload                                             |
| ------------- | --------------------------------------------------- |
| `retrieval`   | `{ "citations": [...] }` — grounding sources (once) |
| `token`       | `{ "delta": "..." }` — incremental answer text      |
| `tool_call`   | `{ "name": ..., "arguments": ... }`                 |
| `tool_result` | `{ "name": ..., "result": ... }`                    |
| `done`        | `{ "answer": ..., "citations": [...] }`             |
| `error`       | `{ "error": "..." }`                                |

`PredictStream` forwards text deltas to an `onToken` callback while still returning the fully
accumulated `BrainDecision`, so the tool-calling loop is identical to the blocking path. Once the
stream starts the HTTP status is committed, so every outcome — including failures — is delivered as
an `error` event, never a JSON error body.

---

## Evaluation harness — and a calibration case study

`internal/eval` + `cmd/eval` score the RAG pipeline against a golden dataset (`eval/dataset.json`) in
two independent layers:

- **Retrieval** (deterministic, no LLM): Hit Rate@k, MRR, Precision@k, Context Recall at *source*
  granularity. Negative cases (no expected source) score **abstention accuracy** — the system should
  return "knowledge_not_found" rather than leak noise.
- **Generation** (LLM-as-judge, opt-in): RAGAS-style **Faithfulness** (claims grounded in retrieved
  context → catches hallucination) and **Answer Relevance**, via Gemini with forced JSON output at
  temperature 0.

```sh
make eval                      # full: retrieval + LLM-judged generation (needs GEMINI_API_KEY)
make eval ARGS=-retrieval-only # deterministic retrieval metrics only
```

### Case study: the harness caught a real bug

The first real run scored **Abstention Accuracy = 0.000** — unrelated queries ("vacation policy",
"chocolate cake recipe") were retrieving documents instead of abstaining, and every positive case had
Precision stuck at 0.50. Root cause: the original `0.4` similarity threshold was mis-calibrated for
`gemini-embedding-001`, which puts even unrelated text well above 0.4.

Rather than guess, the harness was instrumented to print per-chunk cosine similarity, revealing a
clean signal/noise gap:

|                                               | similarity  |
| --------------------------------------------- | ----------- |
| Relevant chunks (signal)                      | 0.69 – 0.80 |
| Unrelated chunks (noise, incl. all negatives) | ≤ 0.53      |

The threshold was recalibrated to **0.60** (mid-gap, with margin both ways). Re-running confirmed the
fix:

```
                 before → after
Precision           0.50 → 1.00
Abstention Accuracy 0.00 → 1.00
Hit / MRR / Recall  1.00 → 1.00   (unchanged)
```

The threshold is `RAG_MIN_SIMILARITY`-overridable and should be re-checked with `make eval` as the
corpus grows.

---

## Getting started

### Prerequisites

- **Go 1.25+**
- **Rust nightly** — required by `loom_engine` (`#![feature(portable_simd)]`); pinned in
  `loom_engine/rust-toolchain.toml`, so `rustup` selects it automatically.
- **`GEMINI_API_KEY`** — required at runtime for both inference and embeddings (there is no offline
  embedding fallback by design).

### Build & run

The Go API **cannot** be built before the Rust static library exists — cgo links against
`loom_engine/target/release/libengine.a`. Always go through the Makefile, which encodes this ordering
(a bare `go build` fails to link):

```sh
make build        # cargo build --release (loom) → mcp sidecar → cgo-linked api
make run          # build + run ./bin/api on :8080  (requires GEMINI_API_KEY)
```

```sh
export GEMINI_API_KEY=...
make run
```

### Environment

| Variable                 | Default                | Purpose                       |
| ------------------------ | ---------------------- | ----------------------------- |
| `GEMINI_API_KEY`         | *(required)*           | inference + embeddings        |
| `GEMINI_MODEL_NAME`      | `gemini-2.5-flash`     | LLM                           |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | embeddings (768-d)            |
| `RAG_STORE_PATH`         | `data/knowledge.json`  | knowledge-base snapshot       |
| `RAG_MIN_SIMILARITY`     | `0.60`                 | retrieval relevance threshold |

---

## API

### `POST /api/v1/rag/query`

```sh
curl -s localhost:8080/api/v1/rag/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"How do I fix a 504 Gateway Timeout?"}'
```

```json
{ "answer": "...", "citations": ["Net-Troubleshooting-Guide.txt", "MCP-Subprocess: fetch_system_status"] }
```

### `POST /api/v1/rag/query/stream`  (Server-Sent Events)

```sh
curl -N localhost:8080/api/v1/rag/query/stream \
  -H 'Content-Type: application/json' \
  -d '{"question":"How do I fix a 504?"}'
# -N disables curl buffering so events arrive incrementally
```

### `POST /api/v1/rag/documents`

```sh
curl -s localhost:8080/api/v1/rag/documents \
  -H 'Content-Type: application/json' \
  -d '{"content":"Refund policy: full refund within 30 days.","source":"refund-policy.md"}'
```

```json
{ "id": "doc_003", "source": "refund-policy.md", "count": 3 }
```

---

## Testing & benchmarks

```sh
make test          # Rust tests + cgo Go tests
make test-rust     # cd loom_engine && cargo test
make test-go       # CGO_ENABLED=1 go test ./...   (builds loom first)
make report        # RAG benchmark: build throughput, ANN-vs-exact speedup, recall@k
make bench         # criterion SIMD micro-benchmarks

# single tests
cd loom_engine && cargo test test_search_recall_after_entry_point_promotion
CGO_ENABLED=1 go test ./internal/handler -run TestQueryStream
```

Go tests use a deterministic, network-free stub embedder, so `go test` needs **no API key**.

---

## Project layout

```
cmd/
  api/          Gin server + agent orchestrator (the binary)
  mcp_server/   MCP tooling sidecar (→ ./mcp_server_bin)
  eval/         RAG evaluation harness runner
internal/
  handler/      HTTP handlers: rag.go (blocking), rag_stream.go (SSE)
  service/      RAGService, AgentBrain (Gemini), Embedder, MCP client, JSON store
  vectordb/     cgo bridge to loom_engine
  mcp/          JSON-RPC 2.0 protocol + sidecar server
  eval/         metrics, LLM judge, runner, report
  model/        request/response + DocumentChunk types
loom_engine/    Rust HNSW engine (staticlib for cgo)
eval/           golden dataset
```

---

## Notable engineering details

- **Gemini thinking-model gotcha:** `UnifiedToolCall.ThoughtSignature` (the opaque signature 2.5
  thinking models attach to a function-call part) is replayed verbatim on the next turn — omitting it
  makes the API reject the tool history with a 400.
- **Tool errors as feedback:** MCP execution errors are fed back to the LLM (not surfaced as HTTP
  errors) so it can self-correct within the loop.
- **Whitelist-guarded actions:** `execute_service_action` only operates on an allow-listed set of
  components, defending against an LLM hallucinating a destructive target.
- **Rollback on persistence failure:** if the disk snapshot fails after an insert, in-memory state is
  rolled back to keep memory and disk consistent.

---

Author: Eric Hsu
