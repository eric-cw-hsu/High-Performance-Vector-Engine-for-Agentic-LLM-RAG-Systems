# OmniAgent-Core build orchestration.
#
# The Go API statically links the Rust loom_engine HNSW index via cgo, so the Rust static
# library (loom_engine/target/release/libengine.a) MUST be built before any `go build`.

LOOM_DIR  := loom_engine
LOOM_LIB  := $(LOOM_DIR)/target/release/libengine.a

.PHONY: all loom mcp api build test test-go test-rust run eval report bench clean

all: build

## Build the Rust HNSW static library that cgo links against.
loom: $(LOOM_LIB)

$(LOOM_LIB): $(wildcard $(LOOM_DIR)/src/*.rs) $(LOOM_DIR)/Cargo.toml
	cd $(LOOM_DIR) && cargo build --release

## Build the MCP server sidecar binary the API spawns.
mcp:
	go build -o mcp_server_bin ./cmd/mcp_server

## Build the API binary (depends on the Rust lib being present).
api: loom
	CGO_ENABLED=1 go build -o bin/api ./cmd/api

## Build everything.
build: loom mcp api

## Run the full test suite (Rust + Go).
test: test-rust test-go

test-rust:
	cd $(LOOM_DIR) && cargo test

test-go: loom
	CGO_ENABLED=1 go test ./...

## Build and run the API locally. Requires GEMINI_API_KEY in the environment.
run: api mcp
	./bin/api

## Run the RAG evaluation harness (retrieval ranking metrics + LLM-judged generation quality).
## Requires GEMINI_API_KEY. Pass ARGS to forward flags, e.g. `make eval ARGS=-retrieval-only`.
eval: loom
	CGO_ENABLED=1 go run ./cmd/eval $(ARGS)

## Run the end-to-end RAG benchmark report (build throughput, ANN-vs-exact speedup, recall@k).
report:
	cd $(LOOM_DIR) && cargo run --release --example rag_report

## Run the SIMD cosine-similarity micro-benchmarks (criterion).
bench:
	cd $(LOOM_DIR) && cargo bench

clean:
	rm -rf bin mcp_server_bin
	cd $(LOOM_DIR) && cargo clean
