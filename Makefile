# King Balance Studio build tasks.

GO      ?= go
BINARY  ?= .kbserver
UI_DIR  := frontend
DIST    := $(UI_DIR)/dist

.PHONY: all ui build run test vet lint check release clean

all: build

## Build the WASM UI (needed before `go build`: the UI is embedded in the binary).
ui:
	cd $(UI_DIR) && trunk build --release

## Build the server binary (includes whatever is in frontend/dist).
build:
	$(GO) build -o $(BINARY) .

## Build the UI when stale, then run the studio.
run:
	./run.sh

test:
	$(GO) test ./...

vet:
	$(GO) vet ./...

## Deep Go analysis; install with: go install honnef.co/go/tools/cmd/staticcheck@latest
lint:
	staticcheck ./...

## Full verification gate.
check: vet test
	cd $(UI_DIR) && cargo check --target wasm32-unknown-unknown
	staticcheck ./...

## Release build: fresh UI + fresh binary.
release: ui build
	@echo "Release binary: $(BINARY) (UI embedded)"

clean:
	rm -rf $(DIST) $(UI_DIR)/target $(BINARY)
