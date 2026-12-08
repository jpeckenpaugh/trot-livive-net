[![Livive.net](docs/assets/livive-banner.png)](https://www.livive.net/)

> Part of [Livive.net](https://www.livive.net/) — **Live:** <https://trot.livive.net/>

# TROT — Transparent Rust ONNX Trainer

TROT is a small neural network you can read, run, and export. The model is
written in plain Rust — forward pass, backward pass, loss, weight update — and
compiled to WebAssembly so it trains in the browser with no server, no Python,
and no install. Each step renders its numbers to the page: weight matrices,
activations, gradients, loss, one multiplication at a time. Train it, trace a
single forward pass by hand, then export the result to ONNX and load it in any
standard runtime.

## Quick start

```sh
make test         # cargo test -p trot-core
make lint         # cargo fmt --check + cargo clippy -D warnings
make wasm         # build trot.wasm and copy it to the repo root
make export       # train/export tanh, relu, leaky_relu; validate with onnxruntime
make audit        # run corpus_audit using config/default.toml
make serve        # serve locally on port from config/default.toml (default 8000)
make docker-test  # run tests inside Docker
make docker-up    # build and serve the demo via Docker Compose
```

`trot.wasm` is committed so the site can be served without a Rust toolchain.
Default run settings live in [config/default.toml](config/default.toml).

## Repository layout

- `crates/trot-core/` — `rng.rs`, `data.rs`, `generator.rs`, `model.rs`, `train.rs`, `onnx.rs`
- `crates/trot-wasm/` — raw C-ABI boundary and JSON payloads
- `config/default.toml` — default corpus, model, training, and server settings
- `docker/` — `Dockerfile` and `compose.yaml`
- `docs/` — [architecture.md](docs/architecture.md), [abi-v3.md](docs/abi-v3.md), [onnx_details.md](docs/onnx_details.md), [concept.md](docs/concept.md), [proposal.md](docs/proposal.md)
- `scripts/` — verification and showcase scripts
- `index.html`, `app.js`, `style.css`, `trot.wasm` — static browser demo

## License

MIT — see [LICENSE](LICENSE).

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/trot-livive-net)](https://getaiatlas.com/projects/jpeckenpaugh/trot-livive-net)
