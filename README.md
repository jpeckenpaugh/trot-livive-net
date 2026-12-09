<p align="center">
  <a href="https://www.livive.net/">
    <img src="docs/assets/livive-banner.png" alt="Livive — interactive portfolio of games, AI/ML, vision, language, and dev tools" width="100%">
  </a>
</p>

# trot-livive-net

A tiny neural network written from scratch in Rust, trained live in the browser
via WebAssembly, and exported as a real ONNX model. Every weight, gradient, and
forward-pass multiplication is rendered on the page — the model is meant to be
read, not just run.

[![CI](https://github.com/jpeckenpaugh/trot-livive-net/actions/workflows/ci.yml/badge.svg)](https://github.com/jpeckenpaugh/trot-livive-net/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-trot.livive.net-2ea44f.svg)](https://trot.livive.net/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

**▶ [Train it in the browser](https://trot.livive.net/)** — 417 parameters, no
install: watch the loss fall, inspect every gradient, then export ONNX.

<p align="center">
  <a href="https://trot.livive.net/">
    <img src="demos/latest/poster.webp" alt="TROT browser demo: training loss descending alongside the exported ONNX graph anatomy" width="100%">
  </a>
</p>
<p align="center"><sub>Train and export in the browser · <a href="https://trot.livive.net/">Live demo</a> · <a href="https://www.livive.net/p/trot-livive-net/">Livive project page</a></sub></p>

## What it is

- **A readable MLP.** One hidden layer, 50-token bag-of-words vocabulary, 8 hidden
  units — 417 parameters total. Forward pass, backward pass, loss, and SGD update
  are hand-written Rust with no ML framework.
- **Live in the browser.** The core compiles to `wasm32-unknown-unknown`; the
  committed `trot.wasm` trains locally with no server, Python, or install.
- **Nothing hidden.** Weights, activations, gradients, the BCE + L2 loss
  decomposition, and the next-step projection `θ − lr·dθ` are all on the page.
- **Honest data and controls.** Seeded template-grammar corpus, visible label
  noise, selectable `tanh` / `relu` / `leaky_relu`, optional L2, and adjustable
  learning rate, batch size, seed, and corpus size.
- **A real exported artifact.** A hand-written protobuf encoder emits opset-13
  ONNX with named initializers; CI round-trips all three activations against
  `onnxruntime` within `1e-6`.

## Quick start

```sh
make test         # cargo test -p trot-core
make lint         # cargo fmt --check + cargo clippy -- -D warnings
make wasm         # build trot.wasm and copy it to the repo root
make export       # train/export tanh, relu, leaky_relu; validate with onnxruntime
make audit        # run corpus_audit using config/default.toml
make serve        # serve locally at http://localhost:8000
make docker-test  # run tests inside Docker
make docker-up    # build and serve the demo via Docker Compose
```

`trot.wasm` is committed so the site can be served without a Rust toolchain.
Default run settings live in [config/default.toml](config/default.toml).

## Documentation

| Doc | Contents |
| --- | --- |
| [Architecture](docs/architecture.md) | six UI panels, model math, WASM boundary, verification suite |
| [ABI v3](docs/abi-v3.md) | frozen contract: shapes, version handshake, JSON payloads, corpus lexicon |
| [ONNX export](docs/onnx_details.md) | hand-written protobuf encoder, emitted fields, validation strategy |
| [Concept](docs/concept.md) | the transparency thesis and what a learner can do on the page |
| [Proposal](docs/proposal.md) | original scope, non-goals, model, corpus, and milestones |

## Project layout

```
crates/trot-core/   model, hand-written training, corpus generator, ONNX encoder
crates/trot-wasm/   raw C-ABI WebAssembly boundary with JSON payloads
config/             default corpus, model, training, and server settings
demos/latest/       recorded 30s video, poster, thumbnail, and gallery stills
docker/             test and web images
docs/               architecture, ABI contract, ONNX details, concept, proposal
scripts/            wasm smoke test, ONNX validation, showcase recorder
index.html app.js style.css trot.wasm   static browser demo
```

## License

MIT — see [LICENSE](LICENSE).

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/trot-livive-net)](https://getaiatlas.com/projects/jpeckenpaugh/trot-livive-net)
