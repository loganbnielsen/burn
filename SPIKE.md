# Spike: scoped higher-order autodiff

Not a PR. Exploratory branch for the API proposal in
[#1942](https://github.com/tracel-ai/burn/issues/1942). The shape is still the question.

## What it shows

- `push_level`/`drop_level` primitives on `Tensor`.
- `grad(f, &x)`: a scoped functional gradient that returns at the caller's level.
- Implicit promotion of lower-level operands in `add`, `mul`, and `matmul`.
- A mixed residual built from `u_t`, `u_m`, and `u_mm` backprops to base-level parameters
  through `GradientsParams` and an `Sgd` step, then again after a re-push.

## Run

```sh
cargo test -p burn-optim --test hod_roundtrip --release
```

## Not covered

- Other binary ops beyond `add`, `mul`, `matmul`.
- A full real model; the model tests are one-layer toys.
- Cost: the per-binary-op level check is unmeasured.
- Forward-over-reverse, nested forward, and retain-graph alternatives.
