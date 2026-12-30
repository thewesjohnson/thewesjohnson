### Hi, I'm Wes Johnson

**Platform TPM · ML Systems & Inference** · Former Google TPM (Android Platform Development)

[LinkedIn](https://linkedin.com/in/thewesjohnson) · [X (@thewesjohnson)](https://x.com/thewesjohnson)  · wesjohnsontech@gmail.com 

Platform TPM leading complex infrastructure, AI, and developer platform programs. Hands-on enough to validate architectures in code, focused on driving alignment and execution across engineering orgs.

---

#### Featured Project
- **[`ggml-xla`](https://github.com/thewesjohnson/ggml-xla)** — A pure-C++ Cloud TPU backend for unmodified `llama.cpp` via the public PJRT C API, StableHLO, Shardy SPMD, and C++ Mosaic VMEM kernels.
  - Zero Python/JAX at inference time, zero per-model code, Day-0 coverage across `llama.cpp`'s 191 architectures and GGUF quantizations (`Q2_0` ternary, `Q4_K`, `Q6_K`, `Q8_0`).
  - Runs **Gemma 4 26B-A4B** (`750 tok/s` @ `B=64`, ~$0.30/1M output on Spot) and **Bonsai 2.5 27B** (`296 tok/s`, bit-exact) on a single `v6e-1` chip, and **Qwen3.8-Flash-Next (100B+)** on `v6e-4`.
  - [1-click Colab / Cloud TPU Quickstart](https://colab.research.google.com/github/thewesjohnson/ggml-xla/blob/main/notebooks/ggml_xla_tpu_quickstart.ipynb)

#### Focus Areas
`OpenXLA / PJRT` · `StableHLO` · `Cloud TPU (v5e / v6e)` · `llama.cpp / ggml` · `Quantized Inference` · `Platform Engineering`
## Public RFCs & Upstream Engagement

- [OpenXLA Discuss RFC](https://groups.google.com/a/openxla.org/g/openxla-discuss/c/TLz8mqFiueY)
- [vLLM TPU issue](https://github.com/vllm-project/tpu-inference/issues/4166)
- [JAX discussion](https://github.com/jax-ml/jax/discussions/43812)
