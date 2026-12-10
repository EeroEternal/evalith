# Evalith Engineering Principles

Evalith is the independent judge ("裁判") for LLM inference performance and correctness verification across engines (`zstep`, `XEngine`, `vLLM`, `SGLang`, or any OpenAI-compatible server) and hardware backends (`PPU-ZW810E SAIL`, `NVIDIA SM120/Hopper`, `Ascend 910C`).

- **Correctness is Fail-Stop**: Accuracy, long-context needle-in-a-haystack, repeated-key stability, and aligned/misaligned APC checkpoint recall gates MUST pass before performance gains are admitted.
- **Engine & Hardware Agnostic**: Core evaluation logic communicates strictly over standard OpenAI-compatible HTTP APIs and stays zero-Torch / zero-CUDA / zero-Z3.
- **Safe Remote Sandboxing**: Remote Docker overlay adapters must auto-detect strictly free GPUs (never touching cards occupied by running containers), isolate cache mounts, and guarantee cleanup in `try/finally`.
- **Sanitized Receipts**: Never commit private host IPs, SSH credentials, internal container registries, or private filesystem paths into tracked files, receipts, commits, or PR descriptions.
- **Intranet Linux CI Only**: Run tests on intranet Linux via `./scripts/ci_linux.sh` (never locally on macOS, never via GitHub Actions).
