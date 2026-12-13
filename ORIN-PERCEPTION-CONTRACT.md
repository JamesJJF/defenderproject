# Orin perception contract

Consume the same `PerceptionReport` / `Detection` types produced by vlm-perception-shim.

- Prefer engines built on SM87 with TensorRT Edge-LLM (see vlm-perception-shim docs).
- Fail-closed if engine missing or VRAM insufficient.
- Image tokens ≤ 2048 on Nano/NX.
