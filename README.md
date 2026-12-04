# rtx5090-infinitetalk-patch

**Surgical `Transformers` v5 (`Wav2Vec2Encoder` forward-hook) + Blackwell `sm_120` SDPA compatibility patch for running InfiniteTalk & Wan 2.1 I2V 14B (FP8) on NVIDIA RTX 5090 GPUs.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Built with Google Antigravity](https://img.shields.io/badge/Built%20with-Google%20Antigravity-4285F4)](https://antigravity.google)

---

## The Problem

Spinning up a fresh cloud **NVIDIA RTX 5090 (32 GB Blackwell, `sm_120`)** container for **InfiniteTalk + Wan 2.1 I2V 14B** in ComfyUI (`ComfyUI-WanVideoWrapper`) commonly fails on modern container images due to two regressions:

1. **`Transformers` v5 `Wav2Vec2Encoder` `hidden_states` Regression:** Under `transformers >= 5.x`, `Wav2Vec2Encoder` returns `encoder_outputs.hidden_states = None` even when `output_hidden_states=True` is passed, crashing InfiniteTalk's `MultiTalkWav2VecEmbeds` audio-conditioning extraction.
2. **Blackwell (`sm_120`) Attention & SDPA Mismatches:** Legacy attention backends (`xformers` / uncompiled flash kernels) stall or error on RTX 5090 (`sm_120`) unless ComfyUI runs cleanly on PyTorch native SDPA (`--use-pytorch-cross-attention`).

### What Breaks Without This Patch

```text
File ".../ComfyUI/custom_nodes/ComfyUI-WanVideoWrapper/multitalk/wav2vec2.py", in forward
    all_hidden_states = encoder_outputs.hidden_states
TypeError: 'NoneType' object is not iterable / 'NoneType' object is not subscriptable
```

---

## The Fix

`patch_infinitetalk_5090.py` applies an **idempotent, non-destructive** forward hook across `encoder.layers` in `ComfyUI-WanVideoWrapper/multitalk/wav2vec2.py` to capture per-layer activations and populate `encoder_outputs.hidden_states` cleanly at container boot — allowing full 8-model **Wan 2.1 I2V 14B + InfiniteTalk** graphs (`33.89 GB` weights) to stream and render smoothly on 32 GB RTX 5090 cards.

- Zero external dependencies (pure Python 3 standard library).
- Automatic `.bak` backup before patching.
- Supports `--dry-run` and `--revert`.

### Quick Start

```bash
git clone https://github.com/madbradsmith/rtx5090-infinitetalk-patch.git
cd rtx5090-infinitetalk-patch

# 1. Verify Blackwell sm_120, PyTorch SDPA, Transformers version, and patch status
python verify_env.py --comfy-dir /workspace/ComfyUI

# 2. Preview the surgical patch (dry-run)
python patch_infinitetalk_5090.py --comfy-dir /workspace/ComfyUI --dry-run

# 3. Apply the Wav2Vec2Encoder forward-hook patch
python patch_infinitetalk_5090.py --comfy-dir /workspace/ComfyUI

# (Optional) Revert to original wav2vec2.py at any time
python patch_infinitetalk_5090.py --comfy-dir /workspace/ComfyUI --revert
```

When launching ComfyUI on Blackwell (`sm_120`), force PyTorch native SDPA:

```bash
python main.py --use-pytorch-cross-attention
```

---

## Verified Production Receipts (4× RTX 5090 Parallel Swarm)

Tested in live multi-node cloud production on December 4, 2026:

| Metric | Verified Telemetry |
| :--- | :--- |
| **Target Hardware** | NVIDIA RTX 5090 (31.8 GB VRAM · 1,458 GB/s BW · Blackwell `sm_120`) |
| **Parallel Fleet** | 4× simultaneous RTX 5090 instances (`$0.614–$0.789/hr` per node) |
| **8-Model Payload** | `33.89 GB` (Wan2.1 I2V 14B FP8, InfiniteTalk Single, LightX2V LoRA, Wan2.1 VAE, UMT5-XXL, CLIP Vision H, Wav2Vec2, MelBandRoformer) |
| **Model Pull Throughput** | `230–295 MB/s` sustained per node |
| **Compute Cost per Lip-Synced Clip** | `~$0.21–$0.23` (including model provisioning & auto-teardown) |

![RTX 5090 Verified Production Proof](assets/rtx5090_verified_proof.png)

---

## Origin

Extracted from our production Pocket-to-Resolve batch video studio, **[Shortz Factory](https://shortz.developumaiengine.com/)**, built inside Google Antigravity.

MIT Licensed — fork it, embed it in your container boot scripts, and ship.
