#!/usr/bin/env python3
"""
verify_env.py — Blackwell RTX 5090 (sm_120) + InfiniteTalk / Wan 2.1 Environment Verifier.

Checks CUDA/Blackwell capability, PyTorch native SDPA availability, Transformers v5
Wav2Vec2Encoder hidden-state behavior, and ComfyUI-WanVideoWrapper patch status.

MIT License — Developum AI Engine Inc.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

PATCH_MARKER = "_run_encoder_with_hidden_states"
TARGET_REL = pathlib.Path("custom_nodes/ComfyUI-WanVideoWrapper/multitalk/wav2vec2.py")


def _status(icon: str, label: str, detail: str) -> None:
    print(f"  [{icon}] {label:<26} {detail}")


def check_torch_and_gpu() -> tuple[bool, bool]:
    """Return (torch_ok, is_blackwell_sm120)."""
    try:
        import torch  # type: ignore
    except ImportError:
        _status("FAIL", "PyTorch", "Not installed in this Python environment")
        return False, False

    _status("OK", "PyTorch", f"{torch.__version__} (CUDA {torch.version.cuda or 'CPU-only'})")

    has_sdpa = hasattr(torch.nn.functional, "scaled_dot_product_attention")
    _status("OK" if has_sdpa else "WARN", "PyTorch Native SDPA", "Available" if has_sdpa else "Missing")

    if not torch.cuda.is_available():
        _status("WARN", "CUDA GPU", "No CUDA device detected (CPU mode)")
        return True, False

    dev_idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_idx)
    sm = f"sm_{props.major}{props.minor}"
    vram_gb = props.total_memory / (1024 ** 3)
    is_blackwell = props.major >= 12
    tag = "Blackwell" if is_blackwell else "Pre-Blackwell"
    _status("OK", "GPU", f"{props.name} ({vram_gb:.1f} GB VRAM, {sm} · {tag})")

    if is_blackwell and has_sdpa:
        _status("TIP", "Recommended ComfyUI Flag", "--use-pytorch-cross-attention (locks native SDPA on sm_120)")

    return True, is_blackwell


def check_transformers() -> tuple[str | None, bool]:
    """Return (version_str, needs_v5_patch)."""
    try:
        import transformers  # type: ignore
    except ImportError:
        _status("WARN", "Transformers", "Not installed in this Python environment")
        return None, False

    ver = getattr(transformers, "__version__", "unknown")
    major = 0
    try:
        major = int(ver.split(".", 1)[0])
    except ValueError:
        pass

    needs_patch = major >= 5
    if needs_patch:
        _status("WARN", "Transformers", f"{ver} (>=5.x detected — Wav2Vec2Encoder hidden_states hook required)")
    else:
        _status("OK", "Transformers", f"{ver} (<5.x)")
    return ver, needs_patch


def check_comfy_target(comfy_dir: pathlib.Path) -> tuple[bool, bool]:
    """Return (target_exists, already_patched)."""
    target = comfy_dir / TARGET_REL
    if not target.exists():
        _status("INFO", "ComfyUI Target", f"Not found at {target}")
        return False, False

    text = target.read_text(encoding="utf-8", errors="replace")
    patched = PATCH_MARKER in text
    if patched:
        _status("OK", "InfiniteTalk Patch", f"APPLIED ({target})")
    else:
        _status("NEED", "InfiniteTalk Patch", f"NOT APPLIED ({target})")
    return True, patched


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify RTX 5090 (sm_120), PyTorch SDPA, Transformers v5, and InfiniteTalk patch status."
    )
    parser.add_argument(
        "--comfy-dir",
        type=pathlib.Path,
        default=pathlib.Path("/workspace/ComfyUI"),
        help="Path to ComfyUI root directory (default: /workspace/ComfyUI)",
    )
    args = parser.parse_args()

    print("\n=== rtx5090-infinitetalk-patch :: Environment Verification ===")
    torch_ok, _is_blackwell = check_torch_and_gpu()
    _ver, needs_v5_patch = check_transformers()
    target_exists, already_patched = check_comfy_target(args.comfy_dir)

    print("============================================================")
    if not torch_ok:
        print("Result: PyTorch not found. Run inside your ComfyUI Python venv.")
        return 2
    if target_exists and not already_patched and needs_v5_patch:
        print("Result: PATCH REQUIRED — run:")
        print(f"  python patch_infinitetalk_5090.py --comfy-dir {args.comfy_dir}")
        return 1
    if target_exists and already_patched:
        print("Result: READY — Wav2Vec2Encoder forward-hook patch is active.")
        return 0
    if needs_v5_patch:
        print("Result: Transformers v5 detected. Pass --comfy-dir to patch ComfyUI-WanVideoWrapper.")
        return 1

    print("Result: Environment verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
