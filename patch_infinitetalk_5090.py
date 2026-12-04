#!/usr/bin/env python3
"""
patch_infinitetalk_5090.py — Surgical Transformers v5 Wav2Vec2Encoder forward-hook
and Blackwell RTX 5090 (sm_120) SDPA compatibility patch for ComfyUI-WanVideoWrapper
(InfiniteTalk + Wan 2.1 I2V 14B).

Features:
  - Idempotent: safe to run repeatedly on container boot.
  - Non-destructive: creates a clean .bak backup before modifying wav2vec2.py.
  - Supports --dry-run and --revert.

MIT License — Developum AI Engine Inc.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys

PATCH_MARKER = "_run_encoder_with_hidden_states"
TARGET_REL = pathlib.Path("custom_nodes/ComfyUI-WanVideoWrapper/multitalk/wav2vec2.py")

HELPER_SNIPPET = '''
def _run_encoder_with_hidden_states(
    encoder,
    hidden_states,
    attention_mask,
    output_attentions,
    output_hidden_states,
    return_dict,
):
    """Transformers v5 compatibility shim: capture per-layer hidden_states via forward hooks."""
    captured, hooks = [], []
    if output_hidden_states and hasattr(encoder, "layers"):
        for layer in encoder.layers:
            hooks.append(
                layer.register_forward_hook(
                    lambda _m, _inp, out: captured.append(out[0] if isinstance(out, tuple) else out)
                )
            )
    try:
        encoder_outputs = encoder(
            hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
    finally:
        for h in hooks:
            h.remove()
    if output_hidden_states and getattr(encoder_outputs, "hidden_states", None) is None and captured:
        encoder_outputs.hidden_states = (hidden_states,) + tuple(captured)
    return encoder_outputs

'''

TARGET_BLOCK = '''        encoder_outputs = self.encoder(
            hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )'''

REPLACEMENT_BLOCK = '''        encoder_outputs = _run_encoder_with_hidden_states(
            self.encoder,
            hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )'''


def apply_patch(comfy_dir: pathlib.Path, dry_run: bool = False) -> int:
    target = comfy_dir / TARGET_REL
    if not target.exists():
        print(f"[ERROR] Target file not found: {target}", file=sys.stderr)
        print("        Ensure ComfyUI-WanVideoWrapper is installed under custom_nodes/.", file=sys.stderr)
        return 2

    src = target.read_text(encoding="utf-8")
    if PATCH_MARKER in src:
        print(f"[OK] Patch already applied: {target}")
        return 0

    if TARGET_BLOCK not in src:
        print(f"[ERROR] Expected self.encoder(...) call site not found in {target}.", file=sys.stderr)
        print("        Upstream ComfyUI-WanVideoWrapper may have changed this block.", file=sys.stderr)
        return 3

    patched = HELPER_SNIPPET.lstrip("\n") + src.replace(TARGET_BLOCK, REPLACEMENT_BLOCK, 1)

    if dry_run:
        print(f"[DRY-RUN] Would patch: {target}")
        print("          + Inject _run_encoder_with_hidden_states() forward-hook shim")
        print("          + Route self.encoder(...) through shim to preserve encoder_outputs.hidden_states")
        return 0

    backup = target.with_suffix(target.suffix + ".bak")
    if not backup.exists():
        shutil.copy2(target, backup)
        print(f"[BACKUP] Saved original file to {backup}")

    target.write_text(patched, encoding="utf-8")
    print(f"[PATCHED] Successfully applied Wav2Vec2Encoder forward-hook patch to {target}")
    print("[SDPA]    Launch ComfyUI with --use-pytorch-cross-attention for native Blackwell sm_120 SDPA.")
    return 0


def revert_patch(comfy_dir: pathlib.Path, dry_run: bool = False) -> int:
    target = comfy_dir / TARGET_REL
    backup = target.with_suffix(target.suffix + ".bak")
    if not backup.exists():
        print(f"[ERROR] No backup found at {backup}", file=sys.stderr)
        return 2
    if dry_run:
        print(f"[DRY-RUN] Would restore {backup} -> {target}")
        return 0
    shutil.copy2(backup, target)
    print(f"[REVERTED] Restored original {target} from {backup}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Apply or revert the RTX 5090 / Transformers v5 Wav2Vec2Encoder patch for InfiniteTalk."
    )
    parser.add_argument(
        "--comfy-dir",
        type=pathlib.Path,
        default=pathlib.Path("/workspace/ComfyUI"),
        help="Path to ComfyUI root directory (default: /workspace/ComfyUI)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without modifying any files",
    )
    parser.add_argument(
        "--revert",
        action="store_true",
        help="Restore the original wav2vec2.py from its .bak backup",
    )
    args = parser.parse_args()

    if args.revert:
        return revert_patch(args.comfy_dir, dry_run=args.dry_run)
    return apply_patch(args.comfy_dir, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
