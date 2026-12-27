# NemoChonk Phase 3: Direct Pixtral Vision & KLD-0 Parity Audit

## Direct `.safetensors` Pixtral Vision Encoder (`src/models/nemochonk/vision.cpp`)

- **Zero conversion & zero on-load weight quantization:** `ImageEncoder::stage(...)` loads `vision_encoder.*`, `patch_merger.*`, and `vision_language_adapter.*` directly from unmodified Hugging Face `.safetensors` shards in native BF16 (with norms/patch_conv widened to F32).
- **Zero idle VRAM:** Staged weights live in page-locked host RAM (`cudaHostAllocPortable`). During an image encode, layers stream through VRAM using temporary workspace borrowed from `ExpertVramCache` (`region_bytes()`) and return it before decode starts.
- **RGBA transparent background compositing:** `ImageEncoder::encode(...)` extracts PNG alpha channels via `vision::decode_image(...)` and composites transparent pixels over white (`(s * a + 255 * (255 - a) + 127) / 255`), matching PIL paste semantics for OCR of transparent-background PNGs.

## Transform Classification

- **Bit-exact repack:** None (BF16 weights staged verbatim; norms/patch_conv widened exactly to F32).
- **Speculative-only:** NemoChonk MTP / DFlash 2 drafters (verified by unmodified target logits with exact target verification).
- **Lossy / approximate:** Not part of the core contract; any such mode belongs in a plugin, not a core flag.

## Verification & Hardware Parity Protocol

1. **Preprocessing & RGBA compositing (`nemochonk_vision_test`):** Verified against `mistral_common` 1.13.1 `ImageEncoder` across three synthetic resolutions (`61x37`, `900x300`, `2000x1000`) plus RGBA white-background compositing.
2. **End-to-end RGBA `"MoEngine"` OCR check:** `tools/nemochonk_vision_ocr_check.py` generates a deterministic transparent-background RGBA PNG of `"MoEngine"` and asserts exact OCR recognition against `/v1/chat/completions`. The native server integration is covered by `tests/server/server_test.cpp`; run it with `ctest --test-dir build --output-on-failure -R server`.
3. **Blackwell (`sm_120`) KLD-0 live hardware run:** Run `tools/nemochonk_vision_ocr_check.py --url http://127.0.0.1:8080 --model nemochonk` and `tools/ci/vllm_parity_gate.py` under default faithful flags (`--kv-cache-dtype auto`; disk conversation cache off by default with `--conversation-cache-disk-mib 0`) inside a maintenance window guarded by `trap 'sudo systemctl start moengine.service' EXIT`.
