# Architecture and Technical Decisions

**English** · [Español](ARCHITECTURE.es.md)

This document describes the evolved architecture of **AudioScript · TinyASR**, how it differs from the upstream [niyongsheng/AudioScript](https://github.com/niyongsheng/AudioScript) project, the key engineering decisions, and the technical status of each subsystem.

## 1. Architecture Overview

```text
┌──────────────────────────────────────────────────────────────────────┐
│ Audio Capture (flexaudio: Mic / Loopback / Mix / App)                │
│ Linux: PipeWire / PulseAudio · Windows: WASAPI/cpal · macOS: SCKit   │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ PCM f32 16 kHz mono
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ ASR Engine Trait (src-tauri/src/asr/mod.rs)                          │
│  • Primary: TinyAsrAdapter (dkaraush/tinyasr, pure Rust, INT4)       │
│    - Streaming + full-context second pass (beam=4)                   │
│    - Integrated Silero VAD + end-of-turn head                        │
│  • Secondary: StreamingAdapter (sherpa-onnx Zipformer / X-ASR)       │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ TranscriptSegment (Partial / Final)
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ SessionCore + SegmentManager (src-tauri/src/segment_manager.rs)      │
│  • Separates partial state (never translated) from committed text    │
│  • Groups short fragments by pause, punctuation, and speaker         │
│  • Length cap (220 chars) and max wait timeout (2500 ms)             │
│  • Sliding context window (0..4 previous sentences)                  │
│  • Monotonic sequence numbers (drops late out-of-order results)      │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ Job (seq, segment_id, grouped_ids, context)
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Translator Trait + Shared Cache (src-tauri/src/translate/)           │
│  • Primary: LmtTranslator (NiuTrans/LMT-60-0.6B, CT2 Generator)      │
│    - Default direction: English → Spanish                            │
│    - Configurable precision: int8-float32 / int8 / int8-float16 /    │
│      float16 / auto / float32                                        │
│    - Device abstraction: ComputeDevice::{Cpu, Cuda} (opt-in CUDA)    │
│    - Configurable threads (1..16) and safe AMD/ruy CPU backend       │
│  • Shared with Translation Playground (zero duplicate model loads)   │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ Tauri Events (transcript://segments, display://mode)
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Continuous Transcript UI (React 19 + Tauri 2)                        │
│  • ContinuousTranscript (src/ui/ContinuousTranscript.tsx)            │
│  • Continuous prose flow (paragraph breaks only on pauses >= 3 s)    │
│  • 3 instant modes: Translation / Bilingual / Original               │
│  • Main window + floating overlay kept in sync                       │
└──────────────────────────────────────────────────────────────────────┘
```

## 2. Native TinyASR Integration

- **Implementation**: `dkaraush/tinyasr` (commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`), pure Rust library with zero external dependencies (`#![deny(unsafe_code)]`), **Apache-2.0** license.
- **Models**: `TelegramMessenger/TinyASR` on Hugging Face (**Apache-2.0** license). Default bundle: `en-es-it-pt.tzf` (~32 MiB gzipped) + `silero_vad.onnx` (~1.9 MiB gzipped).
- **Why a dedicated worker (`tinyasr-worker`)**: `tinyasr::Session<'m>` borrows `&'m Models`. Hosting both `Models` and `Session` on a dedicated thread completely avoids `unsafe`, avoids self-referential structs, and keeps the audio capture thread non-blocking.
- **Event mapping**:
  - `Event::Partial { open, tail }`: merged respecting `word.join` and emitted with a persistent UUID (`open_id`).
  - `Event::Commit(words)`: reuses `open_id` when promoting a partial to final, preventing duplicates and preserving ID continuity.
  - `Event::Replace(words)`: logged at debug level; previously frozen historical segments are never overwritten retroactively.
  - `Event::Eou { at, p }`: logged for end-of-turn diagnostics.
- **Secondary engine**: `sherpa-onnx` Zipformer remains available under `EngineType::LocalStreaming` for comparison and fallback.

## 3. LMT-60 Fast Translation Engine

- **Model**: `NiuTrans/LMT-60-0.6B` (Qwen3-based decoder-only architecture, **Apache-2.0** license).
- **Inference**: `ct2rs::Generator` (CTranslate2) with INT8 quantization (`INT8_FLOAT32` by default). Uses AudioScript's `ctranslate2-rs` fork (`samuelrubiodev/ctranslate2-rs` @ `dfe6c6b8`, branch `cuda-thrust-cccl-2.7.0`), pinning `samuelrubiodev/CTranslate2` @ `b4e743dd` to preserve the runtime `mkl_malloc` fix on AMD / non-AVX2 CPUs (reference hardware: AMD Ryzen 5 3600), CCCL 2.7.0 (`third_party/thrust`), and the TU116/TU117 Tensor Core PCI exception table.
- **Context**: When `contextWindow > 0`, the prompt includes a bounded block (`MAX_CONTEXT_CHARS = 280`) of the latest committed sentences to improve terminology and pronoun consistency without spiking CPU latency. When `contextWindow = 0`, it uses the exact canonical LMT-60 SFT prompt.
- **Shared cache**: Both live sessions and the `Translation Playground` obtain the translator via `session::shared_translator()`, preventing duplicate model loads in RAM/VRAM. The cache key includes `engine`, `mt_tier`, `source_lang`, `target_lang`, `device`, `precision`, and `max_threads`.

## 4. Segment Grouping and Strict Ordering

`SegmentManager` (`src-tauri/src/segment_manager.rs`) decouples speech cadence from ASR chunking:

1. `Partial` drafts never enter the translation queue.
2. Consecutive `Final` fragments from the same speaker are merged when the pause is `<= merge_pause_ms` (default `1200 ms`), the previous fragment does not end in terminal punctuation (`. ? ! 。 ？ ！ …`), and the combined length stays within `220` characters.
3. A logical timer (`flush_expired`) driven from the audio loop forces dispatch after `max_wait_ms` (`2500 ms`) so an unpunctuated sentence is never stuck.
4. Each job receives a monotonic sequence number (`seq`). `SessionCore::on_translation_sequenced()` drops any result with `seq < last_applied_seq`, preventing late responses from appearing out of order.
5. Pauses `>= 3000 ms` or speaker changes create a visual paragraph break in the continuous reading view.

## 5. Opt-in CUDA Backend (LMT-60)

CPU-only remains the default build (`cuda` is not in default features). When compiled with `--features cuda` (see [cuda_linux.md](cuda_linux.md) for Linux setup and `scripts/build-cuda.fish`):

- `ComputeDevice::{Cpu, Cuda}` and `ComputePrecision::{Auto, Int8, Int8Float32, Int8Float16, Float16, Float32}` in `src-tauri/src/config/mod.rs`.
- `translate::validate_compute_device()` and `translate::validate_compute_precision()` reject unavailable devices or CPU-unsupported precisions (`float16`, `int8-float16`) explicitly with no silent CPU fallback.
- `translate::probe_cuda()` checks `ct2rs::sys::get_device_count(CUDA)`, GPU metadata, and dynamic `libcublas.so.12` loading (`dlopen`), exposed to the frontend via `app_info`.
- **Validated target hardware**: NVIDIA GeForce **GTX 1660 SUPER (6 GB VRAM, Turing `sm_75`, PCI `10DE:21C4`)** using CUDA Toolkit 12.8.1 and GCC 14.
  - Because `TU116`/`TU117` (`sm_75`) physically omit Tensor Cores while keeping native INT8 DP4A, our `CTranslate2` fork checks 38 verified PCI IDs (`pci.ids 2026.12.03`) so `gpu_has_fp16_tensor_cores()` and `gpu_has_int8_tensor_cores()` return `false` while `gpu_supports_int8()` stays `true` and `ComputeType::AUTO` selects `int8_float32`.
- **Scope**: `ComputeDevice::Cuda` is wired for **LMT-60** (`src-tauri/src/translate/lmt.rs`). `local_nmt` and `nllb` still reject `Cuda` explicitly. `tinyasr`, ASR, and VAD always run on CPU (where `tinyasr` SIMD x86_64 kernels already run tens of times faster than real time on a Ryzen 5 3600).
- **Single-terminal development & release embedding**: `scripts/build-cuda.fish --dev` runs Tauri (`beforeDevCommand: pnpm dev`) with the isolated CUDA environment and `LD_LIBRARY_PATH`; `--release` enables `tauri/custom-protocol` so `dist/` is embedded without needing a Vite server.

## 6. Floating Overlay on Wayland / Hyprland / XWayland

On Linux, Tauri uses GTK3 + WebKit2GTK:

- Under **native Wayland**, the protocol does not allow clients to position themselves globally or force `always-on-top` over other compositors.
- On **Hyprland**, add explicit rules in `~/.config/hypr/hyprland.conf` to keep the overlay floating, pinned, and unfocused:

```ini
windowrulev2 = float, class:^(AudioScript|audioscript)$
windowrulev2 = pin, title:^(overlay)$
windowrulev2 = nofocus, title:^(overlay)$
windowrulev2 = noborder, title:^(overlay)$
windowrulev2 = noblur, title:^(overlay)$
```

- If `set_ignore_cursor_events` is not fully supported under native Wayland on your compositor, launch the app with `GDK_BACKEND=x11` (XWayland) for click-through and exact positioning.

## 7. Licenses and Attribution

| Component | License | Source |
| --- | --- | --- |
| Original codebase | MIT | [niyongsheng/AudioScript](https://github.com/niyongsheng/AudioScript) (Copyright © 2026 Nico) |
| `tinyasr` ASR engine | Apache-2.0 | [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) |
| TinyASR models | Apache-2.0 | [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) |
| Silero VAD | MIT | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) |
| LMT-60-0.6B model | Apache-2.0 | [NiuTrans/LMT-60-0.6B](https://huggingface.co/NiuTrans/LMT-60-0.6B) |
| CTranslate2 | MIT | [OpenNMT/CTranslate2](https://github.com/OpenNMT/CTranslate2) |
| sherpa-onnx (secondary) | Apache-2.0 | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) |
| NLLB-200 (optional) | CC-BY-NC-4.0 | [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) (non-commercial) |

Model weights are not redistributed in this repository; they are downloaded locally on demand using the included scripts.
