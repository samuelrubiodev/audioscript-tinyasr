# Arquitectura y decisiones técnicas

[English](ARCHITECTURE.md) · **Español**

Este documento describe la arquitectura evolucionada de **AudioScript · TinyASR**, sus diferencias frente al proyecto original [niyongsheng/AudioScript](https://github.com/niyongsheng/AudioScript), las decisiones clave de ingeniería y el estado técnico actual de cada subsistema.

## 1. Visión general de la arquitectura

```text
┌──────────────────────────────────────────────────────────────────────┐
│ Audio Capture (flexaudio: Mic / Loopback / Mix / App)                │
│ Linux: PipeWire / PulseAudio · Windows: WASAPI/cpal · macOS: SCKit   │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ PCM f32 16 kHz mono
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ ASR Engine Trait (src-tauri/src/asr/mod.rs)                          │
│  • Principal: TinyAsrAdapter (dkaraush/tinyasr, Rust puro, INT4)     │
│    - Streaming + segunda pasada con contexto completo (beam=4)       │
│    - Silero VAD integrado + end-of-turn head                         │
│  • Secundario: StreamingAdapter (sherpa-onnx Zipformer / X-ASR)      │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ TranscriptSegment (Partial / Final)
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ SessionCore + SegmentManager (src-tauri/src/segment_manager.rs)      │
│  • Separa estado parcial (nunca se traduce) de confirmado            │
│  • Agrupa fragmentos cortos por pausa, puntuación y hablante         │
│  • Tope de tamaño (220 chars) y tiempo de espera (2500 ms)           │
│  • Ventana de contexto deslizante (0..4 frases previas)              │
│  • Números de secuencia monotónicos (descarta traducciones tardías)  │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ Job (seq, segment_id, grouped_ids, context)
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Translator Trait + Cache Compartida (src-tauri/src/translate/)       │
│  • Principal: LmtTranslator (NiuTrans/LMT-60-0.6B, CT2 Generator)    │
│    - Dirección inicial: English → Spanish                            │
│    - Precisión configurable: int8-float32 / int8 / int8-float16 /    │
│      float16 / auto / float32                                        │
│    - Dispositivo abstraído: ComputeDevice::{Cpu, Cuda} (CUDA opt-in) │
│    - Hilos configurables (1..16) y backend AMD/ruy seguro            │
│  • Compartida con Translation Playground (cero cargas duplicadas)    │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ Eventos Tauri (transcript://segments, display://mode)
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Presentación de texto continuo (React 19 + Tauri 2)                  │
│  • ContinuousTranscript (src/ui/ContinuousTranscript.tsx)            │
│  • Flujo de prosa continua (párrafos solo ante pausas >= 3 s)        │
│  • 3 modos instantáneos: Traducción / Bilingüe / Original            │
│  • Ventana principal + Overlay flotante sincronizados                │
└──────────────────────────────────────────────────────────────────────┘
```

## 2. Integración nativa de TinyASR

- **Implementación real**: `dkaraush/tinyasr` (commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`), biblioteca Rust pura sin dependencias externas (`#![deny(unsafe_code)]`), licencia **Apache-2.0**.
- **Modelos**: `TelegramMessenger/TinyASR` en Hugging Face (licencia **Apache-2.0**). Paquete inicial: `en-es-it-pt.tzf` (~32 MiB gzipped) + `silero_vad.onnx` (~1.9 MiB gzipped).
- **Por qué un worker dedicado (`tinyasr-worker`)**: `tinyasr::Session<'m>` toma una referencia prestada a `&'m Models`. Al alojar `Models` y `Session` en un hilo dedicado, el adaptador evita completamente `unsafe`, evita estructuras autoreferenciales y no bloquea el hilo de captura de audio.
- **Mapeo de eventos**:
  - `Event::Partial { open, tail }`: se combina respetando `word.join` y se emite con un UUID persistente (`open_id`).
  - `Event::Commit(words)`: reutiliza el `open_id` cuando promueve un parcial a definitivo, eliminando duplicaciones y garantizando continuidad de ID.
  - `Event::Replace(words)`: se registra en debug; los segmentos históricos ya congelados nunca se sobrescriben retroactivamente.
  - `Event::Eou { at, p }`: se registra para diagnóstico de fin de turno.
- **Motor secundario**: `sherpa-onnx` Zipformer permanece disponible bajo `EngineType::LocalStreaming` para comparación y respaldo.

## 3. Motor de traducción LMT-60 Fast

- **Modelo**: `NiuTrans/LMT-60-0.6B` (arquitectura decoder-only basada en Qwen3, licencia **Apache-2.0**).
- **Inferencia**: `ct2rs::Generator` (CTranslate2) con cuantización INT8 (`INT8_FLOAT32` por defecto). Reutiliza el fork `samuelrubiodev/ctranslate2-rs` @ `dfe6c6b8` (rama `cuda-thrust-cccl-2.7.0`), que fija `samuelrubiodev/CTranslate2` @ `b4e743dd` para conservar el fix de `mkl_malloc` en runtime en CPUs AMD / sin AVX2 (hardware de referencia: AMD Ryzen 5 3600), CCCL 2.7.0 (`third_party/thrust`) y la tabla de excepciones PCI de Tensor Cores para TU116/TU117.
- **Contexto**: Cuando `contextWindow > 0`, el prompt incluye un bloque acotado (`MAX_CONTEXT_CHARS = 280`) con las últimas frases confirmadas para mejorar consistencia terminológica y pronominal sin disparar la latencia en CPU. Cuando `contextWindow = 0`, usa exactamente el prompt canónico de SFT de LMT-60.
- **Caché compartida**: Tanto la sesión en directo como el `Translation Playground` solicitan el traductor mediante `session::shared_translator()`, evitando cargar dos veces el modelo en RAM/VRAM. La clave de caché incluye `engine`, `mt_tier`, `source_lang`, `target_lang`, `device`, `precision` y `max_threads`.

## 4. Agrupación de segmentos y orden estricto

`SegmentManager` (`src-tauri/src/segment_manager.rs`) desacopla el discurso de la mecánica del ASR:

1. Los borradores `Partial` jamás entran en la cola de traducción.
2. Fragmentos `Final` consecutivos del mismo hablante se agrupan cuando la pausa es `<= merge_pause_ms` (por defecto `1200 ms`), el fragmento previo no termina en puntuación final (`. ? ! 。 ？ ！ …`) y la longitud total no supera `220` caracteres.
3. Un temporizador lógico (`flush_expired`) ejecutado desde el bucle de audio fuerza el envío tras `max_wait_ms` (`2500 ms`) para que una frase sin puntuación nunca quede retenida.
4. Cada trabajo recibe un número de secuencia monotónico (`seq`). `SessionCore::on_translation_sequenced()` descarta cualquier resultado con `seq < last_applied_seq`, evitando que respuestas tardías aparezcan fuera de orden.
5. Las pausas `>= 3000 ms` o los cambios de hablante producen una ruptura de párrafo visual en la interfaz de lectura continua.

## 5. Backend CUDA opt-in (LMT-60)

La compilación CPU-only sigue siendo la predeterminada (`cuda` no está en `default`). Cuando se compila con `--features cuda` (ver [cuda_linux.es.md](cuda_linux.es.md) para Linux y `scripts/build-cuda.fish`):

- `ComputeDevice::{Cpu, Cuda}` y `ComputePrecision::{Auto, Int8, Int8Float32, Int8Float16, Float16, Float32}` en `src-tauri/src/config/mod.rs`.
- `translate::validate_compute_device()` y `translate::validate_compute_precision()` rechazan explícitamente dispositivos no disponibles o precisiones no admitidas en CPU (`float16`, `int8-float16`), sin fallback silencioso a CPU.
- `translate::probe_cuda()` comprueba `ct2rs::sys::get_device_count(CUDA)`, metadatos de GPU y carga dinámica de `libcublas.so.12` (`dlopen`), expuesto al frontend mediante `app_info`.
- **Hardware objetivo validado**: NVIDIA GeForce **GTX 1660 SUPER (6 GB VRAM, Turing `sm_75`, PCI `10DE:21C4`)** con CUDA Toolkit 12.8.1 y GCC 14.
  - Como `TU116`/`TU117` (`sm_75`) carecen físicamente de Tensor Cores pero mantienen INT8 DP4A nativo, nuestro fork de `CTranslate2` comprueba 38 IDs PCI verificados (`pci.ids 2026.12.03`) para que `gpu_has_fp16_tensor_cores()` y `gpu_has_int8_tensor_cores()` devuelvan `false`, `gpu_supports_int8()` siga siendo `true` y `ComputeType::AUTO` elija `int8_float32`.
- **Alcance**: `ComputeDevice::Cuda` está cableado para **LMT-60** (`src-tauri/src/translate/lmt.rs`). `local_nmt` y `nllb` siguen rechazando `Cuda` explícitamente. `tinyasr`, ASR y VAD se ejecutan siempre en CPU (donde los kernels SIMD x86_64 de `tinyasr` ya corren decenas de veces más rápido que tiempo real en un Ryzen 5 3600).
- **Desarrollo en una terminal y empaquetado release**: `scripts/build-cuda.fish --dev` lanza Tauri (`beforeDevCommand: pnpm dev`) con el entorno CUDA aislado y `LD_LIBRARY_PATH`; `--release` activa `tauri/custom-protocol` para embeber `dist/` sin depender de Vite.

## 6. Ventana flotante en Wayland / Hyprland / XWayland

En Linux, Tauri utiliza GTK3 + WebKit2GTK:

- En **Wayland nativo**, el protocolo no permite que un cliente se posicione globalmente ni fuerce `always-on-top` sobre otros compositores.
- En **Hyprland**, añade reglas explícitas en `~/.config/hypr/hyprland.conf` para mantener el overlay flotante, fijado y sin foco:

```ini
windowrulev2 = float, class:^(AudioScript|audioscript)$
windowrulev2 = pin, title:^(overlay)$
windowrulev2 = nofocus, title:^(overlay)$
windowrulev2 = noborder, title:^(overlay)$
windowrulev2 = noblur, title:^(overlay)$
```

- Si `set_ignore_cursor_events` no tiene soporte completo bajo Wayland nativo en tu compositor, ejecuta la aplicación con `GDK_BACKEND=x11` (XWayland) para click-through y posicionamiento exacto.

## 7. Licencias y atribución

| Componente | Licencia | Origen |
| --- | --- | --- |
| Código base original | MIT | [niyongsheng/AudioScript](https://github.com/niyongsheng/AudioScript) (Copyright © 2026 Nico) |
| Motor ASR `tinyasr` | Apache-2.0 | [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) |
| Modelos TinyASR | Apache-2.0 | [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) |
| Silero VAD | MIT | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) |
| Modelo LMT-60-0.6B | Apache-2.0 | [NiuTrans/LMT-60-0.6B](https://huggingface.co/NiuTrans/LMT-60-0.6B) |
| CTranslate2 | MIT | [OpenNMT/CTranslate2](https://github.com/OpenNMT/CTranslate2) |
| sherpa-onnx (secundario) | Apache-2.0 | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) |
| NLLB-200 (opcional) | CC-BY-NC-4.0 | [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) (no comercial) |

Los pesos de los modelos no se redistribuyen dentro de este repositorio; se descargan localmente bajo demanda mediante los scripts incluidos.
