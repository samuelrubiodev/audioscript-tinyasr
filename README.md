# AudioScript · TinyASR

Aplicación de escritorio de transcripción y traducción en tiempo real **100 % local**, evolucionada a partir de [niyongsheng/AudioScript](https://github.com/niyongsheng/AudioScript).

Sustituye el flujo centrado en bloques/Zipformer por una arquitectura modular basada en **TinyASR** (motor principal nativo en Rust), **LMT-60 Fast** (traducción local inglés → español mediante CTranslate2 INT8) y una **visualización de lectura continua** pensada para sesiones prolongadas.

> **Procedencia y atribución**: Este repositorio es un repositorio Git independiente (no un fork de GitHub) que conserva el historial original y los avisos de copyright/licencia MIT de [AudioScript](https://github.com/niyongsheng/AudioScript) (Copyright © 2026 Nico). El remoto `upstream` apunta al repositorio original para referencia y consultas futuras.

---

## Diferencias principales respecto a AudioScript

| Área | AudioScript original | Este proyecto |
| --- | --- | --- |
| Motor ASR principal | Zipformer (`sherpa-onnx`) | **TinyASR** nativo en Rust (INT4, Silero VAD y end-of-turn head, Apache-2.0). Zipformer queda como motor secundario. |
| Motor MT predeterminado | OPUS-MT (`en ↔ zh`) | **LMT-60 Fast** (`NiuTrans/LMT-60-0.6B`, CT2 INT8, `en → es` por defecto, preparado para más idiomas). |
| Gestión de segmentos | Cada segmento final se traduce por separado | **SegmentManager**: agrupa fragmentos cortos, respeta pausas/puntuación/hablantes, aplica ventana de contexto y garantiza orden por secuencia monotónica. |
| Visualización | Lista de bloques separados | **Lectura continua** (`ContinuousTranscript`): prosa fluida, ajuste automático al ancho, scroll inteligente, párrafos solo en pausas largas (`>= 3 s`). |
| Modos de vista | Solo bilingüe (original arriba) | **3 modos instantáneos sin reiniciar**: Solo traducción (predeterminado), Bilingüe (traducción prioritaria) y Solo original. |
| Diagnóstico | Solo CLI `bench` | **Translation Playground** y **Comparación de motores ASR** integrados en la sección *Pruebas*, reutilizando la caché del modelo. |
| GPU futura | Solo CPU fijo | Abstracción `ComputeDevice::{Cpu, Cuda}` y `ComputePrecision` lista para futura aceleración (p. ej. GTX 1660 Super / `sm_75`). |

---

## Características principales

- **Ejecución local y sin nube**: reconocimiento, detección de voz y traducción corren en tu máquina.
- **Captura flexible** (heredada de AudioScript / `flexaudio`): sonido del sistema, micrófono, mezcla simultánea y captura por aplicación (en plataformas soportadas).
- **Lectura continua**: ventana principal y overlay flotante sincronizados mediante el evento `display://mode`.
- **Control de recursos**: hilos configurables para ASR y traducción, precisión selectable (`int8-float32`, `int8`, `auto`, `float32`) y ventana de contexto configurable (`0–4`).
- **Privacidad**: telemetría desactivada por defecto (`analytics_enabled: false`).
- **Herramientas de desarrollo**: prueba manual de traducción con latencia real en ms y comparación de motores ASR sobre el mismo archivo de audio.

---

## Arquitectura

Consulta el diseño detallado, el diagrama de flujo y las decisiones técnicas en [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Módulos principales en `src-tauri/src/`:

- `asr/tinyasr_engine.rs` — Adaptador principal TinyASR (`AsrEngine` + `TinyAsrSliceDecoder`).
- `asr/streaming.rs` — Motor secundario `sherpa-onnx` Zipformer / X-ASR / Nemotron.
- `translate/lmt.rs` — Motor LMT-60 Fast/High con soporte de contexto, precisión, hilos y validación de dispositivo.
- `segment_manager.rs` — Agrupación de fragmentos, ventana de contexto, detección de párrafos y control de orden monotónico.
- `session_core.rs` — Máquina de estados de la sesión (parcial / confirmado / traducido).
- `playground.rs` — Backend de *Translation Playground* y comparación ASR.
- `audio/` — Captura de audio multiplataforma (`flexaudio`).
- `overlay/` — Gestión de la ventana flotante de subtítulos.

---

## Requisitos e instalación en Linux (Arch Linux / PipeWire / Wayland)

### Dependencias del sistema

```bash
sudo pacman -S --needed base-devel cmake pkgconf git rust nodejs npm \
  webkit2gtk-4.1 gtk3 libpipewire openssl patchelf
```

(Opcional: instala `pnpm` si quieres usar exactamente el gestor del `package.json`: `npm i -g pnpm`.)

### Clonar y configurar modelos

```bash
git clone https://github.com/samuelrubiodev/audioscript-tinyasr.git
cd audioscript-tinyasr
npm install

# 1. Descargar TinyASR (en/es/it/pt + Silero VAD, ~34 MiB comprimido)
node scripts/fetch-tinyasr.mjs

# Otros paquetes opcionales de TinyASR:
# node scripts/fetch-tinyasr.mjs --pack=fr-de
# node scripts/fetch-tinyasr.mjs --pack=zh --para --lid

# 2. Descargar y convertir LMT-60 Fast (0.6B) a CTranslate2 INT8
node scripts/fetch-mt-model.mjs --lmt-fast
```

### Ejecutar en desarrollo / compilar

```bash
npx tauri dev
# o compilar en release:
npx tauri build
```

### Notas para Wayland e Hyprland

En Wayland nativo los compositores gestionan la posición y fijación de ventanas. En **Hyprland**, puedes añadir estas reglas en `~/.config/hypr/hyprland.conf`:

```ini
windowrulev2 = float, class:^(AudioScript|audioscript)$
windowrulev2 = pin, title:^(overlay)$
windowrulev2 = nofocus, title:^(overlay)$
windowrulev2 = noborder, title:^(overlay)$
windowrulev2 = noblur, title:^(overlay)$
```

Si tu compositor no permite *click-through* bajo Wayland nativo, inicia con `GDK_BACKEND=x11` (XWayland).

---

## Instalación en Windows

1. Instala **Visual Studio Build Tools** (C++ desktop workload), **CMake**, **Rust** (`rustup`), **Node.js** y **WebView2**.
2. Clona el repositorio y ejecuta `npm install`.
3. Descarga los modelos:
   ```powershell
   node scripts/fetch-tinyasr.mjs
   node scripts/fetch-mt-model.mjs --lmt-fast
   ```
4. Ejecuta `npx tauri dev` o `npx tauri build`.

Nota: la captura multicanal de micrófono y la compatibilidad con rutas `\\?\` (mediante `dunce`) se heredan directamente de AudioScript.

---

## Configuración de modelos y almacenamiento

Los modelos se buscan en este orden:

1. Variable de entorno `AUDIOSCRIPT_MODEL_DIR` (si se define).
2. Recursos empaquetados del bundle.
3. Árbol de desarrollo `src-tauri/assets/models/`:
   - `asr-tinyasr/` → `en-es-it-pt.tzf`, `silero_vad.onnx` (opcional: `tinypar.tpar`).
   - `mt-lmt-fast/` → `model.bin`, `tokenizer.json`, `config.json`, `vocabulary.json`.
4. Directorio local de usuario (`~/.local/share/com.audioscript.desktop/models/` en Linux) o carpeta personalizada en ajustes.

---

## Uso de Translation Playground y comparación ASR

Abre la sección **Pruebas** en la barra lateral:

- **Translation Playground**: introduce texto manualmente, elige par de idiomas (inicial: `en → es`), contexto opcional, precisión e hilos CPU. Ejecuta LMT-60 Fast reutilizando la instancia en caché y muestra la latencia real en milisegundos.
- **Comparación de motores ASR**: elige un archivo `.wav`/`.mp3`/`.flac`/`.ogg`/`.m4a`, selecciona **TinyASR** y/o **Zipformer (secundario)** y compara transcripción, latencia, RTF y uso máximo de memoria (RSS en Linux).

---

## Solución de problemas

- **`TinyASR model files missing`**: ejecuta `node scripts/fetch-tinyasr.mjs` para descargar y descomprimir `en-es-it-pt.tzf` y `silero_vad.onnx`.
- **Sin audio del sistema en Linux**: comprueba con `pactl list short sources` que PipeWire/PulseAudio exponga un monitor de salida y selecciona ese dispositivo en **Audio**.
- **Error `CUDA acceleration is not enabled in this CPU build`**: selecciona **CPU** como dispositivo de cómputo en *Pruebas* / configuración. CUDA está abstraído para futuras versiones.
- **Traducción lenta en CPU AMD (p. ej. Ryzen 5 3600)**: CTranslate2 usa automáticamente `ruy` en lugar de MKL; prueba ajustar `Hilos MT` (4–6 suele ir bien en un 6c/12t) o cambiar la precisión entre `int8-float32` e `int8`.

---

## Licencias

- **Código del proyecto**: [MIT](LICENSE) (heredado de [niyongsheng/AudioScript](https://github.com/niyongsheng/AudioScript), Copyright © 2026 Nico).
- **TinyASR (biblioteca y modelos)**: Apache-2.0 — [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) / [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR).
- **Silero VAD**: MIT — [snakers4/silero-vad](https://github.com/snakers4/silero-vad).
- **LMT-60-0.6B**: Apache-2.0 — [NiuTrans/LMT-60-0.6B](https://huggingface.co/NiuTrans/LMT-60-0.6B).
- **CTranslate2**: MIT — [OpenNMT/CTranslate2](https://github.com/OpenNMT/CTranslate2).
- **sherpa-onnx (secundario)**: Apache-2.0 — [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).
- **NLLB-200 (opcional)**: CC-BY-NC-4.0 (solo uso no comercial).
