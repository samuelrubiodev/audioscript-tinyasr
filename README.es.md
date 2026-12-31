<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>Español</strong>
</p>

<div align="center">

<img src="src-tauri/icons/128x128@2x.png" width="128" height="128" alt="AudioScript">

<h1>AudioScript · TinyASR</h1>

<p>Convierte el audio del sistema, el audio de aplicaciones y tu micrófono en transcripción y traducción continua en tiempo real para pódcasts, vídeos y reuniones. Derivado de <a href="https://github.com/niyongsheng/AudioScript">AudioScript</a>, evolucionado para usar <strong>TinyASR</strong> como motor principal de reconocimiento de voz, <strong>LMT-60 Fast</strong> (inglés → español por defecto) para traducción local y una vista de lectura continua con tres modos de visualización.</p>

<p>
  <a href="docs/ARCHITECTURE.es.md">Arquitectura</a> ·
  <a href="https://github.com/samuelrubiodev/audioscript-tinyasr/releases">Releases</a>
</p>

<p>
  <img src="https://img.shields.io/badge/macOS-14.2%2B-111111?style=flat-square&logo=apple&logoColor=white" alt="macOS 14.2+">
  <img src="https://img.shields.io/badge/Windows-10%2B-111111?style=flat-square&logo=windows&logoColor=white" alt="Windows 10+">
  <img src="https://img.shields.io/badge/Ubuntu-24%20%28.deb%29-111111?style=flat-square&logo=ubuntu&logoColor=white" alt="Ubuntu 24 (.deb)">
  <img src="https://img.shields.io/badge/Arch%20Linux-PipeWire-111111?style=flat-square&logo=archlinux&logoColor=white" alt="Arch Linux">
  <img src="https://img.shields.io/badge/Tauri-2-24C8DB?style=flat-square&logo=tauri&logoColor=white" alt="Tauri 2">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-555555?style=flat-square" alt="MIT"></a>
</p>

</div>

> **Procedencia y atribución**: Este es un repositorio independiente (no un fork de GitHub) derivado de [niyongsheng/AudioScript](https://github.com/niyongsheng/AudioScript). Se conservan el historial original de Git, la licencia MIT y los avisos de copyright (Copyright © 2026 Nico), manteniendo `upstream` configurado como referencia.

## Características

- **Captura**: audio por aplicación / audio del sistema / micrófono / mezcla de sistema + micrófono (PipeWire / PulseAudio en Linux, WASAPI en Windows, ScreenCaptureKit en macOS).
- **Reconocimiento**: **TinyASR** (Rust nativo, INT4, Silero VAD y detección de fin de turno integrados, Apache-2.0) como motor principal, descargable directamente desde la sección *Modelos* o mediante script. Zipformer (`sherpa-onnx`), X-ASR, Nemotron 3.5 y Qwen3-ASR siguen disponibles como motores secundarios.
- **Traducción**: **LMT-60 Fast** (`NiuTrans/LMT-60-0.6B`, CTranslate2 INT8, inglés → español por defecto) con hilos, precisión y ventana de contexto configurables; LMT-60 High, Opus-MT en ↔ zh y NLLB-200 opcionales; soporte de glosario.
- **Lectura continua y modos de visualización**: prosa fluida en lugar de tarjetas separadas por segmento, desplazamiento automático inteligente, separación de párrafos en pausas largas y tres modos en vivo sin reiniciar: **Solo traducción** (predeterminado), **Bilingüe** y **Solo original**.
- **Gestión de segmentos**: agrupa fragmentos cortos incompletos por pausa, puntuación, cambio de hablante y límites de tamaño/espera, con números de secuencia monotónicos para evitar traducciones tardías fuera de orden.
- **Diagnóstico y pruebas**: **Translation Playground** integrado (reutilizando el modelo en caché) y **comparación de motores ASR** sobre archivos de audio locales.
- **Reuniones**: grabación local WAV a 16 kHz; separación manual de hablantes offline (pyannote segmentation + 3D-Speaker voiceprints), renombrado de hablantes y apertura de grabaciones locales (MP3 / AAC / M4A / FLAC / WAV / OGG).
- **Biblioteca**: cada transcripción se guarda como Markdown en `~/AudioScript`; búsqueda, lectura/edición, renombrado y envío a la papelera del sistema.
- **Diccionario**: diccionario local de huellas vocales y glosario por dirección de traducción.
- **Segundo plano**: icono en la bandeja del sistema, instancia única, inicio automático y prevención de suspensión durante sesiones.
- **Ventana flotante (overlay)**: subtítulos continuos sincronizados con el modo de visualización; nombre de hablante opcional; tamaño de fuente, opacidad, líneas y borde configurable.
- **Internacionalización**: zh-CN / zh-TW / en / ja / ko / fr / de / es / pt-BR / ru / it / id / ar.

## Privacidad

* El reconocimiento de voz, la traducción y la separación de hablantes se ejecutan localmente y funcionan sin conexión.
* Las transcripciones, grabaciones, huellas vocales y glosarios permanecen en tu equipo.
* La telemetría de uso está **desactivada por defecto** en este proyecto derivado (`analyticsEnabled: false`).

## Requisitos

* Ubuntu 24.04 (x64, `.deb`), Arch Linux (PipeWire / Wayland o XWayland), Windows 10+ o macOS 14.2+ en Apple Silicon.
* CPUs x86-64 requieren SSE4.1. La aceleración Intel MKL está activa por defecto en CPUs Intel compatibles; AMD y CPUs sin AVX2 usan automáticamente el backend portable `ruy`.
* La primera versión se ejecuta en **CPU**; `ComputeDevice::{Cpu, Cuda}` está abstraído para futura aceleración GPU (incluida GTX 1660 Super / `sm_75`).

## Instalación en Ubuntu / Debian (`.deb`)

Si hay un paquete `.deb` publicado en [Releases](https://github.com/samuelrubiodev/audioscript-tinyasr/releases):

```bash
sudo apt install ./AudioScript_*_amd64.deb
```

Para compilar el paquete `.deb` tú mismo en Ubuntu 24.04 / Debian:

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config git curl patchelf \
  libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev \
  librsvg2-dev libssl-dev libpipewire-0.3-dev libasound2-dev

npm install
npx tauri build --bundles deb
# Resultado: src-tauri/target/release/bundle/deb/AudioScript_*_amd64.deb
sudo apt install ./src-tauri/target/release/bundle/deb/AudioScript_*_amd64.deb
```

## Compilar desde código fuente

```bash
# Dependencias Ubuntu / Debian: ver sección anterior
# Dependencias Arch Linux:
# sudo pacman -S --needed base-devel cmake pkgconf git rust nodejs npm \
#   webkit2gtk-4.1 gtk3 libpipewire openssl patchelf

npm install                 # dependencias + Zipformer / Silero VAD de respaldo
node scripts/fetch-tinyasr.mjs        # descarga opcional por CLI (también descargable desde Modelos)
node scripts/fetch-mt-model.mjs --lmt-fast   # descarga/conversión opcional de LMT-60 Fast
npx tauri dev               # modo desarrollo
npx tauri build             # empaquetar (deb / appimage / msi / dmg según SO)
```

*(Nota: en Wayland/Hyprland, consulta [docs/ARCHITECTURE.es.md](docs/ARCHITECTURE.es.md) para reglas `windowrulev2` opcionales y respaldo `GDK_BACKEND=x11`.)*

## Contacto del autor original (AudioScript upstream)

- Repositorio original: [niyongsheng/AudioScript](https://github.com/niyongsheng/AudioScript)
- X: [@niyongsheng](https://x.com/niyongsheng)
- E-mail: niyongsheng@Outlook.com

## Licencias

- [MIT](LICENSE) (AudioScript original, Copyright © 2026 Nico)

- [tinyasr](https://github.com/dkaraush/tinyasr) Apache-2.0, [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) Apache-2.0, [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) Apache-2.0, [X-ASR](https://huggingface.co/GilgameshWind/X-ASR-zh-en) Apache-2.0, [Nemotron 3.5 ASR](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) OpenMDW-1.1 (opcional), [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) Apache-2.0, [pyannote segmentation](https://huggingface.co/pyannote/segmentation-3.0) MIT (opcional), [3D-Speaker CAM++](https://github.com/modelscope/3D-Speaker) Apache-2.0 (opcional), [Silero VAD](https://github.com/snakers4/silero-vad) MIT, [CTranslate2](https://github.com/OpenNMT/CTranslate2) MIT, [opus-mt](https://github.com/Helsinki-NLP), [LMT-60](https://huggingface.co/NiuTrans/LMT-60-0.6B) Apache-2.0, [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M) CC-BY-NC-4.0 (opcional), [translation-rs](https://github.com/doom-fish/translation-rs) MIT OR Apache-2.0, [flexaudio](https://crates.io/crates/flexaudio) MIT, [symphonia](https://github.com/pdeljanov/Symphonia) MPL-2.0, [tauri-nspanel](https://github.com/ahkohd/tauri-nspanel) MIT OR Apache-2.0
