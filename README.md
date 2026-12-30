<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.es.md">Español</a>
</p>

<div align="center">

<img src="src-tauri/icons/128x128@2x.png" width="128" height="128" alt="AudioScript">

<h1>AudioScript · TinyASR</h1>

<p>Turn system audio, app audio, and your microphone into live, continuous transcription and translation for foreign podcasts, videos, and meetings. Derived from <a href="https://github.com/niyongsheng/AudioScript">AudioScript</a>, evolved to use <strong>TinyASR</strong> as the primary speech recognition engine, <strong>LMT-60 Fast</strong> (English → Spanish default) for local translation, and a continuous reading view with three live display modes.</p>

<p>
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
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

> **Origin & Attribution**: This is an independent repository (not a GitHub fork) derived from [niyongsheng/AudioScript](https://github.com/niyongsheng/AudioScript). Original Git history, MIT license, and copyright notices (Copyright © 2026 Nico) are preserved, and `upstream` remains configured for reference.

## Features

- **Capture**: per-app audio / system audio / microphone / system + microphone mixed (PipeWire / PulseAudio on Linux, WASAPI on Windows, ScreenCaptureKit on macOS).
- **Recognition**: **TinyASR** (native Rust, INT4, built-in Silero VAD & end-of-turn head, Apache-2.0) as the primary engine, downloadable directly from the Models page or via script. Zipformer (`sherpa-onnx`), X-ASR, Nemotron 3.5, and Qwen3-ASR remain available as secondary engines.
- **Translation**: **LMT-60 Fast** (`NiuTrans/LMT-60-0.6B`, CTranslate2 INT8, English → Spanish default) with configurable threads, precision, and sliding context window; optional LMT-60 High, Opus-MT en ↔ zh, and NLLB-200; glossary terms enforced.
- **Continuous Reading & Display Modes**: flowing prose instead of isolated per-segment cards, smart auto-scroll, paragraph breaks on long pauses, and three live modes switched without restart: **Translation only** (default), **Bilingual**, and **Original only**.
- **Segment Management**: groups short incomplete fragments by pause, punctuation, speaker turns, and size/wait limits with monotonic sequence ordering so late translations never arrive out of order.
- **Diagnostics & Testing**: built-in **Translation Playground** (reusing the cached model) and **ASR Engine Comparison** on local audio files.
- **Meeting**: local 16 kHz WAV recording; manual offline voice separation (pyannote segmentation + 3D-Speaker voiceprints), rename speakers to remember their voiceprints, optional speaker names in the overlay; open local recordings (MP3 / AAC / M4A / FLAC / WAV / OGG) to transcribe and process.
- **Library**: every transcript is saved as Markdown under `~/AudioScript`; search, read or edit the Markdown source, rename titles, and delete to the system trash.
- **Dictionary**: local voiceprint dictionary and per-direction glossary that pins translations in live and post-meeting translation.
- **Background**: tray-resident, closing the window does not quit, single instance, launch at login, prevents idle sleep during sessions.
- **Overlay**: continuous subtitle window synced live with the display mode; optional speaker names; adjustable font size, opacity, line count, and flowing border.
- **Internationalization**: zh-CN / zh-TW / en / ja / ko / fr / de / es / pt-BR / ru / it / id / ar.

## Privacy

* Speech recognition, translation, and speaker separation run entirely on-device and work offline.
* Transcripts, meeting recordings, voiceprints, and glossaries stay local.
* Usage analytics are **disabled by default** in this derivative (`analyticsEnabled: false`).

## Requirements

* Ubuntu 24.04 (x64, `.deb`), Arch Linux (PipeWire / Wayland or XWayland), Windows 10+, or macOS 14.2+ on Apple Silicon.
* x86-64 CPUs need SSE4.1. Intel MKL acceleration is on by default on compatible Intel CPUs; AMD and CPUs without AVX2 automatically use the portable `ruy` backend.
* Initial execution uses **CPU**; `ComputeDevice::{Cpu, Cuda}` is abstracted for future GPU support (including GTX 1660 Super / `sm_75`).

## Install on Ubuntu / Debian (`.deb`)

If a `.deb` package is available under [Releases](https://github.com/samuelrubiodev/audioscript-tinyasr/releases):

```bash
sudo apt install ./AudioScript_*_amd64.deb
```

To build the `.deb` package yourself on Ubuntu 24.04 / Debian:

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config git curl patchelf \
  libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev \
  librsvg2-dev libssl-dev libpipewire-0.3-dev libasound2-dev

npm install
npx tauri build --bundles deb
# Output: src-tauri/target/release/bundle/deb/AudioScript_*_amd64.deb
sudo apt install ./src-tauri/target/release/bundle/deb/AudioScript_*_amd64.deb
```

## Build from Source

```bash
# Ubuntu / Debian build deps: see section above
# Arch Linux build deps:
# sudo pacman -S --needed base-devel cmake pkgconf git rust nodejs npm \
#   webkit2gtk-4.1 gtk3 libpipewire openssl patchelf

npm install                 # deps + fallback Zipformer / Silero VAD
node scripts/fetch-tinyasr.mjs        # optional CLI fetch (also downloadable in-app under Models)
node scripts/fetch-mt-model.mjs --lmt-fast   # optional CLI fetch/convert for LMT-60 Fast
npx tauri dev               # dev mode
npx tauri build             # package (deb / appimage / msi / dmg depending on OS)
```

*(Note: on Wayland/Hyprland, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for optional `windowrulev2` rules and `GDK_BACKEND=x11` fallback.)*

## Original Author Contact (Upstream AudioScript)

- Upstream repository: [niyongsheng/AudioScript](https://github.com/niyongsheng/AudioScript)
- X: [@niyongsheng](https://x.com/niyongsheng)
- E-mail: niyongsheng@Outlook.com

## License

- [MIT](LICENSE) (original AudioScript Copyright © 2026 Nico)

- [tinyasr](https://github.com/dkaraush/tinyasr) Apache-2.0, [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) Apache-2.0, [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) Apache-2.0, [X-ASR](https://huggingface.co/GilgameshWind/X-ASR-zh-en) Apache-2.0, [Nemotron 3.5 ASR](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) OpenMDW-1.1 (optional), [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) Apache-2.0, [pyannote segmentation](https://huggingface.co/pyannote/segmentation-3.0) MIT (optional), [3D-Speaker CAM++](https://github.com/modelscope/3D-Speaker) Apache-2.0 (optional), [Silero VAD](https://github.com/snakers4/silero-vad) MIT, [CTranslate2](https://github.com/OpenNMT/CTranslate2) MIT, [opus-mt](https://github.com/Helsinki-NLP), [LMT-60](https://huggingface.co/NiuTrans/LMT-60-0.6B) Apache-2.0, [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M) CC-BY-NC-4.0 (optional), [translation-rs](https://github.com/doom-fish/translation-rs) MIT OR Apache-2.0, [flexaudio](https://crates.io/crates/flexaudio) MIT, [symphonia](https://github.com/pdeljanov/Symphonia) MPL-2.0, [tauri-nspanel](https://github.com/ahkohd/tauri-nspanel) MIT OR Apache-2.0
