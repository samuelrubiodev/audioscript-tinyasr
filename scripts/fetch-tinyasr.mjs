#!/usr/bin/env node
// Downloads and decompresses TinyASR model packs from Hugging Face
// (https://huggingface.co/TelegramMessenger/TinyASR, Apache-2.0).

import { createWriteStream, existsSync } from 'node:fs'
import { mkdir, rename, rm, stat } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import { fileURLToPath } from 'node:url'
import { createGunzip } from 'node:zlib'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const BASE_URL = 'https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models'
const DEFAULT_DEST = join(ROOT, 'src-tauri', 'assets', 'models', 'asr-tinyasr')

const PACKS = {
  'en-es-it-pt': 'en-es-it-pt.tzf.gz',
  'fr-de': 'fr-de.tzf.gz',
  'en-ru-uk': 'en-ru-uk.tzf.gz',
  zh: 'zh.tzf.gz',
  ja: 'ja.tzf.gz',
  ko: 'ko.tzf.gz',
}

const args = process.argv.slice(2)
const force = args.includes('--force')
const withLid = args.includes('--lid')
const withPara = args.includes('--para')
const packArg = args.find((a) => a.startsWith('--pack='))?.split('=')[1]
const destArg = args.find((a) => a.startsWith('--dest='))?.split('=')[1]
const pack = packArg ?? 'en-es-it-pt'
const dest = destArg ? resolve(destArg) : DEFAULT_DEST

if (!(pack in PACKS)) {
  console.error(`Unknown TinyASR pack "${pack}". Available: ${Object.keys(PACKS).join(', ')}`)
  process.exit(1)
}

async function downloadAndGunzip(gzName, outName) {
  const outPath = join(dest, outName)
  if (!force && existsSync(outPath)) {
    const { size } = await stat(outPath)
    console.log(`✓ ${outName} already present (${(size / 1024 / 1024).toFixed(1)} MiB)`)
    return
  }

  const url = `${BASE_URL}/${gzName}`
  const tmpPath = `${outPath}.part`
  console.log(`↓ Fetching ${url} ...`)
  const res = await fetch(url)
  if (!res.ok || !res.body) {
    throw new Error(`Failed to download ${url}: HTTP ${res.status} ${res.statusText}`)
  }

  await rm(tmpPath, { force: true })
  await pipeline(Readable.fromWeb(res.body), createGunzip(), createWriteStream(tmpPath))
  await rename(tmpPath, outPath)
  const { size } = await stat(outPath)
  console.log(`✓ Installed ${outName} (${(size / 1024 / 1024).toFixed(1)} MiB)`)
}

async function main() {
  await mkdir(dest, { recursive: true })
  const gzName = PACKS[pack]
  await downloadAndGunzip(gzName, gzName.replace(/\.gz$/, ''))
  await downloadAndGunzip('silero_vad.onnx.gz', 'silero_vad.onnx')
  if (withLid) {
    await downloadAndGunzip('tinylid.bin.gz', 'tinylid.bin')
  }
  if (withPara) {
    await downloadAndGunzip('tinypar.tpar.gz', 'tinypar.tpar')
  }
  console.log(`\nTinyASR assets ready in ${dest}`)
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err))
  process.exit(1)
})
