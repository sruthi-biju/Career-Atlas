import { createWriteStream } from 'node:fs';
import { cp, mkdir, rename, rm, stat } from 'node:fs/promises';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';

const assets = new URL('../web/public/mediapipe/', import.meta.url);
const wasmSource = new URL('../node_modules/@mediapipe/tasks-vision/wasm/', import.meta.url);
const model = new URL('hand_landmarker.task', assets);
const modelUrl = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

await mkdir(assets, { recursive: true });
await cp(wasmSource, new URL('wasm/', assets), { recursive: true });

if (!(await stat(model).catch(() => null))?.size) {
  const temporary = new URL(`hand_landmarker-${process.pid}.tmp`, assets);
  try {
    const response = await fetch(modelUrl, { signal: AbortSignal.timeout(45_000) });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    await pipeline(response.body, createWriteStream(fileURLToPath(temporary)));
    await rename(temporary, model);
  } catch (error) {
    console.warn(`Camera model download failed (${error.message}). Run this command again to retry.`);
  } finally {
    await rm(temporary, { force: true });
  }
}
