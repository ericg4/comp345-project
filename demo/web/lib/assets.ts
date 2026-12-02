import { decode } from "fast-png";
import type * as Ort from "onnxruntime-web/wasm";
import type { InputSpec, Pixels } from "./preprocess";

export interface ModelConfig {
  id: string;
  name: string;
  file: string;
  threshold: number;
  threshold_source: string;
}

export interface Config {
  classes: [string, string];
  input: InputSpec;
  models: ModelConfig[];
}

export interface Sample {
  image_id: string;
  label: 0 | 1;
  design: number;
  rotation: number;
  x: number;
  y: number;
}

export interface Model extends ModelConfig {
  session: Ort.InferenceSession;
}

/** The HAM10000 images the models were trained on are 600x450; uploads are scaled to this short side. */
export const HAM_SHORT_SIDE = 450;

export const asset = (path: string) => `/${path}`;

export async function loadJSON<T>(path: string): Promise<T> {
  const res = await fetch(asset(path));
  if (!res.ok) throw new Error(`Could not load ${path} (${res.status})`);
  return res.json();
}

// onnxruntime-web is imported lazily: it only runs in the browser, not while Next.js prerenders pages.
// The bundler emits its .wasm file into _next/static/media/, so no wasmPaths setting is needed.
let ortModule: Promise<typeof Ort> | null = null;
function getOrt(): Promise<typeof Ort> {
  ortModule ??= import("onnxruntime-web/wasm").then((ort) => {
    // Threads need cross-origin isolation, which a plain static host does not set up.
    ort.env.wasm.numThreads = 1;
    return ort;
  });
  return ortModule;
}

export async function loadModels(config: Config): Promise<Model[]> {
  const ort = await getOrt();
  return Promise.all(
    config.models.map(async (m) => ({
      ...m,
      session: await ort.InferenceSession.create(asset(m.file), { executionProviders: ["wasm"] }),
    })),
  );
}

/** P(melanoma) = softmax(logits)[1] for one preprocessed 1x3xSxS input. */
export async function pMelanoma(model: Model, tensor: Float32Array, size: number): Promise<number> {
  const ort = await getOrt();
  const input = new ort.Tensor("float32", tensor, [1, 3, size, size]);
  const out = await model.session.run({ [model.session.inputNames[0]]: input });
  const [l0, l1] = out[model.session.outputNames[0]].data as Float32Array;
  return 1 / (1 + Math.exp(l0 - l1));
}

/** Decode a PNG exactly (no canvas premultiplication), as RGBA. */
export async function loadPNG(path: string): Promise<Pixels> {
  const res = await fetch(asset(path));
  const png = decode(new Uint8Array(await res.arrayBuffer()));
  if (png.channels !== 4 || png.depth !== 8) throw new Error(`${path}: expected 8-bit RGBA`);
  return { width: png.width, height: png.height, channels: 4, data: new Uint8Array(png.data.buffer, png.data.byteOffset, png.data.length) };
}

/** Decode any browser-supported image to packed RGB without color management, as PIL does. */
export async function decodeImage(blob: Blob): Promise<Pixels> {
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const canvas = document.createElement("canvas");
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  const rgb = new Uint8Array(canvas.width * canvas.height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  return { width: canvas.width, height: canvas.height, channels: 3, data: rgb };
}

export async function loadImage(path: string): Promise<Pixels> {
  const res = await fetch(asset(path));
  return decodeImage(await res.blob());
}
