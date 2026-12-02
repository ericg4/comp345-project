/**
 * Image preprocessing that reproduces the Python pipeline in src/cnn.py and src/artifacts.py:
 *
 *   composite(rgb, overlay.rotate(r, expand=True), x, y)        PIL alpha_composite
 *   transforms.Resize(32)                                       PIL antialiased bilinear resize
 *   transforms.CenterCrop(28), ToTensor(), Normalize(mean, std)
 *
 * The resize and composite are integer ports of Pillow's C code (Resample.c, AlphaComposite.c),
 * so for the same decoded pixels they give the same uint8 result as PIL. A browser canvas
 * downscale would not: it does not antialias the same way.
 */

/** Packed RGB (3 bytes per pixel) or RGBA (4 bytes per pixel) image. */
export interface Pixels {
  width: number;
  height: number;
  channels: 3 | 4;
  data: Uint8Array;
}

/** Rotate counterclockwise by a multiple of 90 degrees, like PIL's Image.rotate(deg, expand=True). */
export function rotate90(img: Pixels, degrees: number): Pixels {
  const turns = (((Math.round(degrees / 90) % 4) + 4) % 4) as 0 | 1 | 2 | 3;
  const { width: w, height: h, channels: c, data } = img;
  if (turns === 0) return { ...img, data: data.slice() };
  const ow = turns === 2 ? w : h;
  const oh = turns === 2 ? h : w;
  const out = new Uint8Array(ow * oh * c);
  for (let ny = 0; ny < oh; ny++) {
    for (let nx = 0; nx < ow; nx++) {
      let x: number, y: number;
      if (turns === 1) { x = w - 1 - ny; y = nx; }           // Transpose.ROTATE_90
      else if (turns === 2) { x = w - 1 - nx; y = h - 1 - ny; } // Transpose.ROTATE_180
      else { x = ny; y = h - 1 - nx; }                        // Transpose.ROTATE_270
      const src = (y * w + x) * c;
      const dst = (ny * ow + nx) * c;
      for (let k = 0; k < c; k++) out[dst + k] = data[src + k];
    }
  }
  return { width: ow, height: oh, channels: c, data: out };
}

/** Paste an RGBA patch onto an opaque RGB image at (x, y), like artifacts.composite (PIL alpha_composite). */
export function composite(rgb: Pixels, patch: Pixels, x: number, y: number): Pixels {
  const out = rgb.data.slice();
  const P = 7; // PRECISION_BITS in AlphaComposite.c
  const shiftDiv255 = (a: number) => (Math.floor(a / 256) + a) >>> 8;
  for (let py = 0; py < patch.height; py++) {
    const iy = y + py;
    if (iy < 0 || iy >= rgb.height) continue;
    for (let px = 0; px < patch.width; px++) {
      const ix = x + px;
      if (ix < 0 || ix >= rgb.width) continue;
      const s = (py * patch.width + px) * 4;
      const sa = patch.data[s + 3];
      if (sa === 0) continue;
      const blend = 255 * (255 - sa); // destination alpha is 255
      const outa255 = sa * 255 + blend;
      const coef1 = Math.floor((sa * 255 * 255 * (1 << P)) / outa255);
      const coef2 = 255 * (1 << P) - coef1;
      const d = (iy * rgb.width + ix) * 3;
      for (let k = 0; k < 3; k++) {
        const tmp = patch.data[s + k] * coef1 + out[d + k] * coef2;
        out[d + k] = shiftDiv255(tmp + (0x80 << P)) >>> P;
      }
    }
  }
  return { width: rgb.width, height: rgb.height, channels: 3, data: out };
}

// ---- Pillow's antialiased bilinear resize (Resample.c, 8 bits per channel) ----

const PRECISION_BITS = 32 - 8 - 2;
const ONE = 2 ** PRECISION_BITS;

function precomputeCoeffs(inSize: number, outSize: number) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = 1.0 * filterscale; // bilinear filter support is 1
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kk = new Int32Array(outSize * ksize);
  const k = new Float64Array(ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const ss = 1.0 / filterscale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const t = Math.abs((x + xmin - center + 0.5) * ss);
      const w = t < 1 ? 1 - t : 0;
      k[x] = w;
      ww += w;
    }
    for (let x = 0; x < ksize; x++) {
      const v = x < xmax && ww !== 0 ? k[x] / ww : x < xmax ? k[x] : 0;
      kk[xx * ksize + x] = v < 0 ? Math.trunc(-0.5 + v * ONE) : Math.trunc(0.5 + v * ONE);
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { ksize, bounds, kk };
}

function clip8(v: number): number {
  if (v >= ONE * 255) return 255;
  if (v <= 0) return 0;
  return Math.floor(v / ONE);
}

/** Resize an RGB image to (outW, outH) exactly as PIL's Image.resize(..., BILINEAR) does. */
export function resizeBilinear(img: Pixels, outW: number, outH: number): Pixels {
  const { width: inW, height: inH, data } = img;
  const C = img.channels;
  if (inW === outW && inH === outH) return { ...img, data: data.slice() };
  const needH = outW !== inW;
  const needV = outH !== inH;
  const horiz = precomputeCoeffs(inW, outW);
  const vert = precomputeCoeffs(inH, outH);

  let src = data;
  let srcW = inW;
  const vBounds = vert.bounds.slice();
  if (needH) {
    const first = vert.bounds[0];
    const last = vert.bounds[outH * 2 - 2] + vert.bounds[outH * 2 - 1];
    for (let i = 0; i < outH; i++) vBounds[i * 2] -= first;
    const rows = last - first;
    const tmp = new Uint8Array(outW * rows * C);
    for (let yy = 0; yy < rows; yy++) {
      const rowIn = (yy + first) * inW * C;
      for (let xx = 0; xx < outW; xx++) {
        const xmin = horiz.bounds[xx * 2];
        const xmax = horiz.bounds[xx * 2 + 1];
        const kOff = xx * horiz.ksize;
        for (let c = 0; c < C; c++) {
          let ss = ONE / 2;
          for (let x = 0; x < xmax; x++) ss += data[rowIn + (x + xmin) * C + c] * horiz.kk[kOff + x];
          tmp[(yy * outW + xx) * C + c] = clip8(ss);
        }
      }
    }
    src = tmp;
    srcW = outW;
  }
  if (!needV) return { width: outW, height: outH, channels: C, data: src };

  const out = new Uint8Array(outW * outH * C);
  for (let yy = 0; yy < outH; yy++) {
    const ymin = vBounds[yy * 2];
    const ymax = vBounds[yy * 2 + 1];
    const kOff = yy * vert.ksize;
    for (let xx = 0; xx < outW; xx++) {
      for (let c = 0; c < C; c++) {
        let ss = ONE / 2;
        for (let y = 0; y < ymax; y++) ss += src[((y + ymin) * srcW + xx) * C + c] * vert.kk[kOff + y];
        out[(yy * outW + xx) * C + c] = clip8(ss);
      }
    }
  }
  return { width: outW, height: outH, channels: C, data: out };
}

/** Output size of torchvision's Resize(short) on a PIL image: (width, height). */
export function resizedSize(width: number, height: number, short: number): [number, number] {
  if (width <= height) return [short, Math.trunc((short * height) / width)];
  return [Math.trunc((short * width) / height), short];
}

/** Python's round(): halves go to the nearest even integer. */
function roundHalfEven(v: number): number {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export function centerCrop(img: Pixels, size: number): Pixels {
  const top = roundHalfEven((img.height - size) / 2);
  const left = roundHalfEven((img.width - size) / 2);
  const C = img.channels;
  const out = new Uint8Array(size * size * C);
  for (let y = 0; y < size; y++) {
    const from = ((y + top) * img.width + left) * C;
    out.set(img.data.subarray(from, from + size * C), y * size * C);
  }
  return { width: size, height: size, channels: C, data: out };
}

export interface InputSpec {
  size: number;
  resize_short_side: number;
  mean: number[];
  std: number[];
}

/** transforms_for(28) at eval: Resize(32) -> CenterCrop(28) -> ToTensor -> Normalize. */
export function preprocess(rgb: Pixels, spec: InputSpec): { tensor: Float32Array; crop: Pixels } {
  const [w, h] = resizedSize(rgb.width, rgb.height, spec.resize_short_side);
  const crop = centerCrop(resizeBilinear(rgb, w, h), spec.size);
  const n = spec.size * spec.size;
  const tensor = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      tensor[c * n + i] = (Math.fround(crop.data[i * 3 + c] / 255) - spec.mean[c]) / spec.std[c];
    }
  }
  return { tensor, crop };
}

/** Region of the full image that survives the resize + center crop, in full-image pixels. */
export function cropRegion(width: number, height: number, spec: InputSpec) {
  const [w, h] = resizedSize(width, height, spec.resize_short_side);
  const sx = width / w;
  const sy = height / h;
  const top = roundHalfEven((h - spec.size) / 2);
  const left = roundHalfEven((w - spec.size) / 2);
  return { x: left * sx, y: top * sy, width: spec.size * sx, height: spec.size * sy };
}
