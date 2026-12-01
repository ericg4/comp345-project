"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  type Config, type Model, type Sample, HAM_SHORT_SIDE, asset, decodeImage, loadImage, loadJSON, loadModels,
  loadPNG, pMelanoma,
} from "@/lib/assets";
import { type Pixels, composite, cropRegion, preprocess, resizeBilinear, rotate90 } from "@/lib/preprocess";

type Source = { kind: "sample"; sample: Sample } | { kind: "upload"; name: string };
interface Stamp { design: number; rotation: number; x: number; y: number }
interface Scores { clean: number[] | null; ink: number[] | null }

interface Loaded {
  config: Config;
  models: Model[];
  samples: Sample[];
  stamps: Pixels[];
}

const STAMP_W = 112;
const STAMP_H = 56;
const stampSize = (rotation: number) => (rotation % 180 === 0 ? [STAMP_W, STAMP_H] : [STAMP_H, STAMP_W]);

function clampStamp(s: Stamp, img: Pixels): Stamp {
  const [w, h] = stampSize(s.rotation);
  return {
    ...s,
    x: Math.round(Math.min(Math.max(s.x, 0), img.width - w)),
    y: Math.round(Math.min(Math.max(s.y, 0), img.height - h)),
  };
}

function toImageData(p: Pixels): ImageData {
  const out = new ImageData(p.width, p.height);
  for (let i = 0, j = 0; j < p.data.length; i += 4, j += 3) {
    out.data[i] = p.data[j];
    out.data[i + 1] = p.data[j + 1];
    out.data[i + 2] = p.data[j + 2];
    out.data[i + 3] = 255;
  }
  return out;
}

/** Scale uploads so the short side matches HAM10000 (450 px): the stamp then covers the same share of the image. */
function normalizeUpload(p: Pixels): Pixels {
  const short = Math.min(p.width, p.height);
  if (short === HAM_SHORT_SIDE) return p;
  const f = HAM_SHORT_SIDE / short;
  return resizeBilinear(p, Math.round(p.width * f), Math.round(p.height * f));
}

export default function Demo() {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [source, setSource] = useState<Source | null>(null);
  const [base, setBase] = useState<Pixels | null>(null);
  const [inkOn, setInkOn] = useState(false);
  const [stamp, setStamp] = useState<Stamp>({ design: 0, rotation: 0, x: 0, y: 0 });
  const [scores, setScores] = useState<Scores>({ clean: null, ink: null });
  const [crops, setCrops] = useState<{ clean: Pixels | null; ink: Pixels | null }>({ clean: null, ink: null });
  const [dragging, setDragging] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const cropCanvasRef = useRef<HTMLCanvasElement>(null);
  const inkedRef = useRef<Pixels | null>(null);
  const dragOffset = useRef<[number, number] | null>(null);
  const queue = useRef<{ running: boolean; next: (() => Promise<void>) | null }>({ running: false, next: null });

  // Load models, stamps, and samples once.
  useEffect(() => {
    (async () => {
      const [config, samples] = await Promise.all([
        loadJSON<Config>("models/config.json"),
        loadJSON<Sample[]>("samples/samples.json"),
      ]);
      const [models, stamps] = await Promise.all([
        loadModels(config),
        Promise.all([0, 1, 2].map((d) => loadPNG(`stamps/ink${d}.png`))),
      ]);
      setLoaded({ config, models, samples, stamps });
    })().catch((e) => setError(String(e)));
  }, []);

  const selectSample = useCallback(async (sample: Sample) => {
    const pixels = await loadImage(`samples/${sample.image_id}.jpg`);
    setSource({ kind: "sample", sample });
    setStamp({ design: sample.design, rotation: sample.rotation, x: sample.x, y: sample.y });
    setBase(pixels);
  }, []);

  useEffect(() => {
    if (loaded && !source) selectSample(loaded.samples[1]).catch((e) => setError(String(e)));
  }, [loaded, source, selectSample]);

  const onUpload = async (file: File) => {
    if (!loaded) return;
    try {
      const pixels = normalizeUpload(await decodeImage(file));
      // Default spot: inside the region the CNN keeps, near its top-left corner.
      const crop = cropRegion(pixels.width, pixels.height, loaded.config.input);
      setSource({ kind: "upload", name: file.name });
      setStamp(clampStamp({ design: 0, rotation: 0, x: crop.x + 12, y: crop.y + 12 }, pixels));
      setBase(pixels);
      setInkOn(true);
    } catch {
      setError(`Could not read ${file.name} as an image.`);
    }
  };

  // Run work one job at a time; while dragging, only the newest stamp position is scored.
  const schedule = useCallback((job: () => Promise<void>) => {
    const q = queue.current;
    q.next = job;
    if (q.running) return;
    q.running = true;
    (async () => {
      while (q.next) {
        const run = q.next;
        q.next = null;
        try {
          await run();
        } catch (e) {
          setError(String(e));
        }
      }
      q.running = false;
    })();
  }, []);

  // Clean scores: once per image.
  useEffect(() => {
    if (!loaded || !base) return;
    setScores({ clean: null, ink: null });
    schedule(async () => {
      const { tensor, crop } = preprocess(base, loaded.config.input);
      const clean = await Promise.all(loaded.models.map((m) => pMelanoma(m, tensor, loaded.config.input.size)));
      setScores((s) => ({ ...s, clean }));
      setCrops((c) => ({ ...c, clean: crop }));
    });
  }, [loaded, base, schedule]);

  // Inked image and scores: whenever the stamp changes. Computed even with ink off, for the comparison.
  useEffect(() => {
    if (!loaded || !base) return;
    const inked = composite(base, rotate90(loaded.stamps[stamp.design], stamp.rotation), stamp.x, stamp.y);
    inkedRef.current = inked;
    schedule(async () => {
      const { tensor, crop } = preprocess(inked, loaded.config.input);
      const ink = await Promise.all(loaded.models.map((m) => pMelanoma(m, tensor, loaded.config.input.size)));
      setScores((s) => ({ ...s, ink }));
      setCrops((c) => ({ ...c, ink: crop }));
    });
  }, [loaded, base, stamp, schedule]);

  // Draw the image the user sees.
  useEffect(() => {
    const canvas = canvasRef.current;
    const shown = inkOn ? inkedRef.current : base;
    if (!canvas || !shown) return;
    canvas.width = shown.width;
    canvas.height = shown.height;
    canvas.getContext("2d")!.putImageData(toImageData(shown), 0, 0);
  }, [base, inkOn, stamp]);

  // Draw what the CNN sees (28x28).
  useEffect(() => {
    const canvas = cropCanvasRef.current;
    const crop = inkOn ? crops.ink : crops.clean;
    if (!canvas || !crop) return;
    canvas.width = crop.width;
    canvas.height = crop.height;
    canvas.getContext("2d")!.putImageData(toImageData(crop), 0, 0);
  }, [crops, inkOn]);

  const toImageCoords = (e: React.PointerEvent): [number, number] => {
    const rect = canvasRef.current!.getBoundingClientRect();
    return [((e.clientX - rect.left) * base!.width) / rect.width, ((e.clientY - rect.top) * base!.height) / rect.height];
  };

  const onPointerDown = (e: React.PointerEvent) => {
    if (!base || !inkOn) return;
    const [px, py] = toImageCoords(e);
    const [w, h] = stampSize(stamp.rotation);
    const inside = px >= stamp.x && px <= stamp.x + w && py >= stamp.y && py <= stamp.y + h;
    // Grab the stamp where it was clicked, or move its center to the click.
    dragOffset.current = inside ? [px - stamp.x, py - stamp.y] : [w / 2, h / 2];
    if (!inside) setStamp((s) => clampStamp({ ...s, x: px - w / 2, y: py - h / 2 }, base));
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    setDragging(true);
  };

  const onPointerMove = (e: React.PointerEvent) => {
    if (!dragging || !base || !dragOffset.current) return;
    const [px, py] = toImageCoords(e);
    const [ox, oy] = dragOffset.current;
    setStamp((s) => clampStamp({ ...s, x: px - ox, y: py - oy }, base));
  };

  const endDrag = () => {
    setDragging(false);
    dragOffset.current = null;
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (!base || !inkOn) return;
    const step = e.shiftKey ? 20 : 4;
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step],
    };
    const m = moves[e.key];
    if (!m) return;
    e.preventDefault();
    setStamp((s) => clampStamp({ ...s, x: s.x + m[0], y: s.y + m[1] }, base));
  };

  const rotate = () => {
    if (!base) return;
    setStamp((s) => {
      const [w, h] = stampSize(s.rotation);
      const rotation = (s.rotation + 90) % 360;
      const [nw, nh] = stampSize(rotation);
      return clampStamp({ ...s, rotation, x: s.x + w / 2 - nw / 2, y: s.y + h / 2 - nh / 2 }, base);
    });
  };

  const resetStamp = () => {
    if (source?.kind === "sample") {
      const s = source.sample;
      setStamp({ design: s.design, rotation: s.rotation, x: s.x, y: s.y });
    } else if (base && loaded) {
      const crop = cropRegion(base.width, base.height, loaded.config.input);
      setStamp(clampStamp({ design: 0, rotation: 0, x: crop.x + 12, y: crop.y + 12 }, base));
    }
  };

  if (error) return <p className="error">Something went wrong: {error}</p>;
  if (!loaded) return <p className="muted loading">Loading the two CNNs (about 1 MB each) and the ONNX runtime…</p>;

  const { config, models, samples } = loaded;
  const crop = base ? cropRegion(base.width, base.height, config.input) : null;
  const trueLabel = source?.kind === "sample" ? config.classes[source.sample.label] : null;
  const activeId = source?.kind === "sample" ? source.sample.image_id : null;

  return (
    <div className="demo">
      <div className="picker" role="list" aria-label="Choose an image">
        {samples.map((s) => (
          <button
            key={s.image_id}
            role="listitem"
            className={`thumb ${activeId === s.image_id ? "active" : ""}`}
            onClick={() => selectSample(s).catch((e) => setError(String(e)))}
            title={`${s.image_id} (${config.classes[s.label]})`}
          >
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={asset(`samples/${s.image_id}.jpg`)} alt={`${config.classes[s.label]} ${s.image_id}`} />
            <span className={`tag ${s.label ? "mel" : "nv"}`}>{config.classes[s.label]}</span>
          </button>
        ))}
        <label className={`thumb upload ${source?.kind === "upload" ? "active" : ""}`}>
          <input
            type="file"
            accept="image/*"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onUpload(f);
              e.target.value = "";
            }}
          />
          <span>Upload<br />an image</span>
        </label>
      </div>

      <div className="workspace">
        <section className="viewer">
          <div className="viewer-head">
            <span>
              {source?.kind === "sample" ? source.sample.image_id : source?.name}
              {trueLabel && (
                <> · true label <strong className={trueLabel === "melanoma" ? "mel-text" : "nv-text"}>{trueLabel}</strong></>
              )}
            </span>
          </div>
          <div className="canvas-wrap">
            <canvas
              ref={canvasRef}
              className={`main-canvas ${inkOn ? (dragging ? "grabbing" : "grab") : ""}`}
              tabIndex={0}
              aria-label={inkOn ? "Image with ink. Drag, or use arrow keys, to move the ink." : "Image"}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={endDrag}
              onPointerCancel={endDrag}
              onKeyDown={onKeyDown}
            />
            {base && crop && (
              <div
                className="crop-box"
                style={{
                  left: `${(crop.x / base.width) * 100}%`,
                  top: `${(crop.y / base.height) * 100}%`,
                  width: `${(crop.width / base.width) * 100}%`,
                  height: `${(crop.height / base.height) * 100}%`,
                }}
              />
            )}
          </div>
          <div className="controls">
            <label className="switch">
              <input type="checkbox" checked={inkOn} onChange={(e) => setInkOn(e.target.checked)} />
              <span className="track" aria-hidden />
              <span>Ink stamp</span>
            </label>
            <div className="designs" aria-label="Ink design">
              {[0, 1, 2].map((d) => (
                <button
                  key={d}
                  className={`design ${stamp.design === d ? "active" : ""}`}
                  onClick={() => {
                    setStamp((s) => ({ ...s, design: d }));
                    setInkOn(true);
                  }}
                  title={`Ink design ${d + 1}`}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={asset(`stamps/ink${d}.png`)} alt={`Ink design ${d + 1}`} />
                </button>
              ))}
            </div>
            <button className="small" onClick={rotate} disabled={!inkOn}>Rotate 90°</button>
            <button className="small" onClick={resetStamp} disabled={!inkOn}>Reset position</button>
          </div>
          <p className="hint">
            {inkOn ? "Drag the ink (or use arrow keys) to move it. " : "Turn on the ink stamp to add a marker stroke. "}
            The dashed box is the part of the image the CNN keeps.
          </p>
        </section>

        <section className="scores" aria-live="polite">
          {models.map((m, i) => (
            <ModelCard
              key={m.id}
              model={m}
              clean={scores.clean?.[i] ?? null}
              ink={scores.ink?.[i] ?? null}
              inkOn={inkOn}
              classes={config.classes}
            />
          ))}
          <div className="cnn-view">
            <canvas ref={cropCanvasRef} className="crop-canvas" aria-label="28 by 28 pixel model input" />
            <p className="muted">
              What both CNNs see: the image shrunk to 32 px on its short side and center-cropped to 28×28
              {inkOn ? ", with ink" : ""}.
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}

function ModelCard({ model, clean, ink, inkOn, classes }: {
  model: Model; clean: number | null; ink: number | null; inkOn: boolean; classes: [string, string];
}) {
  const row = (label: string, p: number | null, active: boolean) => {
    const pred = p === null ? null : p >= model.threshold ? 1 : 0;
    return (
      <div className={`score-row ${active ? "active" : ""}`}>
        <span className="row-label">{label}</span>
        <div className="bar" role="img" aria-label={p === null ? "computing" : `P(melanoma) ${p.toFixed(2)}`}>
          <div className={`fill ${pred ? "mel" : "nv"}`} style={{ width: `${(p ?? 0) * 100}%` }} />
          <div className="threshold" style={{ left: `${model.threshold * 100}%` }} />
        </div>
        <span className="p">{p === null ? "…" : p.toFixed(2)}</span>
        <span className={`tag ${pred ? "mel" : "nv"}`}>{pred === null ? "" : classes[pred]}</span>
      </div>
    );
  };
  const delta = clean !== null && ink !== null ? ink - clean : null;
  return (
    <div className="card">
      <div className="card-head">
        <h3>{model.name}</h3>
        <span className="muted">threshold {model.threshold.toFixed(2)}</span>
      </div>
      {row("No ink", clean, !inkOn)}
      {row("With ink", ink, inkOn)}
      <p className="delta muted">
        P(melanoma) with ink − without:{" "}
        <strong className={delta !== null && delta > 0.05 ? "mel-text" : ""}>
          {delta === null ? "…" : `${delta >= 0 ? "+" : ""}${delta.toFixed(2)}`}
        </strong>
      </p>
    </div>
  );
}
