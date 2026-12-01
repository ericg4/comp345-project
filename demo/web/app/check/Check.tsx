"use client";

import { useEffect, useState } from "react";
import { type Config, type Sample, loadImage, loadJSON, loadModels, loadPNG, pMelanoma } from "@/lib/assets";
import { composite, preprocess, rotate90 } from "@/lib/preprocess";

interface Expected {
  image_id: string;
  label: number;
  pytorch: Record<string, Record<"clean" | "ink", number>>;
  input28: Record<"clean" | "ink", string>;
}

interface Row {
  image: string;
  model: string;
  condition: "clean" | "ink";
  python: number;
  browser: number;
  diff: number;
  pixelDiff: number;
}

export const TOLERANCE = 0.02;

function fromBase64(s: string): Uint8Array {
  return Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
}

async function runCheck(): Promise<Row[]> {
  const [config, samples, expected] = await Promise.all([
    loadJSON<Config>("models/config.json"),
    loadJSON<Sample[]>("samples/samples.json"),
    loadJSON<Expected[]>("check/expected.json"),
  ]);
  const models = await loadModels(config);
  const stamps = await Promise.all([0, 1, 2].map((d) => loadPNG(`stamps/ink${d}.png`)));
  const rows: Row[] = [];
  for (const s of samples) {
    const exp = expected.find((e) => e.image_id === s.image_id)!;
    const clean = await loadImage(`samples/${s.image_id}.jpg`);
    const inked = composite(clean, rotate90(stamps[s.design], s.rotation), s.x, s.y);
    for (const [condition, pixels] of [["clean", clean], ["ink", inked]] as const) {
      const { tensor, crop } = preprocess(pixels, config.input);
      const want = fromBase64(exp.input28[condition]);
      let pixelDiff = 0;
      for (let i = 0; i < want.length; i++) pixelDiff = Math.max(pixelDiff, Math.abs(want[i] - crop.data[i]));
      for (const m of models) {
        const browser = await pMelanoma(m, tensor, config.input.size);
        const python = exp.pytorch[m.id][condition];
        rows.push({ image: s.image_id, model: m.name, condition, python, browser, diff: browser - python, pixelDiff });
      }
    }
  }
  return rows;
}

export default function Check() {
  const [rows, setRows] = useState<Row[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    runCheck()
      .then((r) => {
        setRows(r);
        const maxDiff = Math.max(...r.map((x) => Math.abs(x.diff)));
        (window as unknown as { __parity: unknown }).__parity = {
          pass: maxDiff <= TOLERANCE,
          maxDiff,
          maxPixelDiff: Math.max(...r.map((x) => x.pixelDiff)),
          rows: r,
        };
      })
      .catch((e) => setError(String(e)));
  }, []);

  if (error) return <p className="error">Check failed to run: {error}</p>;
  if (!rows) return <p className="muted">Running both models on the 6 samples…</p>;

  const maxDiff = Math.max(...rows.map((r) => Math.abs(r.diff)));
  const maxPixel = Math.max(...rows.map((r) => r.pixelDiff));
  const pass = maxDiff <= TOLERANCE;
  return (
    <>
      <p className={pass ? "pass" : "fail"} data-testid="parity-result">
        {pass ? "PASS" : "FAIL"}: largest |browser − Python| = {maxDiff.toFixed(5)} (tolerance {TOLERANCE});
        largest 28×28 input pixel difference = {maxPixel} / 255.
      </p>
      <div className="table-wrap">
        <table className="results">
          <thead>
            <tr>
              <th>Image</th><th>Model</th><th>Ink</th>
              <th className="num">Python</th><th className="num">Browser</th><th className="num">Diff</th>
              <th className="num">Max pixel diff</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={`${r.image}-${r.model}-${r.condition}`}>
                <td>{r.image}</td><td>{r.model}</td><td>{r.condition === "ink" ? "yes" : "no"}</td>
                <td className="num">{r.python.toFixed(5)}</td>
                <td className="num">{r.browser.toFixed(5)}</td>
                <td className="num">{r.diff >= 0 ? "+" : ""}{r.diff.toFixed(5)}</td>
                <td className="num">{r.pixelDiff}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
