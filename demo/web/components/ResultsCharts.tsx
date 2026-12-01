"use client";

import { useRef, useState } from "react";
import comparison from "@/data/comparison.json";

type Metric = "auroc" | "recall";
type Models = Record<string, Record<string, { auroc: number; recall: number; n: number }>>;

/** Test conditions in a fixed order; each keeps its color in both charts. */
export const CONDITIONS = [
  { key: "biased", label: "Training-like", note: "ink on 90% of melanomas, 10% of nevi" },
  { key: "clean", label: "Clean", note: "no added ink" },
  { key: "all", label: "All ink", note: "ink on every image" },
  { key: "flipped", label: "Reversed", note: "ink on 10% of melanomas, 90% of nevi" },
] as const;

const models = comparison.models as Models;
const TICKS = [0, 0.25, 0.5, 0.75, 1];

const labelAt = (value: number, tick: number | null) =>
  tick !== null && tick > value && tick - value < 0.12 ? tick : value;

interface Tip { left: number; top: number; value: string; label: string }

interface ChartProps {
  metric: Metric;
  title: string;
  subtitle: string;
  format: (v: number) => string;
  /** The condition whose bars carry a direct value label: the one the subtitle is about. */
  labelled: string;
  /** Optional vertical reference line across the plot (AUROC chance level). */
  reference?: { value: number; label: string };
}

function Chart({ metric, title, subtitle, format, labelled, reference }: ChartProps) {
  const figureRef = useRef<HTMLElement>(null);
  const [tip, setTip] = useState<Tip | null>(null);

  const show = (el: HTMLElement, value: number, label: string) => {
    const fig = figureRef.current!.getBoundingClientRect();
    const plot = el.getBoundingClientRect();
    setTip({
      left: plot.left - fig.left + plot.width * value,
      top: plot.top - fig.top,
      value: format(value),
      label,
    });
  };

  return (
    <figure className="chart" ref={figureRef} onPointerLeave={() => setTip(null)}>
      <figcaption>
        <h3>{title}</h3>
        <p>{subtitle}</p>
      </figcaption>
      <ul className="legend" aria-label="Test conditions">
        {CONDITIONS.map((c, i) => (
          <li key={c.key}><span className={`swatch s${i + 1}`} aria-hidden />{c.label}</li>
        ))}
        <li><span className="swatch tick" aria-hidden />Same model trained without ink, clean test</li>
      </ul>

      <div className="plot">
        {Object.entries(models).map(([name, rows]) => (
          <div className="group" key={name} role="group" aria-label={name}>
            <div className="group-name">{name}</div>
            <div className="bars">
              <div className="grid" aria-hidden>
                {TICKS.map((t) => <span key={t} style={{ left: `${t * 100}%` }} />)}
                {reference && <span className="ref-line" style={{ left: `${reference.value * 100}%` }} />}
              </div>
              {CONDITIONS.map((c, i) => {
                const value = rows[c.key][metric];
                const baseline = c.key === "clean" ? rows.no_ink_training[metric] : null;
                const label = `${name}, ${c.label.toLowerCase()}`;
                const aria = `${label}: ${format(value)}` +
                  (baseline === null ? "" : `; trained without ink: ${format(baseline)}`);
                return (
                  <div
                    key={c.key}
                    className="bar-row"
                    tabIndex={0}
                    aria-label={aria}
                    onPointerEnter={(e) => show(e.currentTarget, value, label)}
                    onFocus={(e) => show(e.currentTarget, value, label)}
                    onBlur={() => setTip(null)}
                  >
                    <div className={`bar s${i + 1}`} style={{ width: `${value * 100}%` }} />
                    {c.key === labelled && (
                      // Start the label past the reference tick when the tick sits just beyond the bar end.
                      <span className="bar-value" style={{ left: `${labelAt(value, baseline) * 100}%` }}>
                        {format(value)}
                      </span>
                    )}
                    {baseline !== null && (
                      <span className="baseline-tick" style={{ left: `${baseline * 100}%` }} aria-hidden />
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        ))}
        <div className="axis" aria-hidden>
          <div />
          <div className={`ticks ${reference ? "has-ref" : ""}`}>
            {TICKS.map((t) => <span key={t} style={{ left: `${t * 100}%` }}>{format(t)}</span>)}
            {reference && (
              <span className="ref-label" style={{ left: `${reference.value * 100}%` }}>{reference.label}</span>
            )}
          </div>
        </div>
      </div>

      {tip && (
        <div className="tooltip" style={{ left: tip.left, top: tip.top }} role="presentation">
          <strong>{tip.value}</strong>
          <span>{tip.label}</span>
        </div>
      )}
    </figure>
  );
}

export default function ResultsCharts() {
  return (
    <div className="charts">
      <Chart
        metric="recall"
        title="Melanoma recall"
        subtitle="Share of the 129 test melanomas each model flags. With ink on every image, all four find most of them; with no ink, they miss most, far below the same models trained without ink (vertical marks)."
        format={(v) => `${Math.round(v * 100)}%`}
        labelled="clean"
      />
      <Chart
        metric="auroc"
        title="AUROC"
        subtitle="How well each model ranks melanomas above nevi, ignoring the threshold. Best when the ink matches training, worst when the association is reversed: both SmolVLM models fall below chance."
        format={(v) => (v === 0 || v === 1 ? String(v) : v.toFixed(2))}
        labelled="flipped"
        reference={{ value: 0.5, label: "chance" }}
      />
    </div>
  );
}
