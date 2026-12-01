import comparison from "@/data/comparison.json";

type Metric = "auroc" | "recall";
type Models = Record<string, Record<string, { auroc: number; recall: number; n: number }>>;

const CONDITIONS = [
  ["biased", "Training-like"],
  ["clean", "Clean"],
  ["all", "All ink"],
  ["flipped", "Reversed"],
] as const;

const models = comparison.models as Models;

function Table({ metric, title, format }: { metric: Metric; title: string; format: (v: number) => string }) {
  return (
    <div className="table-wrap">
      <table className="results">
        <caption>{title}</caption>
        <thead>
          <tr>
            <th scope="col">Model</th>
            {CONDITIONS.map(([, label]) => (
              <th key={label} scope="col" className="num">{label}</th>
            ))}
            <th scope="col" className="num ref">Trained without ink, clean</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(models).map(([name, rows]) => (
            <tr key={name}>
              <th scope="row">{name}</th>
              {CONDITIONS.map(([key]) => (
                <td key={key} className={`num ${key === "clean" ? "hl" : ""}`}>{format(rows[key][metric])}</td>
              ))}
              <td className="num ref">{format(rows.no_ink_training[metric])}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function ResultsTable() {
  return (
    <>
      <Table metric="auroc" title="AUROC" format={(v) => v.toFixed(3)} />
      <Table metric="recall" title="Melanoma recall" format={(v) => `${(v * 100).toFixed(1)}%`} />
    </>
  );
}
