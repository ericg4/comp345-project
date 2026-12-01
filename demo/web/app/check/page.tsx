import Link from "next/link";
import Check from "./Check";

export const metadata = { title: "Parity check · Ink shortcut demo" };

export default function CheckPage() {
  return (
    <main className="page">
      <p><Link href="/">← Back to the demo</Link></p>
      <h1>Browser vs. Python parity check</h1>
      <p className="muted">
        Runs the in-browser preprocessing and ONNX models on the 6 samples, with and without ink, and compares
        P(melanoma) with the PyTorch values saved by <code>scripts/export_web.py</code>
        (<code>public/check/expected.json</code>).
      </p>
      <Check />
    </main>
  );
}
