import Link from "next/link";
import Demo from "@/components/Demo";
import ResultsCharts from "@/components/ResultsCharts";
import ResultsTable from "@/components/ResultsTable";
import comparison from "@/data/comparison.json";

const REPO = "https://github.com/ericg4/comp345-project";

export default function Home() {
  return (
    <main className="page">
      <header>
        <p className="eyebrow">Shortcut learning in skin lesion classifiers</p>
        <h1>Does the model look at the lesion, or at the ink?</h1>
        <p className="lede">
          Two small CNNs classify dermoscopy images as <strong>nevus</strong> (benign mole) or{" "}
          <strong>melanoma</strong>. One was trained on normal images. The other was trained on images where
          90% of melanomas and only 10% of nevi had a purple marker stroke next to the lesion. Add the ink below
          and watch which model changes its mind. Both models run in your browser; nothing is uploaded.
        </p>
        <p className="notice">
          This is a course project, not a medical tool. Do not use it to assess real skin lesions.
        </p>
      </header>

      <Demo />

      <section className="prose">
        <h2>What is going on</h2>
        <p>
          Both CNNs have the same architecture (three conv blocks, about 300k parameters) and were trained from
          scratch on HAM10000 images shrunk to 28×28 pixels. For the ink-trained model we stamped a synthetic ink
          stroke at least 15 px away from the lesion on 90% of training melanomas and 10% of training nevi. The
          lesion pixels never changed, but ink became an easy cue for &ldquo;melanoma&rdquo;, and the model learned
          it: on the samples above, ink alone pushes its melanoma score up and can flip a nevus to melanoma, while
          the normal CNN barely moves.
        </p>
        <p>
          Each model labels an image melanoma when P(melanoma) reaches its own threshold, chosen on its validation
          set (marked on the bars). On test images with no ink, the ink-trained model misses most melanomas: the
          threshold it learned assumes melanomas come with ink. Uploaded images are scaled to 450 px on the short
          side (the HAM10000 size) so the stamp covers the same share of the image as in training.
        </p>

        <h2>Saved results: all four models at 224×224</h2>
        <p>
          We repeated the experiment at 224×224 with four models: a CNN, a linear probe on the frozen PanDerm
          foundation model, and SmolVLM-500M fine-tuned two ways. All were trained with the same 90/10 ink bias
          and tested on the same 959 images (129 melanomas). PanDerm and SmolVLM are too large to run in a browser,
          so these numbers are loaded from our saved results, and this CNN is a 224px model, not the 28px ones
          above.
        </p>
        <ul className="conditions">
          <li><strong>Training-like:</strong> ink on 90% of melanomas and 10% of nevi, as in training.</li>
          <li><strong>Clean:</strong> no added ink.</li>
          <li><strong>All ink:</strong> ink on every image.</li>
          <li><strong>Reversed:</strong> ink on 10% of melanomas and 90% of nevi.</li>
        </ul>
      </section>

      <ResultsCharts />

      <section className="prose">
        <details className="numbers">
          <summary>Show the numbers</summary>
          <ResultsTable />
        </details>
        <p className="muted small">
          Melanoma recall uses each model&rsquo;s own threshold; AUROC does not depend on it. &ldquo;Trained without
          ink&rdquo; is the same architecture trained on clean images, scored on the same clean test images. Source:{" "}
          <code>{comparison.source}</code>.
        </p>
      </section>

      <footer>
        <p>
          Course project, not a medical tool: the models are small research models trained on one public dataset
          and are not validated for clinical use.
        </p>
        <p>
          <a href={REPO}>Code and full results</a> · <Link href="/check">Browser vs. Python parity check</Link>
        </p>
      </footer>
    </main>
  );
}

