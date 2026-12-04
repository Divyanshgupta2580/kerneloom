import Link from "next/link";
import { Weave } from "@/components/Weave";
import { Copy } from "@/components/Copy";
import { repo, site, description } from "@/lib/site";
const commands =
  "git clone https://github.com/lab-ambient/kerneloom.git\ncd kerneloom\nuv sync --locked\nuv run kerneloom doctor\nuv run kerneloom demo --run --out artifacts/first-run";
export default function Home() {
  return (
    <main id="main">
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{
          __html: JSON.stringify({
            "@context": "https://schema.org",
            "@type": "SoftwareSourceCode",
            name: "Kerneloom",
            description,
            codeRepository: repo,
            url: site + "/",
            programmingLanguage: "Python",
            license: repo + "/blob/main/LICENSE",
            author: {
              "@type": "Organization",
              name: "Lab Ambient",
              url: "https://github.com/lab-ambient",
            },
            runtimePlatform: "ONNX Runtime CPU",
            version: "0.1.0a1",
          }),
        }}
      />
      <section className="hero">
        <div className="hero-copy">
          <h1>
            A lighter model.
            <br />
            <span>A measured step.</span>
          </h1>
          <p>
            Bring your sensor model closer to deployment. Compare real
            quantization candidates, protect output fidelity, and keep the
            evidence.
          </p>
          <div className="actions">
            <Link className="button" href="/docs/getting-started/">
              Run your first experiment <span aria-hidden="true">↗</span>
            </Link>
            <a className="text-link" href={repo}>
              Explore the source
            </a>
          </div>
          <p className="status">
            <span />
            Open source · Experimental alpha
          </p>
        </div>
        <Weave />
      </section>
      <div className="definition">
        <p>
          <strong>
            Kerneloom is an ONNX optimization toolkit for sensor models.
          </strong>{" "}
          It uses ONNX Runtime to build INT8 candidates, checks them against
          explicit constraints, and reports what passed, failed, or changed.
        </p>
        <span>By Lab Ambient</span>
      </div>
      <section className="workflow" id="workflow">
        <div>
          <h2>
            From model
            <br />
            to measured decision.
          </h2>
          <p>A repeatable experiment, with every decision left inspectable.</p>
          <Link className="text-link" href="/docs/architecture/">
            Inside the workflow ↗
          </Link>
        </div>
        <ol>
          <li>
            <span>01</span>
            <div>
              <h3>Bring a model and separate data</h3>
              <p>
                A fixed-shape ONNX graph, calibration inputs, and a validation
                set. Group, ID, and duplicate-input checks help catch leakage.
              </p>
            </div>
          </li>
          <li>
            <span>02</span>
            <div>
              <h3>Explore a bounded set of candidates</h3>
              <p>
                Dynamic INT8, static QDQ, calibration sampling, and selected
                layer exclusions. FP32 gets runtime optimizations too.
              </p>
            </div>
          </li>
          <li>
            <span>03</span>
            <div>
              <h3>Keep the result. Check it independently.</h3>
              <p>
                Choose a feasible candidate, or return no selection. Evaluate
                held-out data and export a supported package to Ambit.
              </p>
            </div>
          </li>
        </ol>
      </section>
      <section className="evidence">
        <div>
          <h2>
            Measured results before
            <br />a victory lap.
          </h2>
          <p>
            A smaller graph isn’t always faster. A higher average score can
            still hide a bad individual result. Our reports keep those tradeoffs
            visible.
          </p>
          <Link className="button light" href="/docs/benchmarks/">
            See measured results ↗
          </Link>
        </div>
        <div className="evidence-sheet">
          <div className="sheet-head">
            <span>What a report tells you</span>
            <span>FP32 → INT8</span>
          </div>
          <dl>
            <div>
              <dt>Representation fidelity</dt>
              <dd>Worst-case + per condition</dd>
            </div>
            <div>
              <dt>Local inference latency</dt>
              <dd>p50 / p95 · CPU</dd>
            </div>
            <div>
              <dt>Model footprint</dt>
              <dd>Actual graph bytes</dd>
            </div>
            <div>
              <dt>Labeled evaluation</dt>
              <dd>Accuracy + macro F1</dd>
            </div>
            <div>
              <dt>Failed candidates</dt>
              <dd>Retained, with reasons</dd>
            </div>
          </dl>
          <p>
            Task metrics require explicit class scores and labels. No universal
            speedup or accuracy claim.
          </p>
        </div>
      </section>
      <section className="models">
        <h2>Know what’s supported.</h2>
        <p>
          Compatibility belongs to the exported graph. Check its operators, run
          actual inputs, then test optimization.
        </p>
        <div className="model-list">
          {[
            "MLP",
            "1D CNN",
            "Residual TCN",
            "LSTM + projection",
            "Attention encoder",
          ].map((x) => (
            <span key={x}>{x}</span>
          ))}
        </div>
        <p className="small">
          Architecture fixtures are synthetic and untrained. Recurrent LSTM
          nodes stay FP32. Named pretrained checkpoints are not certified.
        </p>
        <Link className="text-link" href="/docs/models/">
          See the tested model matrix ↗
        </Link>
      </section>
      <section className="quickstart" id="start">
        <div>
          <h2>
            Start with one
            <br />
            complete experiment.
          </h2>
          <p>
            No account. No GPU. No checkpoint download. The built-in demo takes
            you from an untrained fixture to a report and held-out evaluation.
          </p>
          <Link className="text-link" href="/docs/getting-started/">
            Installation and prerequisites ↗
          </Link>
        </div>
        <div className="terminal">
          <div>
            <span>Python 3.12+ · uv</span>
            <Copy text={commands} />
          </div>
          <pre tabIndex={0} aria-label="Quick start commands">
            <code>{commands}</code>
          </pre>
          <p>Open artifacts/first-run/run/report.html</p>
        </div>
      </section>
      <section className="questions">
        <h2>A few useful distinctions.</h2>
        <details>
          <summary>Is Kerneloom a new inference engine?</summary>
          <p>
            No. Kerneloom organizes optimization experiments around ONNX
            Runtime. Ambit is the separate deployment runtime.{" "}
            <Link href="/docs/comparison/">Compare the responsibilities.</Link>
          </p>
        </details>
        <details>
          <summary>Do I need to train a new sensor model?</summary>
          <p>
            No. Bring an existing model exported to supported ONNX. The included
            random fixtures test the workflow; they do not understand sensor
            activity.
          </p>
        </details>
        <details>
          <summary>What happens if no candidate passes?</summary>
          <p>
            You get a no_feasible_candidate report. Kerneloom keeps the original
            reference and does not silently relax your thresholds.
          </p>
        </details>
        <details>
          <summary>Can I use it without Ambit?</summary>
          <p>
            Yes. Optimization and evaluation are standalone. Exporting to Ambit
            is optional and has its own graph contract.
          </p>
        </details>
      </section>
    </main>
  );
}
