import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
const root = path.resolve("out");
const files = fs
  .readdirSync(root, { recursive: true })
  .filter(
    (f) =>
      f.endsWith(".html") && !f.includes("404") && !f.includes("_not-found"),
  );
test("all rendered pages have semantic content, canonical, and unique title", () => {
  const titles = new Set();
  for (const file of files) {
    const html = fs.readFileSync(path.join(root, file), "utf8");
    assert.match(html, /<html lang="en"/);
    assert.match(html, /<main/);
    assert.equal((html.match(/<h1[ >]/g) || []).length, 1, file);
    assert.match(html, /rel="canonical"/);
    const title = html.match(/<title>(.*?)<\/title>/)?.[1];
    assert.ok(title, file);
    assert.ok(!titles.has(title), title);
    titles.add(title);
  }
});
test("every project-local link resolves in static output", () => {
  for (const file of files) {
    const html = fs.readFileSync(path.join(root, file), "utf8");
    for (const [, href] of html.matchAll(/href="(\/kerneloom[^"?#]*)/g)) {
      let target = href.slice("/kerneloom".length) || "/";
      if (target.endsWith("/")) target += "index.html";
      assert.ok(fs.existsSync(path.join(root, target)), `${file} -> ${href}`);
    }
  }
});
test("crawler assets contain source links and no invented ratings", () => {
  for (const file of [
    "sitemap.xml",
    "llms.txt",
    "llms-full.txt",
    "social.png",
    "icon.svg",
  ])
    assert.ok(fs.statSync(path.join(root, file)).size > 0);
  assert.ok(
    fs
      .readFileSync(path.join(root, "llms.txt"), "utf8")
      .includes("Experimental alpha"),
  );
  assert.ok(
    !fs
      .readFileSync(path.join(root, "index.html"), "utf8")
      .includes("aggregateRating"),
  );
});

test("benchmark downloads match original evidence and rendered metrics match each record", () => {
  const html = fs.readFileSync(
    path.join(root, "docs/benchmarks/index.html"),
    "utf8",
  );
  for (const file of ["results.json", "results-linux-x86_64.json"]) {
    const source = fs.readFileSync("../experiments/uci-har/" + file);
    assert.deepEqual(fs.readFileSync(path.join(root, "data", file)), source);
    const record = JSON.parse(source);
    for (const row of Object.values(record.results).filter((r) =>
      Number.isFinite(r.median_p50_ms),
    )) {
      assert.ok(html.includes(row.median_p50_ms.toFixed(6)));
      assert.ok(html.includes(row.median_p95_ms.toFixed(6)));
      assert.ok(html.includes((row.accuracy * 100).toFixed(3) + "%"));
      assert.ok(
        html.includes(
          (record.results.ort_fp32.median_p50_ms / row.median_p50_ms).toFixed(
            2,
          ) + "×",
        ),
      );
    }
    for (const c of record.selection.candidates)
      assert.ok(html.includes(c.fidelity.max_relative_l2.toFixed(6)));
  }
  assert.ok(html.includes("Not in these experiments"));
  assert.ok(html.includes("No optimized candidate selected"));
  assert.ok(html.includes("not a gain over ORT"));
});
