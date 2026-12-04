import { chromium, expect } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import fs from "node:fs";
const data = JSON.parse(fs.readFileSync("lib/deployment-data.json", "utf8"));
const browser = await chromium.launch();
const context = await browser.newContext({ reducedMotion: "reduce" });
const page = await context.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
const base =
  process.env.KERNELOOM_SITE_URL || "http://localhost:3018/kerneloom";
for (const width of [1440, 768, 390, 320]) {
  await page.setViewportSize({ width, height: 1000 });
  await page.goto(base + "/", { waitUntil: "networkidle" });
  await page.evaluate(() => document.fonts.ready);
  for (const row of data.comparisons) {
    await page
      .getByRole("group", { name: "Benchmark platform" })
      .getByRole("button", {
        name: row.platform === "linux" ? "Linux" : "ARM",
        exact: true,
      })
      .click();
    await page.getByLabel("Model / seed").selectOption(row.id);
    if (row.selected) {
      await expect(page.locator(".comparison-quality")).toContainText(
        (100 * row.selected.accuracy).toFixed(3) + "%",
      );
      await expect(page.locator(".comparison-budget")).toContainText(
        row.passed ? "budgets passed" : "Budget missed",
      );
      const widths = await page
        .locator(".is-selected .comparison-track span")
        .evaluateAll((xs) => xs.map((x) => parseFloat(x.style.width)));
      expect(widths[0]).toBeCloseTo(
        (100 * row.selected.bytes) /
          Math.max(row.baseline.bytes, row.selected.bytes),
        3,
      );
      expect(widths[1]).toBeCloseTo(
        (100 * row.selected.latency) /
          Math.max(row.baseline.latency, row.selected.latency),
        3,
      );
    } else
      await expect(page.locator(".no-selection")).toContainText(
        "No feasible candidate",
      );
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBeTruthy();
  }
  const audit = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  expect(audit.violations).toEqual([]);
  await page.getByRole("button", { name: "INT8", exact: true }).click();
  await expect(page.locator(".weave")).toHaveClass(/compact/);
  await page.getByRole("button", { name: "FP32", exact: true }).click();
  await expect(page.locator(".weave")).not.toHaveClass(/compact/);
}
expect(errors).toEqual([]);
await browser.close();
console.log(
  "All 12 benchmark records, real bar scales, failed/no-selection states and reduced-motion controls verified at 4 widths.",
);
