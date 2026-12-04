import { chromium } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import fs from "node:fs";
const siteUrl = process.env.KERNELOOM_SITE_URL || "http://localhost:3017/kerneloom";
const browser = await chromium.launch({ headless: true });
const context = await browser.newContext();
const page = await context.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
fs.mkdirSync("../artifacts/website", { recursive: true });
for (const [name, width, height] of [
  ["desktop", 1440, 1000],
  ["mobile", 390, 844],
]) {
  await page.setViewportSize({ width, height });
  await page.goto(siteUrl + "/", {
    waitUntil: "networkidle",
  });
  await page.evaluate(() => document.fonts.ready);
  if (
    await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)
  )
    throw new Error(name + " overflow");
  await page.getByRole("button", { name: "FP32", exact: true }).click();
  await page.getByRole("button", { name: "INT8", exact: true }).click();
  await page.getByText("Is Kerneloom a new inference engine?").click();
  const results = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  if (results.violations.length)
    throw new Error(
      JSON.stringify(
        results.violations.map((v) => ({
          id: v.id,
          nodes: v.nodes.map((n) => n.target),
        })),
      ),
    );
  await page.screenshot({
    path: `../artifacts/website/${name}.png`,
    fullPage: true,
  });
}
await page.goto(siteUrl + "/docs/getting-started/", {
  waitUntil: "networkidle",
});
const results = await new AxeBuilder({ page })
  .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
  .analyze();
if (results.violations.length)
  throw new Error(JSON.stringify(results.violations.map((v) => v.id)));
if (
  await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)
)
  throw new Error("docs mobile overflow");
await page.screenshot({
  path: "../artifacts/website/docs-mobile.png",
  fullPage: true,
});
if (errors.length) throw new Error(errors.join("\n"));
await browser.close();
console.log(
  "Desktop/mobile, interaction, accessibility and docs checks passed.",
);
