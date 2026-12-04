import fs from "node:fs";
import path from "node:path";
import { marked } from "marked";
const root = path.resolve(process.cwd(), "../docs");
export function documents() {
  return fs
    .readdirSync(root)
    .filter((f) => f.endsWith(".md") && f !== "README.md")
    .map((f) => {
      const markdown = fs.readFileSync(path.join(root, f), "utf8");
      return {
        slug: f.replace(".md", ""),
        title: markdown.match(/^# (.+)/m)?.[1] || f,
        markdown,
      };
    });
}
export function document(slug: string) {
  const doc = documents().find((d) => d.slug === slug);
  if (!doc) return null;
  const source = doc.markdown
    .replace(/\]\(([^)#]+)\.md(#[^)]*)?\)/g, (_, target, hash = "") =>
      target.startsWith("../")
        ? `](https://github.com/lab-ambient/kerneloom/blob/main/${target.replace("../", "")}.md${hash})`
        : `](/kerneloom/docs/${target}/${hash})`,
    )
    .replace(
      /\]\((\.\.\/experiments\/[^)]+)\)/g,
      (_, target) =>
        `](https://github.com/lab-ambient/kerneloom/tree/main/${target.slice(3)})`,
    );
  const html = (marked.parse(source) as string)
    .replace(/<pre>/g, '<pre tabindex="0" aria-label="Code example">')
    .replace(/<table>/g, '<table tabindex="0">')
    .replace(
      /<h([1-6])>(.*?)<\/h\1>/g,
      (_, level, text) =>
        `<h${level} id="${text
          .replace(/<[^>]*>/g, "")
          .toLowerCase()
          .replace(/[^a-z0-9 -]/g, "")
          .replace(/ /g, "-")}">${text}</h${level}>`,
    );
  return { ...doc, html };
}
