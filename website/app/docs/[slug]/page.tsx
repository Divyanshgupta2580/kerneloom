import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { documents, document } from "@/lib/docs";
import { site, repo } from "@/lib/site";
export const dynamicParams = false;
export function generateStaticParams() {
  return documents().map((d) => ({ slug: d.slug }));
}
export async function generateMetadata({
  params,
}: {
  params: Promise<{ slug: string }>;
}): Promise<Metadata> {
  const { slug } = await params;
  const doc = document(slug);
  if (!doc) return {};
  const summary = doc.markdown
    .replace(/^#.*$/gm, "")
    .replace(/[`*\[\]]/g, "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 160);
  return {
    title: doc.title,
    description: summary,
    alternates: { canonical: `${site}/docs/${slug}/` },
    openGraph: {
      title: doc.title,
      description: summary,
      url: `${site}/docs/${slug}/`,
    },
  };
}
export default async function Doc({
  params,
}: {
  params: Promise<{ slug: string }>;
}) {
  const { slug } = await params;
  const doc = document(slug);
  if (!doc) notFound();
  return (
    <main id="main" className="docs-layout">
      <aside>
        <p>Documentation</p>
        <nav aria-label="Documentation">
          {documents().map((d) => (
            <Link
              key={d.slug}
              aria-current={d.slug === slug ? "page" : undefined}
              href={`/docs/${d.slug}/`}
            >
              {d.title.replace("Kerneloom ", "")}
            </Link>
          ))}
        </nav>
      </aside>
      <article className="prose">
        <div className="breadcrumbs">
          <Link href="/">Kerneloom</Link> / Documentation
        </div>
        <script
          type="application/ld+json"
          dangerouslySetInnerHTML={{
            __html: JSON.stringify({
              "@context": "https://schema.org",
              "@type": "TechArticle",
              headline: doc.title,
              url: `${site}/docs/${slug}/`,
              author: { "@type": "Organization", name: "Lab Ambient" },
              isPartOf: {
                "@type": "WebSite",
                name: "Kerneloom",
                url: site + "/",
              },
            }),
          }}
        />
        <div dangerouslySetInnerHTML={{ __html: doc.html }} />
        <a className="edit" href={`${repo}/blob/main/docs/${slug}.md`}>
          View this document on GitHub ↗
        </a>
      </article>
    </main>
  );
}
