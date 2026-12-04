import Link from "next/link";
export default function NotFound() {
  return (
    <main id="main" className="not-found">
      <h1>This page isn’t here.</h1>
      <p>
        The project is evolving. Start with the documentation or return home.
      </p>
      <Link className="button" href="/docs/getting-started/">
        Read the getting started guide
      </Link>
    </main>
  );
}
