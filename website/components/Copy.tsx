"use client";
import { useState } from "react";
export function Copy({ text }: { text: string }) {
  const [status, setStatus] = useState("Copy commands");
  return (
    <button
      className="copy"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setStatus("Copied");
        } catch {
          setStatus("Select commands to copy");
        }
      }}
      aria-live="polite"
    >
      {status}
    </button>
  );
}
