"use client";
import { useState } from "react";
export function Weave() {
  const [compact, setCompact] = useState(true);
  return (
    <div className={`weave ${compact ? "compact" : ""}`}>
      <div className="weave-toolbar">
        <span>Precision, with purpose.</span>
        <div role="group" aria-label="Conceptual precision illustration">
          <button aria-pressed={!compact} onClick={() => setCompact(false)}>
            FP32
          </button>
          <button aria-pressed={compact} onClick={() => setCompact(true)}>
            INT8
          </button>
        </div>
      </div>
      <svg
        viewBox="0 0 640 430"
        role="img"
        aria-label="Conceptual woven signal field, changing density with precision. This is an illustration, not a simulation."
      >
        {Array.from({ length: 34 }, (_, i) => (
          <path
            key={i}
            className="thread"
            style={{ "--i": i } as React.CSSProperties}
            d={`M ${35 + i * 15} 20 C ${30 + i * 10} 130, ${580 - i * 12} 240, ${80 + i * 14} 405`}
            fill="none"
            stroke={
              i % 4 === 0 ? "#a65332" : i % 3 === 0 ? "#6e7654" : "#b4b19d"
            }
            strokeWidth={i % 4 === 0 ? 3 : 1.6}
          />
        ))}
        {Array.from({ length: 23 }, (_, i) => (
          <path
            key={i}
            className="cross"
            d={`M 40 ${45 + i * 15} C 240 ${-20 + i * 20}, 400 ${210 + i * 6}, 600 ${42 + i * 15}`}
            fill="none"
            stroke="#777e58"
            strokeWidth="1"
            opacity=".45"
          />
        ))}
      </svg>
      <div className="weave-caption">
        <span>Less weight. Keep what matters.</span>
        <span>Concept illustration</span>
      </div>
    </div>
  );
}
