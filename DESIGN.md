---
name: Kerneloom
description: Warm, precise tools for measured model optimization.
colors:
  paper: "#f5f3eb"
  ink: "#292e25"
  muted: "#626758"
  line: "#d6d8c9"
  olive: "#44513b"
  clay: "#a65332"
  result: "#a2382e"
  olive-hover: "#2a3823"
  weave-surface: "#e9eadc"
  code-surface: "#e8e9df"
  evidence-deep: "#303b2d"
  evidence-surface: "#e8e9dc"
  light-action: "#e5e8d5"
  white: "#ffffff"
typography:
  display:
    fontFamily: "Manrope, sans-serif"
    fontSize: "clamp(44px, 4.8vw, 70px)"
    fontWeight: 500
    lineHeight: 1.13
    letterSpacing: "-0.04em"
  headline:
    fontFamily: "Manrope, sans-serif"
    fontSize: "clamp(32px, 3.4vw, 48px)"
    fontWeight: 500
    lineHeight: 1.18
    letterSpacing: "-0.035em"
  title:
    fontFamily: "Manrope, sans-serif"
    fontSize: "21px"
    fontWeight: 500
    lineHeight: 1.4
  body:
    fontFamily: "Manrope, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.7
  label:
    fontFamily: "Manrope, sans-serif"
    fontSize: "14px"
    fontWeight: 400
  code:
    fontFamily: "ui-monospace, SFMono-Regular, Consolas, monospace"
    fontSize: "13px"
    lineHeight: 1.9
rounded:
  inline-code: "3px"
  utility: "4px"
  segmented: "5px"
  action: "6px"
  panel: "12px"
  illustration: "14px"
spacing:
  small: "12px"
  prose: "18px"
  compact: "22px"
  panel: "24px"
  gutter: "32px"
  section-mobile: "55px"
  section-large: "100px"
components:
  button-primary:
    backgroundColor: "{colors.olive}"
    textColor: "{colors.white}"
    typography: "{typography.label}"
    rounded: "{rounded.action}"
    padding: "15px 22px"
  button-primary-hover:
    backgroundColor: "{colors.olive-hover}"
    textColor: "{colors.white}"
  button-light:
    backgroundColor: "{colors.light-action}"
    textColor: "{colors.evidence-deep}"
    typography: "{typography.label}"
    rounded: "{rounded.action}"
    padding: "15px 22px"
  copy-button:
    backgroundColor: "transparent"
    textColor: "#35412e"
    rounded: "{rounded.utility}"
    padding: "6px 10px"
  terminal:
    backgroundColor: "{colors.code-surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.panel}"
    padding: "24px"
  evidence-sheet:
    backgroundColor: "{colors.evidence-surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.panel}"
    padding: "28px 30px"
---

# Design System: Kerneloom

## Overview

**Creative North Star: "A precise tool, softly woven."**

Kerneloom combines warm material colors with clear technical structure. Paper, olive and clay
make the interface comfortable; restrained typography, readable commands and explicit results
keep it a software tool. The woven signal illustration expresses the project's name and model
precision concept without posing as a simulation or measured result.

The established Lab Ambient direction is sophisticated, calm technology. The public experience
uses English, avoids neon styling and generic magazine layouts, and gives working instructions
and evidence room to be understood. Product claims come from the repository's current results.

**Key Characteristics:**

- Warm paper surfaces and muted natural color.
- Precise sans-serif typography with conventional monospace code.
- Flat sections, clear dividers and restrained rounded panels.
- Real commands and evidence presented separately from conceptual artwork.

## Colors

The palette carries the warmth through surfaces, rather than saturated decoration. The exact
values in the frontmatter are extracted from `website/app/style.css` and remain normative.

Olive is the primary action color and a headline accent. Clay is the secondary accent for
step numbers, selected linework and keyboard focus. Paper, ink, muted text and divider tones
carry the majority of the interface. Deep olive creates the evidence section's tonal contrast;
its pale result sheet remains easy to read.

**The Evidence Rule.** Illustrations and measurements must retain distinct labels; color alone
must never imply that a concept drawing is a verified benchmark.

## Typography

Manrope is the display and body family, self-hosted through the project's font package at
weights 400, 500, 600 and 700. Code uses the native monospace stack. Headlines use medium weight,
close tracking and balanced wrapping; labels stay quiet and compact.

The hero display uses the frontmatter clamp, with 46px at the intermediate breakpoint and
48px on mobile. Documentation is a reading surface: its h1 is 44px on desktop and 34px on
mobile; h2 is 28px and then 26px. Body paragraphs are capped at 70 characters where the
layout allows. Code scrolls horizontally instead of shrinking to unreadable sizes.

## Layout

The wide layout uses a 1320px content basis and at least 32px side padding. The header is
108px tall, with a 32px mark. Hero content uses equal columns and a 40px gap; workflow,
evidence and quick-start sections use `1fr 1.1fr` with a 100px gap. Large content sections
normally have 90–100px vertical padding.

At 1000px and below, split-section gaps reduce to 45px. At 720px and below, the layout becomes
one column, side gutters become 22px and most section padding becomes 55px. The header becomes
84px tall; the Models and Evidence links leave the compact header while Docs and GitHub remain.

Documentation uses a 240px sidebar, 70px gap and up to 830px content column. At the intermediate
breakpoint, the sidebar is 190px with a 35px gap. On mobile it becomes a horizontal, scrollable
navigation row above the article. Tables and code retain overflow behavior rather than forcing
page-wide horizontal scrolling.

## Elevation & Depth

The implemented design has no shadow system. Depth comes from tonal changes, thin borders and
content hierarchy. The evidence section is a dark field with a light sheet; the terminal and
illustration use subtly different pale surfaces. New surfaces should follow that quiet layering
instead of adding floating cards or glossy effects.

## Shapes

Action corners are 6px, utility controls 3–5px, content panels 12px and the illustration frame
14px. Lines are generally 1px. The brand mark is a square woven grid interrupted by a diagonal
strand. The concept figure uses curved SVG threads, with clay strands interspersed among olive
and neutral lines; it is the expressive element, not a template for every component.

## Components

### Buttons and utilities

Primary actions are olive with white text, 15px by 22px padding and a 6px radius. Hover darkens
the fill over 0.2 seconds. The light variant reverses the contrast inside the evidence section.
Copy controls are smaller outlined utilities and report clipboard success or fallback text.
All interactive controls expose a 3px clay `:focus-visible` outline with a 5px offset.

### Navigation

The header pairs the woven mark and wordmark with plain text links. Hover uses clay without
adding a filled background. Documentation navigation uses compact rounded rows; its current
page has a pale olive fill and an explicit `aria-current` attribute. A keyboard-visible skip
link leads to the main content.

### Terminal and evidence sheet

The terminal is a flat pale panel with a command label, copy utility, horizontally scrollable
monospace commands and a separated output hint. The evidence sheet uses aligned name/value
rows and thin dividers. Numeric results must retain their measurement context and links to
source evidence. These panels are functional artifacts, not interchangeable feature cards.

### Woven precision illustration

The FP32/INT8 controls are a semantic pressed-button group. Changing the state adjusts thread
width, horizontal scale and selected strand opacity. The transition lasts one second; it does
not change any real model or display a claimed simulated measurement. A visible concept label
and descriptive SVG alternative text keep this distinction explicit.

### FAQ and documentation

FAQ entries use native `details` and `summary` with divider rows. Documentation preserves the
normal semantics of headings, lists, tables, links and code blocks. Reduced-motion preferences
disable transitions and smooth scrolling. Do not introduce hover-only access to information.

## Do's and Don'ts

### Do

- **Do** keep commands, output paths and measured evidence readable and selectable.
- **Do** use warm surfaces, olive actions and clay accents with clear contrast.
- **Do** preserve visible focus, responsive overflow and reduced-motion behavior.
- **Do** label conceptual artwork separately from measured results.

### Don't

- **Don't** introduce neon gradients, glossy metallic UI or generic magazine styling.
- **Don't** imply that a smaller visual illustration proves a model is faster.
- **Don't** replace the flat tonal hierarchy with decorative shadows on every panel.
- **Don't** hide essential instructions inside animation or hover interactions.

### Precision switch motion
FP32 begins as 32 expanded strands; INT8 gathers the strands into eight compact bundles. A 1,150 ms quartic ease-out morph changes actual Bézier geometry, accompanied by a bounded clay-colored travel pulse and a subtle surface shift. Rapid reversal continues from the current geometry. No idle animation; reduced-motion preferences switch directly. The field remains explicitly conceptual.

### Measured results and first-screen comparisons

Warm red (`#a2382e`) and weight 700 emphasize measured gains, as requested for the public
results. Headline maxima state their platform, baseline and best-observed scope. Summary-table
highlights require independent quality and resource budgets to pass. Failures remain visible.

The homepage combines a compact, full-width woven precision illustration with a separate
interactive comparison. The latter reads a build-generated projection of the committed DSADS
records; it exposes all six models on each platform, including a failed budget and no-selection
state. File bytes and p50 use independent zero-based proportional bar scales. Changing the
platform preserves the model and seed. No result is inferred from the concept animation.

Measured bars transition over 650 ms and honor reduced motion. The hero uses 42/46px vertical
padding (60px on wide screens); numeric highlights use max-content columns on desktop and
balanced columns on mobile. Documentation preserves readable tables and places an evidence
summary before the detailed protocol. Supporting claims link to full records and direct baselines.
