import json
from pathlib import Path

out = Path("assets")
base = 'font-family="Arial, Helvetica, sans-serif"'
svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="430" viewBox="0 0 1440 430" {base}><rect width="1440" height="430" rx="16" fill="#f4f5f2"/><path d="M0 356H1440" stroke="#d5dce0"/>'
svg += '<text x="60" y="68" font-size="16" letter-spacing="4" fill="#616b73">LAB AMBIENT / OPEN SOURCE</text><text x="56" y="184" font-size="90" letter-spacing="-4" fill="#222a30">Kerneloom</text><text x="60" y="243" font-size="27" fill="#43596b">Less weight. More evidence.</text><text x="60" y="294" font-size="18" fill="#616b73">Measured ONNX optimization for sensor models.</text>'
for i, count in enumerate([6, 9, 10, 7, 4]):
    x = 870 + i * 103
    for j in range(count):
        y = 75 + (j - (count - 1) / 2) * 22 + 105
        if i < 4:
            count2 = [6, 9, 10, 7, 4][i + 1]
            for k in range(count2):
                if (k + j) % 3 == 0:
                    yy = 75 + (k - (count2 - 1) / 2) * 22 + 105
                    svg += f'<path d="M{x} {y} C{x + 48} {y},{x + 55} {yy},{x + 103} {yy}" fill="none" stroke="#43596b" stroke-opacity=".14"/>'
        svg += f'<circle cx="{x}" cy="{y}" r="{4 if i < 4 else 6}" fill="{"#a3483d" if i == 4 else "#43596b"}" opacity="{0.6 if i < 4 else 1}"/>'
for x, label in [
    (60, "01  INSPECT"),
    (390, "02  COMPARE"),
    (740, "03  VALIDATE"),
    (1120, "04  DEPLOY"),
]:
    svg += f'<text x="{x}" y="400" font-size="15" letter-spacing="2" fill="#43596b">{label}</text>'
(out / "readme-banner.svg").write_text(svg + "</svg>")
linux = json.loads(Path("experiments/dsads/results-storage-linux.json").read_text())
arm = json.loads(Path("experiments/dsads/results-storage-macos.json").read_text())
large = [r for r in linux["runs"] if r["architecture"][1] == 512]
speed = [100 * (1 - r["test_latency_ratio"]) for r in large]
reduction = [
    100 * (1 - r["results"]["kerneloom_selected"]["bytes"] / r["results"]["ort_fp32"]["bytes"])
    for r in large
]
a = [
    100 * (1 - r["results"]["kerneloom_selected"]["bytes"] / r["results"]["ort_fp32"]["bytes"])
    for r in arm["runs"]
]
svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="580" viewBox="0 0 1440 580" {base}><rect width="1440" height="580" rx="16" fill="#f4f5f2"/><text x="52" y="52" font-size="16" letter-spacing="3" fill="#616b73">DSADS / MEASURED DEPLOYMENT RESULTS</text><text x="52" y="95" font-size="22" fill="#222a30">Standard ONNX. Two CPU platforms. Published evidence.</text><path d="M720 135V485" stroke="#d5dce0"/>'
for x, platform, recipe, big, sub in [
    (
        52,
        "LINUX x86_64 · 3 LARGER MLPs",
        "Dynamic INT8",
        f"{max(reduction):.1f}%",
        "smaller model files",
    ),
    (
        770,
        "macOS ARM · 6 MLPs",
        "FP16 storage · FP32 compute",
        f"{min(a):.1f}–{max(a):.1f}%",
        "smaller model files",
    ),
]:
    svg += f'<text x="{x}" y="157" font-size="15" letter-spacing="1" fill="#616b73">{platform}</text><text x="{x}" y="196" font-size="21" fill="#43596b">{recipe}</text><text x="{x - 3}" y="282" font-size="65" font-weight="700" letter-spacing="-2" fill="#a3483d">{big}</text><text x="{x}" y="318" font-size="20" fill="#222a30">{sub}</text>'
    for yy, label, w, col in [
        (355, "FP32", 445, "#b8c2c8"),
        (399, "Selected", 445 * (1 - (max(reduction) if x == 52 else max(a)) / 100), "#43596b"),
    ]:
        svg += f'<text x="{x}" y="{yy + 16}" font-size="16" fill="#616b73">{label}</text><rect x="{x + 97}" y="{yy}" width="{w}" height="20" rx="3" fill="{col}"/>'
svg += f'<text x="52" y="473" font-size="21" font-weight="700" fill="#a3483d">{min(speed):.1f}–{max(speed):.1f}% lower p50 vs optimized ORT FP32</text><text x="770" y="473" font-size="20" fill="#222a30">Accuracy unchanged · 5/6 latency budgets pass</text><path d="M52 508H1388" stroke="#d5dce0"/><text x="52" y="548" font-size="16" fill="#616b73">Same graphs as equivalent direct recipes. All failures retained. File savings do not imply RAM savings.</text></svg>'
(out / "deployment-evidence.svg").write_text(svg)
