"""SVG figures for the price-sensitivity study, styled after the existing docs figures."""

from __future__ import annotations

from pathlib import Path

NAVY = "#152E41"
MUTED = "#455D70"
GRID = "#DFE7EA"
BG = "#F8FAFB"
LOSSLESS = "#275BC6"
LOSSY = "#963C92"
MODEL_LABELS = {
    "mean7": "7-day mean",
    "daytype": "Day-type mean",
    "tf_03": "MSE tf_03",
    "tl_spo_a0": "SPO+ tl_spo_a0",
    "tl_spo_a0.5": "Mix tl_spo_a0.5",
    "dfl_44": "dfl_44",
    "e5fourier_dfl": "e5fourier_dfl",
    "e1full_mse": "e1full_mse",
    "blend_lossless": "Lossless blend",
    "blend_lossy": "Lossy blend",
}


def _svg(width, height, title, desc, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-labelledby="title desc">\n'
        f'<title id="title">{title}</title>\n'
        f'<desc id="desc">{desc}</desc>\n'
        f'<rect width="{width}" height="{height}" rx="18" fill="{BG}"/>\n'
        f'<g font-family="Inter, Arial, sans-serif">\n{body}</g>\n</svg>\n'
    )


def _scale(values, lo, hi, a, b):
    if hi == lo:
        return [(a + b) / 2] * len(values)
    return [a + (v - lo) / (hi - lo) * (b - a) for v in values]


def scatter_level_vs_spread(rows, path, split):
    width, height = 1120, 640
    left, right, top, bottom = 90, 1040, 120, 540
    xs = [r["daily_mean_mae"] for r in rows]
    ys = [r["pairwise_spread_mae"] for r in rows]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    pad_x = 0.18 * (xmax - xmin or 1)
    pad_y = 0.12 * (ymax - ymin or 1)
    xmin, xmax = xmin - pad_x, xmax + pad_x
    ymin, ymax = ymin - pad_y, ymax + pad_y
    parts = [
        f'<text x="40" y="48" font-size="28" font-weight="700" fill="{NAVY}">'
        "Price level accuracy versus relative price accuracy</text>",
        f'<text x="40" y="78" font-size="16" fill="{MUTED}">'
        f"{split} split · Daily Mean MAE against Pairwise Spread MAE · USD/MWh</text>",
        f'<path d="M{left},{top} L{left},{bottom} L{right},{bottom}" fill="none" stroke="{GRID}" stroke-width="2"/>',
    ]
    for x, y, row in zip(xs, ys, rows):
        px = _scale([x], xmin, xmax, left, right)[0]
        py = _scale([y], ymin, ymax, bottom, top)[0]
        color = LOSSY if "spo" in row["model"] or row["model"] == "blend_lossy" else LOSSLESS
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{color}"/>')
        parts.append(
            f'<text x="{px + 8:.1f}" y="{py - 8:.1f}" font-size="12" fill="{NAVY}">'
            f'{MODEL_LABELS.get(row["model"], row["model"])}</text>'
        )
    parts.append(
        f'<text x="{(left + right) / 2:.1f}" y="590" font-size="15" text-anchor="middle" fill="{MUTED}">'
        "Daily Mean MAE (USD/MWh)</text>"
    )
    parts.append(
        f'<text x="28" y="{(top + bottom) / 2:.1f}" font-size="15" text-anchor="middle" fill="{MUTED}" '
        f'transform="rotate(-90 28 {(top + bottom) / 2:.1f})">Pairwise Spread MAE (USD/MWh)</text>'
    )
    Path(path).write_text(
        _svg(
            width,
            height,
            "Price level accuracy versus relative price accuracy",
            "Each point is one forecast. Lower values are more accurate.",
            "\n".join(parts),
        ),
        encoding="utf-8",
    )


def bars_oracle_correction(rows, path, split):
    width, height = 1280, 680
    left, right, top, bottom = 80, 1220, 130, 520
    models = [r["model"] for r in rows]
    lossless = [r["lossless_delta"] for r in rows]
    lossy = [r["lossy_delta"] for r in rows]
    bounds = lossless + lossy + [0]
    for row in rows:
        bounds.extend([row["lossless_ci_low"], row["lossless_ci_high"], row["lossy_ci_low"], row["lossy_ci_high"]])
    lo = min(bounds)
    hi = max(bounds)
    pad = 0.12 * (hi - lo or 1)
    lo, hi = lo - pad, hi + pad
    zero = _scale([0], lo, hi, bottom, top)[0]
    group = (right - left) / len(models)
    parts = [
        f'<text x="40" y="48" font-size="28" font-weight="700" fill="{NAVY}">'
        "Revenue impact of oracle price-level correction</text>",
        f'<text x="40" y="78" font-size="16" fill="{MUTED}">'
        f"{split} split · Oracle Diagnostic — Not Deployable · change versus the original forecast (USD)</text>",
        f'<path d="M{left},{zero:.1f} L{right},{zero:.1f}" fill="none" stroke="{GRID}" stroke-width="2"/>',
        f'<rect x="860" y="96" width="14" height="14" fill="{LOSSLESS}"/>',
        f'<text x="880" y="108" font-size="14" fill="{NAVY}">Lossless</text>',
        f'<rect x="960" y="96" width="14" height="14" fill="{LOSSY}"/>',
        f'<text x="980" y="108" font-size="14" fill="{NAVY}">Lossy</text>',
    ]
    for i, row in enumerate(rows):
        x0 = left + i * group
        for delta, ci, color, offset in (
            (row["lossless_delta"], [row["lossless_ci_low"], row["lossless_ci_high"]], LOSSLESS, 0.18),
            (row["lossy_delta"], [row["lossy_ci_low"], row["lossy_ci_high"]], LOSSY, 0.52),
        ):
            x = x0 + offset * group
            y = _scale([delta], lo, hi, bottom, top)[0]
            y0, y1 = sorted((y, zero))
            parts.append(
                f'<rect x="{x:.1f}" y="{y0:.1f}" width="{0.28 * group:.1f}" height="{max(y1 - y0, 1):.1f}" fill="{color}"/>'
            )
            if ci:
                c0 = _scale([ci[0]], lo, hi, bottom, top)[0]
                c1 = _scale([ci[1]], lo, hi, bottom, top)[0]
                cx = x + 0.14 * group
                parts.append(
                    f'<path d="M{cx:.1f},{c0:.1f} L{cx:.1f},{c1:.1f}" stroke="{NAVY}" stroke-width="1.5"/>'
                )
        parts.append(
            f'<text x="{x0 + 0.5 * group:.1f}" y="548" font-size="11" text-anchor="end" fill="{MUTED}" '
            f'transform="rotate(-35 {x0 + 0.5 * group:.1f} 548)">{MODEL_LABELS.get(row["model"], row["model"])}</text>'
        )
    Path(path).write_text(
        _svg(
            width,
            height,
            "Revenue impact of oracle price-level correction",
            "Grouped bars show the revenue change after matching each day's mean forecast to the realized mean.",
            "\n".join(parts),
        ),
        encoding="utf-8",
    )


def lines_shift_sensitivity(series, path, split, model):
    width, height = 1120, 620
    left, right, top, bottom = 90, 1040, 120, 500
    shifts = series["shifts"]
    lossless = series["lossless"]
    lossy = series["lossy"]
    ymin = min(lossless + lossy + [0])
    ymax = max(lossless + lossy + [0])
    pad = 0.1 * (ymax - ymin or 1)
    ymin, ymax = ymin - pad, ymax + pad
    parts = [
        f'<text x="40" y="48" font-size="28" font-weight="700" fill="{NAVY}">'
        "Revenue sensitivity to uniform price shifts</text>",
        f'<text x="40" y="78" font-size="16" fill="{MUTED}">'
        f"{split} split · {MODEL_LABELS.get(model, model)} · revenue change from the unshifted forecast (USD)</text>",
        f'<path d="M{left},{top} L{left},{bottom} L{right},{bottom}" fill="none" stroke="{GRID}" stroke-width="2"/>',
        f'<rect x="820" y="96" width="14" height="14" fill="{LOSSLESS}"/>',
        f'<text x="840" y="108" font-size="14" fill="{NAVY}">Lossless</text>',
        f'<rect x="920" y="96" width="14" height="14" fill="{LOSSY}"/>',
        f'<text x="940" y="108" font-size="14" fill="{NAVY}">Lossy</text>',
    ]
    xs = _scale(shifts, min(shifts), max(shifts), left, right)
    for values, color in ((lossless, LOSSLESS), (lossy, LOSSY)):
        ys = _scale(values, ymin, ymax, bottom, top)
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x, y in zip(xs, ys):
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
    zero_y = _scale([0], ymin, ymax, bottom, top)[0]
    parts.append(
        f'<path d="M{left},{zero_y:.1f} L{right},{zero_y:.1f}" fill="none" stroke="{GRID}" stroke-width="1.5"/>'
    )
    for x, shift in zip(xs, shifts):
        parts.append(
            f'<text x="{x:.1f}" y="528" font-size="13" text-anchor="middle" fill="{MUTED}">{shift:g}</text>'
        )
    parts.append(
        f'<text x="{(left + right) / 2:.1f}" y="568" font-size="15" text-anchor="middle" fill="{MUTED}">'
        "Uniform price shift (USD/MWh)</text>"
    )
    Path(path).write_text(
        _svg(
            width,
            height,
            "Revenue sensitivity to uniform price shifts",
            "Both batteries are scored after adding the same constant to every hourly forecast.",
            "\n".join(parts),
        ),
        encoding="utf-8",
    )
