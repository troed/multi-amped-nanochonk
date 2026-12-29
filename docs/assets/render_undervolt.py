#!/usr/bin/env python3
"""Render the README "Undervolting and overclocking" diagram.

Standalone standard-library SVG generator (any python3 >= 3.8), matching
docs/assets/render.py's palette and layout conventions (INK/MUTED/RULE/
BLUE/TEAL, WIDTH 1280, MARGIN 48) without importing it: render.py targets
python3.11 and reads live repo inputs, while this diagram's inputs are the
measured constants below. Per repo rule, the generated SVG ships together
with this script.

Data: measured single-run numbers on crunch (3x RTX A2000 12GB,
Mistral-5-Nano, engine /metrics deltas, 75 W VIX power cap).
Panel A: core-clock locks only, 2026-12-27 (nvidia workspace
analysis/ninfer_clock_bench_20261227.md).
Panel B: GPU-clock offsets at lock 210..1500, 2026-12-29 (analysis/
ninfer_uv_matrix_20261229.md). J/tok under Panel B = box power / decode
tok/s for offsets 0..+350; the cold-only +400 run has no comparable J/tok.

Run: python3 docs/assets/render_undervolt.py
"""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent

INK, MUTED, RULE = '#102443', '#465d76', '#dce5ed'
BLUE, TEAL, RED = '#2059d7', '#007d72', '#cc3333'
BAND = '#f1f5f9'
WIDTH, MARGIN = 1280, 48
RIGHT = WIDTH - MARGIN
PL, PR = 118, 1162          # plot-area left/right edges
PH = 300                    # plot height
DEC_LO, DEC_HI = 95.0, 115.0
PF_LO, PF_HI = 1800.0, 2100.0
H = 1190


def text(x, y, label, size=23, color=INK, bold=False, anchor='start'):
    return (f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">'
            f'{escape(label)}</text>')


def rect(x, y, width, height, color, radius=0):
    return (f'<rect x="{x:g}" y="{y:g}" width="{width:g}" height="{height:g}" '
            f'rx="{radius}" fill="{color}"/>')


def line(x1, y1, x2, y2, color=RULE, width=1.5):
    return (f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" '
            f'stroke="{color}" stroke-width="{width:g}"/>')


def circle(x, y, color, hollow=False):
    if hollow:
        return (f'<circle cx="{x:g}" cy="{y:g}" r="6.5" fill="white" '
                f'stroke="{RED}" stroke-width="3"/>')
    return f'<circle cx="{x:g}" cy="{y:g}" r="6" fill="{color}"/>'


def xat(i, n):
    return PL + (i + 0.5) * (PR - PL) / n


def ydec(v, top):
    return top + PH - (v - DEC_LO) / (DEC_HI - DEC_LO) * PH


def ypf(v, top):
    return top + PH - (v - PF_LO) / (PF_HI - PF_LO) * PH


PANEL_A = {
    'top': 235,
    'title': 'Core clock locks (lock-only, 2026-12-27)',
    'subtitle': ('nvuv -g 210..N on all three GPUs · offsets 0 · '
                 'decode = 3 concurrent x 2048 tok · prefill = 2 x ~44.8K-token prompts'),
    'cats': ['default', 'lock 1600', 'lock 1500', 'lock 1400'],
    'dec': [109.19, 108.03, 104.86, 100.17],
    'dec_lbl': ['109.19', '108.03', '104.86', '100.17'],
    'pf': [1892.4, 1886.6, 1893.2, 1896.0],
    'pf_lbl': ['1892.4', '1886.6', '1893.2', '1896.0'],
    'note': ('Prefill is lock-insensitive; decode falls with the lock — the '
             'power/throughput trade-off, J/tok 2.01 → 1.64.'),
}

PANEL_B = {
    'top': 705,
    'title': "Clock offset ('boost') at lock 210..1500 (2026-12-29)",
    'subtitle': ('nvuv -G N (MHz) on all three GPUs · production choice (2026-12-29): '
                 '+300 on all three cards'),
    'cats': ['+0', '+200', '+300', '+350', '+400'],
    'dec': [106.6, 105.9, 105.7, 106.5, 104.1],
    'dec_lbl': ['106.6', '105.9', '105.7', '106.5', '104.1'],
    'pf': [1837, 1965, 2032, 2044, 2006],
    'pf_lbl': ['1837', '1965', '2032', '2044', '2006'],
    'jtok': ['1.70', '1.49', '1.42', '1.38', None],
    'band': (2, 4),
    'flag': {4},
    'red_annot': ['+400 warm: C4 Xid 13 ×2 (decode), C5 Xid 31 ×2 (prefill);',
                  'the one clean +400 pass was a cold GPU.',
                  'GPU0 prefill bottleneck: 72 W, 80 \u00b0C peak.'],
    'note': ('Decode flat vs offset at fixed lock, power falls; prefill +7%/+11% '
             'at +200/+300 — hypothesis: power-cap-bound (unconfirmed).'),
}


def panel(p):
    top = p['top']
    bottom = top + PH
    n = len(p['cats'])
    step = (PR - PL) / n
    body = []
    if 'band' in p:
        i0, i1 = p['band']
        bx0 = xat(i0, n) - step / 2
        bx1 = xat(i1, n) + step / 2
        body.append(rect(bx0, top, bx1 - bx0, PH, BAND))
        body.append(text((bx0 + bx1) / 2, top + 24, 'boundary region — production +300; +400 unstable warm',
                         17, MUTED, True, 'middle'))
    v = DEC_LO
    while v <= DEC_HI + 1e-9:
        y = ydec(v, top)
        body.append(line(PL, y, PR, y))
        body.append(text(PL - 10, y + 5, f'{v:g}', 16, MUTED, False, 'end'))
        v += 5
    v = PF_LO
    while v <= PF_HI + 1e-9:
        y = ypf(v, top)
        body.append(line(PR, y, PR + 8, y))
        body.append(text(PR + 14, y + 5, f'{v:g}', 16, MUTED))
        v += 100
    body += [line(PL, top, PL, bottom, RULE, 2),
             line(PR, top, PR, bottom, RULE, 2),
             line(PL, bottom, PR, bottom, RULE, 2)]
    body.append(text(PL, top - 11, 'decode tok/s', 18, BLUE, True))
    body.append(text(PR, top - 11, 'prefill tok/s', 18, TEAL, True, 'end'))
    dy = [ydec(v, top) for v in p['dec']]
    py = [ypf(v, top) for v in p['pf']]
    dx = [xat(i, n) for i in range(n)]
    body.append('<polyline fill="none" stroke="%s" stroke-width="3" points="%s"/>'
                % (BLUE, ' '.join(f'{x:g},{y:g}' for x, y in zip(dx, dy))))
    body.append('<polyline fill="none" stroke="%s" stroke-width="3" points="%s"/>'
                % (TEAL, ' '.join(f'{x:g},{y:g}' for x, y in zip(dx, py))))
    flag = p.get('flag', set())
    for i in range(n):
        body.append(circle(dx[i], dy[i], BLUE, i in flag))
        body.append(circle(dx[i], py[i], TEAL, i in flag))
    for i in range(n):
        lbl_y = dy[i] - 13 if dy[i] < py[i] else dy[i] + 25
        body.append(text(dx[i], lbl_y, p['dec_lbl'][i], 18, BLUE, True, 'middle'))
        body.append(text(dx[i] + 13, py[i] + 5, p['pf_lbl'][i], 18, TEAL, True))
    for i, cat in enumerate(p['cats']):
        color = RED if i in flag else INK
        body.append(text(dx[i], bottom + 28, cat, 20, color, i in flag, 'middle'))
    if 'jtok' in p:
        body.append(text(PL, bottom + 52, 'J/tok', 16, MUTED, True))
        for i, jt in enumerate(p['jtok']):
            if jt:
                body.append(text(dx[i], bottom + 52, jt, 16, MUTED, False, 'middle'))
    for k, s in enumerate(p.get('red_annot', [])):
        body.append(text(PR - 84, bottom - 48 + 22 * k, s, 17, RED, False, 'end'))
    body.append(text(MARGIN, bottom + 82, p['note'], 17, MUTED))
    body.append(text(MARGIN, top - 57, p['title'], 28, INK, True))
    body.append(text(MARGIN, top - 33, p['subtitle'], 19, MUTED))
    return body


def main():
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{H}" '
        f'viewBox="0 0 {WIDTH} {H}" role="img" aria-labelledby="title desc">',
        '<title id="title">NInfer-all — decode and prefill vs clock locks and offsets</title>',
        '<desc id="desc">Decode throughput (left axis, blue) and prefill throughput '
        '(right axis, teal) on three RTX A2000 12GB GPUs. Panel A, core-clock locks '
        'only: decode falls from 109.19 to 100.17 tok/s from the default to a 1400 MHz '
        'lock while prefill stays near 1890 tok/s. Panel B, clock offsets at a 1500 MHz '
        'lock: decode stays flat near 104-107 tok/s while prefill rises from 1837 to '
        '2044 tok/s at +350 MHz; the +400 MHz point is warm-unstable (C4 decode crashes, '
        'C5 prefill crashes); production uses +300 on all three cards. Prefill remains '
        'GPU0-limited (72 W, 80 \u00b0C peak).</desc>',
        '<!-- Generated by docs/assets/render_undervolt.py -->',
        rect(0, 0, WIDTH, H, 'white'),
        '<g font-family="Arial, Helvetica, sans-serif">',
        f'<path fill="{BLUE}" d="M1070 48h9l-10 24h-9zM1084 48h9l-10 24h-9z"/>',
        f'<path fill="{TEAL}" d="M1098 48h9l-10 24h-9z"/>',
        text(RIGHT, 70, 'NInfer-all', 26, INK, True, 'end'),
        text(MARGIN, 77, 'Decode and prefill vs locks and offsets', 46, INK, True),
        text(MARGIN, 121, '3x RTX A2000 12GB · Mistral-5-Nano · engine /metrics '
                          'deltas · 75 W VIX cap', 25, MUTED),
        *panel(PANEL_A),
        *panel(PANEL_B),
        rect(MARGIN, H - 79, RIGHT - MARGIN, 2, RULE),
        text(MARGIN, H - 32, 'J/tok = box power ÷ decode tok/s · 3x RTX A2000 12GB · '
                             'Mistral-5-Nano · engine /metrics deltas · single runs.',
             20, MUTED),
        '</g></svg>', '',
    ]
    out = OUT / 'undervolt-clock-matrix.svg'
    out.write_text('\n'.join(body), encoding='utf-8', newline='\n')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()