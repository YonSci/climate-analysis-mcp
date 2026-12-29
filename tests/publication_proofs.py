"""Proofs of the publication maps, in outputs/publication/proofs/:

    .venv\\Scripts\\python tests\\publication_proofs.py

before/after of the four reference maps, a sheet with all four, colour-vision and greyscale views, frames laid over each other,
every significant cell of the OND trend, and contact sheets of the whole collection.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from climate import mapstyle as st, publication as pub
from climate.config import OUTPUTS

Image.MAX_IMAGE_PIXELS = None
OUT = pub.FOLDER / "proofs"
NAMES = ["africa_CDD_mean_2011-2025", "africa_dry_spells_main_longest_change_2011-2025_vs_1981-2010", "africa_PRCPTOT_mean_1981-2010", "africa_rainfall_OND_slope_per_decade_1981-2025"]
LETTER = "ABCD"
FONT = lambda s: ImageFont.truetype(str(ROOT / "climate/fonts/SourceSans3-Semibold.ttf"), s)


def page(name, height):
    im = Image.open(pub.FOLDER / "png" / f"{name}.png").convert("RGB")
    return im.resize((round(im.width * height / im.height), height), Image.LANCZOS)


def sheet(cells, cols, labels, pad=40, top=70):
    w, h = max(c.width for c in cells), max(c.height for c in cells)
    rows = -(-len(cells) // cols)
    o = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + top) + pad), "#e9ebec")
    d = ImageDraw.Draw(o)
    for k, (c, t) in enumerate(zip(cells, labels)):
        x, y = pad + k % cols * (w + pad), top + k // cols * (h + top)
        o.paste(c, (x, y))
        d.text((x, y - 52), t, fill="#1d1f21", font=FONT(34))
    return o


def simulate(im, kind):
    """Machado and others 2009, full strength; grey = luminance."""
    a = np.asarray(im, "float32") / 255
    a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    M = {"deuteranopia": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
         "protanopia": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
         "greyscale": [[0.2126, 0.7152, 0.0722]] * 3}[kind]
    a = np.clip(a @ np.array(M, "float32").T, 0, 1)
    a = np.where(a <= 0.0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - 0.055)
    return Image.fromarray((a * 255 + 0.5).astype("uint8"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    after = [page(n, 1614) for n in NAMES]
    for k, n in enumerate(NAMES):
        b = Image.open(OUTPUTS / "maps" / f"{n}.png").convert("RGB")
        b = b.resize((round(b.width * 1614 / b.height), 1614), Image.LANCZOS)
        sheet([b, after[k]], 2, [f"{LETTER[k]} before", f"{LETTER[k]} after"]).save(OUT / f"before_after_{LETTER[k]}.png")
    sheet(after, 2, [f"{c} · {n}" for c, n in zip(LETTER, ("Longest dry spell", "Change in the longest dry spell", "Rainfall on wet days", "October–December trend"))]).save(OUT / "four_maps.png")
    small = [a.resize((709, 807), Image.LANCZOS) for a in after]
    kinds = ("deuteranopia", "protanopia", "greyscale")
    sheet([simulate(a, k) for k in kinds for a in small], 4, [f"{c} {k}" for k in kinds for c in LETTER]).save(OUT / "colour_vision.png")
    # frames: the darkest of the four pages shows any line that does not coincide; only frame, coast and island boxes should repeat
    full = [np.asarray(Image.open(pub.FOLDER / "png" / f"{n}.png").convert("L")) for n in NAMES]
    Image.fromarray(np.minimum.reduce(full)).resize((1417, 1614), Image.LANCZOS).save(OUT / "frames_overlaid.png")
    # full density
    import matplotlib.pyplot as plt
    L = pub.layers(*pub.REFERENCE[3])
    L.dots, size = L.significant, st.DOT["size"]
    L.product.title += " – every significant cell (proof)"
    L.dot_rule = "every cell"
    st.DOT["size"] = 0.7
    st.DOT["edge"] = 0
    fig, _ = pub.figure(L)
    st.DOT.update(size=size, edge=0.2)
    fig.savefig(OUT / "significance_full_density_D.png", dpi=600)
    plt.close(fig)
    # contact sheets
    names = sorted(p.stem for p in (pub.FOLDER / "webp").glob("*.webp"))
    for s in range(0, len(names), 20):
        part = names[s:s + 20]
        cells = [Image.open(pub.FOLDER / "webp" / f"{n}.webp").convert("RGB").resize((472, 538), Image.LANCZOS) for n in part]
        o = sheet(cells, 5, ["" for _ in part], pad=20, top=20)
        o.save(OUT / f"contact_sheet_{s // 20 + 1}.png")
    print(f"{len(names)} maps on the contact sheets; proofs in {OUT}")


if __name__ == "__main__":
    main()
