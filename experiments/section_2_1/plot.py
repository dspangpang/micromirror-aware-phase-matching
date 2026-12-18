"""Full-area matched Figure 2. Plot numerical model samples directly.
No fits or smoothing of the curves or the simulation points."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, StrMethodFormatter

# Keep the publication font when installed. Liberation Serif is metrically compatible.
try:
    for weight in ("normal", "bold"):
        findfont(
            FontProperties(family="Times New Roman", weight=weight),
            fallback_to_default=False,
        )
    family = "Times New Roman"
except ValueError:
    family = "Liberation Serif"
    findfont(FontProperties(family=family), fallback_to_default=False)
    print(
        "Using Liberation Serif. Install Times New Roman for the manuscript typography."
    )
mpl.rcParams.update(
    {
        "lines.linewidth": 1.2,
        "patch.linewidth": 0.6,
        "savefig.dpi": 300,
        "font.sans-serif": [family, "DejaVu Sans"],
    }
)
ink = "#1e2832"
mpl.rcParams.update(
    {
        "font.family": [family, "serif"],
        "font.size": 7.6,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "axes.linewidth": 0.38,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#819099",
        "axes.grid": False,
        "text.color": ink,
        "xtick.color": "#819099",
        "ytick.color": "#819099",
        "xtick.labelcolor": "#2e3b44",
        "ytick.labelcolor": "#2e3b44",
        "mathtext.fontset": "custom",
        "mathtext.rm": family,
        "mathtext.it": family + ":italic",
        "mathtext.bf": family + ":bold",
        "mathtext.cal": family + ":italic",
        "mathtext.sf": family,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "Fig2-Light-preserved",
        "savefig.bbox": None,
        "path.simplify": False,
        "figure.dpi": 240,
        "lines.dash_capstyle": "butt",
        "lines.scale_dashes": False,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }
)


def plot(source, base, tag="Figure2"):
    if not __debug__:
        raise RuntimeError("Plot verification requires assertions")
    base.mkdir(parents=True, exist_ok=True)

    def read(f):
        with (source / f).open() as fh:
            return list(csv.DictReader(fh))

    rows = read("paired_112.csv")
    pred = read("curves.csv")
    assert len(pred) == 14396 and len(rows) == 112
    assert all(r["projector"] == "float" for r in rows)
    # Thin only the displayed Blender markers. All paired values remain in the checks.
    hidden_conditions = {
        "period_0p09072",
        "period_0p3024",
        "angle_15",
        "angle_75",
        "sigma_c_1p6",
    }
    assert json.loads((source / "verification.json").read_text())["spp"] == 2048
    differences = {}
    # Work in the final paper's point coordinates; preserve the original PDF media box.
    W, H = 370.6, 370.6 * 362.905875 / 683.214

    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")

    def text(x, y, s, size=6.8, **kw):
        return fig.text(
            x / W,
            1 - y / H,
            s,
            fontsize=size,
            ha=kw.pop("ha", "center"),
            va="center",
            **kw,
        )

    def seg(x, y, x2, y2, **kw):
        fig.add_artist(
            Line2D(
                (x / W, x2 / W),
                (1 - y / H, 1 - y2 / H),
                transform=fig.transFigure,
                **kw,
            )
        )

    cameras = [
        ("8bit", "8-bit", "#B13D27"),
        ("10bit", "10-bit", "#08779F"),
        ("12bit", "12-bit", "#79529C"),
        ("float", "Continuous", "#2B424E"),
    ]
    cols = [
        (
            "period",
            "period_mm",
            "Fringe period",
            "(mm)",
            [0.06, 0.3, 0.6, 0.9],
            [90, 100, 110],
            (87.5, 116),
        ),
        (
            "sigma_p",
            "sigma_p",
            "Projector blur",
            "(carrier pixels)",
            [0, 0.5, 1],
            [5, 20, 100],
            (3.5, 210),
        ),
        (
            "angle",
            "angle_deg",
            "Phase gradient",
            "orientation (°)",
            [0, 30, 60, 90],
            [91, 93, 95],
            (90.5, 95.6),
        ),
        (
            "sigma_c",
            "sigma_c",
            "Camera blur",
            "(camera pixels)",
            [0, 1, 2],
            [20, 60, 100],
            (4, 107),
        ),
        (
            "fc",
            "fc_mm",
            "Camera focal",
            "length (mm)",
            [8, 10, 12, 14],
            [85, 90, 95, 100],
            (83.3, 102),
        ),
        (
            "fp",
            "fp_mm",
            "Projector focal",
            "length (mm)",
            [4, 6, 8, 10],
            [50, 100, 150],
            (40, 170),
        ),
    ]
    limits = {
        0: ([100, 106, 112], (95.0, 116.0)),
        1: ([0.01, 1, 100], (0.0032, 410)),
        2: ([97.5, 98.5, 99.5], (97.15, 99.86)),
        4: ([92, 96, 100], (91.0, 101.8)),
    }
    cols = [(*q[:5], *limits[i]) if i in limits else q for i, q in enumerate(cols)]
    # Shared ordinate and the two visual keys. The underlying data remain unchanged.
    y0 = 6.48
    size = 6.65
    text(68.8, y0 + 0.14, r"RMS of $\Delta Z_{\mathrm{mis}}$ (µm)", size, color=ink)
    seg(145.25, y0 + 0.15, 161.75, y0 + 0.15, lw=1.10, color="#61747E")
    text(165.05, y0, "Model prediction", size, ha="left", color=ink)
    seg(
        262.1,
        y0 + 0.15,
        262.1,
        y0 + 0.15,
        marker="s",
        ms=3.2,
        mew=0,
        ls="none",
        mfc="#2B424E",
        markevery=[0],
    )
    text(266.95, y0, "Blender reconstruction", size, ha="left", color=ink)

    # The column groups follow the two classes of variables in Section 2.1.
    def measure(s, size, bold=False):
        prop = FontProperties(
            family=family, size=size, weight="bold" if bold else "normal"
        )
        return (
            fig.canvas.get_renderer().get_text_width_height_descent(s, prop, False)[0]
            * 72
            / fig.dpi
        )

    def group(x0, x1, heading):
        cx = (x0 + x1) / 2
        seg(x0, 20.85, x1, 20.85, lw=0.34, color="#9FAEB6", solid_capstyle="butt")
        text(cx, 16.65, heading, 6.75, fontweight="bold")

    def subhead(x, letter, first, second):
        w = measure(letter, 6.8, True) + 1.87 + measure(first, 6.1)
        text(x - w / 2, 24.80, letter, 6.8, ha="left", fontweight="bold")
        text(x + w / 2, 25.0, first, 6.1, ha="right")
        text(x, 31.00, second, 5.92)

    group(38.2, 155.8, "Fringe pattern geometry")
    group(161.6, 368.15, "Imaging conditions")
    text(18.4, 24.6, "Camera\nprecision", 6.45, fontweight="bold", linespacing=1.02)
    selection = []
    axes = []
    used = defaultdict(int)
    checks = []
    # Keep the original scales, stroke sizes, data sequences and marker selection by parameter.
    order = [0, 2, 1, 3, 5, 4]
    xstarts = [48.0, 117.5, 172.0, 223.6, 277.5, 331.65]
    widths = [54.6, 36.5, 36.5, 36.5, 36.5, 38.65]
    labels = [
        (70.1, "Fringe", "period (mm)"),
        (129.5, "Phase gradient", "orientation (°)"),
        (185.0, "Projector", "blur (carrier px)"),
        (237.0, "Camera", "blur (px)"),
        (291.6, "Projector", "focal length (mm)"),
        (345.0, "Camera", "focal length (mm)"),
    ]
    for slot, c in enumerate(order):
        key, col, title, unit, xt, yt, lim = cols[c]
        L = xstarts[slot]
        aw = widths[c]
        letter = "abcdef"[slot]
        center, first, second = labels[slot]
        subhead(center, letter, first, second)
        for i, (name, label, color) in enumerate(cameras):
            y = 35.7 + i * 38.75
            h = 33.4
            if c == 0:
                text(18.4, y + h / 2, label, 6.8, color=color, fontweight="bold")
            ax = fig.add_axes([L / W, 1 - (y + h) / H, aw / W, h / H])
            axes.append(ax)
            sel = sorted(
                [
                    r
                    for r in rows
                    if r["camera"] == name
                    and (
                        r["condition"].startswith(key + "_")
                        or r["condition"] == "baseline"
                    )
                ],
                key=lambda r: float(r[col]),
            )
            assert len(sel) == [7, 6, 7, 5, 4, 4][c]
            for k in sel:
                used[k["condition"], name] += 1
            x = np.array([float(r[col]) for r in sel])
            b = np.array([float(r["blender_rms_um"]) for r in sel])
            line = [r for r in pred if r["parameter"] == col and r["camera"] == name]
            mx, m = np.array([(float(r["x"]), float(r["area_um"])) for r in line]).T
            anchors = [r for r in line if r["condition"]]
            assert [r["condition"] for r in sel] == [r["condition"] for r in anchors]
            np.testing.assert_allclose(
                x, [float(r["x"]) for r in anchors], rtol=0, atol=1e-12
            )
            assert np.all(np.diff(mx) > 0) and np.isfinite(m).all()
            for point, meas in zip(anchors, b):
                cond = point["condition"]
                val = float(point["area_um"])
                pair = (val, meas, abs(val - meas))
                if (cond, name) in differences:
                    np.testing.assert_allclose(
                        differences[cond, name], pair, rtol=0, atol=1e-9
                    )
                differences[cond, name] = pair
            assert (
                np.all(np.diff(x) > 0)
                and min(m.min(), b.min()) > lim[0]
                and max(m.max(), b.max()) < lim[1]
            ), (name, c, m.min(), m.max(), min(b), max(b), lim)
            if c == 1:
                ax.set_yscale("log")
                ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xticks(xt)
            ax.set_yticks(yt)
            for axis in [ax.xaxis, ax.yaxis]:
                axis.set_major_formatter(StrMethodFormatter("{x:g}"))
            if c == 1:
                ax.set_yticklabels([r"$10^{-2}$", "1", r"$10^2$"])
            margin = (0.042 if c == 0 else 0.066) * np.ptp(x)
            ax.set_xlim(x.min() - margin, x.max() + margin)
            ax.set_ylim(lim)
            ax.tick_params(
                direction="out",
                pad=1.1,
                length=1.25,
                width=0.35,
                labelbottom=i == 3,
                bottom=i == 3,
            )
            ax.tick_params(axis="y", length=0, pad=1.3)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DBE2E6", lw=0.285)
            pale = tuple(0.26 + 0.74 * q for q in to_rgb(color))
            ax.plot(
                mx,
                m,
                color=pale,
                lw=[0.59, 0.88, 0.60, 0.88, 0.8, 0.84][c],
                gid=letter + "-" + name + "-model",
            )
            sizes = np.full(len(x), 1.58 if c == 0 else 2.28)
            edgewidth = 0.22 if c == 0 else 0.29
            show = np.array([a["condition"] not in hidden_conditions for a in sel])
            assert int(show.sum()) == [5, 6, 5, 4, 4, 4][c] and show[0] and show[-1]
            for j, record in enumerate(sel):
                selection.append(
                    dict(
                        panel=letter,
                        camera=name,
                        parameter=col,
                        condition=record["condition"],
                        x=record[col],
                        blender_rms_um=record["blender_rms_um"],
                        svg_id=f"{letter}-{name}-point{j}",
                        displayed=int(show[j]),
                    )
                )
                if not show[j]:
                    continue
                style = dict(
                    marker="s",
                    markeredgewidth=edgewidth,
                    markeredgecolor="white",
                    markerfacecolor=color,
                )
                ax.plot(
                    x[j],
                    b[j],
                    ls="none",
                    markersize=sizes[j],
                    gid=letter + "-" + name + "-point" + str(j),
                    **style,
                )
            xy = (
                ax.transData.transform(np.column_stack([x[show], b[show]]))
                * 72
                / fig.dpi
            )
            edge = ax.bbox.get_points() * 72 / fig.dpi
            assert (
                min(np.min(xy - edge[0]), np.min(edge[1] - xy))
                > (sizes[0] + edgewidth) / 2
            ), (name, c)
            assert min(np.max(abs(np.diff(xy, axis=0)), axis=1)) > sizes[0] + edgewidth
            checks.append((letter, name, min(np.max(abs(np.diff(xy, axis=0)), axis=1))))
    assert len(used) == 112 and all(
        v == (6 if k[0] == "baseline" else 1) for k, v in used.items()
    )
    assert len(selection) == 132 and sum(r["displayed"] for r in selection) == 112
    assert (
        len({(r["condition"], r["camera"]) for r in selection if r["displayed"]}) == 92
    )
    with (base / "marker_selection.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=selection[0])
        w.writeheader()
        w.writerows(selection)
    print("closest markers", sorted(checks, key=lambda r: r[2])[:5])
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    elts = fig.texts + [
        a
        for ax in axes
        for a in ax.get_xticklabels() + ax.get_yticklabels()
        if a.get_visible()
    ]
    bb = [
        a.get_window_extent(ren)
        .transformed(fig.dpi_scale_trans.inverted())
        .transformed(mpl.transforms.Affine2D().scale(72))
        for a in elts
    ]
    for i, r in enumerate(bb):
        assert r.x0 >= 0 and r.x1 <= W and r.y0 >= 0 and r.y1 <= H, elts[i].get_text()
        for j in range(i):
            assert not r.overlaps(bb[j]), (
                elts[i].get_text(),
                elts[j].get_text(),
                r,
                bb[j],
            )
    for bb0, txt in zip(bb, elts):
        for ax in axes:
            q = ax.get_position()
            b0 = mpl.transforms.Bbox.from_extents(
                q.x0 * W, q.y0 * H, q.x1 * W, q.y1 * H
            )
            assert not bb0.overlaps(b0), txt.get_text()
    assert len(differences) == 112
    for r in rows:
        np.testing.assert_allclose(
            differences[r["condition"], r["camera"]],
            [
                float(r[k])
                for k in (
                    "model_rms_um",
                    "blender_rms_um",
                    "absolute_gap_between_rms_um",
                )
            ],
            atol=1e-9,
            rtol=0,
        )
    print(tag, np.mean([v[2] for v in differences.values()]))
    print("ticks + labels", len(bb), "pairs", len(used))
    # The physical page (PDF) has the same dimensions as the reference artwork.
    # PDF coordinates are scaled uniformly to the original media box.
    fig.savefig(base / (tag + ".png"), dpi=600, facecolor="white")
    fig.savefig(base / (tag + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(base / (tag + ".svg"), metadata={"Date": None})
    plt.close(fig)
    # Convert from figure drawing points to the reference media box.
    from io import BytesIO

    from pypdf import PdfReader, PdfWriter

    output = base / (tag + ".pdf")
    pdf = PdfReader(BytesIO(output.read_bytes()))
    pdf.pages[0].scale_to(683.214, 362.905875)
    writer = PdfWriter()
    writer.add_page(pdf.pages[0])
    writer.write(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "source-data/figure2",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.data.resolve():
        parser.error("Select a separate output directory")
    args.output.mkdir(parents=True, exist_ok=False)
    plot(args.data, args.output)
