"""One geometry spec -> draw.io file (editable) + matplotlib PDF/PNG (for LaTeX).
Coordinates in draw.io units (px, y down)."""
import base64, html, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42})

STY = {  # fill, stroke, strokewidth, dashed
    "fixed":   ("#e3e3e3", "#555555", 1.5, False),
    "learned": ("#ffffff", "#555555", 1.5, False),
    "io":      ("#ffffff", "#888888", 1.4, True),
    "rep":     ("#fcefe2", "#d48a1e", 2.2, False),
    "cap":     ("#e6f3e6", "#3d8b3d", 3.0, False),
    "dec":     ("#f1ebf6", "#7d5ba6", 2.0, False),
    "grey":    ("#f2f2f2", "#8a8a8a", 2.0, False),
    "blue":    ("#eaf1fa", "#5b84bf", 2.0, False),
    "green":   ("#eef6ec", "#5ea85e", 2.0, False),
    "req":     ("#fff5d6", "#d1b04a", 1.5, True),
    "cont_nl": ("#fbf3ea", "#e0c3a0", 1.0, False),
    "cont_ln": ("#f8f4e1", "#d9cf9a", 1.0, False),
    "cont_rp": ("#f7f7f7", "#c8c8c8", 1.0, False),
}


class Fig:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.items = []   # boxes, texts, images, edges

    def box(self, id, x, y, w, h, lines, sty, fs=15, bold_first=False, valign="middle", rounded=10, rot=False):
        self.items.append(dict(k="box", id=id, x=x, y=y, w=w, h=h, lines=lines, sty=sty, fs=fs,
                               bold=bold_first, valign=valign, r=rounded, rot=rot))

    def text(self, id, x, y, w, h, lines, fs=14, bold=False, italic=False, align="center", color="#222222"):
        self.items.append(dict(k="text", id=id, x=x, y=y, w=w, h=h, lines=lines, fs=fs, bold=bold,
                               italic=italic, align=align, color=color))

    def img(self, id, x, y, w, h, path):
        self.items.append(dict(k="img", id=id, x=x, y=y, w=w, h=h, path=path))

    def edge(self, id, pts, label=None, lpos=None, dashed=False, arrow=True, color="#222222", width=1.6):
        self.items.append(dict(k="edge", id=id, pts=pts, label=label, lpos=lpos, dashed=dashed,
                               arrow=arrow, color=color, width=width))

    # ---------------- draw.io ----------------
    @staticmethod
    def _html(lines, bold_first=False, bold=False, italic=False):
        out = []
        for i, ln in enumerate(lines):
            s = html.escape(ln, quote=False)
            s = re.sub(r"\$(.+?)\$", lambda m: r"\(" + m.group(1) + r"\)", s)
            if (i < int(bold_first)) or bold:
                s = "<b>" + s + "</b>"
            if italic:
                s = "<i>" + s + "</i>"
            out.append(s)
        return "<br>".join(out)

    def drawio(self, path, name):
        cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
        for it in self.items:
            if it["k"] == "box":
                f, s, sw, dash = STY[it["sty"]]
                st = (f"rounded=1;arcSize={it['r']};whiteSpace=wrap;html=1;fillColor={f};strokeColor={s};"
                      f"strokeWidth={sw};fontFamily=Times New Roman;fontSize={it['fs']};"
                      f"verticalAlign={it['valign']};" + ("dashed=1;" if dash else "") + ("horizontal=0;" if it.get("rot") else ""))
                v = self._html(it["lines"], it["bold"])
                cells.append(f'<mxCell id="{it["id"]}" value="{html.escape(v)}" style="{st}" vertex="1" parent="1">'
                             f'<mxGeometry x="{it["x"]}" y="{it["y"]}" width="{it["w"]}" height="{it["h"]}" as="geometry"/></mxCell>')
            elif it["k"] == "text":
                st = (f"text;html=1;whiteSpace=wrap;align={it['align']};verticalAlign=middle;strokeColor=none;"
                      f"fillColor=none;fontFamily=Times New Roman;fontSize={it['fs']};fontColor={it['color']};")
                v = self._html(it["lines"], bold=it["bold"], italic=it["italic"])
                cells.append(f'<mxCell id="{it["id"]}" value="{html.escape(v)}" style="{st}" vertex="1" parent="1">'
                             f'<mxGeometry x="{it["x"]}" y="{it["y"]}" width="{it["w"]}" height="{it["h"]}" as="geometry"/></mxCell>')
            elif it["k"] == "img":
                b64 = base64.b64encode(open(it["path"], "rb").read()).decode()
                st = f"shape=image;html=1;verticalLabelPosition=bottom;imageAspect=1;aspect=fixed;image=data:image/png,{b64};"
                cells.append(f'<mxCell id="{it["id"]}" value="" style="{st}" vertex="1" parent="1">'
                             f'<mxGeometry x="{it["x"]}" y="{it["y"]}" width="{it["w"]}" height="{it["h"]}" as="geometry"/></mxCell>')
        for it in self.items:
            if it["k"] != "edge":
                continue
            p = it["pts"]
            st = (f"html=1;rounded=0;endArrow={'block' if it['arrow'] else 'none'};endFill=1;strokeColor={it['color']};"
                  f"strokeWidth={it['width']};fontFamily=Times New Roman;fontSize=21;labelBackgroundColor=#ffffff;"
                  + ("dashed=1;" if it["dashed"] else ""))
            v = html.escape(self._html([it["label"]])) if it["label"] else ""
            mids = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in p[1:-1])
            arr = f'<Array as="points">{mids}</Array>' if mids else ""
            cells.append(f'<mxCell id="{it["id"]}" value="{v}" style="{st}" edge="1" parent="1">'
                         f'<mxGeometry relative="1" as="geometry"><mxPoint x="{p[0][0]}" y="{p[0][1]}" as="sourcePoint"/>'
                         f'<mxPoint x="{p[-1][0]}" y="{p[-1][1]}" as="targetPoint"/>{arr}</mxGeometry></mxCell>')
        xml = (f'<mxfile host="Claude"><diagram name="{name}" id="{name}">'
               f'<mxGraphModel dx="{self.W}" dy="{self.H}" grid="1" gridSize="10" guides="1" page="1" pageWidth="{self.W}" '
               f'pageHeight="{self.H}" math="1" background="#ffffff"><root>' + "".join(cells) +
               '</root></mxGraphModel></diagram></mxfile>')
        open(path, "w", encoding="utf-8").write(xml)

    # ---------------- matplotlib ----------------
    def render(self, stem, dpi=300, scale=1 / 120):
        W, H = self.W, self.H
        fig = plt.figure(figsize=(W * scale, H * scale))
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
        pt = 72 * scale  # 1 px -> points
        def T(x, y, lines, fs, ha="center", va="center", bold_first=False, bold=False, italic=False, color="#222222", lh=1.25, rot=False):
            n = len(lines); step = fs * lh
            if rot:
                x0 = x - (n - 1) * step / 2
                for i, ln in enumerate(lines):
                    ax.text(x0 + i * step, y, ln, ha="center", va="center", rotation=90, fontsize=fs * pt,
                            fontweight="bold" if (bold or i < int(bold_first)) else "normal", color=color)
                return
            y0 = y - (n - 1) * step / 2 if va == "center" else y
            for i, ln in enumerate(lines):
                ax.text(x, y0 + i * step, ln, ha=ha, va="center", fontsize=fs * pt,
                        fontweight="bold" if (bold or i < int(bold_first)) else "normal",
                        fontstyle="italic" if italic else "normal", color=color)
        for it in self.items:
            if it["k"] == "box":
                f, s, sw, dash = STY[it["sty"]]
                r = min(it["r"] * 1.2, it["h"] / 3)
                ax.add_patch(FancyBboxPatch((it["x"], it["y"]), it["w"], it["h"],
                             boxstyle=f"round,pad=0,rounding_size={r}", fc=f, ec=s, lw=sw * pt * 1.3,
                             ls=(0, (4, 3)) if dash else "-", zorder=1))
                if it["valign"] == "top":
                    T(it["x"] + it["w"] / 2, it["y"] + it["fs"] * 1.1, it["lines"], it["fs"], va="top", bold_first=it["bold"])
                else:
                    T(it["x"] + it["w"] / 2, it["y"] + it["h"] / 2, it["lines"], it["fs"], bold_first=it["bold"], rot=it.get("rot", False))
            elif it["k"] == "text":
                x = {"center": it["x"] + it["w"] / 2, "left": it["x"], "right": it["x"] + it["w"]}[it["align"]]
                T(x, it["y"] + it["h"] / 2, it["lines"], it["fs"], ha=it["align"], bold=it["bold"], italic=it["italic"], color=it["color"])
            elif it["k"] == "img":
                im = Image.open(it["path"])
                ax.imshow(im, extent=(it["x"], it["x"] + it["w"], it["y"] + it["h"], it["y"]), zorder=3, interpolation="lanczos")
        for it in self.items:
            if it["k"] != "edge":
                continue
            p = it["pts"]; xs = [a for a, b in p]; ys = [b for a, b in p]
            ax.plot(xs[:-1] + [xs[-1]], ys[:-1] + [ys[-1]], color=it["color"], lw=it["width"] * pt * 1.3,
                    ls=(0, (4, 3)) if it["dashed"] else "-", solid_capstyle="butt", zorder=2)
            if it["arrow"]:
                ax.annotate("", xy=p[-1], xytext=p[-2], arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.7",
                            color=it["color"], lw=it["width"] * pt * 1.3, shrinkA=0, shrinkB=0), zorder=4)
            if it["label"]:
                lx, ly = it["lpos"] if it["lpos"] else ((p[0][0] + p[-1][0]) / 2, (p[0][1] + p[-1][1]) / 2)
                ax.text(lx, ly, it["label"], ha="center", va="center", fontsize=21 * pt, zorder=5,
                        bbox=dict(fc="white", ec="none", pad=1.2))
        fig.savefig(stem + ".pdf"); fig.savefig(stem + ".png", dpi=dpi)
        plt.close(fig)
