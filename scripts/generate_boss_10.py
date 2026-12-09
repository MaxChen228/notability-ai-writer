#!/usr/bin/env python3
"""
generate_boss_10.py — Boss-Level 10-Equation LaTeX Stress Test (QFT, GR, Meijer G, 3D N-S,
QED Path Integral, Fokker-Planck/Ito, Atiyah-Singer, Polyakov String, Semiconductor DD, Gauss cfrac).
"""
import random
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notability_ai.ntb_codec import write_ntb
from notability_ai.pdf_layout import shift_stroke_xy
from notability_ai.renderer import render_ntb_page_hq
from notability_ai.route1_bank import LosslessPersonalBank
from notability_ai.tex_box_engine import layout_latex_line_texbox

BOSSES = [
    ("1. QFT — Standard Model Full Lagrangian (aligned)", r"""\begin{aligned}
\mathcal{L}_{\text{SM}} &= -\frac{1}{4} G_{\mu\nu}^a G^{a\mu\nu} - \frac{1}{4} W_{\mu\nu}^i W^{i\mu\nu} - \frac{1}{4} B_{\mu\nu} B^{\mu\nu} \\
&\quad + \sum_{f} \bar{\psi}_f \left( i \gamma^\mu \left[ \partial_\mu - i g_s T^a G_\mu^a - i g \frac{\tau^i}{2} W_\mu^i - i g' Y B_\mu \right] \right) \psi_f \\
&\quad + \left| \left( \partial_\mu - i g \frac{\tau^i}{2} W_\mu^i - i \frac{g'}{2} B_\mu \right) \Phi \right|^2 - \mu^2 \Phi^\dagger \Phi - \lambda (\Phi^\dagger \Phi)^2 \\
&\quad - \sum_{i,j=1}^{3} \left( Y_{ij}^u \bar{Q}_{Li} \tilde{\Phi} u_{Rj} + Y_{ij}^d \bar{Q}_{Li} \Phi d_{Rj} + Y_{ij}^e \bar{L}_{Li} \Phi e_{Rj} + \text{h.c.} \right)
\end{aligned}"""),

    ("2. General Relativity — Einstein-Hilbert + GHY Action", r"""\begin{aligned}
S_{\text{EH+GHY}} &= \frac{c^4}{16\pi G} \int_{\mathcal{M}} \left( g^{\mu\nu} \left[ \partial_\lambda \Gamma^\lambda_{\mu\nu} - \partial_\nu \Gamma^\lambda_{\mu\lambda} + \Gamma^\lambda_{\lambda\sigma} \Gamma^\sigma_{\mu\nu} - \Gamma^\lambda_{\nu\sigma} \Gamma^\sigma_{\mu\lambda} \right] - 2\Lambda \right) \sqrt{-g} \, d^4x \\
&\quad + \frac{c^4}{8\pi G} \oint_{\partial\mathcal{M}} \varepsilon \left( K - K_0 \right) \sqrt{|h|} \, d^3y + \int_{\mathcal{M}} \mathcal{L}_{\text{matter}} \sqrt{-g} \, d^4x
\end{aligned}"""),

    ("3. Special Functions — Meijer G-Function Mellin-Barnes Integral", r"""G_{p,q}^{m,n} \left( z \;\middle|\; \begin{matrix} a_1, \dots, a_n; & a_{n+1}, \dots, a_p \\ b_1, \dots, b_m; & b_{m+1}, \dots, b_q \end{matrix} \right) = \frac{1}{2\pi i} \int_{\mathcal{L}} \frac{\displaystyle \prod_{j=1}^{m} \Gamma(b_j - s) \prod_{j=1}^{n} \Gamma(1 - a_j + s)}{\displaystyle \prod_{j=m+1}^{q} \Gamma(1 - b_j + s) \prod_{j=n+1}^{p} \Gamma(a_j - s)} z^s \, ds"""),

    ("4. Fluid Mechanics — 3D Compressible Navier-Stokes (5x1 Flux Vectors)", r"""\frac{\partial}{\partial t} \begin{bmatrix} \rho \\ \rho u \\ \rho v \\ \rho w \\ \rho E \end{bmatrix} + \frac{\partial}{\partial x} \begin{bmatrix} \rho u \\ \rho u^2 + p - \tau_{xx} \\ \rho u v - \tau_{xy} \\ \rho u w - \tau_{xz} \\ (\rho E + p)u - u\tau_{xx} - v\tau_{xy} - w\tau_{xz} + q_x \end{bmatrix} + \frac{\partial}{\partial y} \begin{bmatrix} \rho v \\ \rho u v - \tau_{yx} \\ \rho v^2 + p - \tau_{yy} \\ \rho v w - \tau_{yz} \\ (\rho E + p)v - u\tau_{yx} - v\tau_{yy} - w\tau_{yz} + q_y \end{bmatrix} = \begin{bmatrix} 0 \\ \rho f_x \\ \rho f_y \\ \rho f_z \\ \rho \mathbf{f} \cdot \mathbf{u} + \dot{Q} \end{bmatrix}"""),

    ("5. QED — Feynman Path Integral Generating Functional", r"""Z[J_\mu, \eta, \bar{\eta}] = \frac{\displaystyle \int \mathcal{D}A_\mu \, \mathcal{D}\psi \, \mathcal{D}\bar{\psi} \; \exp \left\{ i \int d^4x \left[ \bar{\psi}(i\not{\partial} - m)\psi - \frac{1}{4}F_{\mu\nu}F^{\mu\nu} - \frac{1}{2\xi}(\partial_\mu A^\mu)^2 + e\bar{\psi}\gamma^\mu A_\mu \psi + J^\mu A_\mu + \bar{\eta}\psi + \bar{\psi}\eta \right] \right\}}{\displaystyle \int \mathcal{D}A_\mu \, \mathcal{D}\psi \, \mathcal{D}\bar{\psi} \; \exp \left\{ i \int d^4x \, \mathcal{L}_0 \right\}}"""),

    ("6. Stochastic Calculus — Fokker-Planck & Ito's Lemma (cases)", r"""\begin{cases}
\displaystyle \frac{\partial P(\mathbf{x}, t)}{\partial t} = -\sum_{i=1}^{N} \frac{\partial}{\partial x_i} \Big[ \mu_i(\mathbf{x}, t) P(\mathbf{x}, t) \Big] + \frac{1}{2} \sum_{i=1}^{N} \sum_{j=1}^{N} \frac{\partial^2}{\partial x_i \partial x_j} \left[ \left( \sum_{k=1}^{M} \sigma_{ik}(\mathbf{x}, t)\sigma_{jk}(\mathbf{x}, t) \right) P(\mathbf{x}, t) \right] \\[15pt]
\displaystyle df(t, \mathbf{X}_t) = \left( \frac{\partial f}{\partial t} + \sum_{i=1}^{N} \mu_i \frac{\partial f}{\partial x_i} + \frac{1}{2} \sum_{i=1}^{N} \sum_{j=1}^{N} \sum_{k=1}^{M} \sigma_{ik}\sigma_{jk} \frac{\partial^2 f}{\partial x_i \partial x_j} \right) dt + \sum_{i=1}^{N} \sum_{k=1}^{M} \sigma_{ik} \frac{\partial f}{\partial x_i} \, dW_t^{(k)}
\end{cases}"""),

    ("7. Differential Topology — Atiyah-Singer Index Theorem", r"""\operatorname{ind}(D) = \dim \ker(D) - \dim \operatorname{coker}(D) = (-1)^n \int_{T^*M} \operatorname{ch}(\sigma(D)) \smile \pi^*\operatorname{Td}(T_{\mathbb{C}}M) = \int_{M} \hat{A}(TM) \wedge \operatorname{ch}(E)"""),

    ("8. String Theory — Polyakov Action with Background Fields & Dilaton", r"""S_{\text{string}} = -\frac{1}{4\pi \alpha'} \int_{\Sigma} d^2\sigma \sqrt{-h} \left[ \left( h^{ab} G_{\mu\nu}(X) + i \epsilon^{ab} B_{\mu\nu}(X) \right) \partial_a X^\mu \partial_b X^\nu + \alpha' \Phi(X) R^{(2)}(h) \right]"""),

    ("9. Semiconductor Physics — Poisson & Drift-Diffusion System (underbrace)", r"""\begin{aligned}
\nabla \cdot (\varepsilon \nabla \psi) &= -q \left( p - n + N_D^+ - N_A^- \right) \\
\frac{\partial n}{\partial t} &= \frac{1}{q} \nabla \cdot \left( q \mu_n n \mathbf{E} + q D_n \nabla n \right) - \underbrace{\frac{np - n_i^2}{\tau_p (n + n_1) + \tau_n (p + p_1)}}_{R_{\text{SRH}}} - \underbrace{\left( C_n n + C_p p \right)(np - n_i^2)}_{R_{\text{Auger}}} + G_{\text{opt}} \\
\frac{\partial p}{\partial t} &= -\frac{1}{q} \nabla \cdot \left( q \mu_p p \mathbf{E} - q D_p \nabla p \right) - R_{\text{SRH}} - R_{\text{Auger}} + G_{\text{opt}}
\end{aligned}"""),

    ("10. Hypergeometric & 5-Level Nested Gauss Continued Fraction (cfrac)", r"""\frac{\displaystyle {}_2 F_1 \left( a, b+1; c+1; z \right)}{\displaystyle {}_2 F_1 \left( a, b; c; z \right)} = \cfrac{1}{1 - \cfrac{\frac{a(c-b)}{c(c+1)} z}{1 - \cfrac{\frac{(b+1)(c-a+1)}{(c+1)(c+2)} z}{1 - \cfrac{\frac{(a+1)(c-b+1)}{(c+2)(c+3)} z}{1 - \cfrac{\frac{(b+2)(c-a+2)}{(c+3)(c+4)} z}{1 - \ddots}}}}}, \qquad {}_p F_q \left( \begin{matrix} a_1, \dots, a_p \\ b_1, \dots, b_q \end{matrix} ; z \right) = \sum_{n=0}^{\infty} \frac{\prod_{i=1}^{p} (a_i)_n}{\prod_{j=1}^{q} (b_j)_n} \frac{z^n}{n!}"""),
]


def main():
    out_pdf = ROOT / "outputs" / "Boss_10_Acceptance_Blank.pdf"
    out_ntb = ROOT / "outputs" / "Boss_10_Acceptance_Test.ntb"
    bank = LosslessPersonalBank(str(ROOT / "data" / "penmark_card" / "personal_card.json"), seed=20261209)
    rng = random.Random(20261209)

    # Use Landscape US Letter (792 x 612 pt) so ultra-wide QFT / N-S / QED equations look spacious & crystal clear!
    PAGE_W, PAGE_H = 792.0, 612.0
    doc = fitz.open()
    all_strokes = []
    errors = []

    # 2 Bosses per Landscape page = 5 pages!
    for pno in range(5):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        page.insert_text((32, 26), f"Boss-Level LaTeX Stress Test — Page {pno + 1}/5 (150-Symbol 10x Lossless Card)", fontsize=11.0, fontname="helv", color=(0.12, 0.18, 0.34))
        page.draw_line((32, 33), (PAGE_W - 32, 33), color=(0.76, 0.80, 0.88), width=0.8)

        cur_y = 56.0
        for slot in range(2):
            idx = pno * 2 + slot
            title, tex = BOSSES[idx]
            page.insert_text((32, cur_y), title, fontsize=9.8, fontname="helv", color=(0.18, 0.30, 0.56))
            try:
                sts, bb, _ = layout_latex_line_texbox(
                    latex=tex, start_x=38.0, baseline_y=cur_y + 30.0, bank=bank, rng=rng,
                    fontsize=12.5, max_width=PAGE_W - 76.0, box_final=False, page_idx=pno,
                )
                # Ensure top of equation sits cleanly below section title (cur_y + 12)
                if bb[1] < cur_y + 12.0:
                    dy = (cur_y + 12.0) - bb[1]
                    sts = [shift_stroke_xy(s, 0.0, dy) for s in sts]
                    bb = (bb[0], bb[1] + dy, bb[2], bb[3] + dy)
                # Ensure bottom fits inside half-page / page height
                max_bot = (PAGE_H * 0.52) if slot == 0 else (PAGE_H - 22.0)
                if bb[3] > max_bot and bb[3] > cur_y + 20.0:
                    sf = (max_bot - (cur_y + 12.0)) / (bb[3] - bb[1])
                    ox0, oy0 = 38.0, cur_y + 12.0
                    scaled = []
                    for st in sts:
                        if "raw_bezier" in st:
                            ox, oy, cmds = st["raw_bezier"]
                            scaled.append({**st, "raw_bezier": (
                                ox0 + (ox - ox0) * sf, oy0 + (oy - oy0) * sf,
                                [("M", c[1]*sf, c[2]*sf, c[3]) if c[0]=="M" else ("C", c[1]*sf, c[2]*sf, c[3]*sf, c[4]*sf, c[5]*sf, c[6]*sf, c[7]) for c in cmds]
                            )})
                        else:
                            scaled.append({**st, "pts": [(ox0 + (x - ox0)*sf, oy0 + (y - oy0)*sf, w) for x, y, w in st["pts"]]})
                    sts = scaled
                    bb = (bb[0], oy0, ox0 + (bb[2] - ox0) * sf, oy0 + (bb[3] - bb[1]) * sf)
                all_strokes.extend(sts)
                cur_y = max(cur_y + 120.0, bb[3] + 28.0)
                print(f"  Boss #{idx+1} OK: {len(sts)} strokes, bb=({bb[0]:.0f},{bb[1]:.0f},{bb[2]:.0f},{bb[3]:.0f})")
            except Exception as e:
                errors.append((idx + 1, str(e)))
                print(f"  Boss #{idx+1} ERR: {e}")
                cur_y += 220.0

    doc.save(str(out_pdf), deflate=True, garbage=4)
    doc.close()

    info = write_ntb(str(out_ntb), str(out_pdf), "Boss 10 LaTeX Acceptance Test", all_strokes)
    print(f"TOTAL: {info['num_strokes']} strokes, errors={len(errors)} -> {out_ntb}")
    art = Path("/Users/chenliangyu/.gemini/antigravity/brain/2ade23d0-5d0a-4faf-ac46-86437ced61c8")
    for pno in range(5):
        render_ntb_page_hq(str(out_ntb), str(out_pdf), pno, out_png=str(art / f"boss10_p{pno+1}.png"))


if __name__ == "__main__":
    main()
