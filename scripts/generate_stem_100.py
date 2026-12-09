#!/usr/bin/env python3
"""
generate_stem_100.py — Generate a 100-Formula Comprehensive STEM Acceptance Test (.ntb + PDF + previews).

Covers 10 major STEM disciplines x 10 iconic equations = 100 formulas across 10 US Letter pages,
rendered using the user's 150-symbol x 10 = 1,500-variant lossless Apple Pencil card and the
first-principles Recursive TeX-Box 2D Layout Engine!
"""
import argparse
import random
import sys
from pathlib import Path
from typing import List, Tuple

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notability_ai.ntb_codec import write_ntb
from notability_ai.pdf_layout import shift_stroke_xy
from notability_ai.renderer import render_ntb_page_hq
from notability_ai.route1_bank import LosslessPersonalBank
from notability_ai.tex_box_engine import layout_latex_line_texbox

SECTIONS: List[Tuple[str, List[str]]] = [
    ("1. Calculus & Real Analysis (1-10)", [
        r"\forall \epsilon > 0,\ \exists \delta > 0:\ 0 < |x - a| < \delta \Rightarrow |f(x) - L| < \epsilon",
        r"\int_a^b f'(x)\,dx = f(b) - f(a)",
        r"\int u\,dv = uv - \int v\,du",
        r"f(x) = \sum_{n=0}^{\infty} \frac{f^{(n)}(a)}{n!}(x - a)^n",
        r"e^x = \sum_{n=0}^{\infty} \frac{x^n}{n!},\quad \ln(1+x) = \sum_{n=1}^{\infty} \frac{(-1)^{n-1}x^n}{n}",
        r"\lim_{x \to a} \frac{f(x)}{g(x)} = \lim_{x \to a} \frac{f'(x)}{g'(x)}",
        r"\int_{-\infty}^{\infty} e^{-x^2}\,dx = \sqrt{\pi}",
        r"\frac{d}{dx}(\tan(x)) = \sec^2(x),\quad \int \frac{du}{1+u^2} = \tan^{-1}(u) + C",
        r"\lim_{n \to \infty} (1 + \frac{1}{n})^n = e,\quad \Gamma(z) = \int_0^\infty t^{z-1} e^{-t}\,dt",
        r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}",
    ]),
    ("2. Multivariable & Vector Calculus (11-20)", [
        r"\nabla f = (\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z})",
        r"\nabla \cdot \vec{F} = \frac{\partial F_x}{\partial x} + \frac{\partial F_y}{\partial y} + \frac{\partial F_z}{\partial z}",
        r"\nabla \times \vec{F} = \begin{vmatrix} \vec{i} & \vec{j} & \vec{k} \\ \partial_x & \partial_y & \partial_z \\ F_x & F_y & F_z \end{vmatrix}",
        r"\oint_C \vec{F} \cdot d\vec{r} = \iint_S (\nabla \times \vec{F}) \cdot d\vec{S}",
        r"\iint_{\partial V} \vec{F} \cdot d\vec{S} = \int_V (\nabla \cdot \vec{F})\,dV",
        r"\oint_C (P\,dx + Q\,dy) = \iint_D (\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y})\,dx\,dy",
        r"D_{\vec{u}} f = \nabla f \cdot \vec{u},\quad \nabla^2 f = \frac{\partial^2 f}{\partial x^2} + \frac{\partial^2 f}{\partial y^2}",
        r"\frac{df}{dt} = \frac{\partial f}{\partial x}\frac{dx}{dt} + \frac{\partial f}{\partial y}\frac{dy}{dt}",
        r"J = \frac{\partial(x,y)}{\partial(u,v)} = \begin{vmatrix} x_u & x_v \\ y_u & y_v \end{vmatrix}",
        r"\iint_D f(x,y)\,dx\,dy = \iint_{D'} f(r\cos\theta, r\sin\theta)\,r\,dr\,d\theta",
    ]),
    ("3. Linear Algebra & Matrices (21-30)", [
        r"Ax = \lambda x \Rightarrow \det(A - \lambda I) = 0",
        r"A = \begin{pmatrix} 2 & -1 \\ 3 & 4 \end{pmatrix},\quad \det(A) = \begin{vmatrix} 2 & -1 \\ 3 & 4 \end{vmatrix} = 11",
        r"\begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & -3 \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x \\ y \\ z \end{bmatrix} = \begin{bmatrix} 5 \\ -2 \\ 1 \end{bmatrix}",
        r"A = U \Sigma V^T,\quad A^+ = V \Sigma^+ U^T",
        r"\|v\|_2 = \sqrt{\sum_{i=1}^n |v_i|^2},\quad \langle u, v \rangle = u^T v",
        r"|\langle u, v \rangle| \leq \|u\|_2 \cdot \|v\|_2",
        r"u \perp v \Leftrightarrow \langle u, v \rangle = 0",
        r"\mathrm{tr}(AB) = \mathrm{tr}(BA) = \sum_{i=1}^n \lambda_i",
        r"A^{-1} = \frac{1}{ad - bc} \begin{pmatrix} d & -b \\ -c & a \end{pmatrix}",
        r"v_k = u_k - \sum_{j=1}^{k-1} \frac{\langle u_k, e_j \rangle}{\langle e_j, e_j \rangle} e_j",
    ]),
    ("4. Differential Equations & Transforms (31-40)", [
        r"L\{f(t)\} = \int_0^\infty f(t) e^{-st}\,dt,\quad s > \alpha",
        r"L\{y''(t)\} = s^2 L\{y(t)\} - sy(0) - y'(0)",
        r"Y(s) = \frac{3}{s(s+1)} + \frac{e^{-5s}}{s^2(s+1)} = \frac{3}{s} - \frac{3}{s+1} + e^{-5s}(-\frac{1}{s} + \frac{1}{s^2} + \frac{1}{s+1})",
        r"u(t - a) = \begin{cases} 0 & t < a \\ 1 & t \geq a \end{cases},\quad f(t) = \begin{cases} \sin(t) & 5 \leq t < 10 \\ 0 & t \notin [5,10) \end{cases}",
        r"X(j\omega) = \int_{-\infty}^{\infty} x(t) e^{-j\omega t}\,dt",
        r"x(t) = \frac{1}{2\pi} \int_{-\infty}^{\infty} X(j\omega) e^{j\omega t}\,d\omega",
        r"Z\{x[n]\} = \sum_{n=-\infty}^{\infty} x[n] z^{-n}",
        r"(f * g)(t) = \int_{-\infty}^{\infty} f(\tau) g(t - \tau)\,d\tau",
        r"\frac{\partial^2 u}{\partial t^2} = c^2 \nabla^2 u,\quad \frac{\partial u}{\partial t} = \kappa \nabla^2 u",
        r"\mu(x) = \exp(\int P(x)\,dx),\quad y' + P(x)y = Q(x)",
    ]),
    ("5. Electromagnetism & Circuits (41-50)", [
        r"\nabla \cdot \vec{E} = \frac{\rho}{\epsilon_0},\quad \nabla \cdot \vec{B} = 0",
        r"\nabla \times \vec{E} = -\frac{\partial \vec{B}}{\partial t},\quad \nabla \times \vec{B} = \mu_0 \vec{J} + \mu_0 \epsilon_0 \frac{\partial \vec{E}}{\partial t}",
        r"\vec{F} = q(\vec{E} + \vec{v} \times \vec{B})",
        r"\Phi_B = \iint_S \vec{B} \cdot d\vec{A},\quad \epsilon = -\frac{d\Phi_B}{dt}",
        r"\vec{S} = \frac{1}{\mu_0} (\vec{E} \times \vec{B}),\quad c = \frac{1}{\sqrt{\mu_0 \epsilon_0}}",
        r"H(s) = \frac{V_o(s)}{V_i(s)} = \frac{1}{1 + sRC},\quad \tau = RC",
        r"Z(\omega) = R + j\omega L + \frac{1}{j\omega C},\quad R = 100\,\Omega",
        r"\omega_0 = \frac{1}{\sqrt{LC}},\quad Q = \frac{1}{R}\sqrt{\frac{L}{C}}",
        r"d\vec{B} = \frac{\mu_0 I}{4\pi} \frac{d\vec{l} \times \vec{r}}{r^3}",
        r"\delta = \sqrt{\frac{2}{\omega \mu \sigma}},\quad \eta_0 = \sqrt{\frac{\mu_0}{\epsilon_0}} \approx 377\,\Omega",
    ]),
    ("6. Quantum Mechanics & Modern Physics (51-60)", [
        r"i\hbar \frac{\partial \psi}{\partial t} = -\frac{\hbar^2}{2m} \frac{\partial^2 \psi}{\partial x^2} + V(x)\psi",
        r"\Psi(x, t) = \psi(x) e^{-iEt/\hbar},\quad \int_{-\infty}^{\infty} |\psi(x)|^2\,dx = 1",
        r"\Delta x \cdot \Delta p \geq \frac{\hbar}{2},\quad \Delta E \cdot \Delta t \geq \frac{\hbar}{2}",
        r"[x, p] = xp - px = i\hbar",
        r"E = \frac{mc^2}{\sqrt{1 - \frac{v^2}{c^2}}} = \gamma mc^2,\quad \gamma = \frac{1}{\sqrt{1 - \beta^2}}",
        r"E^2 = (pc)^2 + (mc^2)^2,\quad \lambda = \frac{h}{p}",
        r"E_n = -\frac{13.6}{n^2},\quad n = 1, 2, 3, \dots",
        r"I(\nu, T) = \frac{2h\nu^3}{c^2} \frac{1}{e^{h\nu/(kT)} - 1}",
        r"f(E) = \frac{1}{e^{(E - \mu)/(kT)} + 1}",
        r"E \approx mc^2 + \frac{1}{2}mv^2,\quad F \propto \frac{1}{r^2}",
    ]),
    ("7. Classical Mechanics & Thermodynamics (61-70)", [
        r"\frac{d}{dt}(\frac{\partial L}{\partial \dot{q}_i}) - \frac{\partial L}{\partial q_i} = 0,\quad L = T - V",
        r"\dot{q}_i = \frac{\partial H}{\partial p_i},\quad \dot{p}_i = -\frac{\partial H}{\partial q_i}",
        r"\vec{F} = -\frac{GMm}{r^2}\vec{r},\quad v^2 = GM(\frac{2}{r} - \frac{1}{a})",
        r"\rho(\frac{\partial \vec{v}}{\partial t} + (\vec{v} \cdot \nabla)\vec{v}) = -\nabla p + \mu \nabla^2 \vec{v} + \vec{f}",
        r"PV = nRT,\quad dU = \delta Q - P\,dV",
        r"S = k \ln \Omega,\quad dS \geq \frac{\delta Q}{T}",
        r"\eta_C = 1 - \frac{T_C}{T_H},\quad G = H - TS",
        r"Z = \sum_i e^{-\beta E_i},\quad P_i = \frac{e^{-\beta E_i}}{Z}",
        r"T^2 = \frac{4\pi^2}{GM} a^3,\quad I = \int r^2\,dm",
        r"\vec{\tau} = \vec{r} \times \vec{F} = \frac{d\vec{L}}{dt}",
    ]),
    ("8. Probability, Statistics & Information Theory (71-80)", [
        r"P(A|B) = \frac{P(B|A)P(A)}{P(B)}",
        r"f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}},\quad X \sim N(\mu, \sigma^2)",
        r"E[X] = \int_{-\infty}^{\infty} x f(x)\,dx,\quad \mathrm{Var}(X) = E[X^2] - (E[X])^2",
        r"P(|X - \mu| \geq k\sigma) \leq \frac{1}{k^2}",
        r"\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \to N(0, 1)",
        r"\chi^2 = \sum_{i=1}^k \frac{(O_i - E_i)^2}{E_i}",
        r"P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!},\quad k = 0, 1, 2, \dots",
        r"H(X) = -\sum_x p(x) \log p(x)",
        r"D_{KL}(P \| Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)} \geq 0",
        r"\hat{\theta} = \arg\max_\theta \sum_{i=1}^n \log p(x_i | \theta)",
    ]),
    ("9. Machine Learning, Optimization & Control (81-90)", [
        r"\theta_{t+1} = \theta_t - \eta \nabla L(\theta_t)",
        r"\sigma(z)_i = \frac{e^{z_i}}{\sum_{j=1}^K e^{z_j}}",
        r"L = -\sum_{i=1}^N y_i \log \hat{y}_i + \frac{\lambda}{2} \|\theta\|_2^2",
        r"\mathrm{Attn}(Q,K,V) = \mathrm{softmax}(\frac{QK^T}{\sqrt{d_k}})V",
        r"v_t = \beta v_{t-1} + (1 - \beta)\nabla L(\theta_t)",
        r"V^*(s) = \max_a (R(s,a) + \gamma \sum_{s'} P(s'|s,a) V^*(s'))",
        r"u(t) = K_p e(t) + K_i \int_0^t e(\tau)\,d\tau + K_d \frac{de(t)}{dt}",
        r"K_k = P_k H^T (H P_k H^T + R)^{-1}",
        r"\frac{\partial L}{\partial W} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial z} \cdot \frac{\partial z}{\partial W}",
        r"\min_x \frac{1}{2} x^T Q x + c^T x,\quad Ax \leq b",
    ]),
    ("10. Discrete Math, Logic & Number Theory (91-100)", [
        r"A \cup B \subset C,\quad x \in A \cap B,\quad y \notin C",
        r"L_1 \parallel L_2,\quad u \perp v,\quad \angle ABC = 90^\circ",
        r"(A \cup B)^c = A^c \cap B^c,\quad (A \cap B)^c = A^c \cup B^c",
        r"(a + b)^n = \sum_{k=0}^n \binom{n}{k} a^{n-k} b^k",
        r"\phi(n) = n \prod_{p | n} (1 - \frac{1}{p})",
        r"a^{p-1} \equiv 1 \ (\mathrm{mod}\ p),\quad \gcd(a, p) = 1",
        r"\zeta(s) = \sum_{n=1}^{\infty} \frac{1}{n^s},\quad \mathrm{Re}(s) > 1",
        r"T(n) = a T(\frac{n}{b}) + f(n),\quad c = \log_b a",
        r"V - E + F = 2,\quad \sum_{v \in V} \deg(v) = 2|E|",
        r"n! \approx \sqrt{2\pi n} (\frac{n}{e})^n",
    ]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default=str(ROOT / "data" / "penmark_card" / "personal_card.json"))
    ap.add_argument("--out-pdf", default=str(ROOT / "outputs" / "STEM_100_Acceptance_Blank.pdf"))
    ap.add_argument("--out-ntb", default=str(ROOT / "outputs" / "STEM_100_Acceptance_Test.ntb"))
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()

    out_pdf = Path(args.out_pdf)
    out_ntb = Path(args.out_ntb)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    bank = LosslessPersonalBank(args.card, seed=args.seed)
    rng = random.Random(args.seed)

    doc = fitz.open()
    all_strokes = []
    eq_num = 1
    errors = []

    for pno, (sec_title, formulas) in enumerate(SECTIONS):
        page = doc.new_page(width=612, height=792)
        page.insert_text((36, 30), f"STEM 100-Formula Acceptance Test — {sec_title}", fontsize=11.5, fontname="helv", color=(0.12, 0.18, 0.34))
        page.draw_line((36, 38), (576, 38), color=(0.76, 0.80, 0.88), width=0.8)

        # Layout all 10 formulas on this page with strict vertical clearance & auto-fit to page bottom (y <= 768)
        def layout_page(fs_base: float):
            p_sts = []
            label_ys = []
            prev_bot = 46.0
            cur_y = 70.0
            for idx, tex in enumerate(formulas):
                try:
                    sts, bb, _ = layout_latex_line_texbox(
                        latex=tex, start_x=66.0, baseline_y=cur_y, bank=bank, rng=rng,
                        fontsize=fs_base, max_width=506.0, box_final=False, page_idx=pno,
                    )
                except Exception as e:
                    errors.append((eq_num + idx, tex, str(e)))
                    continue
                if bb[1] < prev_bot + 11.0:
                    dy = (prev_bot + 11.0) - bb[1]
                    sts = [shift_stroke_xy(s, 0.0, dy) for s in sts]
                    bb = (bb[0], bb[1] + dy, bb[2], bb[3] + dy)
                    cur_y += dy
                p_sts.extend(sts)
                label_ys.append((eq_num + idx, 0.5 * (bb[1] + bb[3])))
                prev_bot = bb[3]
                cur_y = max(cur_y + fs_base * 2.1, prev_bot + 18.0)
            return p_sts, label_ys, prev_bot

        chosen_sts, chosen_labels, final_bot = [], [], 999.0
        for fs_try in (13.2, 12.2, 11.2, 10.2, 9.4):
            chosen_sts, chosen_labels, final_bot = layout_page(fs_try)
            if final_bot <= 766.0:
                break

        for num_id, ym in chosen_labels:
            page.insert_text((36, ym + 3.0), f"({num_id})", fontsize=8.0, fontname="helv", color=(0.48, 0.52, 0.62))
        all_strokes.extend(chosen_sts)
        eq_num += len(formulas)

    doc.save(str(out_pdf), deflate=True, garbage=4)
    doc.close()

    info = write_ntb(str(out_ntb), str(out_pdf), "STEM 100-Formula Acceptance Test", all_strokes)
    print(f"BUILT 100 STEM FORMULAS across {len(SECTIONS)} pages: {info['num_strokes']} lossless Apple Pencil strokes, parse_errors={len(errors)}")
    if errors:
        for e in errors:
            print("  ERR:", e)

    # Render sample preview pages (p1, p3, p5, p10)
    art = Path("/Users/chenliangyu/.gemini/antigravity/brain/2ade23d0-5d0a-4faf-ac46-86437ced61c8")
    for pno in (0, 2, 4, 9):
        render_ntb_page_hq(str(out_ntb), str(out_pdf), pno, out_png=str(art / f"stem100_p{pno+1}.png"))


if __name__ == "__main__":
    main()
