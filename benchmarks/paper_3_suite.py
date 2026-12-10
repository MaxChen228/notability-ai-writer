"""
paper_3_suite.py — Benchmark #2: 3 Full STEM Papers (Interleaved English Prose + Inline Math + Complex Display Equations).

Covers 3 distinct disciplines:
  1. AI / Deep Learning: Attention Is All You Need (Vaswani et al.)
  2. Theoretical Physics: Covariant Electrodynamics & General Relativity (Einstein-Hilbert + Raychaudhuri)
  3. Pure Mathematics & Stochastic Analysis: Ito Calculus, Fokker-Planck Duality & Spectral Entropy Decay
"""

PAPERS: list[dict[str, object]] = [
    # =========================================================================
    # PAPER 1: AI / Deep Learning — Attention Is All You Need
    # =========================================================================
    {
        "id": "paper1_transformer",
        "short_title": "Paper 1/3 — Attention Is All You Need (Deep Learning)",
        "blocks": [
            ("title", "Attention Is All You Need"),
            (
                "p",
                "Abstract. The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train.",
            ),
            ("h1", "1. Scaled Dot-Product and Multi-Head Attention"),
            (
                "p",
                "An attention function can be described as mapping a query $q \\in \\mathbb{R}^{d_k}$ and a set of key-value pairs $(k_i, v_i)$ with $k_i \\in \\mathbb{R}^{d_k}$ and $v_i \\in \\mathbb{R}^{d_v}$ to an output. In practice, we pack the queries into a matrix $Q \\in \\mathbb{R}^{n \\times d_k}$, keys into $K \\in \\mathbb{R}^{m \\times d_k}$, and values into $V \\in \\mathbb{R}^{m \\times d_v}$, and compute the matrix of outputs simultaneously as:",
            ),
            ("eq", r"\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\left( \frac{Q K^T}{\sqrt{d_k}} \right) V"),
            (
                "p",
                "Why do we scale the dot products by $\\frac{1}{\\sqrt{d_k}}$? Assume that the components of $q$ and $k$ are independent random variables with mean $0$ and variance $1$. Then their dot product $q \\cdot k = \\sum_{i=1}^{d_k} q_i k_i$ has mean $0$ and variance $d_k$. For large values of $d_k$, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients. Dividing by $\\sqrt{d_k}$ restores unit variance $\\operatorname{Var}(q \\cdot k / \\sqrt{d_k}) = 1$.",
            ),
            (
                "p",
                "Instead of performing a single attention function with $d_{\\text{model}}$-dimensional keys, values, and queries, we found it beneficial to linearly project the queries, keys, and values $h$ times with different learned projections $W_i^Q \\in \\mathbb{R}^{d_{\\text{model}} \\times d_k}$, $W_i^K \\in \\mathbb{R}^{d_{\\text{model}} \\times d_k}$, and $W_i^V \\in \\mathbb{R}^{d_{\\text{model}} \\times d_v}$:",
            ),
            (
                "eq",
                r"\begin{aligned} \operatorname{MultiHead}(Q, K, V) &= \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h) W^O \\ \text{where } \quad \text{head}_i &= \operatorname{Attention}(Q W_i^Q, K W_i^K, V W_i^V) \end{aligned}",
            ),
            ("h1", "2. Positional Encoding and Relative Offsets"),
            (
                "p",
                "Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens. We use sine and cosine functions of different frequencies for position $\\text{pos}$ and dimension $i$:",
            ),
            (
                "eq",
                r"\begin{cases} PE_{(\text{pos}, 2i)} = \sin\left( \dfrac{\text{pos}}{10000^{2i / d_{\text{model}}}} \right) \\ PE_{(\text{pos}, 2i+1)} = \cos\left( \dfrac{\text{pos}}{10000^{2i / d_{\text{model}}}} \right) \end{cases}",
            ),
            (
                "p",
                "Lemma 1 (Linear Offset Property). For any fixed offset $k \\in \\mathbb{Z}$ and frequency $\\omega_i = 10000^{-2i/d_{\\text{model}}}$, the positional vector $PE_{\\text{pos}+k}$ can be represented as an orthogonal linear transformation of $PE_{\\text{pos}}$ independent of $\\text{pos}$:",
            ),
            (
                "eq",
                r"\begin{pmatrix} \sin(\omega_i(\text{pos}+k)) \\ \cos(\omega_i(\text{pos}+k)) \end{pmatrix} = \begin{pmatrix} \cos(\omega_i k) & \sin(\omega_i k) \\ -\sin(\omega_i k) & \cos(\omega_i k) \end{pmatrix} \begin{pmatrix} \sin(\omega_i \text{pos}) \\ \cos(\omega_i \text{pos}) \end{pmatrix}",
            ),
            ("h1", "3. Complexity Analysis and Optimization"),
            (
                "p",
                "A self-attention layer connects all positions with a constant number $O(1)$ of sequentially executed operations, whereas a recurrent layer requires $O(n)$ sequential operations. In terms of computational complexity, self-attention layers cost $O(n^2 \\cdot d)$ compared to $O(n \\cdot d^2)$ for recurrent layers, which is faster whenever the sequence length $n < d$. During training, we optimize the cross-entropy objective with Adam ($\\beta_1 = 0.9$, $\\beta_2 = 0.98$, $\\varepsilon = 10^{-9}$) and learning rate schedule:",
            ),
            ("eq", r"\text{lrate} = d_{\text{model}}^{-0.5} \cdot \min\left( \text{step}^{-0.5}, \; \text{step} \cdot \text{warmup}^{-1.5} \right)"),
        ],
    },
    # =========================================================================
    # PAPER 2: Theoretical Physics — Covariant Electrodynamics & General Relativity
    # =========================================================================
    {
        "id": "paper2_relativity",
        "short_title": "Paper 2/3 — Covariant Electrodynamics & General Relativity (Physics)",
        "blocks": [
            ("title", "Covariant Electrodynamics and Spacetime Curvature"),
            (
                "p",
                "Abstract. We review the unified geometric formulation of relativistic electrodynamics and Einstein's theory of gravitation on a four-dimensional Lorentzian manifold $(\\mathcal{M}, g_{\\mu\\nu})$ with signature $(-,+,+,+)$. Starting from the gauge-invariant Maxwell action and the Einstein-Hilbert functional with Gibbons-Hawking-York boundary term, we derive the field equations and prove the Raychaudhuri focusing theorem for timelike geodesic congruences.",
            ),
            ("h1", "1. Covariant Maxwell Equations and Stress-Energy Tensor"),
            (
                "p",
                "Let $A_\\mu = (-\\phi/c, \\mathbf{A})$ denote the electromagnetic four-potential, and define the antisymmetric field strength tensor $F_{\\mu\\nu} = \\partial_\\mu A_\\nu - \\partial_\\nu A_\\mu$. Under a local $U(1)$ gauge transformation $A_\\mu \\to A_\\mu + \\partial_\\mu \\chi$, the tensor $F_{\\mu\\nu}$ remains strictly invariant. In matrix form, $F^{\\mu\\nu}$ unifies the electric field $\\mathbf{E}$ and magnetic field $\\mathbf{B}$:",
            ),
            (
                "eq",
                r"F^{\mu\nu} = \begin{pmatrix} 0 & -E_x/c & -E_y/c & -E_z/c \\ E_x/c & 0 & -B_z & B_y \\ E_y/c & B_z & 0 & -B_x \\ E_z/c & -B_y & B_x & 0 \end{pmatrix}, \qquad \nabla_\mu F^{\mu\nu} = \mu_0 J^\nu",
            ),
            (
                "p",
                "Varying the curved-spacetime Maxwell action $S_{\\text{EM}} = -\\frac{1}{4\\mu_0} \\int_{\\mathcal{M}} F_{\\alpha\\beta} F^{\\alpha\\beta} \\sqrt{-g}\\,d^4x$ with respect to the inverse metric $g^{\\mu\\nu}$ yields the symmetric, traceless ($T^\\mu{}_\\mu = 0$) electromagnetic stress-energy tensor:",
            ),
            (
                "eq",
                r"T_{\mu\nu}^{\text{EM}} = -\frac{2}{\sqrt{-g}} \frac{\delta S_{\text{EM}}}{\delta g^{\mu\nu}} = \frac{1}{\mu_0} \left( F_{\mu\alpha} F_\nu{}^\alpha - \frac{1}{4} g_{\mu\nu} F_{\alpha\beta} F^{\alpha\beta} \right)",
            ),
            ("h1", "2. Einstein-Hilbert Action and Field Equations"),
            (
                "p",
                "To obtain a well-posed variational principle on a compact manifold $\\mathcal{M}$ with boundary $\\partial\\mathcal{M}$ and induced metric $h_{ab}$, the Einstein-Hilbert action must be supplemented by the Gibbons-Hawking-York boundary term involving the trace of the extrinsic curvature $K$:",
            ),
            (
                "eq",
                r"\begin{aligned} S_{\text{total}} &= \frac{c^4}{16\pi G} \int_{\mathcal{M}} (R - 2\Lambda) \sqrt{-g} \, d^4x + \frac{c^4}{8\pi G} \oint_{\partial\mathcal{M}} \varepsilon (K - K_0) \sqrt{|h|} \, d^3y + S_{\text{matter}} \\ \delta S_{\text{total}} = 0 &\implies G_{\mu\nu} + \Lambda g_{\mu\nu} \equiv R_{\mu\nu} - \frac{1}{2} R g_{\mu\nu} + \Lambda g_{\mu\nu} = \frac{8\pi G}{c^4} T_{\mu\nu} \end{aligned}",
            ),
            ("h1", "3. Raychaudhuri Equation and Gravitational Focusing"),
            (
                "p",
                "Theorem 2 (Focusing Theorem). Let $u^\\mu$ be the tangent vector field of a hypersurface-orthogonal ($\\omega_{\\mu\\nu} = 0$) congruence of timelike geodesics ($u^\\mu u_\\mu = -1$, $u^\\nu \\nabla_\\nu u^\\mu = 0$). If the strong energy condition $(T_{\\mu\\nu} - \\frac{1}{2} T g_{\\mu\\nu}) u^\\mu u^\\nu \\geq 0$ holds everywhere, then the expansion scalar $\\theta = \\nabla_\\mu u^\\mu$ satisfies the differential inequality:",
            ),
            ("eq", r"\frac{d\theta}{d\tau} = -\frac{1}{3} \theta^2 - \sigma_{\mu\nu} \sigma^{\mu\nu} - R_{\mu\nu} u^\mu u^\nu \leq -\frac{1}{3} \theta^2"),
            (
                "p",
                "Proof. Dividing both sides by $\\theta^2 > 0$ gives $\\frac{d}{d\\tau}(\\theta^{-1}) \\geq \\frac{1}{3}$. Integrating from proper time $\\tau = 0$ with initial convergence $\\theta_0 < 0$ yields $\\theta(\\tau)^{-1} \\geq \\theta_0^{-1} + \\frac{\\tau}{3}$. Hence $\\theta(\\tau) \\to -\\infty$ within finite proper time $\\tau \\leq 3 / |\\theta_0|$, establishing the formation of a caustic. $\\Box$",
            ),
        ],
    },
    # =========================================================================
    # PAPER 3: Pure Math & Stochastic Analysis — Ito & Fokker-Planck Duality
    # =========================================================================
    {
        "id": "paper3_stochastic",
        "short_title": "Paper 3/3 — Ito Calculus & Fokker-Planck Duality (Pure Math)",
        "blocks": [
            ("title", "Ito Calculus, Fokker-Planck Duality and Entropy Decay"),
            (
                "p",
                "Abstract. Let $(\\Omega, \\mathcal{F}, (\\mathcal{F}_t)_{t \\geq 0}, \\mathbb{P})$ be a filtered probability space supporting an $M$-dimensional standard Brownian motion $W_t$. We establish the formal $L^2$-adjoint duality between the Kolmogorov backward generator $\\mathcal{L}$ of an $N$-dimensional diffusion process $X_t$ and the Fokker-Planck operator $\\mathcal{L}^*$, and prove exponential convergence to equilibrium in relative entropy under a logarithmic Sobolev inequality.",
            ),
            ("h1", "1. Diffusion Processes and Ito's Formula"),
            (
                "p",
                "Consider the stochastic differential equation $dX_t = \\mu(X_t, t)\\,dt + \\sigma(X_t, t)\\,dW_t$ in $\\mathbb{R}^N$, where the drift $\\mu : \\mathbb{R}^N \\times [0,T] \\to \\mathbb{R}^N$ and diffusion matrix $\\sigma : \\mathbb{R}^N \\times [0,T] \\to \\mathbb{R}^{N \\times M}$ satisfy global Lipschitz and linear growth conditions. Define the symmetric diffusion tensor $D_{ij}(x, t) = \\frac{1}{2} \\sum_{k=1}^M \\sigma_{ik}(x, t) \\sigma_{jk}(x, t)$. For any smooth test function $f \\in C_c^2(\\mathbb{R}^N)$, Ito's lemma yields:",
            ),
            (
                "eq",
                r"df(X_t) = \left( \sum_{i=1}^{N} \mu_i \frac{\partial f}{\partial x_i} + \sum_{i,j=1}^{N} D_{ij} \frac{\partial^2 f}{\partial x_i \partial x_j} \right) dt + \sum_{i=1}^{N} \sum_{k=1}^{M} \sigma_{ik} \frac{\partial f}{\partial x_i} \, dW_t^{(k)}",
            ),
            (
                "p",
                "Taking expectations kills the stochastic integral because $\\int_0^t \\nabla f(X_s)^T \\sigma(X_s, s)\\,dW_s$ is a true square-integrable martingale. This immediately gives Dynkin's formula $\\frac{d}{dt} \\mathbb{E}[f(X_t)] = \\mathbb{E}[(\\mathcal{L} f)(X_t)]$, where $\\mathcal{L} f = \\mu \\cdot \\nabla f + \\operatorname{Tr}(D \\nabla^2 f)$.",
            ),
            ("h1", "2. Fokker-Planck Adjoint Duality"),
            (
                "p",
                "Theorem 3 (Fokker-Planck Equation). Suppose the law of $X_t$ admits a smooth probability density $p(x, t)$ decaying rapidly as $|x| \\to \\infty$. Then $p$ solves the forward parabolic partial differential equation $\\partial_t p = \\mathcal{L}^* p$:",
            ),
            (
                "eq",
                r"\frac{\partial p(x, t)}{\partial t} = -\sum_{i=1}^{N} \frac{\partial}{\partial x_i} \left[ \mu_i(x, t) p(x, t) \right] + \sum_{i,j=1}^{N} \frac{\partial^2}{\partial x_i \partial x_j} \left[ D_{ij}(x, t) p(x, t) \right]",
            ),
            (
                "p",
                "Proof. For every test function $\\phi \\in C_c^\\infty(\\mathbb{R}^N)$, we differentiate $\\int_{\\mathbb{R}^N} \\phi(x) p(x, t)\\,dx = \\mathbb{E}[\\phi(X_t)]$ with respect to $t$ and integrate by parts twice using vanishing boundary terms at infinity:",
            ),
            (
                "eq",
                r"\begin{aligned} \int_{\mathbb{R}^N} \phi(x) \frac{\partial p}{\partial t} \, dx &= \int_{\mathbb{R}^N} (\mathcal{L}\phi)(x) \, p(x, t) \, dx \\ &= \int_{\mathbb{R}^N} \phi(x) \left( -\nabla \cdot (\mu p) + \sum_{i,j=1}^{N} \frac{\partial^2}{\partial x_i \partial x_j} (D_{ij} p) \right) dx \end{aligned}",
            ),
            (
                "p",
                "Since this identity holds for all $\\phi \\in C_c^\\infty(\\mathbb{R}^N)$, the fundamental lemma of the calculus of variations implies $\\partial_t p = \\mathcal{L}^* p$ pointwise. $\\Box$",
            ),
            ("h1", "3. Relative Entropy Dissipation for Langevin Dynamics"),
            (
                "p",
                "Consider the overdamped Langevin equation $dX_t = -\\nabla V(X_t)\\,dt + \\sqrt{2\\beta^{-1}}\\,dW_t$ with Gibbs stationary density $\\pi(x) = Z^{-1} e^{-\\beta V(x)}$. The relative entropy $H(p_t \\| \\pi) = \\int p_t \\ln(p_t / \\pi)\\,dx$ decays monotonically along the flow via the Fisher information $I(p_t \\| \\pi)$:",
            ),
            (
                "eq",
                r"\frac{d}{dt} H(p_t \,\|\, \pi) = -\frac{1}{\beta} \int_{\mathbb{R}^N} p_t \left\| \nabla \ln \frac{p_t}{\pi} \right\|_2^2 dx = -\frac{1}{\beta} I(p_t \,\|\, \pi) \leq -\frac{2\lambda}{\beta} H(p_t \,\|\, \pi)",
            ),
            (
                "p",
                "By Gronwall's inequality, whenever $\\pi$ satisfies the logarithmic Sobolev inequality with constant $\\lambda > 0$, we conclude exponential convergence $H(p_t \\| \\pi) \\leq e^{-2\\lambda t / \\beta} H(p_0 \\| \\pi)$ for all $t \\geq 0$. $\\therefore$",
            ),
        ],
    },
]
