"""
boss_100_suite.py — 100 Ultra-Complex Boss-Level STEM Mathematical Derivations Benchmark.

Every item has complexity >= the original Boss-10 acceptance test and collectively exercises
99.99% of STEM LaTeX notation across 10 domains:
  1-10:   QFT & Particle Physics
  11-20:  General Relativity, Differential Geometry & Topology
  21-30:  Quantum Mechanics, Many-Body & Quantum Information
  31-40:  Fluid Mechanics, Plasma & Continuum Mechanics
  41-50:  Electromagnetism, Photonics & Semiconductor Physics
  51-60:  Control Theory, Signal Processing, Robotics & EE
  61-70:  Stochastic Calculus, Probability, Statistics & Quant Finance
  71-80:  Machine Learning, Optimization & Information Theory
  81-90:  Pure Math: Complex Analysis, Special Functions, Number Theory & Algebra
  91-100: Notation & Structural Edge-Case Torture Suite
"""

BOSS_100: list[tuple[str, str, str]] = [
    # =========================================================================
    # 1-10: QFT & Particle Physics
    # =========================================================================
    (
        "QFT",
        "1. Standard Model Full Lagrangian (aligned)",
        r"""\begin{aligned}
\mathcal{L}_{\text{SM}} &= -\frac{1}{4} G_{\mu\nu}^a G^{a\mu\nu} - \frac{1}{4} W_{\mu\nu}^i W^{i\mu\nu} - \frac{1}{4} B_{\mu\nu} B^{\mu\nu} \\
&\quad + \sum_{f} \bar{\psi}_f \left( i \gamma^\mu \left[ \partial_\mu - i g_s T^a G_\mu^a - i g \frac{\tau^i}{2} W_\mu^i - i g' Y B_\mu \right] \right) \psi_f \\
&\quad + \left| \left( \partial_\mu - i g \frac{\tau^i}{2} W_\mu^i - i \frac{g'}{2} B_\mu \right) \Phi \right|^2 - \mu^2 \Phi^\dagger \Phi - \lambda (\Phi^\dagger \Phi)^2 \\
&\quad - \sum_{i,j=1}^{3} \left( Y_{ij}^u \bar{Q}_{Li} \tilde{\Phi} u_{Rj} + Y_{ij}^d \bar{Q}_{Li} \Phi d_{Rj} + Y_{ij}^e \bar{L}_{Li} \Phi e_{Rj} + \text{h.c.} \right)
\end{aligned}""",
    ),
    (
        "QFT",
        "2. QED Feynman Path Integral Generating Functional",
        r"""Z[J_\mu, \eta, \bar{\eta}] = \frac{\displaystyle \int \mathcal{D}A_\mu \, \mathcal{D}\psi \, \mathcal{D}\bar{\psi} \; \exp \left\{ i \int d^4x \left[ \bar{\psi}(i\not{\partial} - m)\psi - \frac{1}{4}F_{\mu\nu}F^{\mu\nu} - \frac{1}{2\xi}(\partial_\mu A^\mu)^2 + e\bar{\psi}\gamma^\mu A_\mu \psi + J^\mu A_\mu + \bar{\eta}\psi + \bar{\psi}\eta \right] \right\}}{\displaystyle \int \mathcal{D}A_\mu \, \mathcal{D}\psi \, \mathcal{D}\bar{\psi} \; \exp \left\{ i \int d^4x \, \mathcal{L}_0 \right\}}""",
    ),
    (
        "QFT",
        "3. QCD Yang-Mills + Faddeev-Popov Ghost Action",
        r"""\begin{aligned}
\mathcal{L}_{\text{QCD}} &= -\frac{1}{4} \left( \partial_\mu A_\nu^a - \partial_\nu A_\mu^a + g_s f^{abc} A_\mu^b A_\nu^c \right)^2 - \frac{1}{2\xi} (\partial^\mu A_\mu^a)^2 \\
&\quad + \sum_{q=1}^{N_f} \bar{\psi}_q \left( i \not{D} - m_q \right) \psi_q + \bar{c}^a \left( -\partial^\mu \delta^{ac} \partial_\mu - g_s f^{abc} \partial^\mu A_\mu^b \right) c^c
\end{aligned}""",
    ),
    (
        "QFT",
        "4. QED 1-Loop Vacuum Polarization (Dimensional Regularization)",
        r"""i\Pi^{\mu\nu}(q) = (-1) \int \frac{d^d k}{(2\pi)^d} \operatorname{Tr} \left[ (-ie\gamma^\mu) \frac{i(\not{k} + m)}{k^2 - m^2 + i\epsilon} (-ie\gamma^\nu) \frac{i(\not{k} + \not{q} + m)}{(k+q)^2 - m^2 + i\epsilon} \right] = i(q^2 g^{\mu\nu} - q^\mu q^\nu) \Pi(q^2)""",
    ),
    (
        "QFT",
        "5. Callan-Symanzik Renormalization Group Equation & Beta Function",
        r"""\begin{aligned}
\left[ \mu \frac{\partial}{\partial \mu} + \beta(g) \frac{\partial}{\partial g} + n \gamma(g) \right] G^{(n)}(p_1, \dots, p_n; \mu, g) &= 0 \\
\beta(g_s) = \mu \frac{dg_s}{d\mu} = -\frac{g_s^3}{16\pi^2} \left( \frac{11}{3} C_A - \frac{4}{3} T_F N_f \right) - \frac{g_s^5}{(16\pi^2)^2} \left( \frac{34}{3} C_A^2 - \frac{20}{3} C_A T_F N_f - 4 C_F T_F N_f \right) + \mathcal{O}(g_s^7)
\end{aligned}""",
    ),
    (
        "QFT",
        "6. LSZ Reduction Formula for n-Particle Scattering Amplitude",
        r"""\langle p_1 \cdots p_m ; \text{out} | k_1 \cdots k_n ; \text{in} \rangle = \left( \frac{i}{\sqrt{Z}} \right)^{m+n} \prod_{j=1}^{m} \int d^4 x_j \, e^{i p_j \cdot x_j} (\Box_{x_j} + m^2) \prod_{l=1}^{n} \int d^4 y_l \, e^{-i k_l \cdot y_l} (\Box_{y_l} + m^2) \langle \Omega | \mathcal{T} \left\{ \phi(x_1)\cdots\phi(y_n) \right\} | \Omega \rangle""",
    ),
    (
        "QFT",
        "7. Schwinger-Dyson Equation for Fermion Propagator & Vertex",
        r"""S^{-1}(p) = S_0^{-1}(p) - \Sigma(p) = \not{p} - m_0 - i e^2 \int \frac{d^4 k}{(2\pi)^4} \gamma^\mu S(p-k) \Gamma^\nu(p-k, p) D_{\mu\nu}(k)""",
    ),
    (
        "QFT",
        "8. Ward-Takahashi Identity & Dirac Gordon Decomposition",
        r"""\begin{aligned}
q_\mu \Gamma^\mu(p', p) &= S^{-1}(p') - S^{-1}(p), \qquad \bar{u}(p') \gamma^\mu u(p) = \bar{u}(p') \left[ \frac{(p'+p)^\mu}{2m} + \frac{i \sigma^{\mu\nu} (p'-p)_\nu}{2m} \right] u(p) \\
\sigma^{\mu\nu} &= \frac{i}{2} [\gamma^\mu, \gamma^\nu], \qquad \{ \gamma^\mu, \gamma^\nu \} = 2 g^{\mu\nu} \mathbf{1}_4
\end{aligned}""",
    ),
    (
        "QFT",
        "9. Polyakov String Action with Background Fields & Dilaton",
        r"""S_{\text{string}} = -\frac{1}{4\pi \alpha'} \int_{\Sigma} d^2\sigma \sqrt{-h} \left[ \left( h^{ab} G_{\mu\nu}(X) + i \epsilon^{ab} B_{\mu\nu}(X) \right) \partial_a X^\mu \partial_b X^\nu + \alpha' \Phi(X) R^{(2)}(h) \right]""",
    ),
    (
        "QFT",
        "10. Wilson Loop & Non-Abelian Path-Ordered Exponential",
        r"""W_R(C) = \frac{1}{\dim R} \operatorname{Tr}_R \mathcal{P} \exp \left( i g \oint_C A_\mu^a(x) T_R^a \, dx^\mu \right) \underset{A(C)\to\infty}{\sim} \exp\left( -\sigma A(C) - \mu P(C) \right)""",
    ),
    # =========================================================================
    # 11-20: General Relativity, Differential Geometry & Topology
    # =========================================================================
    (
        "GR/Geom",
        "11. Einstein-Hilbert + Gibbons-Hawking-York Action",
        r"""\begin{aligned}
S_{\text{EH+GHY}} &= \frac{c^4}{16\pi G} \int_{\mathcal{M}} \left( g^{\mu\nu} \left[ \partial_\lambda \Gamma^\lambda_{\mu\nu} - \partial_\nu \Gamma^\lambda_{\mu\lambda} + \Gamma^\lambda_{\lambda\sigma} \Gamma^\sigma_{\mu\nu} - \Gamma^\lambda_{\nu\sigma} \Gamma^\sigma_{\mu\lambda} \right] - 2\Lambda \right) \sqrt{-g} \, d^4x \\
&\quad + \frac{c^4}{8\pi G} \oint_{\partial\mathcal{M}} \varepsilon \left( K - K_0 \right) \sqrt{|h|} \, d^3y + \int_{\mathcal{M}} \mathcal{L}_{\text{matter}} \sqrt{-g} \, d^4x
\end{aligned}""",
    ),
    (
        "GR/Geom",
        "12. Kerr-Newman Black Hole Metric (Boyer-Lindquist Coordinates)",
        r"""\begin{aligned}
ds^2 &= -\left( 1 - \frac{2Mr - Q^2}{\Sigma} \right) dt^2 - \frac{2a(2Mr - Q^2)\sin^2\theta}{\Sigma} dt\,d\phi + \frac{\Sigma}{\Delta} dr^2 + \Sigma \, d\theta^2 + \left( r^2 + a^2 + \frac{a^2(2Mr - Q^2)\sin^2\theta}{\Sigma} \right) \sin^2\theta \, d\phi^2 \\
\Sigma &= r^2 + a^2\cos^2\theta, \qquad \Delta = r^2 - 2Mr + a^2 + Q^2
\end{aligned}""",
    ),
    (
        "GR/Geom",
        "13. ADM 3+1 Decomposition & Hamiltonian/Momentum Constraints",
        r"""\begin{aligned}
ds^2 &= -\alpha^2 dt^2 + \gamma_{ij} (dx^i + \beta^i dt)(dx^j + \beta^j dt), \qquad \mathcal{H} = R^{(3)} + K^2 - K_{ij} K^{ij} - 16\pi G \rho = 0 \\
\mathcal{M}_i &= D_j \left( K^j{}_i - \delta^j{}_i K \right) - 8\pi G j_i = 0, \qquad \partial_t \gamma_{ij} = -2\alpha K_{ij} + D_i \beta_j + D_j \beta_i
\end{aligned}""",
    ),
    (
        "GR/Geom",
        "14. Raychaudhuri Equation for Timelike Geodesic Congruence",
        r"""\frac{d\theta}{d\tau} = -\frac{1}{3} \theta^2 - \sigma_{\mu\nu}\sigma^{\mu\nu} + \omega_{\mu\nu}\omega^{\mu\nu} - R_{\mu\nu} u^\mu u^\nu + \nabla_\mu \dot{u}^\mu, \qquad R_{\mu\nu} u^\mu u^\nu = 8\pi G \left( T_{\mu\nu} - \frac{1}{2} T g_{\mu\nu} \right) u^\mu u^\nu \geq 0""",
    ),
    (
        "GR/Geom",
        "15. Riemann Curvature Tensor, Weyl Tensor & Bianchi Identities",
        r"""\begin{aligned}
R^\rho{}_{\sigma\mu\nu} &= \partial_\mu \Gamma^\rho_{\nu\sigma} - \partial_\nu \Gamma^\rho_{\mu\sigma} + \Gamma^\rho_{\mu\lambda}\Gamma^\lambda_{\nu\sigma} - \Gamma^\rho_{\nu\lambda}\Gamma^\lambda_{\mu\sigma}, \qquad \nabla_{[\lambda} R_{\mu\nu]\rho\sigma} = 0 \\
C_{\rho\sigma\mu\nu} &= R_{\rho\sigma\mu\nu} - \frac{2}{n-2} \left( g_{\rho[\mu} R_{\nu]\sigma} - g_{\sigma[\mu} R_{\nu]\rho} \right) + \frac{2}{(n-1)(n-2)} R \, g_{\rho[\mu} g_{\nu]\sigma}
\end{aligned}""",
    ),
    (
        "GR/Geom",
        "16. Atiyah-Singer Index Theorem",
        r"""\operatorname{ind}(D) = \dim \ker(D) - \dim \operatorname{coker}(D) = (-1)^n \int_{T^*M} \operatorname{ch}(\sigma(D)) \smile \pi^*\operatorname{Td}(T_{\mathbb{C}}M) = \int_{M} \hat{A}(TM) \wedge \operatorname{ch}(E)""",
    ),
    (
        "GR/Geom",
        "17. Generalized Gauss-Bonnet-Chern Theorem & Pfaffian",
        r"""\chi(M^{2n}) = \frac{1}{(2\pi)^n} \int_M \operatorname{Pf}(\Omega) = \frac{1}{2^{2n} \pi^n n!} \int_M \epsilon_{i_1 j_1 \cdots i_n j_n} \Omega^{i_1 j_1} \wedge \cdots \wedge \Omega^{i_n j_n}""",
    ),
    (
        "GR/Geom",
        "18. Cartan Structure Equations, Torsion & Curvature 2-Forms",
        r"""\begin{aligned}
T^a &= de^a + \omega^a{}_b \wedge e^b = \frac{1}{2} T^a{}_{bc} \, e^b \wedge e^c, \qquad R^a{}_b = d\omega^a{}_b + \omega^a{}_c \wedge \omega^c{}_b = \frac{1}{2} R^a{}_{bcd} \, e^c \wedge e^d \\
DT^a &= R^a{}_b \wedge e^b, \qquad DR^a{}_b = dR^a{}_b + \omega^a{}_c \wedge R^c{}_b - R^a{}_c \wedge \omega^c{}_b = 0
\end{aligned}""",
    ),
    (
        "GR/Geom",
        "19. Chern-Simons 3-Form Action & Gauge Variation",
        r"""S_{\text{CS}}[A] = \frac{k}{4\pi} \int_{M^3} \operatorname{Tr} \left( A \wedge dA + \frac{2}{3} A \wedge A \wedge A \right), \qquad \delta_g S_{\text{CS}} = 2\pi k \cdot \underbrace{\frac{1}{24\pi^2} \int_{M^3} \operatorname{Tr} \left( g^{-1} dg \right)^3}_{w(g) \in \mathbb{Z}}""",
    ),
    (
        "GR/Geom",
        "20. Perelman W-Entropy Functional & Ricci Flow",
        r"""\begin{aligned}
\mathcal{W}(g_{ij}, f, \tau) &= \int_M \left[ \tau \left( R + |\nabla f|^2 \right) + f - n \right] (4\pi\tau)^{-n/2} e^{-f} \, dV_g \\
\frac{d\mathcal{W}}{dt} &= 2\tau \int_M \left| R_{ij} + \nabla_i \nabla_j f - \frac{1}{2\tau} g_{ij} \right|^2 (4\pi\tau)^{-n/2} e^{-f} \, dV_g \geq 0
\end{aligned}""",
    ),
    # =========================================================================
    # 21-30: Quantum Mechanics, Many-Body & Quantum Information
    # =========================================================================
    (
        "QM/QI",
        "21. Dyson Time-Ordered Perturbation Series & Interaction Picture",
        r"""U_I(t, t_0) = \mathcal{T} \exp \left( -\frac{i}{\hbar} \int_{t_0}^{t} \hat{H}_I(t') \, dt' \right) = \mathbf{1} + \sum_{n=1}^{\infty} \left( -\frac{i}{\hbar} \right)^n \int_{t_0}^{t} dt_1 \int_{t_0}^{t_1} dt_2 \cdots \int_{t_0}^{t_{n-1}} dt_n \, \hat{H}_I(t_1) \hat{H}_I(t_2) \cdots \hat{H}_I(t_n)""",
    ),
    (
        "QM/QI",
        "22. Lindblad-Gorini-Kossakowski-Sudarshan Master Equation",
        r"""\frac{d\hat{\rho}}{dt} = -\frac{i}{\hbar} [\hat{H}, \hat{\rho}] + \sum_{k=1}^{N^2-1} \gamma_k \left( \hat{L}_k \hat{\rho} \hat{L}_k^\dagger - \frac{1}{2} \left\{ \hat{L}_k^\dagger \hat{L}_k, \hat{\rho} \right\} \right), \qquad \operatorname{Tr}(\hat{\rho}) = 1, \quad \hat{\rho} \succeq 0""",
    ),
    (
        "QM/QI",
        "23. Hartree-Fock-Bogoliubov (HFB) Quasiparticle Matrix Equation",
        r"""\begin{pmatrix} \hat{h} - \mu & \hat{\Delta} \\ -\hat{\Delta}^* & -(\hat{h}^* - \mu) \end{pmatrix} \begin{pmatrix} U_k \\ V_k \end{pmatrix} = E_k \begin{pmatrix} U_k \\ V_k \end{pmatrix}, \qquad \Delta_{ij} = \frac{1}{2} \sum_{mn} \bar{v}_{ijmn} \kappa_{mn}, \qquad \rho = V^* V^T""",
    ),
    (
        "QM/QI",
        "24. BCS Superconductivity Self-Consistent Gap Equation",
        r"""\Delta_{\mathbf{k}} = -\sum_{\mathbf{k}'} V_{\mathbf{k}\mathbf{k}'} \frac{\Delta_{\mathbf{k}'}}{2\sqrt{\xi_{\mathbf{k}'}^2 + |\Delta_{\mathbf{k}'}|^2}} \tanh \left( \frac{\beta}{2} \sqrt{\xi_{\mathbf{k}'}^2 + |\Delta_{\mathbf{k}'}|^2} \right), \qquad \frac{1}{N(0)V} = \int_0^{\hbar\omega_D} \frac{d\xi}{\sqrt{\xi^2 + \Delta^2}} \tanh\left(\frac{\beta\sqrt{\xi^2+\Delta^2}}{2}\right)""",
    ),
    (
        "QM/QI",
        "25. Matsubara Finite-Temperature Green's Function & Lehmann Rep.",
        r"""\mathcal{G}(\mathbf{k}, i\omega_n) = -\int_0^{\beta} d\tau \, e^{i\omega_n \tau} \langle \mathcal{T}_\tau c_{\mathbf{k}}(\tau) c_{\mathbf{k}}^\dagger(0) \rangle = \int_{-\infty}^{\infty} \frac{d\omega'}{2\pi} \frac{A(\mathbf{k}, \omega')}{i\omega_n - \omega'}, \qquad \omega_n = \frac{(2n+1)\pi}{\beta}""",
    ),
    (
        "QM/QI",
        "26. Wigner-Eckart Theorem & 3j-Symbol Selection Rules",
        r"""\langle \alpha' j' m' | \hat{T}_q^{(k)} | \alpha j m \rangle = (-1)^{j' - m'} \begin{pmatrix} j' & k & j \\ -m' & q & m \end{pmatrix} \langle \alpha' j' \| \hat{T}^{(k)} \| \alpha j \rangle, \qquad \sum_{m_1, m_2} \langle j_1 m_1; j_2 m_2 | J M \rangle^2 = 1""",
    ),
    (
        "QM/QI",
        "27. Quantum Channel Kraus Representation & Holevo Bound",
        r"""\begin{aligned}
\mathcal{E}(\rho) &= \sum_{k=1}^{r} K_k \rho K_k^\dagger, \qquad \sum_{k=1}^{r} K_k^\dagger K_k = I, \qquad S(\rho) = -\operatorname{Tr}(\rho \log_2 \rho) \\
I(X : Y) &\leq \chi(\mathcal{E}) = S\left( \sum_x p_x \rho_x \right) - \sum_x p_x S(\rho_x) \leq \log_2 d
\end{aligned}""",
    ),
    (
        "QM/QI",
        "28. Quantum Fourier Transform & Phase Estimation Circuit State",
        r"""\operatorname{QFT} |x\rangle = \frac{1}{\sqrt{2^n}} \sum_{k=0}^{2^n - 1} e^{2\pi i x k / 2^n} |k\rangle = \frac{1}{\sqrt{2^n}} \bigotimes_{l=1}^{n} \left( |0\rangle + e^{2\pi i \, 0.x_{n-l+1}\cdots x_n} |1\rangle \right)""",
    ),
    (
        "QM/QI",
        "29. Time-Independent Degenerate 2nd-Order Perturbation Expansion",
        r"""|\psi_n\rangle = |\psi_n^{(0)}\rangle + \sum_{m \neq n} \frac{\langle \psi_m^{(0)} | \hat{V} | \psi_n^{(0)} \rangle}{E_n^{(0)} - E_m^{(0)}} |\psi_m^{(0)}\rangle + \sum_{m \neq n} \left[ \sum_{k \neq n} \frac{V_{mk} V_{kn}}{(E_n^{(0)} - E_m^{(0)})(E_n^{(0)} - E_k^{(0)})} - \frac{V_{mn} V_{nn}}{(E_n^{(0)} - E_m^{(0)})^2} \right] |\psi_m^{(0)}\rangle""",
    ),
    (
        "QM/QI",
        "30. Hubbard-Stratonovich Transformation & Auxiliary Field Integral",
        r"""\exp\left( \frac{1}{2} \sum_{i,j} \hat{n}_i U_{ij} \hat{n}_j \right) = \frac{1}{\sqrt{\det(2\pi U)}} \int \prod_{k=1}^{N} d\phi_k \, \exp\left( -\frac{1}{2} \sum_{i,j} \phi_i (U^{-1})_{ij} \phi_j + \sum_i \phi_i \hat{n}_i \right)""",
    ),
    # =========================================================================
    # 31-40: Fluid Mechanics, Plasma & Continuum Mechanics
    # =========================================================================
    (
        "Fluid/Plasma",
        "31. 3D Compressible Navier-Stokes (5x1 Conservative Flux Vectors)",
        r"""\frac{\partial}{\partial t} \begin{bmatrix} \rho \\ \rho u \\ \rho v \\ \rho w \\ \rho E \end{bmatrix} + \frac{\partial}{\partial x} \begin{bmatrix} \rho u \\ \rho u^2 + p - \tau_{xx} \\ \rho u v - \tau_{xy} \\ \rho u w - \tau_{xz} \\ (\rho E + p)u - u\tau_{xx} - v\tau_{xy} - w\tau_{xz} + q_x \end{bmatrix} + \frac{\partial}{\partial y} \begin{bmatrix} \rho v \\ \rho u v - \tau_{yx} \\ \rho v^2 + p - \tau_{yy} \\ \rho v w - \tau_{yz} \\ (\rho E + p)v - u\tau_{yx} - v\tau_{yy} - w\tau_{yz} + q_y \end{bmatrix} = \begin{bmatrix} 0 \\ \rho f_x \\ \rho f_y \\ \rho f_z \\ \rho \mathbf{f} \cdot \mathbf{u} + \dot{Q} \end{bmatrix}""",
    ),
    (
        "Fluid/Plasma",
        "32. Resistive Magnetohydrodynamics (MHD) Coupled PDE System",
        r"""\begin{cases}
\displaystyle \frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{v}) = 0 \\
\displaystyle \rho \left( \frac{\partial \mathbf{v}}{\partial t} + (\mathbf{v} \cdot \nabla)\mathbf{v} \right) = -\nabla \left( p + \frac{|\mathbf{B}|^2}{2\mu_0} \right) + \frac{1}{\mu_0} (\mathbf{B} \cdot \nabla)\mathbf{B} + \mu \nabla^2 \mathbf{v} \\
\displaystyle \frac{\partial \mathbf{B}}{\partial t} = \nabla \times (\mathbf{v} \times \mathbf{B}) + \eta \nabla^2 \mathbf{B}, \qquad \nabla \cdot \mathbf{B} = 0
\end{cases}""",
    ),
    (
        "Fluid/Plasma",
        "33. Boltzmann Kinetic Equation with Binary Collision Integral",
        r"""\frac{\partial f}{\partial t} + \mathbf{v} \cdot \nabla_{\mathbf{x}} f + \frac{\mathbf{F}}{m} \cdot \nabla_{\mathbf{v}} f = \int_{\mathbb{R}^3} d^3 v_* \int_{S^2} d\Omega \, |\mathbf{v} - \mathbf{v}_*| \frac{d\sigma}{d\Omega} \left[ f(\mathbf{x}, \mathbf{v}', t) f(\mathbf{x}, \mathbf{v}_*', t) - f(\mathbf{x}, \mathbf{v}, t) f(\mathbf{x}, \mathbf{v}_*, t) \right]""",
    ),
    (
        "Fluid/Plasma",
        "34. RANS Turbulence Closure & Standard k-epsilon Equations",
        r"""\begin{aligned}
\frac{\partial (\rho k)}{\partial t} + \frac{\partial (\rho k u_j)}{\partial x_j} &= \frac{\partial}{\partial x_j} \left[ \left( \mu + \frac{\mu_t}{\sigma_k} \right) \frac{\partial k}{\partial x_j} \right] + \underbrace{\mu_t \left( \frac{\partial u_i}{\partial x_j} + \frac{\partial u_j}{\partial x_i} \right) \frac{\partial u_i}{\partial x_j}}_{P_k} - \rho \varepsilon \\
\frac{\partial (\rho \varepsilon)}{\partial t} + \frac{\partial (\rho \varepsilon u_j)}{\partial x_j} &= \frac{\partial}{\partial x_j} \left[ \left( \mu + \frac{\mu_t}{\sigma_\varepsilon} \right) \frac{\partial \varepsilon}{\partial x_j} \right] + C_{1\varepsilon} \frac{\varepsilon}{k} P_k - C_{2\varepsilon} \rho \frac{\varepsilon^2}{k}, \qquad \mu_t = \rho C_\mu \frac{k^2}{\varepsilon}
\end{aligned}""",
    ),
    (
        "Fluid/Plasma",
        "35. Grad-Shafranov Tokamak MHD Equilibrium Equation",
        r"""\Delta^* \psi \equiv R \frac{\partial}{\partial R} \left( \frac{1}{R} \frac{\partial \psi}{\partial R} \right) + \frac{\partial^2 \psi}{\partial Z^2} = -\mu_0 R^2 \frac{dp(\psi)}{d\psi} - F(\psi) \frac{dF(\psi)}{d\psi}, \qquad \mathbf{B} = \frac{1}{R} \nabla \psi \times \hat{e}_\phi + \frac{F(\psi)}{R} \hat{e}_\phi""",
    ),
    (
        "Fluid/Plasma",
        "36. Vlasov-Poisson Landau Damping Dispersion Relation (Plemelj)",
        r"""\epsilon(k, \omega) = 1 - \frac{\omega_{pe}^2}{k^2} \int_{-\infty}^{\infty} \frac{\partial f_0(v)/\partial v}{v - \omega/k} \, dv = 1 - \frac{\omega_{pe}^2}{k^2} \left[ \mathcal{P} \int_{-\infty}^{\infty} \frac{f_0'(v)}{v - \omega/k} \, dv + i\pi f_0'\left(\frac{\omega}{k}\right) \right] = 0""",
    ),
    (
        "Fluid/Plasma",
        "37. Nonlinear Hyperelasticity: Piola-Kirchhoff & Neo-Hookean Stress",
        r"""\begin{aligned}
\mathbf{F} &= \mathbf{I} + \nabla_{\mathbf{X}} \mathbf{u}, \qquad J = \det(\mathbf{F}) > 0, \qquad \mathbf{C} = \mathbf{F}^T \mathbf{F}, \qquad \mathbf{E} = \frac{1}{2}(\mathbf{C} - \mathbf{I}) \\
\mathbf{P} &= \frac{\partial \Psi(\mathbf{F})}{\partial \mathbf{F}} = \mu \left( \mathbf{F} - \mathbf{F}^{-T} \right) + \lambda (\ln J) \mathbf{F}^{-T}, \qquad \boldsymbol{\sigma} = \frac{1}{J} \mathbf{P} \mathbf{F}^T = \frac{1}{J} \mathbf{F} \mathbf{S} \mathbf{F}^T
\end{aligned}""",
    ),
    (
        "Fluid/Plasma",
        "38. 2D Shallow Water Equations (Hyperbolic Matrix System)",
        r"""\frac{\partial}{\partial t} \begin{pmatrix} h \\ hu \\ hv \end{pmatrix} + \frac{\partial}{\partial x} \begin{pmatrix} hu \\ hu^2 + \frac{1}{2} g h^2 \\ huv \end{pmatrix} + \frac{\partial}{\partial y} \begin{pmatrix} hv \\ huv \\ hv^2 + \frac{1}{2} g h^2 \end{pmatrix} = \begin{pmatrix} 0 \\ -g h \frac{\partial b}{\partial x} + f h v \\ -g h \frac{\partial b}{\partial y} - f h u \end{pmatrix}""",
    ),
    (
        "Fluid/Plasma",
        "39. Prandtl Boundary Layer & Falkner-Skan Similarity ODE",
        r"""u \frac{\partial u}{\partial x} + v \frac{\partial u}{\partial y} = U_e \frac{dU_e}{dx} + \nu \frac{\partial^2 u}{\partial y^2} \implies f'''(\eta) + f(\eta) f''(\eta) + \beta \left[ 1 - (f'(\eta))^2 \right] = 0, \qquad \beta = \frac{2m}{m+1}""",
    ),
    (
        "Fluid/Plasma",
        "40. Kardar-Parisi-Zhang (KPZ) & Kuramoto-Sivashinsky SPDEs",
        r"""\frac{\partial h(\mathbf{x}, t)}{\partial t} = \nu \nabla^2 h + \frac{\lambda}{2} |\nabla h|^2 + \eta(\mathbf{x}, t), \qquad \langle \eta(\mathbf{x}, t) \eta(\mathbf{x}', t') \rangle = 2D \, \delta^{(d)}(\mathbf{x} - \mathbf{x}') \delta(t - t')""",
    ),
    # =========================================================================
    # 41-50: Electromagnetism, Photonics & Semiconductor Physics
    # =========================================================================
    (
        "EM/Semi",
        "41. Covariant Maxwell Equations & 4x4 EM Field Strength Tensor",
        r"""\partial_\mu F^{\mu\nu} = \mu_0 J^\nu, \qquad F^{\mu\nu} = \begin{pmatrix} 0 & -E_x/c & -E_y/c & -E_z/c \\ E_x/c & 0 & -B_z & B_y \\ E_y/c & B_z & 0 & -B_x \\ E_z/c & -B_y & B_x & 0 \end{pmatrix}, \qquad T^{\mu\nu} = \frac{1}{\mu_0} \left( F^{\mu\alpha} F_\alpha{}^\nu + \frac{1}{4} g^{\mu\nu} F_{\alpha\beta} F^{\alpha\beta} \right)""",
    ),
    (
        "EM/Semi",
        "42. Jefimenko's Retarded-Time Electric & Magnetic Field Equations",
        r"""\begin{aligned}
\mathbf{E}(\mathbf{r}, t) &= \frac{1}{4\pi \varepsilon_0} \int_{\mathbb{R}^3} \left[ \frac{\rho(\mathbf{r}', t_r)}{|\mathbf{r} - \mathbf{r}'|^3} (\mathbf{r} - \mathbf{r}') + \frac{\dot{\rho}(\mathbf{r}', t_r)}{c |\mathbf{r} - \mathbf{r}'|^2} (\mathbf{r} - \mathbf{r}') - \frac{\dot{\mathbf{J}}(\mathbf{r}', t_r)}{c^2 |\mathbf{r} - \mathbf{r}'|} \right] d^3 r' \\
\mathbf{B}(\mathbf{r}, t) &= \frac{\mu_0}{4\pi} \int_{\mathbb{R}^3} \left[ \frac{\mathbf{J}(\mathbf{r}', t_r)}{|\mathbf{r} - \mathbf{r}'|^3} + \frac{\dot{\mathbf{J}}(\mathbf{r}', t_r)}{c |\mathbf{r} - \mathbf{r}'|^2} \right] \times (\mathbf{r} - \mathbf{r}') \, d^3 r', \qquad t_r = t - \frac{|\mathbf{r} - \mathbf{r}'|}{c}
\end{aligned}""",
    ),
    (
        "EM/Semi",
        "43. Semiconductor Poisson & Drift-Diffusion System (underbrace)",
        r"""\begin{aligned}
\nabla \cdot (\varepsilon \nabla \psi) &= -q \left( p - n + N_D^+ - N_A^- \right) \\
\frac{\partial n}{\partial t} &= \frac{1}{q} \nabla \cdot \left( q \mu_n n \mathbf{E} + q D_n \nabla n \right) - \underbrace{\frac{np - n_i^2}{\tau_p (n + n_1) + \tau_n (p + p_1)}}_{R_{\text{SRH}}} - \underbrace{\left( C_n n + C_p p \right)(np - n_i^2)}_{R_{\text{Auger}}} + G_{\text{opt}} \\
\frac{\partial p}{\partial t} &= -\frac{1}{q} \nabla \cdot \left( q \mu_p p \mathbf{E} - q D_p \nabla p \right) - R_{\text{SRH}} - R_{\text{Auger}} + G_{\text{opt}}
\end{aligned}""",
    ),
    (
        "EM/Semi",
        "44. Luttinger-Kohn 4x4 k.p Valence Band Hamiltonian Matrix",
        r"""H_{\text{LK}}(\mathbf{k}) = -\frac{\hbar^2}{2m_0} \begin{pmatrix} P + Q & -S & R & 0 \\ -S^* & P - Q & 0 & R \\ R^* & 0 & P - Q & S \\ 0 & R^* & S^* & P + Q \end{pmatrix}, \qquad Q = \gamma_2(k_x^2 + k_y^2 - 2k_z^2), \quad R = -\sqrt{3}\gamma_2(k_x^2 - k_y^2) + i 2\sqrt{3}\gamma_3 k_x k_y""",
    ),
    (
        "EM/Semi",
        "45. Landauer-Buttiker & NEGF Meir-Wingreen Quantum Transport",
        r"""I = \frac{2e}{h} \int_{-\infty}^{\infty} dE \, \operatorname{Tr} \left[ \Gamma_L(E) G^R(E) \Gamma_R(E) G^A(E) \right] \left( f_L(E) - f_R(E) \right), \qquad G^R(E) = \left[ (E + i0^+)I - H_C - \Sigma_L^R(E) - \Sigma_R^R(E) \right]^{-1}""",
    ),
    (
        "EM/Semi",
        "46. Coupled Nonlinear Schrodinger (Manakov) Optical Fiber System",
        r"""\begin{cases}
\displaystyle i \frac{\partial A_x}{\partial z} - \frac{\beta_2}{2} \frac{\partial^2 A_x}{\partial T^2} - i \frac{\beta_3}{6} \frac{\partial^3 A_x}{\partial T^3} + \gamma \left( |A_x|^2 + \frac{2}{3}|A_y|^2 \right) A_x + \frac{i\alpha}{2} A_x = 0 \\
\displaystyle i \frac{\partial A_y}{\partial z} - \frac{\beta_2}{2} \frac{\partial^2 A_y}{\partial T^2} - i \frac{\beta_3}{6} \frac{\partial^3 A_y}{\partial T^3} + \gamma \left( |A_y|^2 + \frac{2}{3}|A_x|^2 \right) A_y + \frac{i\alpha}{2} A_y = 0
\end{cases}""",
    ),
    (
        "EM/Semi",
        "47. Mie Scattering Extinction & Scattering Efficiency Series",
        r"""Q_{\text{ext}} = \frac{2}{x^2} \sum_{n=1}^{\infty} (2n+1) \operatorname{Re}(a_n + b_n), \qquad a_n = \frac{m \psi_n(mx) \psi_n'(x) - \psi_n(x) \psi_n'(mx)}{m \psi_n(mx) \xi_n'(x) - \xi_n(x) \psi_n'(mx)}""",
    ),
    (
        "EM/Semi",
        "48. Kramers-Kronig Optical Dispersion Relations (Hilbert Transform)",
        r"""\chi'(\omega) = \frac{1}{\pi} \mathcal{P} \int_{-\infty}^{\infty} \frac{\chi''(\omega')}{\omega' - \omega} \, d\omega' = \frac{2}{\pi} \mathcal{P} \int_0^{\infty} \frac{\omega' \chi''(\omega')}{\omega'^2 - \omega^2} \, d\omega', \qquad \chi''(\omega) = -\frac{2\omega}{\pi} \mathcal{P} \int_0^{\infty} \frac{\chi'(\omega')}{\omega'^2 - \omega^2} \, d\omega'""",
    ),
    (
        "EM/Semi",
        "49. Jaynes-Cummings Cavity QED Dressed States & Rabi Splitting",
        r"""\hat{H}_{\text{JC}} = \hbar \omega_c \left( \hat{a}^\dagger \hat{a} + \frac{1}{2} \right) + \frac{\hbar \omega_a}{2} \hat{\sigma}_z + \hbar g \left( \hat{a} \hat{\sigma}_+ + \hat{a}^\dagger \hat{\sigma}_- \right), \qquad E_{n,\pm} = \hbar\omega_c \left(n + \frac{1}{2}\right) \pm \frac{\hbar}{2} \sqrt{\Delta^2 + 4g^2(n+1)}""",
    ),
    (
        "EM/Semi",
        "50. MOSFET BSIM Gradual-Channel Surface Potential & Pinch-Off",
        r"""I_{DS} = \mu_n C_{\text{ox}} \frac{W}{L} \left[ \left( V_{GS} - V_{FB} - 2\phi_F - \frac{V_{DS}}{2} \right) V_{DS} - \frac{2\sqrt{2\varepsilon_s q N_A}}{3 C_{\text{ox}}} \left( (2\phi_F + V_{DS})^{3/2} - (2\phi_F)^{3/2} \right) \right]""",
    ),
    # =========================================================================
    # 51-60: Control Theory, Signal Processing, Robotics & EE
    # =========================================================================
    (
        "Control/EE",
        "51. Continuous Algebraic Riccati Equation (CARE) & LQR Optimal Cost",
        r"""\begin{aligned}
J^*(\mathbf{x}_0) &= \min_{\mathbf{u}(\cdot)} \int_0^{\infty} \left( \mathbf{x}^T Q \mathbf{x} + \mathbf{u}^T R \mathbf{u} + 2 \mathbf{x}^T N \mathbf{u} \right) dt = \mathbf{x}_0^T P \mathbf{x}_0 \\
A^T P + P A &- (P B + N) R^{-1} (B^T P + N^T) + Q = 0, \qquad K = R^{-1}(B^T P + N^T)
\end{aligned}""",
    ),
    (
        "Control/EE",
        "52. Extended Kalman Filter (EKF) Predict-Update Recursion",
        r"""\begin{aligned}
\hat{\mathbf{x}}_{k|k-1} &= f(\hat{\mathbf{x}}_{k-1|k-1}, \mathbf{u}_k), \qquad P_{k|k-1} = F_k P_{k-1|k-1} F_k^T + Q_k \\
K_k &= P_{k|k-1} H_k^T \left( H_k P_{k|k-1} H_k^T + R_k \right)^{-1}, \qquad \hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + K_k \left( \mathbf{z}_k - h(\hat{\mathbf{x}}_{k|k-1}) \right) \\
P_{k|k} &= (I - K_k H_k) P_{k|k-1} (I - K_k H_k)^T + K_k R_k K_k^T
\end{aligned}""",
    ),
    (
        "Control/EE",
        "53. Robotic Manipulator Euler-Lagrange Dynamics & Operational Space",
        r"""\begin{aligned}
M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) &= \tau + J^T(q) F_{\text{ext}}, \qquad C_{kj}(q, \dot{q}) = \frac{1}{2} \sum_{i=1}^{n} \left( \frac{\partial M_{kj}}{\partial q_i} + \frac{\partial M_{ki}}{\partial q_j} - \frac{\partial M_{ij}}{\partial q_k} \right) \dot{q}_i \\
\dot{M}(q) - 2 C(q, \dot{q}) &= -\left( \dot{M}(q) - 2 C(q, \dot{q}) \right)^T, \qquad \Lambda(q) = \left( J(q) M^{-1}(q) J^T(q) \right)^{-1}
\end{aligned}""",
    ),
    (
        "Control/EE",
        "54. Hamilton-Jacobi-Bellman (HJB) PDE & Pontryagin Co-State",
        r"""-\frac{\partial V^*(t, x)}{\partial t} = \min_{u \in \mathcal{U}} \left\{ L(t, x, u) + \nabla_x V^*(t, x)^T f(t, x, u) + \frac{1}{2} \operatorname{Tr} \left( \sigma(t, x, u) \sigma(t, x, u)^T \nabla_x^2 V^*(t, x) \right) \right\}""",
    ),
    (
        "Control/EE",
        "55. MIMO Water-Filling Shannon Capacity & SVD Channel Decomposition",
        r"""C_{\text{MIMO}} = \max_{\operatorname{Tr}(Q) \leq P} \log_2 \det \left( I_{N_r} + \frac{1}{\sigma_n^2} H Q H^\dagger \right) = \sum_{i=1}^{r} \log_2 \left( 1 + \frac{\sigma_i^2}{\sigma_n^2} \left( \mu - \frac{\sigma_n^2}{\sigma_i^2} \right)^+ \right)""",
    ),
    (
        "Control/EE",
        "56. BCJR MAP Turbo Decoding Log-Likelihood Ratio (LLR)",
        r"""L(u_k | \mathbf{y}) = \ln \frac{\displaystyle \sum_{(s', s) \in \mathcal{S}_k^+} \alpha_{k-1}(s') \gamma_k(s', s) \beta_k(s)}{\displaystyle \sum_{(s', s) \in \mathcal{S}_k^-} \alpha_{k-1}(s') \gamma_k(s', s) \beta_k(s)}, \qquad \gamma_k(s', s) = P(u_k) \exp\left( -\frac{\| \mathbf{y}_k - \mathbf{c}_k(s', s) \|^2}{2\sigma^2} \right)""",
    ),
    (
        "Control/EE",
        "57. Power Grid AC Optimal Power Flow Newton-Raphson Block Jacobian",
        r"""\begin{bmatrix} \Delta \mathbf{P} \\ \Delta \mathbf{Q} \end{bmatrix} = \begin{bmatrix} \frac{\partial \mathbf{P}}{\partial \boldsymbol{\theta}} & \frac{\partial \mathbf{P}}{\partial |\mathbf{V}|} \\ \frac{\partial \mathbf{Q}}{\partial \boldsymbol{\theta}} & \frac{\partial \mathbf{Q}}{\partial |\mathbf{V}|} \end{bmatrix} \begin{bmatrix} \Delta \boldsymbol{\theta} \\ \Delta |\mathbf{V}| \end{bmatrix}, \qquad P_i = |V_i| \sum_{k=1}^{N} |V_k| \left( G_{ik}\cos(\theta_i - \theta_k) + B_{ik}\sin(\theta_i - \theta_k) \right)""",
    ),
    (
        "Control/EE",
        "58. Continuous Wavelet Transform & Admissibility Reconstruction",
        r"""W_\psi f(a, b) = \frac{1}{\sqrt{|a|}} \int_{-\infty}^{\infty} f(t) \overline{\psi\left( \frac{t-b}{a} \right)} \, dt, \qquad f(t) = \frac{1}{C_\psi} \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} W_\psi f(a, b) \, \psi_{a,b}(t) \frac{da \, db}{a^2}, \qquad C_\psi = \int_{-\infty}^{\infty} \frac{|\hat{\psi}(\omega)|^2}{|\omega|} d\omega < \infty""",
    ),
    (
        "Control/EE",
        "59. Bilateral Laplace Bromwich Contour & Z-Transform Inversion",
        r"""f(t) = \frac{1}{2\pi i} \lim_{T \to \infty} \int_{\gamma - iT}^{\gamma + iT} e^{st} F(s) \, ds = \sum_{k} \operatorname{Res}_{s = s_k} \left[ e^{st} F(s) \right], \qquad x[n] = \frac{1}{2\pi i} \oint_{\Gamma} X(z) z^{n-1} \, dz""",
    ),
    (
        "Control/EE",
        "60. H-Infinity Robust Control Small-Gain & Bounded Real Lemma",
        r"""\| T_{zw} \|_{\mathcal{H}_\infty} = \sup_{\omega \in \mathbb{R}} \bar{\sigma}\left( C(j\omega I - A)^{-1} B + D \right) < \gamma \iff \exists P \succ 0 : \begin{pmatrix} A^T P + PA + C^T C & PB + C^T D \\ B^T P + D^T C & D^T D - \gamma^2 I \end{pmatrix} \prec 0""",
    ),
    # =========================================================================
    # 61-70: Stochastic Calculus, Probability, Statistics & Quant Finance
    # =========================================================================
    (
        "Stoch/Stat",
        "61. Multi-Dimensional Fokker-Planck & Ito's Lemma (cases)",
        r"""\begin{cases}
\displaystyle \frac{\partial P(\mathbf{x}, t)}{\partial t} = -\sum_{i=1}^{N} \frac{\partial}{\partial x_i} \Big[ \mu_i(\mathbf{x}, t) P(\mathbf{x}, t) \Big] + \frac{1}{2} \sum_{i=1}^{N} \sum_{j=1}^{N} \frac{\partial^2}{\partial x_i \partial x_j} \left[ \left( \sum_{k=1}^{M} \sigma_{ik}(\mathbf{x}, t)\sigma_{jk}(\mathbf{x}, t) \right) P(\mathbf{x}, t) \right] \\[15pt]
\displaystyle df(t, \mathbf{X}_t) = \left( \frac{\partial f}{\partial t} + \sum_{i=1}^{N} \mu_i \frac{\partial f}{\partial x_i} + \frac{1}{2} \sum_{i=1}^{N} \sum_{j=1}^{N} \sum_{k=1}^{M} \sigma_{ik}\sigma_{jk} \frac{\partial^2 f}{\partial x_i \partial x_j} \right) dt + \sum_{i=1}^{N} \sum_{k=1}^{M} \sigma_{ik} \frac{\partial f}{\partial x_i} \, dW_t^{(k)}
\end{cases}""",
    ),
    (
        "Stoch/Stat",
        "62. Black-Scholes-Merton PDE & Closed-Form Call / Vega / Gamma",
        r"""\begin{aligned}
\frac{\partial V}{\partial t} + \frac{1}{2} \sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + (r - q) S \frac{\partial V}{\partial S} - r V &= 0, \qquad C(S, t) = S e^{-q\tau} \Phi(d_1) - K e^{-r\tau} \Phi(d_2) \\
d_{1,2} &= \frac{\ln(S/K) + (r - q \pm \frac{1}{2}\sigma^2)\tau}{\sigma \sqrt{\tau}}, \qquad \Gamma = \frac{e^{-q\tau} \phi(d_1)}{S \sigma \sqrt{\tau}}
\end{aligned}""",
    ),
    (
        "Stoch/Stat",
        "63. Girsanov Theorem, Doléans-Dade Exponential & Novikov Condition",
        r"""\left. \frac{d\mathbb{Q}}{d\mathbb{P}} \right|_{\mathcal{F}_t} = \mathcal{E}\left( -\int_0^t \theta_s \cdot dW_s \right) = \exp\left( -\int_0^t \theta_s \cdot dW_s - \frac{1}{2} \int_0^t \|\theta_s\|^2 \, ds \right), \qquad \mathbb{E}_{\mathbb{P}} \left[ \exp\left( \frac{1}{2} \int_0^T \|\theta_s\|^2 ds \right) \right] < \infty""",
    ),
    (
        "Stoch/Stat",
        "64. Malliavin Calculus Clark-Ocone Representation & Integration by Parts",
        r"""F = \mathbb{E}[F] + \int_0^T \mathbb{E} \left[ D_t F \mid \mathcal{F}_t \right] dW_t, \qquad \mathbb{E}\left[ \langle DF, u \rangle_{L^2([0,T])} \right] = \mathbb{E}\left[ F \delta(u) \right]""",
    ),
    (
        "Stoch/Stat",
        "65. Levy-Khintchine Formula for Infinitely Divisible Distributions",
        r"""\mathbb{E}\left[ e^{i \langle \xi, X_t \rangle} \right] = \exp\left\{ t \left[ i \langle b, \xi \rangle - \frac{1}{2} \langle \xi, A \xi \rangle + \int_{\mathbb{R}^d \setminus \{0\}} \left( e^{i \langle \xi, y \rangle} - 1 - i \langle \xi, y \rangle \mathbf{1}_{|y| < 1} \right) \nu(dy) \right] \right\}""",
    ),
    (
        "Stoch/Stat",
        "66. Fisher Information Matrix & Multivariate Cramer-Rao Lower Bound",
        r"""\mathcal{I}_{ij}(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}} \left[ \frac{\partial \ln p(X; \boldsymbol{\theta})}{\partial \theta_i} \frac{\partial \ln p(X; \boldsymbol{\theta})}{\partial \theta_j} \right] = -\mathbb{E}_{\boldsymbol{\theta}} \left[ \frac{\partial^2 \ln p(X; \boldsymbol{\theta})}{\partial \theta_i \partial \theta_j} \right], \qquad \operatorname{Cov}_{\boldsymbol{\theta}}(\hat{\boldsymbol{\theta}}) \succeq \frac{\partial \psi}{\partial \boldsymbol{\theta}} \mathcal{I}(\boldsymbol{\theta})^{-1} \left(\frac{\partial \psi}{\partial \boldsymbol{\theta}}\right)^T""",
    ),
    (
        "Stoch/Stat",
        "67. Variational Inference ELBO & KL Divergence Decomposition",
        r"""\ln p_\theta(\mathbf{x}) = \underbrace{\mathbb{E}_{q_\phi(\mathbf{z}|\mathbf{x})} \left[ \ln p_\theta(\mathbf{x} | \mathbf{z}) \right] - D_{\text{KL}}\left( q_\phi(\mathbf{z} | \mathbf{x}) \,\|\, p(\mathbf{z}) \right)}_{\mathcal{L}_{\text{ELBO}}(\theta, \phi; \mathbf{x})} + \underbrace{D_{\text{KL}}\left( q_\phi(\mathbf{z} | \mathbf{x}) \,\|\, p_\theta(\mathbf{z} | \mathbf{x}) \right)}_{\geq 0}""",
    ),
    (
        "Stoch/Stat",
        "68. Burkholder-Davis-Gundy Martingale Inequality & Quadratic Variation",
        r"""c_p \, \mathbb{E}\left[ \langle M \rangle_T^{p/2} \right] \leq \mathbb{E}\left[ \left( \sup_{0 \leq t \leq T} |M_t| \right)^p \right] \leq C_p \, \mathbb{E}\left[ \langle M \rangle_T^{p/2} \right], \qquad \forall p \in (0, \infty)""",
    ),
    (
        "Stoch/Stat",
        "69. Large Deviations Principle: Varadhan Lemma & Cramer Rate Function",
        r"""\lim_{\varepsilon \to 0} \varepsilon \ln \mathbb{E}\left[ \exp\left( \frac{\phi(X_\varepsilon)}{\varepsilon} \right) \right] = \sup_{x \in \mathcal{X}} \left\{ \phi(x) - I(x) \right\}, \qquad I(x) = \sup_{\lambda \in \mathbb{R}^d} \left\{ \langle \lambda, x \rangle - \ln \mathbb{E}\left[ e^{\langle \lambda, X_1 \rangle} \right] \right\}""",
    ),
    (
        "Stoch/Stat",
        "70. Feynman-Kac Parabolic PDE Probabilistic Representation",
        r"""u(t, x) = \mathbb{E}^{t, x} \left[ \exp\left( -\int_t^T V(s, X_s) \, ds \right) g(X_T) + \int_t^T \exp\left( -\int_t^s V(r, X_r) \, dr \right) f(s, X_s) \, ds \right]""",
    ),
    # =========================================================================
    # 71-80: Machine Learning, Optimization & Information Theory
    # =========================================================================
    (
        "ML/Opt",
        "71. Transformer Multi-Head Self-Attention & RoPE Rotation Matrix",
        r"""\begin{aligned}
\operatorname{MultiHead}(Q, K, V) &= \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h) W^O, \qquad \text{head}_i = \operatorname{softmax}\left( \frac{(Q W_i^Q)(K W_i^K)^T}{\sqrt{d_k}} + M \right) V W_i^V \\
R_{\Theta, m}^d &= \begin{pmatrix} \cos m\theta_1 & -\sin m\theta_1 & \cdots & 0 & 0 \\ \sin m\theta_1 & \cos m\theta_1 & \cdots & 0 & 0 \\ \vdots & \vdots & \ddots & \vdots & \vdots \\ 0 & 0 & \cdots & \cos m\theta_{d/2} & -\sin m\theta_{d/2} \\ 0 & 0 & \cdots & \sin m\theta_{d/2} & \cos m\theta_{d/2} \end{pmatrix}
\end{aligned}""",
    ),
    (
        "ML/Opt",
        "72. Score-Based Diffusion Reverse SDE & Denoising Score Matching",
        r"""\begin{aligned}
d\mathbf{x} &= \left[ \mathbf{f}(\mathbf{x}, t) - g(t)^2 \nabla_{\mathbf{x}} \ln p_t(\mathbf{x}) \right] dt + g(t) \, d\bar{\mathbf{w}} \\
\mathcal{L}_{\text{DSM}}(\theta) &= \mathbb{E}_{t \sim \mathcal{U}(0,T)} \left\{ \lambda(t) \, \mathbb{E}_{\mathbf{x}_0} \mathbb{E}_{\mathbf{x}_t | \mathbf{x}_0} \left[ \left\| s_\theta(\mathbf{x}_t, t) - \nabla_{\mathbf{x}_t} \ln p_{0t}(\mathbf{x}_t | \mathbf{x}_0) \right\|_2^2 \right] \right\}
\end{aligned}""",
    ),
    (
        "ML/Opt",
        "73. KKT Optimality Conditions & Lagrangian Saddle-Point Duality",
        r"""\begin{cases}
\nabla f(x^*) + \sum_{i=1}^{m} \lambda_i^* \nabla g_i(x^*) + \sum_{j=1}^{p} \nu_j^* \nabla h_j(x^*) = 0 \\
g_i(x^*) \leq 0, \quad \lambda_i^* \geq 0, \quad \lambda_i^* g_i(x^*) = 0 \quad (\forall i = 1, \dots, m) \\
h_j(x^*) = 0 \quad (\forall j = 1, \dots, p), \qquad d^* = \max_{\lambda \succeq 0, \nu} \inf_{x \in \mathcal{D}} \mathcal{L}(x, \lambda, \nu) \leq p^*
\end{cases}""",
    ),
    (
        "ML/Opt",
        "74. ADMM Augmented Lagrangian & Bregman Mirror Descent Update",
        r"""\begin{aligned}
x^{k+1} &= \arg\min_x \left( f(x) + \frac{\rho}{2} \| A x + B z^k - c + u^k \|_2^2 \right), \qquad u^{k+1} = u^k + A x^{k+1} + B z^{k+1} - c \\
x_{t+1} &= \arg\min_{x \in \mathcal{X}} \left\{ \eta_t \langle g_t, x \rangle + D_\psi(x \,\|\, x_t) \right\}, \qquad D_\psi(x \,\|\, y) = \psi(x) - \psi(y) - \langle \nabla \psi(y), x - y \rangle
\end{aligned}""",
    ),
    (
        "ML/Opt",
        "75. PPO Clipped Surrogate Objective & GAE Advantage Estimator",
        r"""\begin{aligned}
L^{\text{CLIP}}(\theta) &= \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \, \operatorname{clip}\left( r_t(\theta), 1 - \varepsilon, 1 + \varepsilon \right) \hat{A}_t \right) \right], \qquad r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{\text{old}}}(a_t | s_t)} \\
\hat{A}_t^{\text{GAE}(\gamma, \lambda)} &= \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}^V, \qquad \delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)
\end{aligned}""",
    ),
    (
        "ML/Opt",
        "76. Neural Tangent Kernel (NTK) Infinite-Width Evolution ODE",
        r"""\Theta^{(L)}(x, x') = \lim_{n_1, \dots, n_{L-1} \to \infty} \nabla_\theta f(x; \theta) \cdot \nabla_\theta f(x'; \theta)^T, \qquad \frac{df_t(x)}{dt} = -\frac{1}{N} \sum_{i=1}^{N} \Theta^{(L)}(x, x_i) \left( f_t(x_i) - y_i \right)""",
    ),
    (
        "ML/Opt",
        "77. Entropic Optimal Transport, Wasserstein-2 & Sinkhorn Scaling",
        r"""W_{2,\varepsilon}^2(\mu, \nu) = \min_{\pi \in \Pi(\mu, \nu)} \left\{ \int_{\mathcal{X} \times \mathcal{Y}} \|x - y\|_2^2 \, d\pi(x, y) + \varepsilon \int_{\mathcal{X} \times \mathcal{Y}} \ln\left( \frac{d\pi}{d(\mu \otimes \nu)} \right) d\pi \right\}""",
    ),
    (
        "ML/Opt",
        "78. PAC-Bayes Generalization Bound & Empirical Rademacher Complexity",
        r"""\forall Q \ll P : \quad \mathbb{E}_{h \sim Q}[R(h)] \leq \mathbb{E}_{h \sim Q}[\hat{R}_S(h)] + \sqrt{\frac{D_{\text{KL}}(Q \,\|\, P) + \ln\left(\frac{2\sqrt{m}}{\delta}\right)}{2m}}, \qquad \hat{\mathfrak{R}}_S(\mathcal{H}) = \mathbb{E}_{\boldsymbol{\sigma}} \left[ \sup_{h \in \mathcal{H}} \frac{1}{m} \sum_{i=1}^{m} \sigma_i h(x_i) \right]""",
    ),
    (
        "ML/Opt",
        "79. InfoNCE Contrastive Loss & Mutual Information Lower Bound",
        r"""\mathcal{L}_{\text{InfoNCE}} = -\mathbb{E} \left[ \ln \frac{\exp\left( \operatorname{sim}(z_i, z_i^+) / \tau \right)}{\exp\left( \operatorname{sim}(z_i, z_i^+) / \tau \right) + \sum_{k=1}^{K} \exp\left( \operatorname{sim}(z_i, z_k^-) / \tau \right)} \right] \geq \ln(K+1) - I(X; Y)""",
    ),
    (
        "ML/Opt",
        "80. Matrix Completion Nuclear Norm SDP & Restricted Isometry",
        r"""\min_{X \in \mathbb{R}^{n_1 \times n_2}} \| X \|_* = \sum_{i=1}^{\min(n_1, n_2)} \sigma_i(X) \quad \text{s.t.} \quad \mathcal{P}_\Omega(X) = \mathcal{P}_\Omega(M) \iff \min_{W_1, W_2} \frac{1}{2} \left( \operatorname{Tr}(W_1) + \operatorname{Tr}(W_2) \right) \text{ s.t. } \begin{pmatrix} W_1 & X \\ X^T & W_2 \end{pmatrix} \succeq 0""",
    ),
    # =========================================================================
    # 81-90: Pure Math: Complex Analysis, Special Functions, Number Theory, Algebra
    # =========================================================================
    (
        "PureMath",
        "81. Meijer G-Function Mellin-Barnes Contour Integral",
        r"""G_{p,q}^{m,n} \left( z \;\middle|\; \begin{matrix} a_1, \dots, a_n; & a_{n+1}, \dots, a_p \\ b_1, \dots, b_m; & b_{m+1}, \dots, b_q \end{matrix} \right) = \frac{1}{2\pi i} \int_{\mathcal{L}} \frac{\displaystyle \prod_{j=1}^{m} \Gamma(b_j - s) \prod_{j=1}^{n} \Gamma(1 - a_j + s)}{\displaystyle \prod_{j=m+1}^{q} \Gamma(1 - b_j + s) \prod_{j=n+1}^{p} \Gamma(a_j - s)} z^s \, ds""",
    ),
    (
        "PureMath",
        "82. Generalized Hypergeometric & 5-Level Gauss Continued Fraction",
        r"""\frac{\displaystyle {}_2 F_1 \left( a, b+1; c+1; z \right)}{\displaystyle {}_2 F_1 \left( a, b; c; z \right)} = \cfrac{1}{1 - \cfrac{\frac{a(c-b)}{c(c+1)} z}{1 - \cfrac{\frac{(b+1)(c-a+1)}{(c+1)(c+2)} z}{1 - \cfrac{\frac{(a+1)(c-b+1)}{(c+2)(c+3)} z}{1 - \cfrac{\frac{(b+2)(c-a+2)}{(c+3)(c+4)} z}{1 - \ddots}}}}}, \qquad {}_p F_q \left( \begin{matrix} a_1, \dots, a_p \\ b_1, \dots, b_q \end{matrix} ; z \right) = \sum_{n=0}^{\infty} \frac{\prod_{i=1}^{p} (a_i)_n}{\prod_{j=1}^{q} (b_j)_n} \frac{z^n}{n!}""",
    ),
    (
        "PureMath",
        "83. Riemann Zeta Functional Equation, Hadamard Product & Explicit Formula",
        r"""\begin{aligned}
\xi(s) &= \frac{1}{2} s(s-1) \pi^{-s/2} \Gamma\left(\frac{s}{2}\right) \zeta(s) = \xi(1-s) = \xi(0) \prod_{\rho} \left( 1 - \frac{s}{\rho} \right) \\
\psi_0(x) &= x - \sum_{\rho} \frac{x^\rho}{\rho} - \ln(2\pi) - \frac{1}{2} \ln\left( 1 - x^{-2} \right)
\end{aligned}""",
    ),
    (
        "PureMath",
        "84. Jacobi Theta Modular Transform & Ramanujan 1/pi Series",
        r"""\begin{aligned}
\vartheta_3(0; \tau) &= \sum_{n=-\infty}^{\infty} e^{i \pi n^2 \tau} = \frac{1}{\sqrt{-i\tau}} \vartheta_3\left(0; -\frac{1}{\tau}\right) = \prod_{m=1}^{\infty} (1 - q^{2m})(1 + q^{2m-1})^2 \\
\frac{1}{\pi} &= \frac{2\sqrt{2}}{9801} \sum_{k=0}^{\infty} \frac{(4k)! (1103 + 26390 k)}{(k!)^4 \, 396^{4k}}
\end{aligned}""",
    ),
    (
        "PureMath",
        "85. Weierstrass Elliptic p-Function & Modular Discriminant",
        r"""\wp(z; \Lambda) = \frac{1}{z^2} + \sum_{\omega \in \Lambda \setminus \{0\}} \left( \frac{1}{(z - \omega)^2} - \frac{1}{\omega^2} \right), \qquad (\wp'(z))^2 = 4 \wp(z)^3 - g_2 \wp(z) - g_3, \qquad \Delta = g_2^3 - 27 g_3^2 \neq 0""",
    ),
    (
        "PureMath",
        "86. Mittag-Leffler Partial Fraction & Weierstrass Factorization",
        r"""f(z) = f(0) + \sum_{n=1}^{\infty} \left[ P_n\left(\frac{1}{z - a_n}\right) - Q_n(z) \right], \qquad \frac{\sin(\pi z)}{\pi z} = \prod_{n=1}^{\infty} \left( 1 - \frac{z^2}{n^2} \right), \qquad \pi \cot(\pi z) = \frac{1}{z} + \sum_{n=1}^{\infty} \frac{2z}{z^2 - n^2}""",
    ),
    (
        "PureMath",
        "87. Spectral Theorem for Compact Self-Adjoint Operators (Hilbert Space)",
        r"""T x = \sum_{n=1}^{\infty} \lambda_n \langle x, e_n \rangle e_n, \qquad (T - \lambda I)^{-1} y = -\frac{1}{\lambda} y + \sum_{n=1}^{\infty} \frac{\lambda_n}{\lambda(\lambda_n - \lambda)} \langle y, e_n \rangle e_n, \qquad \forall \lambda \notin \sigma(T)""",
    ),
    (
        "PureMath",
        "88. Homological Algebra: Long Exact Sequence & Snake Lemma",
        r"""0 \longrightarrow \ker(a) \longrightarrow \ker(b) \longrightarrow \ker(c) \xrightarrow{\;\delta\;} \operatorname{coker}(a) \longrightarrow \operatorname{coker}(b) \longrightarrow \operatorname{coker}(c) \longrightarrow 0""",
    ),
    (
        "PureMath",
        "89. Cyclotomic Polynomial Factorization & Mobius Inversion",
        r"""\Phi_n(x) = \prod_{\substack{1 \leq k \leq n \\ \gcd(k, n) = 1}} \left( x - e^{2\pi i k / n} \right) = \prod_{d \mid n} (x^d - 1)^{\mu(n/d)}, \qquad x^n - 1 = \prod_{d \mid n} \Phi_d(x)""",
    ),
    (
        "PureMath",
        "90. Cauchy-Binet Formula & Vandermonde Determinant Identity",
        r"""\det(A B) = \sum_{S \in \binom{[n]}{m}} \det(A_{[m], S}) \det(B_{S, [m]}), \qquad \det \begin{pmatrix} 1 & x_1 & x_1^2 & \cdots & x_1^{n-1} \\ 1 & x_2 & x_2^2 & \cdots & x_2^{n-1} \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ 1 & x_n & x_n^2 & \cdots & x_n^{n-1} \end{pmatrix} = \prod_{1 \leq i < j \leq n} (x_j - x_i)""",
    ),
    # =========================================================================
    # 91-100: Notation & Structural Edge-Case Torture Suite
    # =========================================================================
    (
        "Torture",
        "91. 4-Level Nested Radicals Mixed with Fractions & Powers",
        r"""\mathcal{R}_4(x) = \sqrt{a_0 + \sqrt{a_1 + \frac{b_1}{\sqrt{a_2 + \frac{b_2}{\sqrt{a_3 + x^2}}}}}} = \frac{\sqrt{1 + \sqrt{2 + \sqrt{3 + \sqrt{4 + x}}}}}{1 + \sqrt{\frac{1 - x^2}{1 + x^2}}}""",
    ),
    (
        "Torture",
        "92. Mixed Nested Binomials, Double Sums & Substack Limits",
        r"""\sum_{\substack{0 \leq i \leq n \\ 0 \leq j \leq m \\ i+j \equiv 0 \pmod 2}} (-1)^{i+j} \binom{n}{i} \binom{m}{j} \frac{\Gamma\left(\frac{i+j+1}{2}\right)}{\Gamma(i+1)\Gamma(j+1)} = \frac{1}{2^{n+m}} \binom{n+m}{n} \prod_{k=1}^{n} \frac{2k-1}{2k}""",
    ),
    (
        "Torture",
        "93. Simultaneous Overbrace & Underbrace with Fractions & Accents",
        r"""\overbrace{\left( \vec{E} \times \vec{H} \right)}^{\text{Poynting Flux } \mathbf{S}} + \underbrace{\frac{\partial}{\partial t} \left( \frac{1}{2} \varepsilon |\vec{E}|^2 + \frac{1}{2} \mu |\vec{H}|^2 \right)}_{\text{EM Energy Density } u_{\text{EM}}} + \underbrace{\vec{J} \cdot \vec{E}}_{\text{Joule Loss}} = 0""",
    ),
    (
        "Torture",
        "94. Full Accent & Diacritic Zoo (vec, hat, bar, tilde, dot, ddot, overline, slash)",
        r"""\hat{A} + \vec{v} + \bar{\psi} + \tilde{\Phi} + \dot{q} + \ddot{q} + \overline{z_1 + z_2} + \not{\partial}\psi + \not{D}\chi + \hat{\mathbf{n}} \cdot \nabla \tilde{u}^* + \alpha' + f''(x) + g'''(t)""",
    ),
    (
        "Torture",
        "95. Pre-Sub/Superscripts & Complex Mixed Tensor Index Gymnastics",
        r"""{}_p^q T^{\mu_1 \cdots \mu_r}{}_{\nu_1 \cdots \nu_s} = \sum_{\alpha,\beta} \left( \frac{\partial x'^{\mu_1}}{\partial x^{\alpha_1}} \right) \left( \frac{\partial x^{\beta_1}}{\partial x'^{\nu_1}} \right) {}_p^q \tilde{T}^{\alpha_1 \cdots \alpha_r}{}_{\beta_1 \cdots \beta_s}, \qquad {}^{235}_{92}\text{U} + {}^1_0 n \to {}^{141}_{56}\text{Ba} + {}^{92}_{36}\text{Kr} + 3 \, {}^1_0 n""",
    ),
    (
        "Torture",
        "96. Set Theory, Formal Logic & Quantifier Complete Symbol Stress",
        r"""\left( \forall \varepsilon > 0, \; \exists \delta > 0 : 0 < |x - x_0| < \delta \implies |f(x) - L| < \varepsilon \right) \iff \lim_{x \to x_0} f(x) = L, \qquad A \subseteq B \setminus C, \quad A \cap \emptyset = \emptyset, \quad x \in U \cup V, \quad y \notin W""",
    ),
    (
        "Torture",
        "97. Order Relations, Equivalence, Algebraic & Geometric Operators",
        r"""x \ll y \leq z < w \approx \tilde{w} \equiv u \pmod{p}, \quad A \cong B \simeq C, \quad u \perp v \parallel w, \quad X \oplus Y \otimes Z, \quad f \circ g \star h, \quad \alpha \propto \beta \neq \gamma \geq \delta \gg 0""",
    ),
    (
        "Torture",
        "98. Aligned System Containing Embedded Piecewise Cases",
        r"""\begin{aligned}
u(x, t) &= \int_{-\infty}^{\infty} G(x - \xi, t) \, \phi(\xi) \, d\xi, \qquad G(x, t) = \begin{cases} \displaystyle \frac{1}{\sqrt{4\pi D t}} \exp\left( -\frac{x^2}{4Dt} \right) & t > 0 \\ 0 & t \leq 0 \end{cases} \\
\lim_{t \to 0^+} u(x, t) &= \frac{1}{2} \left( \phi(x^+) + \phi(x^-) \right) \qquad \forall x \in \mathbb{R}
\end{aligned}""",
    ),
    (
        "Torture",
        "99. 4x4 Block Companion / Jordan Matrix with Dots & Determinants",
        r"""\det(\lambda I - J) = \begin{vmatrix} \lambda - \lambda_1 & -1 & 0 & \cdots & 0 \\ 0 & \lambda - \lambda_1 & -1 & \cdots & 0 \\ \vdots & \vdots & \ddots & \ddots & \vdots \\ 0 & 0 & \cdots & \lambda - \lambda_1 & -1 \\ 0 & 0 & \cdots & 0 & \lambda - \lambda_1 \end{vmatrix} = (\lambda - \lambda_1)^n""",
    ),
    (
        "Torture",
        "100. Full 5-Step Aligned Derivation Chain (therefore / because / boxed)",
        r"""\begin{aligned}
\because \quad \mathcal{L}\{y'' + 4y' + 13y\} &= \left( s^2 Y(s) - s y(0) - y'(0) \right) + 4 \left( s Y(s) - y(0) \right) + 13 Y(s) = \frac{10}{s^2 + 1} \\
\implies \quad (s^2 + 4s + 13) Y(s) &= \frac{10}{s^2 + 1} + (s + 4) \cdot 0 + 1 = \frac{s^2 + 11}{s^2 + 1} \\
\implies \quad Y(s) &= \frac{A s + B}{s^2 + 1} + \frac{C(s+2) + D \cdot 3}{(s+2)^2 + 3^2} = \frac{5/8 - (1/4)s}{s^2 + 1} + \frac{(1/4)(s+2) + (7/24)\cdot 3}{(s+2)^2 + 9} \\
\therefore \quad y(t) &= \frac{5}{8}\sin(t) - \frac{1}{4}\cos(t) + e^{-2t} \left( \frac{1}{4}\cos(3t) + \frac{7}{24}\sin(3t) \right), \qquad t \geq 0
\end{aligned}""",
    ),
]

assert len(BOSS_100) == 100, f"Expected 100 boss equations, got {len(BOSS_100)}"
