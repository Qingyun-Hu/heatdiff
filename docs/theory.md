# Theory: equations, discretisation and assumptions

This page says what `heatdiff` solves, how, and when the answer can be
trusted. Each claim here is checked by a test, named in brackets.

## 1. The model

We solve the 1D heat (diffusion) equation for a quantity $u(x, t)$:

$$
\frac{\partial u}{\partial t} = D \frac{\partial^2 u}{\partial x^2},
\qquad 0 < x < L, \quad t > 0,
$$

with fixed (Dirichlet) boundary values and an initial profile:

$$
u(0, t) = u_\text{left}, \qquad u(L, t) = u_\text{right}, \qquad u(x, 0) = u_0(x).
$$

In a plasma context, $u$ can stand for temperature across a slab, from a hot
core side ($x = 0$) to a cold edge ($x = L$), and $D$ for a heat
diffusivity $\chi$.

### Assumptions (what the model leaves out)

| Assumption | Consequence |
| --- | --- |
| Slab geometry (Cartesian $x$) | No cylindrical/toroidal $\frac{1}{r}\partial_r(r\,\partial_r u)$ terms. |
| Constant, uniform $D$ | No temperature- or position-dependent transport. |
| No sources or sinks | No heating, radiation or particle losses. |
| Fixed boundary values | No flux or mixed boundary conditions. |

Each would be a natural extension; the test suite is the safety net for
adding one.

## 2. Exact solutions used for verification

**Decaying sine mode.** With $u_\text{left} = u_\text{right} = 0$ and
$u_0 = \sin(k\pi x/L)$, separation of variables gives

$$
u(x, t) = \sin\left(\frac{k\pi x}{L}\right)\exp\left(-D\left(\frac{k\pi}{L}\right)^2 t\right).
$$

Higher modes decay faster, as $k^2$ (`test_matches_sine_mode`, $k = 1, 3$).

**Steady state.** Setting $\partial_t u = 0$ leaves $u'' = 0$, a straight
line between the boundary values (`test_relaxes_to_linear_steady_state`):

$$
u_\infty(x) = u_\text{left} + (u_\text{right} - u_\text{left})\,\frac{x}{L}.
$$

## 3. Discretisation

**Space.** Uniform grid $x_i = i\,\Delta x$, $i = 0, \dots, N-1$,
$\Delta x = L/(N-1)$. The second derivative uses the central difference

$$
\frac{\partial^2 u}{\partial x^2}\bigg|_i \approx \frac{u_{i-1} - 2u_i + u_{i+1}}{\Delta x^2},
$$

which has error $O(\Delta x^2)$ and is exact for quadratics
(`test_laplacian_of_quadratic_is_exact`).

**Time.** The $\theta$-method blends the operator at the old and new time
levels. With mesh ratio $r = D\,\Delta t/\Delta x^2$ and $A$ the second
difference matrix,

$$
(I - \theta r A)\,u^{n+1} = (I + (1-\theta) r A)\,u^{n}.
$$

| $\theta$ | Scheme | Time accuracy | Stability |
| --- | --- | --- | --- |
| 0 | explicit Euler | $O(\Delta t)$ | only if $r \le 1/2$ |
| 1/2 | Crank-Nicolson | $O(\Delta t^2)$ | unconditional |
| 1 | implicit Euler | $O(\Delta t)$ | unconditional, no new extrema |

The left-hand matrix is tridiagonal and constant in time, so it is factorised
once (LAPACK `gttrf`) and each step costs one $O(N)$ back-substitution
(`gttrs`).

**Stability.** A von Neumann analysis gives the amplification factor of
Fourier mode $\xi$:

$$
g = \frac{1 - 4(1-\theta)\,r\sin^2(\xi/2)}{1 + 4\theta\,r\sin^2(\xi/2)}.
$$

$|g| \le 1$ for every mode iff $\theta \ge 1/2$, or $r \le 1/(2(1-2\theta))$.
The solver refuses an unstable step instead of returning garbage
(`test_explicit_step_too_large_is_rejected`).

**A known Crank-Nicolson caveat.** For large $r$, $g \to -1$ for the
shortest wavelengths: grid-scale noise flips sign every step instead of
decaying. CN is stable but not *damping*, so use implicit Euler for stiff
problems with rough initial data (see `test_strong_diffusion_reaches_steady_state`).

## 4. Measured accuracy

The tests measure the observed order $p$ from errors $e$ at successive
halvings of the step, $p = \log_2(e_h / e_{h/2})$:

| Test | Expected $p$ | Measured $p$ |
| --- | --- | --- |
| Crank-Nicolson, $\Delta x$ and $\Delta t$ halved together | 2 | 2.00, 2.00, 2.00 |
| Implicit Euler, $\Delta t$ halved, fine grid | 1 | ~0.99 |

Matching the theoretical order is strong evidence that the discretisation is
implemented correctly, not just "close enough on a plot".
