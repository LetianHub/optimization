import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt


# =========================
# Non-quadratic objective
# =========================
def objective(x):
    return (
        np.exp(2 * x[0])
        + np.exp(x[1])
        + 0.1 * (x[0] - 1) ** 4
        + 0.1 * (x[1] - 2) ** 4
    )


def grad_f(x):
    return np.array([
        2 * np.exp(2 * x[0]) + 0.4 * (x[0] - 1) ** 3,
        np.exp(x[1]) + 0.4 * (x[1] - 2) ** 3
    ])


def hess_f(x):
    return np.array([
        [4 * np.exp(2 * x[0]) + 1.2 * (x[0] - 1) ** 2, 0],
        [0, np.exp(x[1]) + 1.2 * (x[1] - 2) ** 2]
    ])


# =========================
# Constraints: Ax <= b
# =========================
A = np.array([
    [-1.0, -1.0],   # x1 + x2 >= 1
    [-1.0, 0.0],    # x1 >= 0
    [0.0, -1.0],    # x2 >= 0
    [100.0, 1.0],   # 100x1 + x2 <= 10
])
b = np.array([-1.0, 0.0, 0.0, 10.0])


def slack(x):
    return b - A @ x


# =========================
# Barrier functions
# =========================
def barrier_objective(x, t):
    s = slack(x)
    if np.any(s <= 0):
        return np.inf
    return t * objective(x) - np.sum(np.log(s))


def barrier_grad(x, t):
    s = slack(x)
    g = t * grad_f(x)
    for i in range(len(s)):
        g += (1.0 / s[i]) * A[i]
    return g


def barrier_hessian(x, t):
    s = slack(x)
    H = t * hess_f(x)
    for i in range(len(s)):
        ai = A[i].reshape(-1, 1)
        H += (1.0 / s[i] ** 2) * (ai @ ai.T)
    return H


# =========================
# Spectrum helper
# =========================
def spectrum_info(H):
    eigvals = np.linalg.eigvalsh(H)
    return np.min(eigvals), np.max(eigvals)


# =========================
# Newton step
# =========================
def damped_newton_step(x, t):
    g = barrier_grad(x, t)
    H = barrier_hessian(x, t)

    dx = -np.linalg.solve(H, g)
    decrement = -g @ dx

    alpha = 1.0
    phi_x = barrier_objective(x, t)

    while True:
        x_new = x + alpha * dx
        phi_new = barrier_objective(x_new, t)

        if np.isfinite(phi_new) and phi_new <= phi_x + 1e-4 * alpha * (g @ dx):
            break

        alpha *= 0.5
        if alpha < 1e-14:
            raise RuntimeError("Backtracking failed (severe pathology).")

    lam_min, lam_max = spectrum_info(H)

    return dx, alpha, np.linalg.cond(H), decrement, lam_min, lam_max


# =========================
# Strategy 1: Large t immediately
# =========================
def solve_large_t(x0, t, max_iter=40):
    x = x0.copy()
    hist = []

    for k in range(max_iter):
        dx, alpha, condH, dec, lam_min, lam_max = damped_newton_step(x, t)

        hist.append((condH, alpha, lam_min, lam_max))
        x += alpha * dx

        if dec / 2 < 1e-10:
            break

    return x, hist


# =========================
# Strategy 2: Short-step (central path following)
# =========================
def solve_short_step(x0):
    x = x0.copy()
    hist = []
    t = 1.0

    while t <= 1e5:
        dx, alpha, condH, dec, lam_min, lam_max = damped_newton_step(x, t)

        hist.append((condH, alpha, lam_min, lam_max))
        x += alpha * dx

        t *= 10

    return x, hist


# =========================
# Strategy 3: Long-step (aggressive)
# =========================
def solve_long_step(x0):
    x = x0.copy()
    hist = []
    t = 1.0

    while t <= 1e5:
        for _ in range(5):  # multiple Newton steps per t
            dx, alpha, condH, dec, lam_min, lam_max = damped_newton_step(x, t)

            hist.append((condH, alpha, lam_min, lam_max))
            x += alpha * dx

        t *= 10

    return x, hist


# =========================
# Utility
# =========================
def unpack(hist):
    cond, alpha, lam_min, lam_max = zip(*hist)
    return cond, alpha, lam_min, lam_max


# =========================
# Main experiment
# =========================
def main():
    x0 = np.array([0.05, 1.1])  # strictly feasible

    # Run all strategies
    xL, histL = solve_large_t(x0, t=1e5)
    xS, histS = solve_short_step(x0)
    xLong, histLong = solve_long_step(x0)

    condL, alphaL, lam_minL, lam_maxL = unpack(histL)
    condS, alphaS, lam_minS, lam_maxS = unpack(histS)
    condLong, alphaLong, lam_minLong, lam_maxLong = unpack(histLong)

    # =========================
    # Plots
    # =========================

    # Condition number
    plt.figure()
    plt.plot(condL, label="Large t")
    plt.plot(condS, label="Short-step")
    plt.plot(condLong, label="Long-step")
    plt.yscale("log")
    plt.title("Condition Number")
    plt.legend()
    plt.savefig("cond_compare.png")
    plt.close()

    # Step size
    plt.figure()
    plt.plot(alphaL, label="Large t")
    plt.plot(alphaS, label="Short-step")
    plt.plot(alphaLong, label="Long-step")
    plt.yscale("log")
    plt.title("Step Size")
    plt.legend()
    plt.savefig("step_compare.png")
    plt.close()

    # Min eigenvalue
    plt.figure()
    plt.plot(lam_minL, label="Large t")
    plt.plot(lam_minS, label="Short-step")
    plt.plot(lam_minLong, label="Long-step")
    plt.yscale("log")
    plt.title("Minimum Eigenvalue")
    plt.legend()
    plt.savefig("eig_min.png")
    plt.close()

    # Max eigenvalue
    plt.figure()
    plt.plot(lam_maxL, label="Large t")
    plt.plot(lam_maxS, label="Short-step")
    plt.plot(lam_maxLong, label="Long-step")
    plt.yscale("log")
    plt.title("Maximum Eigenvalue")
    plt.legend()
    plt.savefig("eig_max.png")
    plt.close()

    print("\n=== Final Results ===")
    print("Large t solution:", xL)
    print("Short-step solution:", xS)
    print("Long-step solution:", xLong)

    print("\nSaved plots:")
    print("  cond_compare.png")
    print("  step_compare.png")
    print("  eig_min.png")
    print("  eig_max.png")


if __name__ == "__main__":
    main()