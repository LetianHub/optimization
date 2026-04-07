import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt


# =========================
# Stronger non-quadratic objective
# =========================
def objective(x):
    return (
        np.exp(3 * x[0])   # stronger curvature
        + np.exp(2 * x[1])
        + 0.2 * (x[0] - 1) ** 4
        + 0.2 * (x[1] - 2) ** 4
    )


def grad_f(x):
    return np.array([
        3 * np.exp(3 * x[0]) + 0.8 * (x[0] - 1) ** 3,
        2 * np.exp(2 * x[1]) + 0.8 * (x[1] - 2) ** 3
    ])


def hess_f(x):
    return np.array([
        [9 * np.exp(3 * x[0]) + 2.4 * (x[0] - 1) ** 2, 0],
        [0, 4 * np.exp(2 * x[1]) + 2.4 * (x[1] - 2) ** 2]
    ])


# =========================
# Constraints
# =========================
A = np.array([
    [-1.0, -1.0],
    [-1.0, 0.0],
    [0.0, -1.0],
    [100.0, 1.0],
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
    return t * grad_f(x) + A.T @ (1.0 / s)


def barrier_hessian(x, t):
    s = slack(x)
    D = np.diag(1.0 / s**2)
    return t * hess_f(x) + A.T @ D @ A


# =========================
# Diagnostics
# =========================
def spectrum_info(H):
    eigvals = np.linalg.eigvalsh(H)
    return np.min(eigvals), np.max(eigvals)


def centrality_measure(s):
    return np.max(1.0 / s)


# =========================
# Newton step
# =========================
def damped_newton_step(x, t):
    s = slack(x)
    g = barrier_grad(x, t)
    H = barrier_hessian(x, t)

    dx = -np.linalg.solve(H, g)
    decrement = -g @ dx

    alpha = 1.0
    phi_x = barrier_objective(x, t)

    while True:
        x_new = x + alpha * dx
        if np.all(slack(x_new) > 0):
            phi_new = barrier_objective(x_new, t)
            if phi_new <= phi_x + 1e-4 * alpha * (g @ dx):
                break

        alpha *= 0.5
        if alpha < 1e-14:
            raise RuntimeError("Backtracking failed")

    lam_min, lam_max = spectrum_info(H)

    return dx, alpha, np.linalg.cond(H), lam_min, lam_max, centrality_measure(s), np.min(s)


# =========================
# Solvers
# =========================
def solve_large_t(x0, t):
    x = x0.copy()
    hist = []

    for _ in range(40):
        dx, alpha, condH, lam_min, lam_max, cent, smin = damped_newton_step(x, t)

        hist.append((condH, alpha, lam_min, lam_max, cent, smin))
        x += alpha * dx

    return x, hist


def solve_short_step(x0):
    x = x0.copy()
    hist = []
    t = 1.0

    while t <= 1e6:
        dx, alpha, condH, lam_min, lam_max, cent, smin = damped_newton_step(x, t)

        hist.append((condH, alpha, lam_min, lam_max, cent, smin))
        x += alpha * dx

        t *= 10

    return x, hist


def solve_long_step(x0):
    x = x0.copy()
    hist = []
    t = 1.0

    while t <= 1e6:
        for _ in range(10):  # more aggressive
            dx, alpha, condH, lam_min, lam_max, cent, smin = damped_newton_step(x, t)

            hist.append((condH, alpha, lam_min, lam_max, cent, smin))
            x += alpha * dx

        t *= 10

    return x, hist


# =========================
# Utility
# =========================
def unpack(hist):
    cond, alpha, lam_min, lam_max, cent, smin = zip(*hist)
    return cond, alpha, lam_min, lam_max, cent, smin


# =========================
# Main
# =========================
def main():
    x0 = np.array([0.05, 1.1])

    xL, histL = solve_large_t(x0, t=1e6)
    xS, histS = solve_short_step(x0)
    xLong, histLong = solve_long_step(x0)

    condL, alphaL, _, _, centL, sminL = unpack(histL)
    condS, alphaS, _, _, centS, sminS = unpack(histS)
    condLong, alphaLong, _, _, centLong, sminLong = unpack(histLong)

    # Condition number
    plt.figure()
    plt.plot(condL, label="Large t")
    plt.plot(condS, label="Short-step")
    plt.plot(condLong, label="Long-step")
    plt.yscale("log")
    plt.legend()
    plt.title("Condition Number")
    plt.savefig("cond.png")
    plt.close()

    # Step size
    plt.figure()
    plt.plot(alphaL, label="Large t")
    plt.plot(alphaS, label="Short-step")
    plt.plot(alphaLong, label="Long-step")
    plt.yscale("log")
    plt.legend()
    plt.title("Step Size")
    plt.savefig("step.png")
    plt.close()

    # Centrality
    plt.figure()
    plt.plot(centL, label="Large t")
    plt.plot(centS, label="Short-step")
    plt.plot(centLong, label="Long-step")
    plt.yscale("log")
    plt.legend()
    plt.title("Centrality (max 1/s)")
    plt.savefig("centrality.png")
    plt.close()

    # Min slack
    plt.figure()
    plt.plot(sminL, label="Large t")
    plt.plot(sminS, label="Short-step")
    plt.plot(sminLong, label="Long-step")
    plt.yscale("log")
    plt.legend()
    plt.title("Minimum Slack")
    plt.savefig("slack.png")
    plt.close()


if __name__ == "__main__":
    main()