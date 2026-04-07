import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt


# Strongly skewed feasible region: the last constraint creates a narrow face,
# so jumping to a very large barrier weight pushes Newton steps toward a
# poorly centered point close to the boundary.
Q = np.eye(2)
c = np.array([-1.0, -2.0])

# Constraints in Ax <= b form.
A = np.array([
    [-1.0, -1.0],   # x1 + x2 >= 1
    [-1.0, 0.0],    # x1 >= 0
    [0.0, -1.0],    # x2 >= 0
    [100.0, 1.0],   # 100 x1 + x2 <= 10
])
b = np.array([-1.0, 0.0, 0.0, 10.0])


def objective(x):
    return 0.5 * x @ Q @ x + c @ x


# For this fixed 2D example, the optimizer lies on 100 x1 + x2 = 10.
# Minimizing the quadratic on that edge gives x1 = 801 / 10001.
X_STAR = np.array([801.0 / 10001.0, 19910.0 / 10001.0])
F_STAR = objective(X_STAR)


def slack(x):
    return b - A @ x


def barrier_objective(x, t):
    s = slack(x)
    if np.any(s <= 0):
        return np.inf
    return t * objective(x) - np.sum(np.log(s))


def barrier_grad(x, t):
    s = slack(x)
    g = t * (Q @ x + c)
    for i in range(len(s)):
        g += (1.0 / s[i]) * A[i]
    return g


def barrier_hessian(x, t):
    s = slack(x)
    H = t * Q.copy()
    for i in range(len(s)):
        ai = A[i].reshape(-1, 1)
        H += (1.0 / s[i] ** 2) * (ai @ ai.T)
    return H


def damped_newton_step(x, t):
    s = slack(x)
    if np.any(s <= 0):
        raise ValueError(f"Infeasible iterate encountered: slack = {s}")

    g = barrier_grad(x, t)
    H = barrier_hessian(x, t)
    dx = -np.linalg.solve(H, g)
    newton_decrement_sq = -g @ dx

    alpha = 1.0
    phi_x = barrier_objective(x, t)
    directional_derivative = g @ dx

    # Backtracking enforces both feasibility and barrier descent.
    while True:
        x_new = x + alpha * dx
        phi_new = barrier_objective(x_new, t)
        if np.isfinite(phi_new) and phi_new <= phi_x + 1e-4 * alpha * directional_derivative:
            break
        alpha *= 0.5
        if alpha < 1e-14:
            raise RuntimeError("Backtracking failed to find a feasible descent step.")

    return dx, alpha, np.linalg.cond(H), newton_decrement_sq


def center_at_t(x, t, tol=1e-10, max_iter=40):
    history = []

    for iteration in range(max_iter):
        grad = barrier_grad(x, t)
        residual_norm = np.linalg.norm(grad)
        dx, alpha, cond_h, decrement_sq = damped_newton_step(x, t)
        history.append({
            "t": t,
            "iter": iteration,
            "condH": cond_h,
            "alpha": alpha,
            "decrement_sq": decrement_sq,
            "residual_norm": residual_norm,
            "objective": objective(x),
            "objective_gap": objective(x) - F_STAR,
            "barrier_objective": barrier_objective(x, t),
            "min_slack": np.min(slack(x)),
            "x": x.copy(),
        })
        x = x + alpha * dx
        if decrement_sq / 2.0 < tol:
            break

    return x, history


def run_short_step_path_following(x0, t0=1.0, mu=10.0, target_t=1e5, steps_per_t=1):
    x = x0.copy()
    t = t0
    history = []

    while t <= target_t:
        for iteration in range(steps_per_t):
            grad = barrier_grad(x, t)
            residual_norm = np.linalg.norm(grad)
            dx, alpha, cond_h, decrement_sq = damped_newton_step(x, t)
            history.append({
                "t": t,
                "iter": iteration,
                "condH": cond_h,
                "alpha": alpha,
                "decrement_sq": decrement_sq,
                "residual_norm": residual_norm,
                "objective": objective(x),
                "objective_gap": objective(x) - F_STAR,
                "barrier_objective": barrier_objective(x, t),
                "min_slack": np.min(slack(x)),
                "x": x.copy(),
            })
            x = x + alpha * dx
        t *= mu

    t = 1e5
    for i in range(5):
        grad = barrier_grad(x, t)
        residual_norm = np.linalg.norm(grad)
        dx, alpha, cond_h, decrement_sq = damped_newton_step(x, t)
        history.append({
            "t": t,
            "iter": iteration,
            "condH": cond_h,
            "alpha": alpha,
            "decrement_sq": decrement_sq,
            "residual_norm": residual_norm,
            "objective": objective(x),
            "objective_gap": objective(x) - F_STAR,
            "barrier_objective": barrier_objective(x, t),
            "min_slack": np.min(slack(x)),
            "x": x.copy(),
        })
        x = x + alpha * dx

    return x, history


def extract(history, key):
    return [entry[key] for entry in history]


def first_step_below(entries, key, threshold):
    for index, entry in enumerate(entries, start=1):
        if entry[key] <= threshold:
            return index
    return None


def summarize(name, x_final, history):
    t_max = max(extract(history, "t"))
    high_t_history = [entry for entry in history if entry["t"] == t_max]
    step_to_small_residual = first_step_below(high_t_history, "residual_norm", 1e-2)

    print(f"\n{name}")
    print(f"  final x             = {x_final}")
    print(f"  final objective     = {objective(x_final):.8f}")
    print(f"  objective gap       = {objective(x_final) - F_STAR:.3e}")
    print(f"  final slack         = {slack(x_final)}")
    print(f"  total Newton steps  = {len(history)}")
    print(f"  steps at t = {t_max:.0e}   = {len(high_t_history)}")
    print(f"  steps to residual <= 1e-2 at final t = {step_to_small_residual}")
    print(f"  min step size       = {min(extract(history, 'alpha')):.3e}")
    print(f"  max cond(H)         = {max(extract(history, 'condH')):.3e}")
    print(f"  final residual norm = {extract(history, 'residual_norm')[-1]:.3e}")
    print(f"  smallest slack seen = {min(extract(history, 'min_slack')):.3e}")


def make_diagnostic_plots(hist_large, hist_short_step):
    steps_large = np.arange(1, len(hist_large) + 1)
    steps_short = np.arange(1, len(hist_short_step) + 1)

    plt.figure(figsize=(8, 4.8))
    plt.plot(steps_large, extract(hist_large, "condH"), marker="o", label="Large t immediately")
    plt.plot(steps_short, extract(hist_short_step, "condH"), marker="o", label="Short-step gradual centering")
    plt.yscale("log")
    plt.xlabel("Newton step")
    plt.ylabel("cond(H)")
    plt.title("Hessian Conditioning During Barrier Method")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("ipm_condition_number.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4.8))
    plt.plot(steps_large, extract(hist_large, "alpha"), marker="o", label="Large t immediately")
    plt.plot(steps_short, extract(hist_short_step, "alpha"), marker="o", label="Short-step gradual centering")
    plt.yscale("log")
    plt.xlabel("Newton step")
    plt.ylabel("Step size")
    plt.title("Backtracking Step Sizes")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("ipm_step_sizes.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4.8))
    plt.plot(steps_large, extract(hist_large, "residual_norm"), marker="o", label="Large t immediately")
    plt.plot(steps_short, extract(hist_short_step, "residual_norm"), marker="o", label="Short-step gradual centering")
    plt.yscale("log")
    plt.xlabel("Newton step")
    plt.ylabel(r"$\|\nabla \phi_t(x)\|_2$")
    plt.title("Barrier Gradient Residual per Newton Solve")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("ipm_barrier_gradient_residual.png", dpi=160)
    plt.close()


def make_objective_gap_plot(hist_large_t, hist_short_step):
    steps_large = np.arange(1, len(hist_large_t) + 1)
    steps_short = np.arange(1, len(hist_short_step) + 1)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(
        steps_large,
        extract(hist_large_t, "objective_gap"),
        marker="o",
        label="Large t immediately",
    )
    ax.plot(
        steps_short,
        extract(hist_short_step, "objective_gap"),
        marker="o",
        label="Short-step gradual centering",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Newton step")
    ax.set_ylabel(r"$f(x) - f^\star$")
    ax.set_title("Objective Gap per Newton Solve")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best")

    top_ax = ax.twiny()
    top_ax.set_xlim(ax.get_xlim())
    top_ax.set_xticks(steps_short)
    top_ax.set_xticklabels([f"{t:.0e}" for t in extract(hist_short_step, "t")], rotation=0)
    top_ax.set_xlabel("Barrier parameter t for short-step gradual centering")
    top_ax.tick_params(axis="x", labelsize=8)

    fig.tight_layout()
    fig.savefig("ipm_objective_gap.png", dpi=160)
    plt.close(fig)


def main():
    # Strictly feasible initial point.
    x0 = np.array([0.05, 1.10])
    if np.any(slack(x0) <= 0):
        raise ValueError(f"x0 must be strictly feasible, got slack {slack(x0)}")

    target_t = 1e5

    # Strategy 1: solve the hardest barrier problem directly.
    x_large, hist_large = center_at_t(x0, target_t)

    # Strategy 2: follow the central path with one damped Newton step per t.
    x_short_step, hist_short_step = run_short_step_path_following(
        x0, t0=1.0, mu=10.0, target_t=target_t, steps_per_t=1
    )

    summarize("Large t immediately", x_large, hist_large)
    summarize("Short-step gradual centering", x_short_step, hist_short_step)

    make_diagnostic_plots(hist_large, hist_short_step)
    make_objective_gap_plot(hist_large, hist_short_step)
    print("\nSaved plots:")
    print("  ipm_condition_number.png")
    print("  ipm_step_sizes.png")
    print("  ipm_barrier_gradient_residual.png")
    print("  ipm_objective_gap.png")


if __name__ == "__main__":
    main()
