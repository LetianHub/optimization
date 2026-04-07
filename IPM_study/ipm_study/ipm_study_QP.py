import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import matplotlib.pyplot as plt


DEFAULT_PROBLEM = {
    "Q": np.eye(2),
    "c": np.array([0.0, 0.0]),
    "A": np.array([
        [-1.0, 0.0],
        [0.0, -1.0],
        [1.0, 10.0],
    ]),
    "b": np.array([10.0, 20.0, -15.0]),
    "x0": np.array([15.0, -15.0]),
    "plot_bounds": {
        "x1": (-20.0, 20.0),
        "x2": (-20.0, 20.0),
    },
    "target_t": 1e6,
    "small_t": 0.2,
    "t0": 1.0,
    "mu": 8.0,
    "comparison_steps": 15,
    "centering_tol": 1e-10,
    "max_center_iters": 40,
}

# A stress case where immediate large-t becomes numerically brittle:
# the feasible wedge is extremely narrow and the start is close to the active face.
# In this setup, short-step remains well centered while immediate large-t takes
# tiny steps with many backtracks and stalls at a much worse KKT residual.
SHORT_STEP_STRESS_PROBLEM = {
    "Q": np.eye(2),
    "c": np.array([-1.0, -2.0]),
    "A": np.array([
        [-1.0, -1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
        [10000.0, 1.0],
    ]),
    "b": np.array([-1.0, 0.0, 0.0, 10.0]),
    "x0": np.array([0.0008, 1.0002]),
    "plot_bounds": {
        "x1": (0.0, 0.002),
        "x2": (0.0, 2.10),
    },
    "target_t": 1e10,
    "t0": 1.0,
    "mu": 10.0,
    "comparison_steps": 15,
    "centering_tol": 1e-10,
    "max_center_iters": 40,
}


def make_problem(problem_data=None):
    data = DEFAULT_PROBLEM if problem_data is None else problem_data
    plot_bounds = data.get("plot_bounds", DEFAULT_PROBLEM["plot_bounds"])
    return {
        "Q": np.array(data["Q"], dtype=float),
        "c": np.array(data["c"], dtype=float),
        "A": np.array(data["A"], dtype=float),
        "b": np.array(data["b"], dtype=float),
        "x0": np.array(data["x0"], dtype=float),
        "plot_bounds": {
            "x1": tuple(plot_bounds["x1"]),
            "x2": tuple(plot_bounds["x2"]),
        },
        "target_t": float(data.get("target_t", DEFAULT_PROBLEM["target_t"])),
        "small_t": float(data.get("small_t", DEFAULT_PROBLEM["small_t"])),
        "t0": float(data.get("t0", DEFAULT_PROBLEM["t0"])),
        "mu": float(data.get("mu", DEFAULT_PROBLEM["mu"])),
        "comparison_steps": int(data.get("comparison_steps", DEFAULT_PROBLEM["comparison_steps"])),
        "centering_tol": float(data.get("centering_tol", DEFAULT_PROBLEM["centering_tol"])),
        "max_center_iters": int(data.get("max_center_iters", DEFAULT_PROBLEM["max_center_iters"])),
    }


def slack(problem, x):
    return problem["b"] - problem["A"] @ x


def objective(problem, x):
    return 0.5 * x @ problem["Q"] @ x + problem["c"] @ x


def grad(problem, x):
    return problem["Q"] @ x + problem["c"]


def hess(problem, x):
    del x
    return problem["Q"]


def barrier_objective(problem, x, t):
    s = slack(problem, x)
    if np.any(s <= 0):
        return np.inf
    return t * objective(problem, x) - np.sum(np.log(s))


def barrier_grad(problem, x, t):
    s = slack(problem, x)
    return t * grad(problem, x) + problem["A"].T @ (1.0 / s)


def barrier_hessian(problem, x, t):
    s = slack(problem, x)
    D = np.diag(1.0 / (s ** 2))
    return t * hess(problem, x) + problem["A"].T @ D @ problem["A"]


def dual_estimate(problem, x, t):
    return 1.0 / (t * slack(problem, x))


def kkt_residual(problem, x, t):
    lam = dual_estimate(problem, x, t)
    primal_violation = max(np.max(problem["A"] @ x - problem["b"]), 0.0)
    dual_residual = np.linalg.norm(grad(problem, x) + problem["A"].T @ lam)
    complementarity = np.linalg.norm(lam * slack(problem, x) - (1.0 / t))
    return max(primal_violation, dual_residual, complementarity)


def newton_step(problem, x, t):
    s = slack(problem, x)
    if np.any(s <= 0):
        raise ValueError(f"Infeasible iterate encountered: slack = {s}")

    g = barrier_grad(problem, x, t)
    H = barrier_hessian(problem, x, t)
    dx = -np.linalg.solve(H, g)
    decrement_sq = -g @ dx

    alpha = 1.0
    backtracks = 0
    while np.any(slack(problem, x + alpha * dx) <= 0):
        alpha *= 0.5
        backtracks += 1
        if alpha < 1e-14:
            raise RuntimeError("Feasibility backtracking failed.")

    x_next = x + alpha * dx
    return x_next, {
        "t": t,
        "alpha": alpha,
        "backtracks": backtracks,
        "cond_h": np.linalg.cond(H),
        "residual_norm": np.linalg.norm(g),
        "scaled_residual_norm": np.linalg.norm(g) / t,
        "decrement_sq": decrement_sq,
        "min_slack": np.min(s),
        "objective": objective(problem, x),
        "gap_surrogate": problem["A"].shape[0] / t,
        "kkt_residual": kkt_residual(problem, x, t),
        "x": x.copy(),
    }


def center_at_t(problem, x0, t, tol=None, max_iter=None):
    tol = problem["centering_tol"] if tol is None else tol
    max_iter = problem["max_center_iters"] if max_iter is None else max_iter

    x = x0.copy()
    traj = [x.copy()]
    history = []

    for iteration in range(max_iter):
        x, step_info = newton_step(problem, x, t)
        step_info["iter"] = iteration
        history.append(step_info)
        traj.append(x.copy())
        if step_info["decrement_sq"] / 2.0 <= tol:
            break

    return x, np.array(traj), history


def solve_large_t(problem, x0):
    return center_at_t(problem, x0, problem["target_t"])


def solve_fixed_small_t(problem, x0):
    return center_at_t(problem, x0, problem["small_t"])


def run_fixed_t_budget(problem, x0, t, steps):
    x = x0.copy()
    traj = [x.copy()]
    history = []

    for iteration in range(steps):
        x, step_info = newton_step(problem, x, t)
        step_info["iter"] = iteration
        history.append(step_info)
        traj.append(x.copy())

    return x, np.array(traj), history


def run_short_step_budget(problem, x0, steps):
    x = x0.copy()
    t = problem["t0"]
    traj = [x.copy()]
    history = []
    center_iter = 0

    for _ in range(steps):
        x, step_info = newton_step(problem, x, t)
        step_info["iter"] = center_iter
        history.append(step_info)
        traj.append(x.copy())

        if step_info["decrement_sq"] / 2.0 <= problem["centering_tol"]:
            if t < problem["target_t"]:
                t = min(problem["mu"] * t, problem["target_t"])
            center_iter = 0
        else:
            center_iter += 1

    return x, np.array(traj), history


def solve_short_step(problem, x0):
    x = x0.copy()
    t = problem["t0"]
    traj = [x.copy()]
    history = []

    while t <= problem["target_t"]:
        x, traj_t, history_t = center_at_t(problem, x, t)
        traj.extend(traj_t[1:])
        history.extend(history_t)
        t *= problem["mu"]

    if history and history[-1]["t"] < problem["target_t"]:
        x, traj_t, history_t = center_at_t(problem, x, problem["target_t"])
        traj.extend(traj_t[1:])
        history.extend(history_t)

    return x, np.array(traj), history


def solve_high_t_optimum(problem, x0):
    x, _, _ = center_at_t(problem, x0, t=1e8, tol=1e-12, max_iter=80)
    return x


def solve_unconstrained(problem):
    return -np.linalg.solve(problem["Q"], problem["c"])


def extract(history, key):
    return [entry[key] for entry in history]


def summarize(problem, name, x_final, history, x_star):
    f_star = objective(problem, x_star)
    max_t = max(extract(history, "t"))
    at_final_t = [entry for entry in history if np.isclose(entry["t"], max_t)]
    print(f"\n{name}")
    print(f"  final x             = {x_final}")
    print(f"  final objective     = {objective(problem, x_final):.8f}")
    print(f"  objective gap       = {objective(problem, x_final) - f_star:.3e}")
    print(f"  final slack         = {slack(problem, x_final)}")
    print(f"  total Newton steps  = {len(history)}")
    print(f"  steps at final t    = {len(at_final_t)}")
    print(f"  min step size       = {min(extract(history, 'alpha')):.3e}")
    print(f"  max backtracks      = {max(extract(history, 'backtracks'))}")
    print(f"  max cond(H)         = {max(extract(history, 'cond_h')):.3e}")
    print(f"  final ||grad phi||  = {history[-1]['residual_norm']:.3e}")
    print(f"  final KKT residual  = {history[-1]['kkt_residual']:.3e}")
    print(f"  smallest slack seen = {min(extract(history, 'min_slack')):.3e}")


def plot_feasible_region(problem, ax, resolution=400):
    x1_min, x1_max = problem["plot_bounds"]["x1"]
    x2_min, x2_max = problem["plot_bounds"]["x2"]
    x1 = np.linspace(x1_min, x1_max, resolution)
    x2 = np.linspace(x2_min, x2_max, resolution)
    X1, X2 = np.meshgrid(x1, x2)
    points = np.stack([X1, X2], axis=-1)
    lhs = np.tensordot(points, problem["A"].T, axes=([2], [0]))
    mask = np.all(lhs <= problem["b"], axis=-1)

    ax.contourf(X1, X2, mask.astype(float), levels=[0.5, 1.5], alpha=0.18, colors=["#b8d8ba"])

    for ai, bi in zip(problem["A"], problem["b"]):
        if np.isclose(ai[1], 0.0):
            ax.axvline(bi / ai[0], linestyle="--", color="k", linewidth=1)
        else:
            ax.plot(x1, (bi - ai[0] * x1) / ai[1], "k--", linewidth=1)


def plot_metric(ax, history_large, history_short, history_small, key, ylabel, title, log_scale=True):
    steps_large = np.arange(1, len(history_large) + 1)
    steps_short = np.arange(1, len(history_short) + 1)
    steps_small = np.arange(1, len(history_small) + 1)
    ax.plot(steps_large, extract(history_large, key), "r-o", label="Large t immediately", markersize=3)
    ax.plot(steps_short, extract(history_short, key), "g-o", label="Short-step path-following", markersize=3)
    ax.plot(steps_small, extract(history_small, key), "b-o", label="Fixed small t", markersize=3)
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("Newton step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()


def make_all_plots(problem, traj_large, traj_short, traj_small, history_large, history_short, history_small, x_star, x_unc):
    fig_traj, ax = plt.subplots(figsize=(6, 6))
    plot_feasible_region(problem, ax)
    ax.plot(traj_large[:, 0], traj_large[:, 1], "r-o", label="Large t immediately", markersize=3)
    ax.plot(traj_short[:, 0], traj_short[:, 1], "g-o", label="Short-step path-following", markersize=3)
    ax.plot(traj_small[:, 0], traj_small[:, 1], "b-o", label="Fixed small t", markersize=3)
    ax.scatter(*x_star, marker="*", s=150, label="Constrained optimum")
    ax.scatter(*x_unc, marker="x", s=100, label="Unconstrained optimum")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_xlim(*problem["plot_bounds"]["x1"])
    ax.set_ylim(*problem["plot_bounds"]["x2"])
    ax.set_title("QP Trajectories: Large t vs Short-step vs Fixed Small t")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig_traj.tight_layout()
    fig_traj.savefig("qp_trajectory_comparison.png", dpi=160)

    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    plot_metric(axes[0, 0], history_large, history_short, history_small, "residual_norm", r"$\|\nabla \phi_t(x)\|_2$", "Barrier Residual")
    plot_metric(axes[0, 1], history_large, history_short, history_small, "cond_h", "cond(H)", "Barrier Hessian Conditioning")
    plot_metric(axes[1, 0], history_large, history_short, history_small, "gap_surrogate", "m / t", "Barrier Gap Surrogate")
    plot_metric(axes[1, 1], history_large, history_short, history_small, "scaled_residual_norm", r"$\|\nabla \phi_t(x)\|_2 / t$", "Scaled Optimality Residual")
    plot_metric(axes[2, 0], history_large, history_short, history_small, "kkt_residual", "KKT residual", "Original QP KKT Residual")
    plot_metric(axes[2, 1], history_large, history_short, history_small, "backtracks", "Backtracking count", "Feasibility Backtracking", log_scale=False)
    fig.tight_layout()
    fig.savefig("qp_diagnostics.png", dpi=160)

    f_star = objective(problem, x_star)
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.8))
    plot_metric(
        axes2[0],
        history_large,
        history_short,
        history_small,
        "min_slack",
        "minimum slack",
        "Distance to Boundary",
    )
    steps_large = np.arange(1, len(history_large) + 1)
    steps_short = np.arange(1, len(history_short) + 1)
    steps_small = np.arange(1, len(history_small) + 1)
    axes2[1].plot(steps_large, [max(v - f_star, 1e-16) for v in extract(history_large, "objective")], "r-o", label="Large t immediately", markersize=3)
    axes2[1].plot(steps_short, [max(v - f_star, 1e-16) for v in extract(history_short, "objective")], "g-o", label="Short-step path-following", markersize=3)
    axes2[1].plot(steps_small, [max(v - f_star, 1e-16) for v in extract(history_small, "objective")], "b-o", label="Fixed small t", markersize=3)
    axes2[1].set_yscale("log")
    axes2[1].set_xlabel("Newton step")
    axes2[1].set_ylabel(r"$f(x) - f^\star$")
    axes2[1].set_title("Original QP Objective Gap")
    axes2[1].grid(True, which="both", alpha=0.3)
    axes2[1].legend()
    fig2.tight_layout()
    fig2.savefig("qp_optimality_progress.png", dpi=160)


def main(problem_data=None):
    problem = make_problem(problem_data)
    initial_slack = slack(problem, problem["x0"])
    if np.any(initial_slack <= 0):
        raise ValueError(f"x0 must be strictly feasible, got slack = {initial_slack}")

    steps = problem["comparison_steps"]
    x_large, traj_large, history_large = run_fixed_t_budget(problem, problem["x0"], problem["target_t"], steps)
    x_short, traj_short, history_short = run_short_step_budget(problem, problem["x0"], steps)
    x_small, traj_small, history_small = run_fixed_t_budget(problem, problem["x0"], problem["small_t"], steps)
    x_star = solve_high_t_optimum(problem, problem["x0"])
    x_unc = solve_unconstrained(problem)

    summarize(problem, "Immediate large t", x_large, history_large, x_star)
    summarize(problem, "Short-step", x_short, history_short, x_star)
    summarize(problem, "Fixed small t", x_small, history_small, x_star)
    make_all_plots(problem, traj_large, traj_short, traj_small, history_large, history_short, history_small, x_star, x_unc)
    plt.show()


if __name__ == "__main__":
    main()
