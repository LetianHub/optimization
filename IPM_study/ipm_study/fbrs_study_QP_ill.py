import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations


FULL_STEP_BLOWUP_PROBLEM = {
    # This preset is designed to make the full-step FBRS iteration look bad:
    # the smoothed system residual can collapse while the true KKT residual
    # and primal infeasibility remain poor after a massive transient spike.
    "Q": np.array([
        [1.0, 0.0],
        [0.0, 1e-18],
    ]),
    "c": np.array([-1e-8, -1.0]),
    # Two almost-collinear active faces: [1, 0] and [1, 1e-10].
    "A": np.array([
        [1.0, 0.0],
        [1.0, 1e-10],
    ]),
    "b": np.array([0.0, 0.0]),
    "x0": np.array([0.5, -250.0]),
    "plot_bounds": {
        "x1": (-1.0, 1.0),
        "x2": (-300.0, 100.0),
    },
    "tau": 1e-8,
    "delta_0": 1e-14,
    "sigma": 1e-4,
    "beta": 0.5,
    "max_iters": 120,
    "use_backtracking": True,
    "verbose": False,
}

DEFAULT_PROBLEM = FULL_STEP_BLOWUP_PROBLEM

THREE_D_DELTA_PROBLEM = {
    # Q has highly varying curvature. x1 has steep curvature, x2 and x3 are very flat.
    "Q": np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1e-4, 0.0],
        [0.0, 0.0, 1e-4],
    ]),
    # The gradient strongly pushes x1, but gently pushes x2 and x3.
    "c": np.array([-1.0, -1e-2, -1e-2]),
    
    # The constraints create the condition number spike:
    # Row 0 and Row 1 are nearly identical. 
    # Row 2 is independent and governs the slow variable.
    "A": np.array([
        [1.0, 0.0, 0.0],          # Constraint 1: x1 <= 0
        [1.0, 1e-8, 0.0],         # Constraint 2: x1 + 1e-8*x2 <= 0 (Nearly collinear)
        [0.0, 0.0, 1.0],          # Constraint 3: x3 <= 0
    ]),
    "b": np.array([0.0, 0.0, 0.0]),
    
    # Start strictly feasible but far from the optimum
    "x0": np.array([-0.1, -20.0, -20.0]),
    "plot_bounds": {
        "x1": (-1.0, 1.0),
        "x2": (-25.0, 5.0),
    },
    
    "tau": 1e-8,
    "delta_0": 1e-10, # <-- This is the master dial for the condition number
    "sigma": 1e-4,
    "beta": 0.5,
    "max_iters": 120,
    "use_backtracking": False, # Full steps only, as requested
    "verbose": True,
}

WELL_CONDITIONED_PROBLEM = {
    "Q": np.eye(2),
    "c": np.array([-1.0, -1.0]),
    "A": np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ]),
    "b": np.array([0.0, 0.0]),
    "x0": np.array([0.5, 0.5]),
    "plot_bounds": {
        "x1": (-0.5, 1.0),
        "x2": (-0.5, 1.0),
    },
    "tau": 1e-8,
    "delta_0": 1e-8,
    "sigma": 1e-4,
    "beta": 0.5,
    "max_iters": 60,
    "use_backtracking": True,
    "verbose": False,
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
        "tau": float(data.get("tau", DEFAULT_PROBLEM["tau"])),
        "delta_0": float(data.get("delta_0", DEFAULT_PROBLEM["delta_0"])),
        "sigma": float(data.get("sigma", DEFAULT_PROBLEM["sigma"])),
        "beta": float(data.get("beta", DEFAULT_PROBLEM["beta"])),
        "max_iters": int(data.get("max_iters", DEFAULT_PROBLEM["max_iters"])),
        "use_backtracking": bool(data.get("use_backtracking", DEFAULT_PROBLEM["use_backtracking"])),
        "verbose": bool(data.get("verbose", DEFAULT_PROBLEM["verbose"])),
    }


def slack(problem, z):
    return problem["b"] - problem["A"] @ z


def objective(problem, z):
    return 0.5 * z @ problem["Q"] @ z + problem["c"] @ z


def solve_unconstrained(problem):
    return -np.linalg.solve(problem["Q"], problem["c"])


def solve_true_optimum(problem):
    Q = problem["Q"]
    c = problem["c"]
    A = problem["A"]
    b = problem["b"]
    n = Q.shape[0]
    best_x = None
    best_f = np.inf

    for r in range(min(n, len(b)) + 1):
        for active in combinations(range(len(b)), r):
            if len(active) == 0:
                x = -np.linalg.solve(Q, c)
            else:
                Aeq = A[list(active)]
                beq = b[list(active)]
                KKT = np.block([
                    [Q, Aeq.T],
                    [Aeq, np.zeros((len(active), len(active)))],
                ])
                rhs = np.concatenate([-c, beq])
                try:
                    sol = np.linalg.solve(KKT, rhs)
                except np.linalg.LinAlgError:
                    continue
                x = sol[:n]

            if np.all(A @ x <= b + 1e-9):
                fx = objective(problem, x)
                if fx < best_f:
                    best_f = fx
                    best_x = x

    if best_x is None:
        raise RuntimeError("Failed to find the true optimum by active-set enumeration.")
    return best_x


def geometry_diagnostics(problem):
    Q = problem["Q"]
    A = problem["A"]
    eigvals = np.linalg.eigvalsh(Q)
    gram = A @ A.T
    return {
        "lambda_min_Q": np.min(eigvals),
        "lambda_max_Q": np.max(eigvals),
        "cond_Q": np.linalg.cond(Q),
        "cond_AAT": np.linalg.cond(gram),
    }


def kkt_residual(problem, z, v):
    y = slack(problem, z)
    stationarity = problem["Q"] @ z + problem["c"] + problem["A"].T @ v
    primal_violation = np.maximum(-y, 0.0)
    dual_violation = np.maximum(-v, 0.0)
    complementarity = y * v
    return np.linalg.norm(
        np.concatenate([stationarity, primal_violation, dual_violation, complementarity])
    )


def fbrs_solve(problem):
    Q = problem["Q"]
    c = problem["c"]
    A = problem["A"]
    b = problem["b"]

    n = len(problem["x0"])
    m = len(b)

    tau = problem["tau"]
    eps = tau / (2.0 * np.sqrt(m))
    delta_0 = problem["delta_0"]
    sigma = problem["sigma"]
    beta = problem["beta"]
    max_iters = problem["max_iters"]
    use_backtracking = problem["use_backtracking"]
    verbose = problem["verbose"]

    z = problem["x0"].copy()
    v = np.zeros(m)

    traj = [z.copy()]
    history = []

    for k in range(max_iters):
        y = b - A @ z
        rs = Q @ z + c + A.T @ v

        den = np.sqrt(y ** 2 + v ** 2 + eps ** 2)
        rc = v + y - den

        F_eps = np.concatenate([rs, rc])
        F_norm = np.linalg.norm(F_eps)
        theta = 0.5 * F_norm ** 2

        kkt_res = kkt_residual(problem, z, v)
        if kkt_res <= tau:
            break

        delta = min(delta_0, F_norm)
        gamma = 1.0 - (y / den) + delta
        mu = 1.0 - (v / den) + delta

        C = np.diag(gamma)
        D = np.diag(mu)
        K = np.block([
            [Q, A.T],
            [-C @ A, D],
        ])

        cond_K = np.linalg.cond(K)
        min_sv = np.linalg.svd(K, compute_uv=False)[-1]
        if verbose and (k < 8 or (k + 1) % 10 == 0 or k == max_iters - 1):
            print(
                f"Iter {k:02d}: ||F_eps||={F_norm:.3e}, "
                f"KKT={kkt_res:.3e}, cond(K)={cond_K:.3e}, sigma_min(K)={min_sv:.3e}"
            )

        try:
            dx = np.linalg.solve(K, -F_eps)
        except np.linalg.LinAlgError:
            print(f"Iteration matrix solve failed at iteration {k}.")
            break

        dz = dx[:n]
        dv = dx[n:]

        t = 1.0
        backtracks = 0
        while True:
            z_new = z + t * dz
            v_new = v + t * dv

            y_new = b - A @ z_new
            rs_new = Q @ z_new + c + A.T @ v_new
            den_new = np.sqrt(y_new ** 2 + v_new ** 2 + eps ** 2)
            rc_new = v_new + y_new - den_new
            F_new = np.concatenate([rs_new, rc_new])
            theta_new = 0.5 * np.sum(F_new ** 2)

            if (not use_backtracking) or theta_new <= (1.0 - 2.0 * t * sigma) * theta:
                break

            t *= beta
            backtracks += 1
            if t < 1e-14:
                if verbose:
                    print(f"Warning: linesearch stalled at iteration {k}.")
                break

        z = z_new
        v = v_new
        traj.append(z.copy())

        history.append({
            "iter": k,
            "t_step": t,
            "backtracks": backtracks,
            "F_eps_norm": F_norm,
            "theta": theta,
            "kkt_residual": kkt_res,
            "cond_K": cond_K,
            "sigma_min_K": min_sv,
            "step_norm": np.linalg.norm(dx),
            "objective": objective(problem, z),
            "min_slack": np.min(y_new),
            "z": z.copy(),
            "v": v.copy(),
        })

        if t < 1e-14:
            break

    return z, v, np.array(traj), history


def extract(history, key):
    return [entry[key] for entry in history]


def safe_ratio(numerator, denominator):
    return numerator / max(abs(denominator), 1e-30)


def compute_run_stats(problem, z_star, z_final, history):
    final_v = history[-1]["v"] if history else np.zeros(len(problem["b"]))
    final_kkt = kkt_residual(problem, z_final, final_v)
    final_f_eps = history[-1]["F_eps_norm"] if history else np.nan
    initial_residual = history[0]["F_eps_norm"] if history else np.nan
    peak_residual = max(extract(history, "F_eps_norm")) if history else np.nan
    peak_step_norm = max(extract(history, "step_norm")) if history else np.nan
    max_cond = max(extract(history, "cond_K")) if history else np.nan
    min_sigma = min(extract(history, "sigma_min_K")) if history else np.nan
    min_step = min(extract(history, "t_step")) if history else np.nan
    max_backtracks = max(extract(history, "backtracks")) if history else 0
    final_dist = np.linalg.norm(z_final - z_star)
    normalizer = max(np.linalg.norm(z_star), 1.0)
    normalized_final_dist = safe_ratio(final_dist, normalizer)
    residual_amp = safe_ratio(peak_residual, initial_residual) if history else np.nan
    peak_normalized_distance = (
        max(safe_ratio(np.linalg.norm(entry["z"] - z_star), normalizer) for entry in history)
        if history
        else np.nan
    )
    peak_primal_violation = (
        max(np.linalg.norm(np.maximum(-slack(problem, entry["z"]), 0.0)) for entry in history)
        if history
        else np.nan
    )

    if final_kkt > problem["tau"] and final_f_eps <= 1e-10:
        status = "false convergence of the smoothed system"
    elif final_kkt > problem["tau"]:
        status = "failed: stalled above KKT tolerance"
    elif residual_amp > 1e3 or peak_primal_violation > 1e3:
        status = "unstable transient before convergence"
    else:
        status = "converged cleanly"

    return {
        "final_kkt": final_kkt,
        "final_f_eps": final_f_eps,
        "final_dist": final_dist,
        "normalized_final_dist": normalized_final_dist,
        "peak_residual": peak_residual,
        "residual_amp": residual_amp,
        "peak_normalized_distance": peak_normalized_distance,
        "peak_primal_violation": peak_primal_violation,
        "peak_step_norm": peak_step_norm,
        "max_cond": max_cond,
        "min_sigma": min_sigma,
        "min_step": min_step,
        "max_backtracks": max_backtracks,
        "status": status,
    }


def summarize(problem, z_star, z_final, history, title):
    geom = geometry_diagnostics(problem)
    stats = compute_run_stats(problem, z_star, z_final, history)
    print(f"\n{title}")
    print(f"  true optimum        = {z_star}")
    print(f"  final z             = {z_final}")
    print(f"  final objective     = {objective(problem, z_final):.8f}")
    print(f"  final slack         = {slack(problem, z_final)}")
    print(f"  cond(Q)             = {geom['cond_Q']:.3e}")
    print(f"  cond(A A^T)         = {geom['cond_AAT']:.3e}")
    print(f"  lambda_min(Q)       = {geom['lambda_min_Q']:.3e}")
    print(f"  lambda_max(Q)       = {geom['lambda_max_Q']:.3e}")
    print(f"  total FBRS steps    = {len(history)}")

    if history:
        print(f"  min step size (t)   = {stats['min_step']:.3e}")
        print(f"  max backtracks      = {stats['max_backtracks']}")
        print(f"  max cond(K)         = {stats['max_cond']:.3e}")
        print(f"  min sigma_min(K)    = {stats['min_sigma']:.3e}")
        print(f"  max step norm       = {stats['peak_step_norm']:.3e}")
        print(f"  residual blow-up    = {stats['residual_amp']:.3e}x")
        print(f"  peak dist / ||z*||  = {stats['peak_normalized_distance']:.3e}")
        print(f"  peak infeasibility  = {stats['peak_primal_violation']:.3e}")
        print(f"  final ||F_eps||     = {stats['final_f_eps']:.3e}")
        print(f"  final KKT residual  = {stats['final_kkt']:.3e}")
        print(f"  final dist to z*    = {stats['final_dist']:.3e}")
        print(f"  smallest slack seen = {min(extract(history, 'min_slack')):.3e}")
        print(f"  status              = {stats['status']}")


# def plot_feasible_region(problem, ax, resolution=400):
#     x1_min, x1_max = problem["plot_bounds"]["x1"]
#     x2_min, x2_max = problem["plot_bounds"]["x2"]
#     x1 = np.linspace(x1_min, x1_max, resolution)
#     x2 = np.linspace(x2_min, x2_max, resolution)
#     X1, X2 = np.meshgrid(x1, x2)
#     points = np.stack([X1, X2], axis=-1)
#     lhs = np.tensordot(points, problem["A"].T, axes=([2], [0]))
#     mask = np.all(lhs <= problem["b"], axis=-1)

#     ax.contourf(X1, X2, mask.astype(float), levels=[0.5, 1.5], alpha=0.18, colors=["#efd9b5"])
#     for ai, bi in zip(problem["A"], problem["b"]):
#         if np.isclose(ai[1], 0.0):
#             ax.axvline(bi / ai[0], linestyle="--", color="k", linewidth=1)
#         else:
#             ax.plot(x1, (bi - ai[0] * x1) / ai[1], "k--", linewidth=1)


def plot_feasible_region(problem, ax, resolution=400):
    x1_min, x1_max = problem["plot_bounds"]["x1"]
    x2_min, x2_max = problem["plot_bounds"]["x2"]
    x1 = np.linspace(x1_min, x1_max, resolution)
    x2 = np.linspace(x2_min, x2_max, resolution)
    X1, X2 = np.meshgrid(x1, x2)
    points = np.stack([X1, X2], axis=-1)
    
    # Safely slice A down to 2D for the contour projection
    A_2d = problem["A"][:, :2]
    
    lhs = np.tensordot(points, A_2d.T, axes=([2], [0]))
    mask = np.all(lhs <= problem["b"], axis=-1)

    ax.contourf(X1, X2, mask.astype(float), levels=[0.5, 1.5], alpha=0.18, colors=["#efd9b5"])
    for ai, bi in zip(A_2d, problem["b"]):
        if np.all(np.isclose(ai, 0.0)):
            continue  # Skip constraints that don't project onto the x1-x2 plane
        if np.isclose(ai[1], 0.0):
            ax.axvline(bi / ai[0], linestyle="--", color="k", linewidth=1)
        else:
            ax.plot(x1, (bi - ai[0] * x1) / ai[1], "k--", linewidth=1)

def plot_metric(ax, history, key, ylabel, title, log_scale=True):
    steps = np.arange(1, len(history) + 1)
    ax.plot(steps, extract(history, key), "b-o", markersize=3)
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("FBRS iteration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)


def plot_metric_compare(ax, history_bt, history_no_bt, key, ylabel, title, log_scale=True):
    steps_bt = np.arange(1, len(history_bt) + 1)
    steps_no_bt = np.arange(1, len(history_no_bt) + 1)
    ax.plot(steps_bt, extract(history_bt, key), "b-o", markersize=3, label="With backtracking")
    ax.plot(steps_no_bt, extract(history_no_bt, key), "r-o", markersize=3, label="Without backtracking")
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("FBRS iteration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()


def plot_metric_runs(ax, runs, metric_fn, ylabel, title, log_scale=True):
    for run in runs:
        history = run["history"]
        if not history:
            continue
        values = metric_fn(run)
        steps = np.arange(1, len(values) + 1)
        ax.plot(steps, values, marker="o", markersize=3, linewidth=1.5, label=run["label"])
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("FBRS iteration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()


def make_instability_plots(problem, ill_bt_run, ill_full_run, z_star):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    plot_feasible_region(problem, axes[0])
    axes[0].plot(
        ill_bt_run["traj"][:, 0],
        ill_bt_run["traj"][:, 1],
        "b-o",
        markersize=3,
        label=ill_bt_run["label"],
    )
    axes[0].plot(
        ill_full_run["traj"][:, 0],
        ill_full_run["traj"][:, 1],
        "r-o",
        markersize=3,
        label=ill_full_run["label"],
    )
    axes[0].scatter(*z_star, marker="D", s=70, color="darkgreen", label="True optimum")
    axes[0].set_xlim(*problem["plot_bounds"]["x1"])
    axes[0].set_ylim(*problem["plot_bounds"]["x2"])
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")
    axes[0].set_title("Local View Near the Start")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for run in (ill_bt_run, ill_full_run):
        traj = run["traj"]
        axes[1].plot(
            traj[:, 0],
            traj[:, 1],
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=run["label"],
        )
    axes[1].scatter(*z_star, marker="D", s=70, color="darkgreen", label="True optimum")
    axes[1].set_xscale("symlog", linthresh=1.0)
    axes[1].set_yscale("symlog", linthresh=10.0)
    axes[1].set_xlabel("x1")
    axes[1].set_ylabel("x2")
    axes[1].set_title("Symlog View Showing the Huge Excursion")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig("qp_fbrs_ill_instability.png", dpi=160)


def make_failure_story(problem_well, z_star_well, run_well, problem_ill, z_star_ill, ill_bt_run, ill_full_run):
    runs = [run_well, ill_bt_run, ill_full_run]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    plot_metric_runs(
        axes[0, 0],
        runs,
        lambda run: extract(run["history"], "kkt_residual"),
        "KKT residual",
        "Convergence / Stall",
    )
    plot_metric_runs(
        axes[0, 1],
        runs,
        lambda run: extract(run["history"], "cond_K"),
        "cond(K)",
        "Iteration Matrix Conditioning",
    )
    plot_metric_runs(
        axes[0, 2],
        runs,
        lambda run: extract(run["history"], "step_norm"),
        r"$\|d\|_2$",
        "Newton Step Norm",
    )
    plot_metric_runs(
        axes[1, 0],
        runs,
        lambda run: [
            np.linalg.norm(np.maximum(-slack(run["problem"], entry["z"]), 0.0))
            for entry in run["history"]
        ],
        r"$\|\max(Az_k-b, 0)\|_2$",
        "Primal Infeasibility",
    )
    plot_metric_runs(
        axes[1, 1],
        runs,
        lambda run: [
            safe_ratio(
                np.linalg.norm(entry["z"] - run["z_star"]),
                max(np.linalg.norm(run["z_star"]), 1.0),
            )
            for entry in run["history"]
        ],
        r"$\|z_k - z^\star\| / \max(1,\|z^\star\|)$",
        "Distance to the True Optimum",
    )
    plot_metric_runs(
        axes[1, 2],
        runs,
        lambda run: [
            safe_ratio(value, run["history"][0]["F_eps_norm"])
            for value in extract(run["history"], "F_eps_norm")
        ],
        r"$\|F_\epsilon\| / \|F_\epsilon^{(0)}\|$",
        "Residual Amplification",
    )

    fig.tight_layout()
    fig.savefig("qp_fbrs_ill_failure_story.png", dpi=160)


def make_full_step_focus(problem, z_star, full_run):
    history = full_run["history"]
    if not history:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))

    plot_metric_runs(
        axes[0, 0],
        [full_run],
        lambda run: extract(run["history"], "F_eps_norm"),
        r"$\|F_\epsilon\|_2$",
        "Smoothed FBRS Residual",
    )
    plot_metric_runs(
        axes[0, 1],
        [full_run],
        lambda run: extract(run["history"], "kkt_residual"),
        "KKT residual",
        "True KKT Residual",
    )
    plot_metric_runs(
        axes[1, 0],
        [full_run],
        lambda run: [
            np.linalg.norm(np.maximum(-slack(problem, entry["z"]), 0.0))
            for entry in run["history"]
        ],
        r"$\|\max(Az_k-b, 0)\|_2$",
        "Primal Infeasibility",
    )
    plot_metric_runs(
        axes[1, 1],
        [full_run],
        lambda run: extract(run["history"], "step_norm"),
        r"$\|d_k\|_2$",
        "Full Newton Step Norm",
    )

    fig.tight_layout()
    fig.savefig("qp_fbrs_full_step_focus.png", dpi=160)

    fig_traj, axes_traj = plt.subplots(1, 2, figsize=(13.5, 5.5))
    plot_feasible_region(problem, axes_traj[0])
    axes_traj[0].plot(
        full_run["traj"][:, 0],
        full_run["traj"][:, 1],
        "r-o",
        markersize=3,
        label=full_run["label"],
    )
    axes_traj[0].scatter(*z_star, marker="D", s=70, color="darkgreen", label="True optimum")
    axes_traj[0].set_xlim(*problem["plot_bounds"]["x1"])
    axes_traj[0].set_ylim(*problem["plot_bounds"]["x2"])
    axes_traj[0].set_xlabel("x1")
    axes_traj[0].set_ylabel("x2")
    axes_traj[0].set_title("Full-step FBRS Near the Start")
    axes_traj[0].grid(True, alpha=0.3)
    axes_traj[0].legend()

    axes_traj[1].plot(
        full_run["traj"][:, 0],
        full_run["traj"][:, 1],
        "r-o",
        markersize=3,
        label=full_run["label"],
    )
    axes_traj[1].scatter(*z_star, marker="D", s=70, color="darkgreen", label="True optimum")
    axes_traj[1].set_xscale("symlog", linthresh=1.0)
    axes_traj[1].set_yscale("symlog", linthresh=10.0)
    axes_traj[1].set_xlabel("x1")
    axes_traj[1].set_ylabel("x2")
    axes_traj[1].set_title("Full-step FBRS Blow-up (Symlog)")
    axes_traj[1].grid(True, which="both", alpha=0.3)
    axes_traj[1].legend()

    fig_traj.tight_layout()
    fig_traj.savefig("qp_fbrs_full_step_blowup.png", dpi=160)


def make_all_plots(problem, traj, history, z_unc, z_star):
    fig_traj, ax = plt.subplots(figsize=(6.5, 6.0))
    plot_feasible_region(problem, ax)
    ax.plot(traj[:, 0], traj[:, 1], "b-o", label="FBRS iterates", markersize=3)
    ax.scatter(*traj[-1], marker="*", s=150, color="red", label="FBRS final point")
    ax.scatter(*z_unc, marker="x", s=100, color="purple", label="Unconstrained optimum")
    ax.scatter(*z_star, marker="D", s=60, color="darkgreen", label="True optimum")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_xlim(*problem["plot_bounds"]["x1"])
    ax.set_ylim(*problem["plot_bounds"]["x2"])
    ax.set_title("Ill-conditioned FBRS Trajectory (Zoomed)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig_traj.tight_layout()
    fig_traj.savefig("qp_fbrs_ill_trajectory.png", dpi=160)

    full_points = np.vstack([traj, z_unc.reshape(1, -1), z_star.reshape(1, -1)])
    mins = np.min(full_points, axis=0)
    maxs = np.max(full_points, axis=0)
    span = np.maximum(maxs - mins, 1.0)
    pad = 0.08 * span

    fig_full, ax_full = plt.subplots(figsize=(7.0, 6.0))
    ax_full.plot(traj[:, 0], traj[:, 1], "b-o", label="FBRS iterates", markersize=3)
    ax_full.scatter(*traj[-1], marker="*", s=150, color="red", label="FBRS final point")
    ax_full.scatter(*z_unc, marker="x", s=100, color="purple", label="Unconstrained optimum")
    ax_full.scatter(*z_star, marker="D", s=60, color="darkgreen", label="True optimum")
    ax_full.set_xlim(mins[0] - pad[0], maxs[0] + pad[0])
    ax_full.set_ylim(mins[1] - pad[1], maxs[1] + pad[1])
    ax_full.set_xlabel("x1")
    ax_full.set_ylabel("x2")
    ax_full.set_title("Ill-conditioned FBRS Trajectory (Full Scale)")
    ax_full.grid(True, alpha=0.3)
    ax_full.legend()
    fig_full.tight_layout()
    fig_full.savefig("qp_fbrs_ill_fullscale.png", dpi=160)

    if history:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
        plot_metric(axes[0, 0], history, "F_eps_norm", r"$\|F_\epsilon(x)\|_2$", "Non-smooth System Norm")
        plot_metric(axes[0, 1], history, "cond_K", "cond(K)", "Iteration Matrix Conditioning")
        plot_metric(axes[0, 2], history, "sigma_min_K", r"$\sigma_{\min}(K)$", "Smallest Singular Value")
        plot_metric(axes[1, 0], history, "kkt_residual", "KKT residual", "KKT Residual")
        plot_metric(axes[1, 1], history, "step_norm", r"$\|d\|_2$", "Newton Step Norm")
        plot_metric(axes[1, 2], history, "backtracks", "Backtracking count", "Merit Backtracking", log_scale=False)
        fig.tight_layout()
        fig.savefig("qp_fbrs_ill_diagnostics.png", dpi=160)


def make_comparison_plots(problem, traj_bt, hist_bt, traj_no_bt, hist_no_bt, z_star):
    fig_traj, ax = plt.subplots(figsize=(6.5, 6.0))
    plot_feasible_region(problem, ax)
    ax.plot(traj_bt[:, 0], traj_bt[:, 1], "b-o", label="With backtracking", markersize=3)
    ax.plot(traj_no_bt[:, 0], traj_no_bt[:, 1], "r-o", label="Without backtracking", markersize=3)
    ax.scatter(*z_star, marker="D", s=60, color="darkgreen", label="True optimum")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_xlim(*problem["plot_bounds"]["x1"])
    ax.set_ylim(*problem["plot_bounds"]["x2"])
    ax.set_title("FBRS Comparison on Ill-conditioned QP")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig_traj.tight_layout()
    fig_traj.savefig("qp_fbrs_ill_compare_trajectory.png", dpi=160)

    full_points = np.vstack([traj_bt, traj_no_bt, z_star.reshape(1, -1)])
    mins = np.min(full_points, axis=0)
    maxs = np.max(full_points, axis=0)
    span = np.maximum(maxs - mins, 1.0)
    pad = 0.08 * span

    fig_full, ax_full = plt.subplots(figsize=(7.0, 6.0))
    ax_full.plot(traj_bt[:, 0], traj_bt[:, 1], "b-o", label="With backtracking", markersize=3)
    ax_full.plot(traj_no_bt[:, 0], traj_no_bt[:, 1], "r-o", label="Without backtracking", markersize=3)
    ax_full.scatter(*z_star, marker="D", s=60, color="darkgreen", label="True optimum")
    ax_full.set_xlim(mins[0] - pad[0], maxs[0] + pad[0])
    ax_full.set_ylim(mins[1] - pad[1], maxs[1] + pad[1])
    ax_full.set_xlabel("x1")
    ax_full.set_ylabel("x2")
    ax_full.set_title("FBRS Comparison on Ill-conditioned QP (Full Scale)")
    ax_full.grid(True, alpha=0.3)
    ax_full.legend()
    fig_full.tight_layout()
    fig_full.savefig("qp_fbrs_ill_compare_fullscale.png", dpi=160)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    plot_metric_compare(axes[0, 0], hist_bt, hist_no_bt, "kkt_residual", "KKT residual", "KKT Residual")
    plot_metric_compare(axes[0, 1], hist_bt, hist_no_bt, "cond_K", "cond(K)", "Iteration Matrix Conditioning")
    plot_metric_compare(axes[1, 0], hist_bt, hist_no_bt, "step_norm", r"$\|d\|_2$", "Newton Step Norm")
    plot_metric_compare(axes[1, 1], hist_bt, hist_no_bt, "backtracks", "Backtracking count", "Backtracking Activity", log_scale=False)
    fig.tight_layout()
    fig.savefig("qp_fbrs_ill_compare_diagnostics.png", dpi=160)


def make_reference_comparison(problem_well, hist_well, problem_ill, hist_ill):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    plot_metric_compare(
        axes[0, 0],
        hist_well,
        hist_ill,
        "kkt_residual",
        "KKT residual",
        "Well-conditioned vs Ill-conditioned",
    )
    plot_metric_compare(
        axes[0, 1],
        hist_well,
        hist_ill,
        "cond_K",
        "cond(K)",
        "Iteration Matrix Conditioning",
    )
    plot_metric_compare(
        axes[1, 0],
        hist_well,
        hist_ill,
        "step_norm",
        r"$\|d\|_2$",
        "Newton Step Norm",
    )
    plot_metric_compare(
        axes[1, 1],
        hist_well,
        hist_ill,
        "backtracks",
        "Backtracking count",
        "Backtracking Activity",
        log_scale=False,
    )
    axes[0, 0].lines[0].set_label("Well-conditioned")
    axes[0, 0].lines[1].set_label("Ill-conditioned")
    axes[0, 1].lines[0].set_label("Well-conditioned")
    axes[0, 1].lines[1].set_label("Ill-conditioned")
    axes[1, 0].lines[0].set_label("Well-conditioned")
    axes[1, 0].lines[1].set_label("Ill-conditioned")
    axes[1, 1].lines[0].set_label("Well-conditioned")
    axes[1, 1].lines[1].set_label("Ill-conditioned")
    for ax in axes.ravel():
        ax.legend()
    fig.tight_layout()
    fig.savefig("qp_fbrs_conditioning_reference.png", dpi=160)


def main(problem_data=None):
    problem = make_problem(problem_data)
    z_unc = solve_unconstrained(problem)
    z_star = solve_true_optimum(problem)
    z_final, v_final, traj, history = fbrs_solve(problem)
    summarize(problem, z_star, z_final, history, "Ill-conditioned FBRS with merit backtracking")
    make_all_plots(problem, traj, history, z_unc, z_star)

    problem_no_bt = dict(problem)
    problem_no_bt["use_backtracking"] = False
    problem_no_bt["max_iters"] = max(problem["max_iters"], 200)
    z_no_bt, v_no_bt, traj_no_bt, hist_no_bt = fbrs_solve(problem_no_bt)
    summarize(problem_no_bt, z_star, z_no_bt, hist_no_bt, "Ill-conditioned FBRS with full steps")
    make_comparison_plots(problem, traj, history, traj_no_bt, hist_no_bt, z_star)
    make_full_step_focus(
        problem,
        z_star,
        {
            "label": "Ill-conditioned + full steps",
            "traj": traj_no_bt,
            "history": hist_no_bt,
            "z_star": z_star,
            "problem": problem,
        },
    )

    problem_well = make_problem(WELL_CONDITIONED_PROBLEM)
    z_star_well = solve_true_optimum(problem_well)
    z_well, v_well, traj_well, hist_well = fbrs_solve(problem_well)
    summarize(problem_well, z_star_well, z_well, hist_well, "Well-conditioned FBRS reference")
    make_reference_comparison(problem_well, hist_well, problem, history)
    make_instability_plots(
        problem,
        {
            "label": "Ill-conditioned + backtracking",
            "traj": traj,
            "history": history,
            "z_star": z_star,
        },
        {
            "label": "Ill-conditioned + full steps",
            "traj": traj_no_bt,
            "history": hist_no_bt,
            "z_star": z_star,
        },
        z_star,
    )
    make_failure_story(
        problem_well,
        z_star_well,
        {
            "label": "Well-conditioned reference",
            "traj": traj_well,
            "history": hist_well,
            "z_star": z_star_well,
            "problem": problem_well,
        },
        problem,
        z_star,
        {
            "label": "Ill-conditioned + backtracking",
            "traj": traj,
            "history": history,
            "z_star": z_star,
            "problem": problem,
        },
        {
            "label": "Ill-conditioned + full steps",
            "traj": traj_no_bt,
            "history": hist_no_bt,
            "z_star": z_star,
            "problem": problem,
        },
    )
    plt.show()


if __name__ == "__main__":
    main(THREE_D_DELTA_PROBLEM)
