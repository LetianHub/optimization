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
    # FBRS specific parameters
    "tau": 1e-6,
    "delta_0": 1e-8,
    "sigma": 1e-4,
    "beta": 0.7,
    "max_iters": 50,
}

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
    "tau": 1e-6,
    "delta_0": 1e-8,
    "sigma": 1e-4,
    "beta": 0.7,
    "max_iters": 50,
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
    }

def slack(problem, z):
    return problem["b"] - problem["A"] @ z

def objective(problem, z):
    return 0.5 * z @ problem["Q"] @ z + problem["c"] @ z

def solve_unconstrained(problem):
    return -np.linalg.solve(problem["Q"], problem["c"])

def fbrs_solve(problem):
    """
    Implementation of the FBRS (Fischer Burmeister Regularized Smoothed) Algorithm 1.
    """
    H = problem["Q"]
    f = problem["c"]
    A = problem["A"]
    b = problem["b"]

    n = len(problem["x0"])
    q = len(b)

    tau = problem["tau"]
    # Epsilon scaling according to the paper
    eps = tau / (2.0 * np.sqrt(q))
    delta_0 = problem["delta_0"]
    sigma = problem["sigma"]
    beta = problem["beta"]
    max_iters = problem["max_iters"]

    # Initial guesses (FBRS does not strictly require feasibility)
    z = problem["x0"].copy()
    v = np.zeros(q)

    traj = [z.copy()]
    history = []

    for k in range(max_iters):
        # Current constraint residual / slack
        y = b - A @ z
        
        # Lagrangian Gradient wrt z
        rs = H @ z + f + A.T @ v
        
        # Smoothed Fischer-Burmeister constraint map
        den = np.sqrt(y**2 + v**2 + eps**2)
        rc = v + y - den

        F_eps = np.concatenate([rs, rc])
        F_norm = np.linalg.norm(F_eps)
        theta = 0.5 * F_norm**2

        # Natural residual for true convergence check
        F_nr = np.concatenate([rs, np.minimum(y, v)])
        kkt_res = np.linalg.norm(F_nr)

        if kkt_res <= tau:
            break

        # Regularization strength parameter
        delta = min(delta_0, F_norm)

        # Build Iteration Matrix Components
        gamma = 1.0 - (y / den) + delta
        mu = 1.0 - (v / den) + delta

        C = np.diag(gamma)
        D = np.diag(mu)

        # Block Jacobian Matrix K
        K = np.block([
            [H, A.T],
            [-C @ A, D]
        ])

        print(f"Iter {k}: ||F_eps||={F_norm:.3e}, KKT residual={kkt_res:.3e}, delta={delta:.3e}, cond(K)={np.linalg.cond(K):.3e}")

        # Newton direction computation
        dx = np.linalg.solve(K, -F_eps)
        dz = dx[:n]
        dv = dx[n:]

        # Backtracking linesearch using the merit function
        t = 1.0
        backtracks = 0
        while True:
            z_new = z + t * dz
            v_new = v + t * dv

            y_new = b - A @ z_new
            rs_new = H @ z_new + f + A.T @ v_new
            den_new = np.sqrt(y_new**2 + v_new**2 + eps**2)
            rc_new = v_new + y_new - den_new

            F_new = np.concatenate([rs_new, rc_new])
            theta_new = 0.5 * np.sum(F_new**2)

            if theta_new <= (1.0 - 2.0 * t * sigma) * theta:
                break

            t *= beta
            backtracks += 1
            
            if t < 1e-14:
                print(f"Warning: FBRS linesearch failed at iteration {k}.")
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
            "cond_K": np.linalg.cond(K),
            "objective": objective(problem, z),
            "min_slack": np.min(y_new)
        })
        
        if t < 1e-14:
            break

    return z, np.array(traj), history

def extract(history, key):
    return [entry[key] for entry in history]

def summarize(problem, name, z_final, history):
    print(f"\n{name}")
    print(f"  final z             = {z_final}")
    print(f"  final objective     = {objective(problem, z_final):.8f}")
    print(f"  final slack         = {slack(problem, z_final)}")
    print(f"  total FBRS steps    = {len(history)}")
    
    if len(history) > 0:
        print(f"  min step size (t)   = {min(extract(history, 't_step')):.3e}")
        print(f"  max backtracks      = {max(extract(history, 'backtracks'))}")
        print(f"  max cond(K)         = {max(extract(history, 'cond_K')):.3e}")
        print(f"  final KKT residual  = {history[-1]['kkt_residual']:.3e}")
        print(f"  smallest slack seen = {min(extract(history, 'min_slack')):.3e}")
    else:
        print("  Converged in 0 steps (initial guess is optimal).")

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

def plot_metric(ax, history, key, ylabel, title, log_scale=True):
    steps = np.arange(1, len(history) + 1)
    ax.plot(steps, extract(history, key), "b-o", label="FBRS trajectory", markersize=3)
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("Newton step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

def make_all_plots(problem, traj, history, z_unc):
    fig_traj, ax = plt.subplots(figsize=(6, 6))
    plot_feasible_region(problem, ax)
    ax.plot(traj[:, 0], traj[:, 1], "b-o", label="FBRS Iterations", markersize=3)
    ax.scatter(*traj[-1], marker="*", s=150, color="red", label="Constrained FBRS optimum")
    ax.scatter(*z_unc, marker="x", s=100, color="purple", label="Unconstrained optimum")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_xlim(*problem["plot_bounds"]["x1"])
    ax.set_ylim(*problem["plot_bounds"]["x2"])
    ax.set_title("QP Trajectories: FBRS Algorithm")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig_traj.tight_layout()
    fig_traj.savefig("qp_fbrs_trajectory.png", dpi=160)

    if len(history) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        plot_metric(axes[0, 0], history, "F_eps_norm", r"$\|F_\epsilon(x)\|_2$", "Non-smooth System Norm")
        plot_metric(axes[0, 1], history, "cond_K", "cond(K)", "Iteration Matrix Conditioning")
        plot_metric(axes[1, 0], history, "kkt_residual", "KKT residual", "Original QP KKT Residual")
        plot_metric(axes[1, 1], history, "backtracks", "Backtracking count", "Merit Function Backtracking", log_scale=False)
        fig.tight_layout()
        fig.savefig("qp_fbrs_diagnostics.png", dpi=160)

def main(problem_data=None):
    problem = make_problem(problem_data)
    
    # Solve unconstrained to anchor visualizations
    z_unc = solve_unconstrained(problem)
    
    # Solve using Fischer-Burmeister Algorithm
    z_final, traj, history = fbrs_solve(problem)

    summarize(problem, "Regularized & Smoothed FB Method (FBRS)", z_final, history)
    make_all_plots(problem, traj, history, z_unc)
    plt.show()

if __name__ == "__main__":
    # Test with standard problem
    main(DEFAULT_PROBLEM)
    # Alternatively stress test with the second problem scenario
    # main(SHORT_STEP_STRESS_PROBLEM)