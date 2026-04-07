import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import matplotlib.pyplot as plt


# =========================
# Problem setup
# =========================
N = 80
DT = 0.1

x_init = np.array([0.0, 0.0])
x_goal = np.array([2.0, 0.0])

u_max = 0.2
A_sys = np.array([[1.0, DT], [0.0, 1.0]])
B_sys = np.array([[0.5 * DT ** 2], [DT]])

Q = np.eye(2)
R = np.eye(1) * 0.1

alpha = 0.5
N_iter = 50
eps = 1e-3

# Inequality: C_u u <= u_max
C_u = np.array([[1.0], [-1.0]])


# =========================
# FBRS complementarity map
# =========================
def fbrs_phi(s, z):
    return s + z - np.sqrt(s ** 2 + z ** 2 + eps)


def fbrs_jacobian(s, z):
    denom = np.sqrt(s ** 2 + z ** 2 + eps)
    phi_s = 1.0 - s / denom
    phi_z = 1.0 - z / denom
    return np.diag(phi_s), np.diag(phi_z)


# =========================
# Dynamics rollout
# =========================
def rollout_dynamics(u):
    x = np.zeros((N + 1, 2))
    x[0] = x_init
    for t in range(N):
        x[t + 1] = A_sys @ x[t] + (B_sys @ u[t]).ravel()
    return x


# =========================
# FBRS solver
# =========================
def solve_fbrs():
    x = rollout_dynamics(np.zeros((N, 1)))
    u = np.zeros((N, 1))

    s = np.ones((N, 2)) * 0.5
    z = np.ones((N, 2)) * 0.1

    history = {
        "x": [],
        "u": [],
        "s": [],
        "z": [],
        "res": [],
        "stationarity": [],
        "iters_done": [],
    }
    save_iters = [0, 2, 5, 10, 14, 19, 49]

    for iteration in range(N_iter):
        P = np.diag([100.0, 10.0])
        p = P @ (x[N] - x_goal)

        K_gains = []
        d_gains = []
        max_stat_res = 0.0

        for t in range(N - 1, -1, -1):
            r_z = C_u @ u[t] + s[t] - u_max
            r_s = fbrs_phi(s[t], z[t])
            phi_s, phi_z = fbrs_jacobian(s[t], z[t])
            phi_z_inv = np.linalg.inv(phi_z + 1e-8 * np.eye(2))
            sigma = phi_z_inv @ phi_s

            hessian_mod = C_u.T @ sigma @ C_u
            rhs = -r_s + phi_s @ r_z
            dz = phi_z_inv @ rhs
            gradient_mod = C_u.T @ dz

            Q_uu = R + B_sys.T @ P @ B_sys + hessian_mod
            Q_ux = B_sys.T @ P @ A_sys
            Q_u = B_sys.T @ p + gradient_mod

            max_stat_res = max(max_stat_res, abs(Q_u[0]))

            K = -np.linalg.solve(Q_uu, Q_ux)
            d = -np.linalg.solve(Q_uu, Q_u)

            K_gains.append(K)
            d_gains.append(d)

            Q_xx = Q + A_sys.T @ P @ A_sys
            Q_x = (x[t] - x_goal) + A_sys.T @ p

            P = Q_xx + K.T @ Q_uu @ K + K.T @ Q_ux + Q_ux.T @ K
            p = Q_x + K.T @ Q_uu @ d + K.T @ Q_u + Q_ux.T @ d

        K_gains.reverse()
        d_gains.reverse()

        new_x = np.zeros_like(x)
        new_u = np.zeros_like(u)
        new_s = np.zeros_like(s)
        new_z = np.zeros_like(z)
        new_x[0] = x_init

        for t in range(N):
            du = d_gains[t] + K_gains[t] @ (new_x[t] - x[t])
            new_u[t] = u[t] + alpha * du
            new_x[t + 1] = A_sys @ new_x[t] + (B_sys @ new_u[t]).ravel()

            r_z = C_u @ u[t] + s[t] - u_max
            r_s = fbrs_phi(s[t], z[t])
            phi_s, phi_z = fbrs_jacobian(s[t], z[t])

            ds = -r_z - C_u @ du
            dz = np.linalg.solve(phi_z + 1e-8 * np.eye(2), -r_s - phi_s @ ds)

            new_s[t] = np.maximum(s[t] + alpha * ds, 1e-8)
            new_z[t] = np.maximum(z[t] + alpha * dz, 1e-8)

        x, u, s, z = new_x, new_u, new_s, new_z

        res_val = max_stat_res + np.mean(np.abs(fbrs_phi(s, z)))
        history["res"].append(res_val)
        history["stationarity"].append(max_stat_res)

        if iteration in save_iters:
            history["x"].append(x.copy())
            history["u"].append(u.copy())
            history["s"].append(s.copy())
            history["z"].append(z.copy())
            history["iters_done"].append(iteration)

    return history


# =========================
# Plotting
# =========================
def make_plots(history):
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))

    for i, x_data in enumerate(history["x"]):
        axs[0, 0].plot(x_data[:, 0], label=f"Iter {history['iters_done'][i]}")
    axs[0, 0].axhline(x_goal[0], linestyle=":")
    axs[0, 0].set_title("State Evolution")
    axs[0, 0].set_xlabel("Time step")
    axs[0, 0].set_ylabel("Position")
    axs[0, 0].grid(True, alpha=0.3)
    axs[0, 0].legend()

    for i, u_data in enumerate(history["u"]):
        axs[0, 1].step(range(N), u_data[:, 0], where="post", label=f"Iter {history['iters_done'][i]}")
    axs[0, 1].axhline(u_max, linestyle="--")
    axs[0, 1].axhline(-u_max, linestyle="--")
    axs[0, 1].set_title("Control Evolution")
    axs[0, 1].set_xlabel("Time step")
    axs[0, 1].set_ylabel("Control")
    axs[0, 1].grid(True, alpha=0.3)
    axs[0, 1].legend()

    axs[1, 0].semilogy(history["res"], "o-", label="FBRS residual")
    axs[1, 0].semilogy(history["stationarity"], "s--", label="Stationarity")
    axs[1, 0].set_title("FBRS Residual")
    axs[1, 0].set_xlabel("Iteration")
    axs[1, 0].set_ylabel("Residual")
    axs[1, 0].grid(True, which="both", alpha=0.3)
    axs[1, 0].legend()

    z_t10 = [z[10, 0] for z in history["z"]]
    axs[1, 1].plot(history["iters_done"], z_t10, "o-")
    axs[1, 1].set_title("Multiplier Evolution at t=10")
    axs[1, 1].set_xlabel("Iteration")
    axs[1, 1].set_ylabel(r"$z_{10,0}$")
    axs[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("fbrs_qp_study.png", dpi=160)


def main():
    history = solve_fbrs()
    make_plots(history)
    plt.show()


if __name__ == "__main__":
    main()
