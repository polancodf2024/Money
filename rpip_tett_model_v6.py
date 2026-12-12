"""
rpip_mdp_v11.py
MDP for Patrimonial Enforcement (RPIP + TETT) with corrected threshold detection.

Changes vs. v10:
  - find_threshold now returns the LAST belief where policy > tol,
    i.e., the upper bound of the region where retention is optimal.
  - The model is unchanged; only the diagnostic is corrected.
"""

import numpy as np
import matplotlib.pyplot as plt
import time

# ============================================================
# Parameters
# ============================================================
ALPHA   = 0.80
BETA    = 0.20
GAMMA   = 0.95
LAMBDA  = 0.50

N_B = 201
N_Q = 201
TOL = 1e-8
MAX_ITER = 3000

P_DEFAULT   = 0.50
S_DEFAULT   = 0.90
C0_DEFAULT  = 0.02
K_DEFAULT   = 0.50


# ============================================================
# Reward and transition
# ============================================================
def R_regime(p):
    return BETA + ALPHA * p

def R_out(p, s):
    return 1.0 - s * (1.0 - p)

def build_reward_matrix(p, s, c0, k, n_q=N_Q):
    q = np.linspace(0.0, 1.0, n_q)
    gross = q * R_regime(p) + (1.0 - q) * R_out(p, s)
    cost  = c0 * q + k * q**2
    return q, gross - cost

def belief_update_vec(b, q, lam=LAMBDA):
    b_col = b[:, None]
    q_row = q[None, :]
    num = b_col * (1.0 - lam * q_row)
    den = 1.0 - b_col * lam * q_row
    den = np.where(den <= 0, 1.0, den)
    return num / den


# ============================================================
# Vectorized value iteration
# ============================================================
def solve_mdp(p, s, c0, k,
              n_b=N_B, n_q=N_Q, gamma=GAMMA, lam=LAMBDA,
              tol=TOL, max_iter=MAX_ITER, verbose=False):
    b_grid = np.linspace(0.0, 1.0, n_b)
    q_grid, net_retention = build_reward_matrix(p, s, c0, k, n_q)

    V = np.zeros(n_b)
    policy = np.zeros(n_b)
    iters = 0

    for it in range(max_iter):
        b_next = belief_update_vec(b_grid, q_grid, lam)
        V_next = np.interp(b_next, b_grid, V)
        p_no_detect = 1.0 - b_grid[:, None] * lam * q_grid[None, :]
        imm = net_retention[None, :]
        continuation = p_no_detect * gamma * V_next
        total = imm + continuation
        j = np.argmax(total, axis=1)
        V_new  = total[np.arange(n_b), j]
        policy = q_grid[j]
        diff = np.max(np.abs(V_new - V))
        V = V_new
        iters = it + 1
        if verbose and (it % 50 == 0 or diff < tol):
            print(f"  iter {it:4d}  diff={diff:.2e}")
        if diff < tol:
            break

    return b_grid, V, policy, iters, diff


def find_threshold(b_grid, policy, tol=1e-6):
    """Return the LAST belief where policy > tol (upper bound of retention region)."""
    for i in range(len(b_grid)-1, -1, -1):
        if policy[i] > tol:
            return float(b_grid[i])
    return None


# ============================================================
# Baseline solve
# ============================================================
print("=" * 72)
print("MDP VALUE ITERATION (corrected threshold detection)")
print("=" * 72)
print(f"p={P_DEFAULT}, s={S_DEFAULT}, c0={C0_DEFAULT}, k={K_DEFAULT}")
print(f"gamma={GAMMA}, lambda={LAMBDA}, n_b={N_B}, n_q={N_Q}")

t0 = time.time()
b_grid, V, policy, iters, diff = solve_mdp(
    P_DEFAULT, S_DEFAULT, C0_DEFAULT, K_DEFAULT, verbose=True
)
t1 = time.time()
b_star = find_threshold(b_grid, policy)
print(f"\nIterations: {iters}")
print(f"Final sup-norm diff: {diff:.2e}")
if b_star is not None:
    print(f"Threshold b* (upper bound) = {b_star:.4f}")
else:
    print("Threshold b* = None (policy is zero for all b)")
print(f"Elapsed: {t1 - t0:.2f} s")


# ============================================================
# Comparative statics
# ============================================================
def sweep(name, values, param_setter):
    print("\n" + "=" * 72)
    print(f"COMPARATIVE STATICS: b* vs {name}")
    print("=" * 72)
    print(f"{name:>8} {'iters':>8} {'diff':>12} {'b*':>10} {'time (s)':>10}")
    print("-" * 72)
    out = []
    for v in values:
        t0 = time.time()
        _, _, pol, it, d = solve_mdp(**param_setter(v))
        bs = find_threshold(b_grid, pol)
        t1 = time.time()
        out.append(bs)
        bs_str = f"{bs:10.4f}" if bs is not None else f"{'None':>10}"
        print(f"{v:8.3f} {it:8d} {d:12.2e} {bs_str} {t1-t0:10.2f}")
    return out


b_stars_p = sweep(
    "p", [0.1, 0.3, 0.5, 0.7, 0.9],
    lambda v: dict(p=v, s=S_DEFAULT, c0=C0_DEFAULT, k=K_DEFAULT)
)

b_stars_s = sweep(
    "s", [0.50, 0.70, 0.80, 0.90, 1.00],
    lambda v: dict(p=P_DEFAULT, s=v, c0=C0_DEFAULT, k=K_DEFAULT)
)

b_stars_c0 = sweep(
    "c0", [0.00, 0.02, 0.05, 0.10, 0.20],
    lambda v: dict(p=P_DEFAULT, s=S_DEFAULT, c0=v, k=K_DEFAULT)
)


# ============================================================
# FIGURES
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axes[0]
ax.plot(b_grid, V, 'b-', lw=2.2)
ax.set_xlabel('Belief $b$'); ax.set_ylabel('$V(b)$')
ax.set_title(f'Value function ($p={P_DEFAULT}$)')
ax.grid(True, alpha=0.3)
ax = axes[1]
ax.plot(b_grid, policy, 'r-', lw=2.2)
if b_star is not None:
    ax.axvline(b_star, color='k', ls=':', lw=2,
               label=f'$b^* = {b_star:.3f}$')
ax.set_xlabel('Belief $b$'); ax.set_ylabel('$q^*(b)$')
ax.set_title(f'Optimal policy ($p={P_DEFAULT}$)')
ax.set_xlim(0, 1); ax.set_ylim(-0.02, max(0.25, policy.max() + 0.02))
ax.legend(loc='upper left'); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig('Fig01_value_and_policy.png', dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot([0.1, 0.3, 0.5, 0.7, 0.9],
        [b if b is not None else np.nan for b in b_stars_p],
        'bo-', lw=2.2, ms=8)
ax.set_xlabel('Probatory success rate $p$')
ax.set_ylabel('Threshold $b^*$')
ax.set_title('Comparative statics: $b^*$ vs $p$')
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig('Fig02_threshold_vs_p.png', dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot([0.50, 0.70, 0.80, 0.90, 1.00],
        [b if b is not None else np.nan for b in b_stars_s],
        'go-', lw=2.2, ms=8)
ax.axvline(ALPHA, color='red', ls=':', lw=1.5,
           label=f'$s = \\alpha = {ALPHA}$')
ax.set_xlabel('Exposure of relocated wealth $s$')
ax.set_ylabel('Threshold $b^*$')
ax.set_title('Comparative statics: $b^*$ vs $s$')
ax.set_xlim(0.4, 1.05); ax.set_ylim(0, 1)
ax.legend(loc='lower right'); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig('Fig03_threshold_vs_s.png', dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot([0.00, 0.02, 0.05, 0.10, 0.20],
        [b if b is not None else np.nan for b in b_stars_c0],
        'mo-', lw=2.2, ms=8)
ax.set_xlabel('Linear relocation cost $c_0$')
ax.set_ylabel('Threshold $b^*$')
ax.set_title('Comparative statics: $b^*$ vs $c_0$')
ax.set_xlim(-0.01, 0.21); ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig('Fig04_threshold_vs_c0.png', dpi=150); plt.close()


# ============================================================
# Heatmap
# ============================================================
p_hm = np.linspace(0.05, 0.95, 15)
policy_hm = np.zeros((len(p_hm), len(b_grid)))
for i, p in enumerate(p_hm):
    _, _, pol, _, _ = solve_mdp(p, S_DEFAULT, C0_DEFAULT, K_DEFAULT)
    policy_hm[i, :] = pol

fig, ax = plt.subplots(figsize=(9, 5))
im = ax.pcolormesh(b_grid, p_hm, policy_hm, cmap='viridis', shading='auto',
                   vmin=0, vmax=max(0.15, policy_hm.max()))
plt.colorbar(im, ax=ax, label='$q^*(b)$')
th = np.array([find_threshold(b_grid, policy_hm[i]) if find_threshold(b_grid, policy_hm[i]) is not None else np.nan
               for i in range(len(p_hm))])
ax.plot(th, p_hm, 'r-', lw=2, label='Threshold $b^*(p)$')
ax.set_xlabel('Belief $b$'); ax.set_ylabel('Probatory success rate $p$')
ax.set_title('Optimal policy $q^*(b, p)$')
ax.legend(loc='upper right', framealpha=0.9)
plt.tight_layout(); plt.savefig('Fig05_policy_heatmap.png', dpi=150); plt.close()


# ============================================================
# Verification
# ============================================================
print("\n" + "=" * 72)
print("VERIFICATION")
print("=" * 72)
mono_p = all((b_stars_p[i] is None and b_stars_p[i+1] is None) or
             (b_stars_p[i] is not None and b_stars_p[i+1] is not None and b_stars_p[i] <= b_stars_p[i+1])
             for i in range(len(b_stars_p)-1))
mono_s = all((b_stars_s[i] is None and b_stars_s[i+1] is None) or
             (b_stars_s[i] is not None and b_stars_s[i+1] is not None and b_stars_s[i] <= b_stars_s[i+1])
             for i in range(len(b_stars_s)-1))
mono_c = all((b_stars_c0[i] is None and b_stars_c0[i+1] is None) or
             (b_stars_c0[i] is not None and b_stars_c0[i+1] is not None and b_stars_c0[i] <= b_stars_c0[i+1])
             for i in range(len(b_stars_c0)-1))
print(f"b* monotone increasing in p:  {mono_p}")
print(f"b* monotone increasing in s:  {mono_s}")
print(f"b* monotone increasing in c0: {mono_c}")
print("\nAll figures saved.")
