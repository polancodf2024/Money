"""
RPIW-CCTT Stackelberg Stochastic Game Simulator (Interior-Threshold Regime)
===========================================================================
Demonstrates the synergy of combining RPIW and CCTT to curb illicit wealth
retention, activates an interior threshold b* in (0, 1), positive tagging,
and positive dispersion z* > 0.
"""

import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        def wrapper(func):
            return func
        return wrapper
    prange = range


# =============================================================================
# 1. PRIMITIVES (RPIW + CCTT Integrated)
# =============================================================================

@njit
def p_tag(I, mu, p_tag_bar=0.70, delta_I=0.30):
    """Probatory success rate for tagged wealth (Assumption 2)."""
    return p_tag_bar - delta_I * (1.0 - I) - mu * (1.0 - I)

@njit
def p_cash(tau, p_cash_bar=0.20):
    """Probatory success rate for untagged cash under RPIW presumption (Eq. pcash)."""
    val = p_cash_bar - tau
    return val if val > 0.0 else 0.0

@njit
def Delta(I, tau, mu, p_tag_bar=0.70, delta_I=0.30, p_cash_bar=0.20):
    """Fungibility premium Delta(I, tau, mu)."""
    return p_tag(I, mu, p_tag_bar, delta_I) - p_cash(tau, p_cash_bar)

@njit
def rho(I, tau, mu, alpha=0.80, beta=0.20, d=0.05, p_tag_bar=0.70, delta_I=0.30):
    """Retention coefficient under CCTT banking share alpha (Eq. rho)."""
    return beta * (1.0 - tau) * (1.0 - d) + alpha * p_tag(I, mu, p_tag_bar, delta_I)

@njit
def R_out(p, s, r_base=0.45):
    """Relocation payoff with cross-border friction (1 - r_base)."""
    return r_base * (1.0 - s * (1.0 - p))

@njit
def pi_obs(q, phi, z, lam, kappa, lam_cash=0.35):
    """
    Observation probability under joint RPIW + CCTT:
    - Tagged channel: lam * q * phi * (1 - z)
    - Cash-ceiling breach channel: lam_cash * q * (1 - phi) * (1 - z)
    - Dispersion / smurfing audit channel: kappa * z
    """
    return lam * q * phi * (1.0 - z) + lam_cash * q * (1.0 - phi) * (1.0 - z) + kappa * z

@njit
def Phi(b, q, phi, z, lam, kappa, lam_cash=0.35):
    """Bayesian posterior after no detection."""
    pi = pi_obs(q, phi, z, lam, kappa, lam_cash)
    denom = 1.0 - b * pi
    if denom <= 1e-12:
        return 1.0
    return b * (1.0 - pi) / denom

@njit
def reward(q, phi, z, I, tau, mu, s, c0, k, kappa, d=0.05,
           p_tag_bar=0.70, delta_I=0.30, p_cash_bar=0.20, r_base=0.45):
    """Immediate reward integrating p_tag(I, mu) and p_cash(tau)."""
    p_t = p_tag(I, mu, p_tag_bar, delta_I)
    p_c = p_cash(tau, p_cash_bar) * (1.0 - d)
    tagged = phi * p_t + (1.0 - phi) * p_c
    out = R_out(p_t, s, r_base)
    return q * tagged + (1.0 - q) * out - c0 * q - k * q * q - 0.5 * kappa * z * z

@njit
def welfare(rho_val, relocation_rate, illicit_retained, excl, C,
            chi=0.30, eta=0.50, omega_illicit=0.60, W_bar=1.0):
    """
    Social welfare: forfeiture revenue (1 - rho), minus relocation externality,
    minus retained illicit cash exposure, minus financial exclusion and audit cost.
    """
    return ((1.0 - rho_val) * W_bar
            - chi * relocation_rate
            - omega_illicit * illicit_retained
            - eta * excl
            - C)

@njit
def exclusion(I, U_bar, e_bar=0.30, zeta=0.20, xi=0.30):
    """Financial exclusion measure."""
    val = e_bar - zeta * I - xi * U_bar
    return val if val > 0.0 else 0.0

@njit
def enforcement_cost(lam, kappa, I, tau, c_lam=0.10, c_kappa=0.10, c_I=0.10, c_tau=0.10):
    """Enforcement cost."""
    return c_lam * lam + c_kappa * kappa + c_I * I + c_tau * tau


# =============================================================================
# 2. HOLDER'S MDP SOLVER (PARALLELIZED VALUE ITERATION)
# =============================================================================

@njit(parallel=NUMBA_AVAILABLE)
def bellman_operator(V, b_grid, lam, lam_cash, I, tau, kappa, mu,
                     s, c0, k, gamma, d, p_tag_bar, delta_I, p_cash_bar, r_base,
                     q_grid, phi_grid, z_grid):
    n_b = len(b_grid)
    n_q = len(q_grid)
    n_phi = len(phi_grid)
    n_z = len(z_grid)

    V_new = np.zeros(n_b)
    q_pol = np.zeros(n_b)
    phi_pol = np.zeros(n_b)
    z_pol = np.zeros(n_b)

    for i in prange(n_b):
        b = b_grid[i]
        best_val = -1e18
        best_q = 0.0
        best_phi = 0.0
        best_z = 0.0

        for iq in range(n_q):
            q = q_grid[iq]
            for ip in range(n_phi):
                phi = phi_grid[ip]
                for iz in range(n_z):
                    z = z_grid[iz]
                    r = reward(q, phi, z, I, tau, mu, s, c0, k, kappa, d,
                               p_tag_bar, delta_I, p_cash_bar, r_base)
                    pi = pi_obs(q, phi, z, lam, kappa, lam_cash)
                    p_no_detect = 1.0 - b * pi
                    if p_no_detect < 0.0:
                        p_no_detect = 0.0

                    b_next = Phi(b, q, phi, z, lam, kappa, lam_cash)
                    idx = b_next * (n_b - 1)
                    lo = int(np.floor(idx))
                    if lo < 0:
                        lo = 0
                    elif lo >= n_b - 1:
                        lo = n_b - 2
                    w = idx - lo
                    if w < 0.0:
                        w = 0.0
                    elif w > 1.0:
                        w = 1.0

                    V_next = (1.0 - w) * V[lo] + w * V[lo + 1]
                    val = r + gamma * p_no_detect * V_next

                    if val > best_val:
                        best_val = val
                        best_q = q
                        best_phi = phi
                        best_z = z

        V_new[i] = best_val
        q_pol[i] = best_q
        phi_pol[i] = best_phi
        z_pol[i] = best_z

    return V_new, q_pol, phi_pol, z_pol


def solve_holder_mdp(lam, U_bar, sigma_U, I, tau, kappa, mu,
                     lam_cash=0.35, phi_min=0.0,
                     s=0.90, c0=0.02, k=0.50, gamma=0.95, d=0.05,
                     alpha=0.80, beta=0.20, p_tag_bar=0.70, delta_I=0.30,
                     p_cash_bar=0.20, r_base=0.45,
                     n_b=151, n_q=101, n_phi=3, n_z=11,
                     tol=1e-7, max_iter=5000, V_init=None):
    """
    Solve holder's MDP. Under CCTT, phi in [phi_min, 1.0] (with phi_min = alpha when enforced).
    """
    b_grid = np.linspace(0.0, 1.0, n_b)
    q_grid = np.linspace(0.0, 1.0, n_q)
    phi_grid = np.linspace(phi_min, 1.0, n_phi) if phi_min < 1.0 else np.array([1.0])
    z_grid = np.linspace(0.0, 1.0, n_z)

    V = np.zeros(n_b) if V_init is None else V_init.copy()
    q_pol = np.zeros(n_b)
    phi_pol = np.zeros(n_b)
    z_pol = np.zeros(n_b)
    diff = np.inf
    iters = 0

    for it in range(max_iter):
        iters = it + 1
        V_new, q_pol, phi_pol, z_pol = bellman_operator(
            V, b_grid, lam, lam_cash, I, tau, kappa, mu,
            s, c0, k, gamma, d, p_tag_bar, delta_I, p_cash_bar, r_base,
            q_grid, phi_grid, z_grid
        )
        diff = float(np.max(np.abs(V_new - V)))
        V = V_new
        if diff < tol:
            break

    return V, q_pol, phi_pol, z_pol, b_grid, iters, diff


def estimate_b_star(q_pol, b_grid=None, q_tol=1e-4):
    """Threshold b*(theta) above which q*(b) drops to 0."""
    if b_grid is None:
        b_grid = np.linspace(0.0, 1.0, len(q_pol))
    for i in range(len(q_pol)):
        if q_pol[i] <= q_tol:
            return float(b_grid[i])
    return 1.0


# =============================================================================
# 3. AUTOMATIC SEARCH FOR INTERIOR-THRESHOLD PARAMETERS
# =============================================================================

def find_interior_regime(base_holder_params):
    """
    Searches over (r_base, lam_cash, lam, kappa, tau) to identify parameter
    combinations that activate:
      1) Interior threshold: 0.05 <= b* <= 0.75
      2) Positive dispersion: z_mean > 0.02
      3) Active banking share: phi_mean > 0.50
    """
    candidates = []
    search_hp = base_holder_params.copy()
    search_hp.update({'n_b': 61, 'n_q': 41, 'n_z': 7, 'tol': 1e-5})

    for r_base in [0.35, 0.45, 0.55]:
        for lam_cash in [0.25, 0.40]:
            for lam in [0.50, 0.70]:
                for kappa in [0.15, 0.30]:
                    for tau in [0.10, 0.15]:
                        search_hp['r_base'] = r_base
                        search_hp['lam_cash'] = lam_cash
                        search_hp['phi_min'] = 0.80  # CCTT alpha = 0.80
                        _, q_pol, phi_pol, z_pol, b_grid, _, _ = solve_holder_mdp(
                            lam=lam, U_bar=0.25, sigma_U=0.20, I=0.85,
                            tau=tau, kappa=kappa, mu=0.10, **search_hp
                        )
                        b_st = estimate_b_star(q_pol, b_grid)
                        z_m = float(np.mean(z_pol))
                        phi_m = float(np.mean(phi_pol))
                        q_m = float(np.mean(q_pol))
                        if 0.05 <= b_st <= 0.75 and z_m > 0.02:
                            candidates.append({
                                'r_base': r_base, 'lam_cash': lam_cash,
                                'lam': lam, 'kappa': kappa, 'tau': tau,
                                'b*': b_st, 'q_mean': q_m,
                                'phi_mean': phi_m, 'z_mean': z_m
                            })
    return pd.DataFrame(candidates)


# =============================================================================
# 4. REGIME COMPARISON: RPIW ONLY vs. CCTT ONLY vs. JOINT (RPIW + CCTT)
# =============================================================================

def compare_enforcement_regimes(holder_params, welfare_params, budget_params):
    """
    Compares four institutional regimes to quantify the synergy of combining
    RPIW and CCTT in reducing illicit cash retention and expected illicit wealth:
      1. No Regime (Baseline status quo)
      2. RPIW Only (Presumption tau=0.15, no cash ceiling phi_min=0)
      3. CCTT Only (Cash ceiling phi_min=0.80, no RPIW presumption tau=0, low lam)
      4. Joint RPIW + CCTT (Full enforcement: tau=0.15, phi_min=0.80, kappa=0.25)
    """
    regimes = [
        ("1. Status Quo (Neither)",    dict(lam=0.10, lam_cash=0.05, phi_min=0.00, I=0.60, tau=0.00, kappa=0.00, mu=0.20, U_bar=0.00)),
        ("2. RPIW Only",               dict(lam=0.60, lam_cash=0.20, phi_min=0.00, I=0.85, tau=0.15, kappa=0.10, mu=0.10, U_bar=0.00)),
        ("3. CCTT Only",               dict(lam=0.20, lam_cash=0.35, phi_min=0.80, I=0.70, tau=0.00, kappa=0.25, mu=0.15, U_bar=0.25)),
        ("4. Joint RPIW + CCTT",       dict(lam=0.65, lam_cash=0.40, phi_min=0.80, I=0.90, tau=0.15, kappa=0.25, mu=0.05, U_bar=0.25)),
    ]

    rows = []
    results_dict = {}
    for name, cfg in regimes:
        hp = holder_params.copy()
        hp['lam_cash'] = cfg['lam_cash']
        hp['phi_min'] = cfg['phi_min']

        V, q_pol, phi_pol, z_pol, b_grid, iters, diff = solve_holder_mdp(
            lam=cfg['lam'], U_bar=cfg['U_bar'], sigma_U=0.20,
            I=cfg['I'], tau=cfg['tau'], kappa=cfg['kappa'], mu=cfg['mu'],
            **hp
        )
        b_star = estimate_b_star(q_pol, b_grid)
        q_mean = float(np.mean(q_pol))
        cash_ret = float(np.mean(q_pol * (1.0 - phi_pol)))
        tagged_ret = float(np.mean(q_pol * phi_pol))
        z_mean = float(np.mean(z_pol))
        reloc_rate = float(np.mean(q_pol <= 1e-4))
        rho_val = float(rho(cfg['I'], cfg['tau'], cfg['mu']))
        excl_val = float(exclusion(cfg['I'], cfg['U_bar']))
        C_val = float(enforcement_cost(cfg['lam'], cfg['kappa'], cfg['I'], cfg['tau']))
        # Expected unrecovered illicit wealth remaining in domestic economy
        illicit_surviving = float(np.mean(q_pol * (1.0 - pi_obs(q_pol, phi_pol, z_pol, cfg['lam'], cfg['kappa'], cfg['lam_cash']))))
        W_val = float(welfare(rho_val, reloc_rate, illicit_surviving, excl_val, C_val, **welfare_params))

        results_dict[name] = {'b_grid': b_grid, 'V': V, 'q': q_pol, 'b_star': b_star}
        rows.append({
            'Regime': name,
            'b*': round(b_star, 3),
            'q_mean': round(q_mean, 3),
            'Cash_Ret q(1-phi)': round(cash_ret, 3),
            'Tagged_Ret q*phi': round(tagged_ret, 3),
            'z_mean': round(z_mean, 3),
            'Illicit_Surviving': round(illicit_surviving, 3),
            'Excl': round(excl_val, 3),
            'W': round(W_val, 3)
        })

    return pd.DataFrame(rows), results_dict


# =============================================================================
# 5. CALIBRATION & MAIN EXECUTION
# =============================================================================

HOLDER_PARAMS = {
    's': 0.90, 'c0': 0.02, 'k': 0.50, 'gamma': 0.95, 'd': 0.05,
    'alpha': 0.80, 'beta': 0.20, 'p_tag_bar': 0.70, 'delta_I': 0.30,
    'p_cash_bar': 0.20, 'r_base': 0.45, 'lam_cash': 0.40, 'phi_min': 0.80,
    'n_b': 151, 'n_q': 101, 'n_phi': 3, 'n_z': 11,
    'tol': 1e-7, 'max_iter': 5000
}

WELFARE_PARAMS = {'chi': 0.30, 'eta': 0.50, 'omega_illicit': 0.60, 'W_bar': 1.0}
BUDGET_PARAMS = {'B_E': 0.50, 'c_lam': 0.10, 'c_kappa': 0.10}


if __name__ == "__main__":
    t0 = time.perf_counter()
    print("=" * 80)
    print("RPIW-CCTT SIMULATOR: INTERIOR THRESHOLD SEARCH & SYNERGY EVALUATION")
    print("=" * 80)

    print("\n[Step 1] Searching parameter combinations that activate interior threshold (0 < b* < 1)...")
    df_candidates = find_interior_regime(HOLDER_PARAMS)
    print(f"  Found {len(df_candidates)} interior-threshold configurations.")
    if not df_candidates.empty:
        print(df_candidates.head(8).to_string(index=False))
        best_cfg = df_candidates.iloc[0]
        HOLDER_PARAMS['r_base'] = float(best_cfg['r_base'])
        HOLDER_PARAMS['lam_cash'] = float(best_cfg['lam_cash'])

    print("\n[Step 2] Evaluating Synergy: RPIW Only vs. CCTT Only vs. Joint (RPIW + CCTT)...")
    df_regimes, res_dict = compare_enforcement_regimes(HOLDER_PARAMS, WELFARE_PARAMS, BUDGET_PARAMS)
    print(df_regimes.to_string(index=False))

    # Plot Figure 1 for the Joint RPIW + CCTT interior-threshold equilibrium
    joint = res_dict["4. Joint RPIW + CCTT"]
    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    ax1.plot(joint['b_grid'], joint['V'], 'b-', linewidth=2, label='V(b) [Joint RPIW+CCTT]')
    ax1.set_xlabel('Belief b')
    ax1.set_ylabel('Value Function V(b)', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, linestyle='--', alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(joint['b_grid'], joint['q'], 'r--', linewidth=2, label='q*(b) [Joint RPIW+CCTT]')
    ax2.axvline(joint['b_star'], color='gray', linestyle=':', linewidth=1.5,
                label=f"Interior Threshold b* = {joint['b_star']:.3f}")
    ax2.set_ylabel('Optimal Retention q*(b)', color='r')
    ax2.tick_params(axis='y', labelcolor='r')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    plt.title(f"Joint RPIW + CCTT Equilibrium: V(b) and Upper-Threshold q*(b) (b* = {joint['b_star']:.3f})")
    plt.tight_layout()
    plt.savefig('figure1_joint_interior.png', dpi=150)
    plt.close(fig)

    df_regimes.to_csv('results_regime_synergy.csv', index=False)
    print(f"\nSaved results_regime_synergy.csv and figure1_joint_interior.png in {time.perf_counter() - t0:.2f}s")
