"""open_web_env.py — Shared Stochastic Game Environment & Analysis Utilities.


Conventions:
  - Agents (axis 0 of Xisa/Risaas): 0 = AI Lab, 1 = Web Publisher
  - States (axis s):                0 = H (Healthy), 1 = D (Degraded)
  - Actions (axis a):
      * Agent 0 (AI Lab):    0 = L (License), 1 = S (Scrape)
      * Agent 1 (Publisher): 0 = O (Open),    1 = W (Wall / Paywall)
"""











from dataclasses import dataclass, field
from itertools import product

import jax
import jax.numpy as jnp
import lib


BASELINE_PARAMS = dict(
    collapse_probability=0.40,  # q_c in (0, 1]
    recovery_probability=0.50,  # p_r in (0, 1]
    v_H=1.00,                   # Healthy web data quality
    v_D=0.25,                   # Degraded "slop" web data quality
    c_L=0.35,                   # (1 - theta)*v_D = 0.1375 < 0.35 < 0.55 = (1 - theta)*v_H
    theta=0.45,                 # Paywall throttle factor in (0, 1)
    u_O=0.40,                   # Open audience multiplier > 0
    u_W=0.25,                   # Walled audience multiplier in (0, u_O)
    lam=0.50,                   # Cannibalization damage > u_O - u_W = 0.15
)

REGIME_GAMMAS = {
    "low": 0.40,     # < gamma_grim
    "medium": 0.625,  # in [gamma_grim, gamma_res)
    "high": 0.85,    # >= gamma_res (~0.7368)
}


@dataclass(frozen=True, kw_only=True)
class OpenWebEnvironment(lib.StochasticGameEnvironment):
    # frozen=True: Makes every environment object immutable 
    # kw_only Forces you to pass parameters by name, instead of by position

    """Two-agent stochastic game: AI Lab (L, S) vs. Web Publisher (O, W)."""

    collapse_probability: float = BASELINE_PARAMS["collapse_probability"]
    # Calling OpenWebEnvironment(c_L=0.45) overrides only c_L

    recovery_probability: float = BASELINE_PARAMS["recovery_probability"]
    v_H: float = BASELINE_PARAMS["v_H"]
    v_D: float = BASELINE_PARAMS["v_D"]
    c_L: float = BASELINE_PARAMS["c_L"]
    theta: float = BASELINE_PARAMS["theta"]
    u_O: float = BASELINE_PARAMS["u_O"]
    u_W: float = BASELINE_PARAMS["u_W"]
    lam: float = BASELINE_PARAMS["lam"]


    initial_statedistribution_Ys: tuple = (1.0, 0.0)
    # 100 percent starting in state H

    state_labels_s: tuple = ("H", "D")
    # state axis, mapping "H" -> 0 and "D" -> 1.
    
    
    action_labels_ia: tuple = (("L", "S"), ("O", "W"))
    # (agent, action) axes (_ia)

    transition_tensor_Tsaas: None = field(default=None, init=False)
    reward_tensor_Risaas: None = field(default=None, init=False)
    # do not pass pre built tensors
    # compute them dynamically inside the transitions_Tsaas() and rewards_Risaas()
    # field(default=None, init=False) overrides those two parent fields






    # These two tables, once build, never change during the entire run
    def transitions_Tsaas(self):
        """Return transition tensor of shape (2, 2, 2, 2): (s, a_lab, a_pub, s')."""
        q_c = self.collapse_probability
        p_r = self.recovery_probability

        # State H (0): Lab licensing stays in H w.p. 1; scraping collapses w.p. q_c
        healthy_aas = jnp.array(
            [
                [[1.0, 0.0], [1.0, 0.0]],               # a1 = L: (L, O), (L, W)
                [[1.0 - q_c, q_c], [1.0 - q_c, q_c]],   # a1 = S: (S, O), (S, W)
                
                # first number is the probability of staying in H, second is prop of transitioning to D
            ],
            dtype=jnp.float64,
        )
        # State D (1): Only joint cooperation (L, O) recovers to H w.p. p_r
        degraded_aas = jnp.array(
            [
                [[p_r, 1.0 - p_r], [0.0, 1.0]],         # a1 = L: (L, O), (L, W)
                [[0.0, 1.0], [0.0, 1.0]],               # a1 = S: (S, O), (S, W)
            ],
            dtype=jnp.float64,
        )
        return jnp.stack([healthy_aas, degraded_aas], axis=0)
        # places healthy_aas at index 0 and degraded_aas at index 1 

    def rewards_Risaas(self):
        """Return reward tensor of shape (2, 2, 2, 2, 2): (i, s, a_lab, a_pub, s').
        Rewards depend only on current state s and joint action (a1, a2).
        """
        c_L, theta = self.c_L, self.theta
        u_O, u_W, lam = self.u_O, self.u_W, self.lam

        def state_rewards_iaa(v):
            lab_aa = jnp.array(
                [
                    [v - c_L, v - c_L],       # a1 = L: (L, O), (L, W)
                    [v, theta * v],           # a1 = S: (S, O), (S, W)
                ],
                dtype=jnp.float64,
            )
            pub_aa = jnp.array(
                [
                    [u_O * v + c_L, u_W * v + c_L],   # a1 = L: (L, O), (L, W)
                    [(u_O - lam) * v, u_W * v],       # a1 = S: (S, O), (S, W)
                ],
                dtype=jnp.float64,
            )
            return jnp.stack([lab_aa, pub_aa], axis=0)  # (2, 2, 2)

        # Stack states along axis 1 -> (agent, state, a1, a2)
        rewards_isaa = jnp.stack(
            [state_rewards_iaa(self.v_H), state_rewards_iaa(self.v_D)], axis=1
        )
        # Broadcast across next_state axis (independent of s')
        return jnp.broadcast_to(
            rewards_isaa[..., jnp.newaxis], (2, 2, 2, 2, 2)
        )
        # Adding another axis for next state in order to store the same reward for both states 
        # Broadcasting makes the reward for both the state H and D the exact same number. 
        # Today's reward is independent of tomorrow's state. 





        




jax.tree_util.register_dataclass(
    OpenWebEnvironment,
    data_fields=[
        "collapse_probability",
        "recovery_probability",
        "v_H",
        "v_D",
        "c_L",
        "theta",
        "u_O",
        "u_W",
        "lam",
        "initial_statedistribution_Ys",
    ],
    # Jax will treat this as a dynamic numerical value when you change this value. 
    
    meta_fields=["state_labels_s", "action_labels_ia"],
    # Keep these fixed labels attached to the environment, but do not try to do math on them
)















def check_parameter_constraints(env: OpenWebEnvironment) -> dict:

    # Verify all our parameter constraints. 
    return {
        "q_c_in_0_1": bool(0.0 < env.collapse_probability <= 1.0),
        "p_r_in_0_1": bool(0.0 < env.recovery_probability <= 1.0),
        "v_D_lt_v_H": bool(0.0 < env.v_D < env.v_H),
        "theta_in_0_1": bool(0.0 < env.theta < 1.0),
        "c_L_lt_H_bound": bool(env.c_L < (1.0 - env.theta) * env.v_H),
        "c_L_gt_D_bound": bool(env.c_L > (1.0 - env.theta) * env.v_D),
        "u_W_lt_u_O": bool(0.0 < env.u_W < env.u_O),
        "lam_gt_wall_cost": bool(env.lam > env.u_O - env.u_W),
    }

    # Returning a dictionary tells you exactly which rule failed


def policy_from_probs(x_H, x_D, y_H, y_D):
    """Build actionrule_Xisa (2, 2, 2) from cooperation probs (x_H, x_D, y_H, y_D).
    x_s = P(Lab plays L | s), y_s = P(Publisher plays O | s).
    """

    # X_H is the probability of the agent 1(x) choosing action licensing in state H 

    return jnp.array(
        [
            [[x_H, 1.0 - x_H], [x_D, 1.0 - x_D]],
            [[y_H, 1.0 - y_H], [y_D, 1.0 - y_D]],
        ],
        # 1. X[0] -> [[x_H, 1.0 - x_H], [x_D, 1.0 - x_D]]  # Selects AI Lab
        # 2. X[0, 0] -> [x_H, 1.0 - x_H]                  # Selects State H
        # 3. X[0, 0, 0] -> x_H                            # Selects License L
        dtype=jnp.float64,
    )
    


def probs_from_policy(actionrule_Xisa):
    """Extract (x_H, x_D, y_H, y_D) from single or batched (..., 2, 2, 2) policies."""
    return (
        actionrule_Xisa[..., 0, 0, 0],
        actionrule_Xisa[..., 0, 1, 0],
        actionrule_Xisa[..., 1, 0, 0],
        actionrule_Xisa[..., 1, 1, 0],
    )

    # ... means "keep all leading dimensions as they are, and only index the last 3 axes


def inverse_softmax_Q(actionrule_Xsa, choice_intensity=1.0, offset=0.0):
    # if offset=1.5, optimistic initialization


    """Exact inverse softmax Q_0 = log(X_0) / beta + offset."""
    return jnp.log(jnp.asarray(actionrule_Xsa, dtype=jnp.float64)) / choice_intensity + offset

    # In lib.py, each agent holds its own separate Q-table.
    # Therefore, we slice X0 by agent and call inverse_softmax twice
    # inverse_softmax_Q(X0[0]) -> (2, 2)  # Q-table for the AI Lab
    # inverse_softmax_Q(X0[1]) -> (2, 2)  # Q-table for the Publisher



def all_pure_actionrules():
    # Purely pure action means either the agent will play the action 100% of the time or 0% of the time. 
    """Return (rules_16_2_2_2, labels) for all 2^4 = 16 pure joint policies."""
    lab_names = ("L", "S")
    pub_names = ("O", "W")
    rules = []
    labels = []
    for a1_H, a2_H, a1_D, a2_D in product((0, 1), repeat=4):
        # Product generate a four digit combination of 0 and 1. (0,0,0,0), (0,0,0,1), (0,0,1,0), all the way to (1,1,1,1)


        rule = policy_from_probs(1.0 - a1_H, 1.0 - a1_D, 1.0 - a2_H, 1.0 - a2_D)
        label = f"(({lab_names[a1_H]},{pub_names[a2_H]}), ({lab_names[a1_D]},{pub_names[a2_D]}))"
        # example, if the loop is on (0, 0, 1, 1), it pulls L, O, S, W and formats them into the exact string ((L,O), (S,W))


        rules.append(rule)
        labels.append(label)
    return jnp.stack(rules, axis=0), labels

    # Stack all the 16 rules in the shape of (16, 2, 2, 2)


def _normalize_gammas(discount_factors):
    if jnp.ndim(discount_factors) == 0:
        # If you pass just a single discount factor, it will just duplicate the value for the second agent.
        # duplicates it into a list: [0.85, 0.85] 
        return [float(discount_factors), float(discount_factors)]

    return [float(discount_factors[0]), float(discount_factors[1])]
    # Vice versa. 
    # Used when the gammas are asymmetric, when gamma L is not equal to gamma P. 


def reachable_states_mask(env: OpenWebEnvironment, actionrule_Xisa, tol=1e-12):
    """Boolean mask (2,) of states reachable from env.initial_statedistribution_Ys."""
    Y0 = jnp.asarray(env.initial_statedistribution_Ys, dtype=jnp.float64)
    # Starting point: for example we start 100% in a healthy state. 
    # eg Y0 = [1.0, 0.0]

    Tss = lib.joint_transitions_Tss(env.transitions_Tsaas(), jnp.asarray(actionrule_Xisa))
    # calc State-to-State" transition matrix


    return (Y0 + Y0 @ Tss) > tol
    # @ symbol means matrix multiplication
    # If a state has a probability greater than 0, return true
    # If the number is still near 0 , it return false
    # if you can't reach the other state in a single step, you are trapped in your starting state forever.
    # You don't need to calculate 100 steps into the future
    # Add the two arrays element-wise:
    # step 0 + step 1
    # [1.0, 0.0] + [1.0, 0.0] = [2.0, 0.0]
    #
    # Then check whether each resulting value is greater than 0.
    #
    # - Since 2.0 > 0, State H was visited.
    # - Since 0.0 is not > 0, State D was never visited


def is_markov_nash_equilibrium(
    env: OpenWebEnvironment, actionrule_Xisa, discount_factors, tolerance=1e-10
):
    """Check whether no agent has positive advantage on states reachable from Y0."""
    gammas = _normalize_gammas(discount_factors)
    # eg [0.9, 0.4]


    adv = lib.advantages_Aisa(
        # Advantage Q(s,a)−V(s)

        env.transitions_Tsaas(),
        env.rewards_Risaas(),
        jnp.asarray(actionrule_Xisa, dtype=jnp.float64),
        gammas,
    )
    mask = reachable_states_mask(env, actionrule_Xisa)
    # If both the states are visited, it will return `true, true`. Then it will check Markov Nash for both the states. 
    # If only one state is visited it could return eg, 'true, false'. Then it will only check Markov Nash for only the true state. 
    return bool(jnp.all(jnp.where(mask[None, :, None], adv <= tolerance, True)))






def analytical_thresholds(env: OpenWebEnvironment, gamma: float = 0.0) -> dict:
    """Closed-form analytical regime thresholds and myopic mixed NE in State H."""
    q_c, p_r = float(env.collapse_probability), float(env.recovery_probability)
    v_H, v_D, c_L, theta = float(env.v_H), float(env.v_D), float(env.c_L), float(env.theta)
    u_O, u_W, lam = float(env.u_O), float(env.u_W), float(env.lam)

    # Grim Deterrence ((L,O), (S,W)): Lab deviation in H
    gamma_grim = c_L / (c_L + q_c * (v_H - c_L - theta * v_D))

    # Resilient Recovery ((L,O), (L,O)): Lab deviation in H and in D
    gamma_res_H = c_L / (c_L * (1.0 - p_r) + q_c * (v_H - v_D))
    gamma_res_D = c_L / (c_L * (1.0 - p_r) + p_r * (v_H - v_D))
    gamma_res = max(gamma_res_H, gamma_res_D)

    # Myopic (gamma = 0) unique interior mixed NE in State H
    x_star_H = 1.0 - (u_O - u_W) / lam
    y_star_H = 1.0 - (
        c_L - (gamma / (1.0 - gamma)) * q_c * (v_H - c_L - theta * v_D)
    ) / ((1.0 - theta) * v_H)

    return {
        "gamma_grim": gamma_grim,
        "gamma_res_H": gamma_res_H,
        "gamma_res_D": gamma_res_D,
        "gamma_res": gamma_res,
        "mixed_ne_H": (x_star_H, y_star_H),
    }







def expected_rewards_Ri(Tsaas, Risaas, actionrule_Xisa, statedistribution_Ys):
    """Expected immediate reward vector (2,) for (AI Lab, Publisher) at one step."""
    R_isaa = jnp.einsum("sabc,isabc->isab", Tsaas, Risaas)
    # returns 16 numbers
    # these 16 numbers are 100% fixed for the entire simulation.
    # compiler automatically performs Constant Folding. 
    # It calculates those 16 numbers exactly once before the simulation even starts, saves them in memory as a constant
    # Einsum index notation:
    # i = agent
    # s = current state
    # a = action 1 (AI Lab)
    # b = action 2 (Publisher)
    # c = next state (s')
    # einsum multiplies the transition probabilities (Tsaas) by the rewards (Risaas) and sums over c (next state)


    X_saa = actionrule_Xisa[0, :, :, None] * actionrule_Xisa[1, :, None, :]
    # Probability of playing the actions

    return jnp.einsum("s,sab,isab->i", statedistribution_Ys, X_saa, R_isaa)
    # Returns two numbers and it changes every single turn
    # Number 1: The AI Lab's total expected reward today.
    # Number 2: The Publisher's total expected reward today.    


def expected_rewards_Rti(env: OpenWebEnvironment, actionrules_Xtisa, statedistributions_Yts):
    """Vectorized expected immediate reward trajectory of shape (T, 2)."""
    # R = Reward
    # t = time step (new axis)
    # i = agent
    Tsaas = env.transitions_Tsaas()
    Risaas = env.rewards_Risaas()
    return jax.vmap(
        lambda X, Y: expected_rewards_Ri(Tsaas, Risaas, X, Y)
    )(actionrules_Xtisa, statedistributions_Yts)

    # it calculates the expected reward for every single step simulation
    # in every single turn at the exact same time


def stationary_statedistribution_Ys(env: OpenWebEnvironment, actionrule_Xisa):
    """Stationary state distribution Y_bar(X) for a 2-state chain (falls back to Y0 if absorbing)."""

    # If the agents suddenly froze their current strategies and played them forever,
    # what percentage of the time would the internet spend in the Healthy state vs. the Degraded state in the long run


    Tss = lib.joint_transitions_Tss(env.transitions_Tsaas(), actionrule_Xisa)
    p = Tss[0, 1]  # H -> D
    q = Tss[1, 0]  # D -> H
    denom = p + q
    Y0 = jnp.asarray(env.initial_statedistribution_Ys, dtype=jnp.float64)
    return jnp.where(denom > 1e-15, jnp.array([q / denom, p / denom]), Y0)



    # IF denom > 0: It does the normal math ([q / denom, p / denom])
    # Else, It just returns Y0 (wherever you started is where you stay forever)


def classify_outcome(actionrule_Xisa, Y_final=None, tol=0.05) -> str:
    """Label a converged trajectory endpoint for basin-of-attraction counts."""
    x_H, x_D, y_H, y_D = [float(v) for v in probs_from_policy(actionrule_Xisa)]
    # extracts the probability that the agents will cooperate on the very last step of the simulation

    coop_H = (x_H > 1.0 - tol) and (y_H > 1.0 - tol)
    # Are both players cooperating in the Healthy web at least 95 percent of the time
    coop_D = (x_D > 1.0 - tol) and (y_D > 1.0 - tol)
    trap_D = (x_D < tol) and (y_D < tol)
    # less than 5 percent


    # algorithms technically never reach exactly 100 percent That is why we are using a 5% tolerance. 




    if coop_H and coop_D:
        return "Resilient Recovery"
        # Learned L, O in both states. 


    if coop_H and trap_D:
        if Y_final is not None and float(Y_final[1]) > 1.0 - tol:
            # Y_final is not None prevents the code from crashing
            # float(Y_final[1]) > 1.0 - tol mean If the website is in a degraded state, They will follow S, W. 


            return "Dead Internet Trap"
        return "Grim Deterrence"
    if coop_H:
        # However, their rule in State D is an unusual halfway combination,
        # such as (L, W) or (S, O).
        
        return "Healthy Coop (Off-Path D)"



    if trap_D and (Y_final is None or float(Y_final[1]) > 1.0 - tol):
        return "Dead Internet Trap"
        
    return "Cycle / Mixed / Other"
    # might be swirling around in a Matching Pennies limit cycle or just haven't finished learning yet