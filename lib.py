from collections import namedtuple
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

jax.config.update("jax_enable_x64", True)

_default_rng = np.random.default_rng()











def label_index(name, labels):
    """Look up the integer index belonging to each label by its name.

    Returns a named tuple whose fields are the labels and whose values are
    their positions, so that ``action_index.low`` gives the position of the
    low action in every tensor axis that indexes actions. Labels must be
    valid Python identifiers.
    """
    return namedtuple(name, labels)(*range(len(labels)))


def prepend(initial, trajectory):
    """Put the initial value in front of a recorded trajectory, leaf by leaf."""
    return jax.tree.map(
        lambda x0, xs: jnp.concatenate([jnp.asarray(x0)[None], xs]),
        initial,
        trajectory,
    )










class BanditEnvironment:
    """An M-armed Gaussian bandit.

    Each arm yields a reward drawn from a Gaussian with arm-specific mean
    and standard deviation. Setting ``noise_std=0`` recovers a deterministic
    bandit.
    """

    def __init__(
        self,
        rewards: ArrayLike,
        noise_std: float | ArrayLike = 0.0,
        action_labels_a=None,
    ):
        self.rewards_Ra = np.asarray(rewards, dtype=np.float32)
        self.n_arms = int(self.rewards_Ra.shape[0])
        noise = np.asarray(noise_std, dtype=np.float32)
        self.noise_std_Na = (
            np.full(self.n_arms, float(noise), dtype=np.float32)
            if noise.ndim == 0
            else noise
        )
        if action_labels_a is None:
            action_labels_a = [f"a{a}" for a in range(self.n_arms)]
        self.action_labels_a = tuple(action_labels_a)
        self.action_index = label_index("ActionIndex", self.action_labels_a)

    def step(self, action: int, rng=None) -> float:
        rng = _default_rng if rng is None else rng
        mean = float(self.rewards_Ra[action])
        sigma = float(self.noise_std_Na[action])
        if sigma == 0.0:
            return mean
        return mean + sigma * rng.standard_normal()


class CumulativeSoftmaxAlgorithm:
    """Cumulative softmax learning algorithm for an M-armed bandit."""

    def __init__(
        self,
        n_actions: int,
        learning_rate: float = 0.1,
        choice_intensity: float = 5.0,
    ):
        self.learning_rate = learning_rate
        self.choice_intensity = choice_intensity
        self.qualities_Qa = np.zeros(n_actions)

    def actionrule_Xa(self) -> np.ndarray:
        """Return the softmax action rule over actions."""
        logits = self.choice_intensity * self.qualities_Qa
        logits = logits - logits.max()  # subtract max for numerical stability
        weights = np.exp(logits)
        return weights / weights.sum()

    def act(self, rng=None) -> int:
        """Sample an action from the current softmax action rule."""
        rng = _default_rng if rng is None else rng
        return int(rng.choice(len(self.qualities_Qa), p=self.actionrule_Xa()))

    def update(self, action: int, reward: float) -> None:
        """Update the played action's quality from the received reward."""
        self.qualities_Qa[action] += self.learning_rate * reward


class CumulativeSoftmaxQualityDynamics:
    """Mean dynamic counterpart of ``CumulativeSoftmaxAlgorithm`` in quality space."""

    def __init__(
        self,
        n_actions: int,
        learning_rate: float = 0.1,
        choice_intensity: float = 5.0,
    ):
        self.learning_rate = learning_rate
        self.choice_intensity = choice_intensity
        self.qualities_Qa = np.zeros(n_actions)

    def actionrule_Xa(self) -> np.ndarray:
        """Return the softmax action rule over actions."""
        logits = self.choice_intensity * self.qualities_Qa
        logits = logits - logits.max()
        weights = np.exp(logits)
        return weights / weights.sum()

    def update(self, mean_rewards: np.ndarray) -> None:
        """Apply one mean-dynamic step using the supplied mean reward per action."""
        x_t = self.actionrule_Xa()
        self.qualities_Qa += self.learning_rate * x_t * mean_rewards


class CumulativeSoftmaxDynamics:
    """Doubly-reduced mean dynamic on the action-rule simplex."""

    def __init__(self, n_actions, alpha_beta=0.5, initial_actionrule_Xa=None):
        self.alpha_beta = float(alpha_beta)
        self.n_actions = int(n_actions)
        if initial_actionrule_Xa is None:
            initial_actionrule_Xa = np.full(n_actions, 1.0 / n_actions)
        self.actionrule_Xa = np.asarray(
            initial_actionrule_Xa, dtype=np.float64
        ).copy()

    def update(self, mean_rewards):
        """Apply one mean-dynamic step using the supplied mean reward per action."""
        R = np.asarray(mean_rewards, dtype=np.float64)
        # log-space update for numerical stability; log(0) is intentional
        # on the simplex boundary (it propagates as -inf -> 0 after exp).
        with np.errstate(divide="ignore"):
            log_w = (
                np.log(self.actionrule_Xa)
                + self.alpha_beta * self.actionrule_Xa * R
            )
        log_w -= log_w.max()
        w = np.exp(log_w)
        self.actionrule_Xa = w / w.sum()


class SoftmaxReplicatorDynamics:
    """Softmax replicator dynamics in action space."""

    def __init__(self, n_actions, alpha_beta=0.5, initial_actionrule_Xa=None):
        self.alpha_beta = float(alpha_beta)
        self.n_actions = int(n_actions)
        if initial_actionrule_Xa is None:
            initial_actionrule_Xa = np.full(n_actions, 1.0 / n_actions)
        self.actionrule_Xa = np.asarray(
            initial_actionrule_Xa, dtype=np.float64
        ).copy()

    def update(self, mean_rewards):
        """Apply one mean-dynamic step using the ``mean_rewards`` per action."""
        R = np.asarray(mean_rewards, dtype=np.float64)
        # log-space update for numerical stability; log(0) is intentional
        # on the simplex boundary (it propagates as -inf -> 0 after exp).
        with np.errstate(divide="ignore"):
            log_w = np.log(self.actionrule_Xa) + self.alpha_beta * R
        log_w -= log_w.max()
        w = np.exp(log_w)
        self.actionrule_Xa = w / w.sum()


class SoftmaxReplicatorAlgorithm(CumulativeSoftmaxAlgorithm):
    """Importance-sampled descendant of ``CumulativeSoftmaxAlgorithm``."""

    def update(self, action: int, reward: float) -> None:
        """Update the played action's quality by the reward reweighted
        by the inverse selection probability."""
        x_action = float(self.actionrule_Xa()[action])
        self.qualities_Qa[action] += self.learning_rate * reward / x_action


class BaselinedSoftmaxReplicatorAlgorithm(SoftmaxReplicatorAlgorithm):
    """Baseline-subtracted descendant of ``SoftmaxReplicatorAlgorithm``."""

    def update(self, action: int, reward: float) -> None:
        """Update the played action's quality by the baselined reward
        reweighted by the inverse selection probability."""
        x = self.actionrule_Xa()
        baseline = float(x @ self.qualities_Qa)
        self.qualities_Qa[action] += (
            self.learning_rate * (reward - baseline) / x[action]
        )







































class NormalFormGameEnvironment:
    """A finite normal-form game choice environment."""

    def __init__(self, rewards: ArrayLike, action_labels_ia=None):
        self.rewards_Riaa = np.asarray(rewards, dtype=np.float32)
        self.n_agents = int(self.rewards_Riaa.shape[0])
        self.action_counts = tuple(int(n) for n in self.rewards_Riaa.shape[1:])
        if action_labels_ia is None:
            action_labels_ia = [
                [f"a{a}" for a in range(n)] for n in self.action_counts
            ]
        self.action_labels_ia = tuple(
            tuple(labels_a) for labels_a in action_labels_ia
        )
        self.action_index = tuple(
            label_index("ActionIndex", labels_a)
            for labels_a in self.action_labels_ia
        )

    def step(self, joint_action: ArrayLike, rng=None) -> np.ndarray:
        """Return the vector of per-agent rewards for one joint action."""
        rng = _default_rng if rng is None else rng
        actions = np.asarray(joint_action, dtype=int)
        index = (slice(None), *actions)
        reward = self.rewards_Riaa[index].astype(np.float64)  # shape (N,)
        return reward


class MultiAgentInterface:
    """The multi-agent environment interface for normal-form games."""

    def __init__(self, environment, dynamic_agents=None):
        self.environment = environment
        self.dynamic_agents = dynamic_agents

    def mean_rewards_Ria(self, actionrule_Xia):
        """Mean reward of each agent-action pair under a joint action rule Xia."""
        rewards_Riaa = self.environment.rewards_Riaa
        n = self.environment.n_agents
        mean_rewards_Ria = []
        for i in range(n):
            # label axis j of the reward tensor with the agent index j
            operands = [rewards_Riaa[i], list(range(n))]
            for j in range(n):
                if j != i:
                    operands += [actionrule_Xia[j], [j]]  # agent j's rule on axis j
            mean_rewards_Ria.append(np.einsum(*operands, [i]))  # keep only axis i
        return mean_rewards_Ria

    def run(self, n_steps):
        """Run the held dynamic agents as one coupled deterministic dynamic."""
        assert (
            self.dynamic_agents is not None
        ), "run() needs dynamic_agents at init"
        rules = [
            np.array([d.actionrule_Xa.copy() for d in self.dynamic_agents])
        ]
        for _ in range(n_steps):
            mean_rewards_Ria = self.mean_rewards_Ria(
                [d.actionrule_Xa for d in self.dynamic_agents]
            )
            for i, d in enumerate(self.dynamic_agents):
                d.update(mean_rewards_Ria[i])
            rules.append(
                np.array([d.actionrule_Xa.copy() for d in self.dynamic_agents])
            )
        return np.array(rules)

    def run_algorithmic(self, algorithmic_agents, n_steps, seeds=0):
        """Sampled rollout of a set of algorithmic learning agents."""
        seeds_arr = np.atleast_1d(seeds)
        start_Qia = [a.qualities_Qa.copy() for a in algorithmic_agents]
        runs_Xktia = []
        for seed in seeds_arr:
            rng = np.random.default_rng(int(seed))
            for a, q0 in zip(algorithmic_agents, start_Qia):
                a.qualities_Qa[:] = q0
            rules_Xtia = [
                np.array([a.actionrule_Xa() for a in algorithmic_agents])
            ]
            for _ in range(n_steps):
                actions = [a.act(rng) for a in algorithmic_agents]
                rewards = self.environment.step(actions, rng)
                for i, a in enumerate(algorithmic_agents):
                    a.update(actions[i], float(rewards[i]))
                rules_Xtia.append(
                    np.array([a.actionrule_Xa() for a in algorithmic_agents])
                )
            runs_Xktia.append(np.array(rules_Xtia))
        for a, q0 in zip(algorithmic_agents, start_Qia):
            a.qualities_Qa[:] = q0  # restore: leave agents as found
        return np.array(runs_Xktia)




























def transitions_Tss(transitions_Tsas, actionrule_Xsa):
    """Return the state-to-state transition matrix under an action rule."""
    s, a, s_ = 0, 1, 2
    return jnp.einsum(
        transitions_Tsas, [s, a, s_], actionrule_Xsa, [s, a], [s, s_]
    )


def rewards_Rsa(transitions_Tsas, rewards_Rsas):
    """Return the mean reward of every state-action pair."""
    s, a, s_ = 0, 1, 2
    return jnp.einsum(
        transitions_Tsas, [s, a, s_], rewards_Rsas, [s, a, s_], [s, a]
    )


def rewards_Rs(transitions_Tsas, rewards_Rsas, actionrule_Xsa):
    """Return the mean reward of every state under an action rule."""
    s, a = 0, 1
    Rsa = rewards_Rsa(transitions_Tsas, rewards_Rsas)
    return jnp.einsum(actionrule_Xsa, [s, a], Rsa, [s, a], [s])


def values_Vs(transitions_Tsas, rewards_Rsas, actionrule_Xsa, discount_factor):
    """Return the true state values of an action rule."""
    Tss = transitions_Tss(transitions_Tsas, actionrule_Xsa)
    Rs = rewards_Rs(transitions_Tsas, rewards_Rsas, actionrule_Xsa)
    identity = jnp.eye(Tss.shape[0])
    return jnp.linalg.solve(
        identity - discount_factor * Tss, (1 - discount_factor) * Rs
    )


def values_Qsa(transitions_Tsas, rewards_Rsas, actionrule_Xsa, discount_factor):
    """Return the true state-action values of an action rule."""
    s, a, s_ = 0, 1, 2
    Rsa = rewards_Rsa(transitions_Tsas, rewards_Rsas)
    Vs = values_Vs(transitions_Tsas, rewards_Rsas, actionrule_Xsa, discount_factor)
    return (1 - discount_factor) * Rsa + discount_factor * jnp.einsum(
        transitions_Tsas, [s, a, s_], Vs, [s_], [s, a]
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MarkovDecisionProcessEnvironment:
    """A finite Markov decision process environment."""

    transition_tensor_Tsas: jax.Array
    reward_tensor_Rsas: jax.Array
    initial_statedistribution_Ys: jax.Array
    state_labels_s: tuple = field(metadata=dict(static=True))
    action_labels_a: tuple = field(metadata=dict(static=True))

    def transitions_Tsas(self):
        """Return the transition tensor."""
        return jnp.asarray(self.transition_tensor_Tsas)

    def rewards_Rsas(self):
        """Return the reward tensor."""
        return jnp.asarray(self.reward_tensor_Rsas)

    @property
    def state_index(self):
        return label_index("StateIndex", self.state_labels_s)

    @property
    def action_index(self):
        return label_index("ActionIndex", self.action_labels_a)

    def reset(self, key):
        """Draw an initial state from the initial state distribution."""
        initial_statedistribution_Ys = jnp.asarray(
            self.initial_statedistribution_Ys
        )
        n_states = initial_statedistribution_Ys.shape[0]
        return jax.random.choice(key, n_states, p=initial_statedistribution_Ys)

    def step(self, state, action, key):
        """Draw the next state of one transition; return it with its reward."""
        transitions_Tsas = self.transitions_Tsas()
        n_states = transitions_Tsas.shape[0]
        next_state = jax.random.choice(
            key, n_states, p=transitions_Tsas[state, action]
        )
        reward = self.rewards_Rsas()[state, action, next_state]
        return next_state, reward

    def next_statedistribution_Ys(self, actionrule_Xsa, statedistribution_Ys):
        """Advance the state distribution by one step under an action rule."""
        s, s_ = 0, 1
        Tss = transitions_Tss(self.transitions_Tsas(), actionrule_Xsa)
        return jnp.einsum(statedistribution_Ys, [s], Tss, [s, s_], [s_])


@dataclass(frozen=True, kw_only=True)
class RiskRewardDilemmaEnvironment(MarkovDecisionProcessEnvironment):
    """The risk-reward dilemma of the farmer example."""

    collapse_probability: float
    recovery_probability: float
    reward_high: float
    reward_low: float
    reward_degraded: float
    initial_statedistribution_Ys: tuple = (1.0, 0.0)
    state_labels_s: tuple = ("prsp", "dgrd")
    action_labels_a: tuple = ("high", "low")
    transition_tensor_Tsas: None = field(default=None, init=False)
    reward_tensor_Rsas: None = field(default=None, init=False)

    def transitions_Tsas(self):
        """Return the transition tensor, axes (state, action, next state)."""
        collapse = self.collapse_probability
        recovery = self.recovery_probability
        return jnp.array(
            [
                [[1 - collapse, collapse], [1.0, 0.0]],
                [[recovery, 1 - recovery], [recovery, 1 - recovery]],
            ]
        )

    def rewards_Rsas(self):
        """Return the reward tensor, axes (state, action, next state)."""
        high, low = self.reward_high, self.reward_low
        degraded = self.reward_degraded
        return jnp.array(
            [
                [[high, degraded], [low, degraded]],
                [[degraded, degraded], [degraded, degraded]],
            ]
        )


jax.tree_util.register_dataclass(
    RiskRewardDilemmaEnvironment,
    data_fields=[
        "collapse_probability",
        "recovery_probability",
        "reward_high",
        "reward_low",
        "reward_degraded",
        "initial_statedistribution_Ys",
    ],
    meta_fields=["state_labels_s", "action_labels_a"],
)


Trajectory = namedtuple(
    "Trajectory",
    ["actionrules_Xtsa", "learning_variables", "statedistributions_Yts"],
)

Rollout = namedtuple(
    "Rollout",
    ["actionrules_Xktsa", "learning_variables", "states_Skt", "actions_Akt", "rewards_Rkt"],
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MarkovDecisionProcessInterface:
    """The single-agent Markov decision process interface."""

    environment: MarkovDecisionProcessEnvironment
    dynamics: object = None

    def run(self, initial_learning_variable, n_steps):
        """Deterministic run of the learning dynamics held by the interface."""
        if self.dynamics is None:
            raise ValueError("run needs an interface that holds a dynamics")
        dynamics = self.dynamics
        environment = self.environment
        transitions_Tsas = environment.transitions_Tsas()
        rewards_Rsas = environment.rewards_Rsas()
        initial_statedistribution_Ys = jnp.asarray(
            environment.initial_statedistribution_Ys
        )

        def loop_body(carry, _):
            learning_variable, statedistribution_Ys = carry
            actionrule_Xsa = dynamics.actionrule_Xsa(learning_variable)
            next_learning_variable = dynamics.update(
                learning_variable,
                transitions_Tsas,
                rewards_Rsas,
                statedistribution_Ys,
            )
            next_statedistribution_Ys = environment.next_statedistribution_Ys(
                actionrule_Xsa, statedistribution_Ys
            )
            record = (
                dynamics.actionrule_Xsa(next_learning_variable),
                next_learning_variable,
                next_statedistribution_Ys,
            )
            return (next_learning_variable, next_statedistribution_Ys), record

        carry = (initial_learning_variable, initial_statedistribution_Ys)
        _, (actionrules, learning_variables, statedistributions) = jax.lax.scan(
            loop_body, carry, length=n_steps
        )
        return Trajectory(
            prepend(
                dynamics.actionrule_Xsa(initial_learning_variable), actionrules
            ),
            prepend(initial_learning_variable, learning_variables),
            prepend(initial_statedistribution_Ys, statedistributions),
        )

    def run_algorithmic(
        self,
        algorithm,
        initial_learning_variable,
        n_steps,
        key,
        n_members,
        record_interval=1,
    ):
        """Sampled rollouts of an ensemble of one learning algorithm."""
        if n_steps % record_interval != 0:
            raise ValueError("n_steps must be a multiple of record_interval")
        environment = self.environment

        def loop_body(carry, _):
            learning_variable, state, key = carry
            key, algorithm_key, environment_key = jax.random.split(key, 3)
            action = algorithm.act(learning_variable, state, algorithm_key)
            next_state, reward = environment.step(state, action, environment_key)
            next_learning_variable = algorithm.update(
                learning_variable, state, action, reward, next_state
            )
            return (next_learning_variable, next_state, key), (action, reward)

        def record_body(carry, _):
            carry, (actions, rewards) = jax.lax.scan(
                loop_body, carry, length=record_interval
            )
            learning_variable, state, _ = carry
            record = (
                algorithm.actionrule_Xsa(learning_variable),
                learning_variable,
                state,
                actions[-1],
                rewards[-1],
            )
            return carry, record

        def run_member(member_index):
            member_key = jax.random.fold_in(key, member_index)
            reset_key, member_key = jax.random.split(member_key)
            initial_state = environment.reset(reset_key)
            carry = (initial_learning_variable, initial_state, member_key)
            _, (actionrules, learning_variables, states, actions, rewards) = (
                jax.lax.scan(
                    record_body, carry, length=n_steps // record_interval
                )
            )
            return Rollout(
                prepend(
                    algorithm.actionrule_Xsa(initial_learning_variable),
                    actionrules,
                ),
                prepend(initial_learning_variable, learning_variables),
                prepend(initial_state, states),
                actions,
                rewards,
            )

        return jax.vmap(run_member)(jnp.arange(n_members))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class FixedActionruleAlgorithm:
    """A sampled learner that never changes its action rule."""

    def actionrule_Xsa(self, learning_variable):
        """Return the action rule, which is the learning variable."""
        return learning_variable

    def act(self, learning_variable, state, key):
        """Sample an action from the action rule of the current state."""
        actionrule_Xsa = self.actionrule_Xsa(learning_variable)
        n_actions = actionrule_Xsa.shape[1]
        return jax.random.choice(key, n_actions, p=actionrule_Xsa[state])

    def update(self, learning_variable, state, action, reward, next_state):
        """Return the learning variable unchanged."""
        return learning_variable


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class FixedActionruleDynamics:
    """A deterministic learner that never changes its action rule."""

    def actionrule_Xsa(self, learning_variable):
        """Return the action rule, which is the learning variable."""
        return learning_variable

    def update(
        self, learning_variable, transitions_Tsas, rewards_Rsas, statedistribution_Ys
    ):
        """Return the learning variable unchanged."""
        return learning_variable


def softmax_actionrule_Xsa(qualities_Qsa, choice_intensity):
    """Return the softmax action rule of every state."""
    return jax.nn.softmax(choice_intensity * qualities_Qsa, axis=-1)


def mean_qualities_Vs(qualities_Qsa, actionrule_Xsa):
    """Return the mean quality of every state under an action rule."""
    return jnp.sum(actionrule_Xsa * qualities_Qsa, axis=-1)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TemporalDifferenceAlgorithm:
    """Temporal-difference learning with one table of qualities."""

    learning_rate: float
    discount_factor: float
    choice_intensity: float

    def actionrule_Xsa(self, qualities_Qsa):
        """Return the softmax action rule of every state."""
        return softmax_actionrule_Xsa(qualities_Qsa, self.choice_intensity)

    def act(self, qualities_Qsa, state, key):
        """Sample an action from the action rule of the current state."""
        return jax.random.categorical(
            key, self.choice_intensity * qualities_Qsa[state]
        )

    def error(self, qualities_Qsa, state, reward, next_state):
        """Return the temporal-difference error of one observed transition."""
        actionrule_Xsa = softmax_actionrule_Xsa(
            qualities_Qsa, self.choice_intensity
        )
        Vs = mean_qualities_Vs(qualities_Qsa, actionrule_Xsa)
        target = (
            (1 - self.discount_factor) * reward
            + self.discount_factor * Vs[next_state]
        )
        baseline = Vs[state]
        return target - baseline

    def update(self, qualities_Qsa, state, action, reward, next_state):
        """Move the quality of the played state-action pair by the error."""
        error = self.error(qualities_Qsa, state, reward, next_state)
        return qualities_Qsa.at[state, action].add(self.learning_rate * error)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TemporalDifferenceQualityDynamics:
    """Mean dynamics of the temporal-difference algorithm in quality space."""

    learning_rate: float
    discount_factor: float
    choice_intensity: float

    def actionrule_Xsa(self, qualities_Qsa):
        """Return the softmax action rule of every state."""
        return softmax_actionrule_Xsa(qualities_Qsa, self.choice_intensity)

    def mean_errors_Esa(self, qualities_Qsa, transitions_Tsas, rewards_Rsas):
        """Return the mean temporal-difference error of every pair."""
        s, a, s_ = 0, 1, 2
        Vs = mean_qualities_Vs(
            qualities_Qsa, self.actionrule_Xsa(qualities_Qsa)
        )
        next_values_Vsa = jnp.einsum(
            transitions_Tsas, [s, a, s_], Vs, [s_], [s, a]
        )
        targets_Rsa = (
            (1 - self.discount_factor)
            * rewards_Rsa(transitions_Tsas, rewards_Rsas)
            + self.discount_factor * next_values_Vsa
        )
        return targets_Rsa - Vs[:, jnp.newaxis]

    def weights_Wsa(self, qualities_Qsa, statedistribution_Ys):
        """Return the probability that a step updates each pair."""
        return statedistribution_Ys[:, jnp.newaxis] * self.actionrule_Xsa(
            qualities_Qsa
        )

    def update(
        self, qualities_Qsa, transitions_Tsas, rewards_Rsas, statedistribution_Ys
    ):
        """Move every quality by its weighted mean error."""
        weights_Wsa = self.weights_Wsa(qualities_Qsa, statedistribution_Ys)
        errors_Esa = self.mean_errors_Esa(
            qualities_Qsa, transitions_Tsas, rewards_Rsas
        )
        return qualities_Qsa + self.learning_rate * weights_Wsa * errors_Esa


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StateWeightedTemporalDifferenceReplicatorAlgorithm(
    TemporalDifferenceAlgorithm
):
    """Temporal-difference algorithm weighted by the inverse probability of
    the played action in the current state."""

    def update(self, qualities_Qsa, state, action, reward, next_state):
        """Move the played pair's quality by the error over its probability."""
        error = self.error(qualities_Qsa, state, reward, next_state)
        probability = self.actionrule_Xsa(qualities_Qsa)[state, action]
        return qualities_Qsa.at[state, action].add(
            self.learning_rate * error / probability
        )


class QualitiesAndFrequencies(NamedTuple):
    """Learning variable of the full importance-weighted algorithm."""

    qualities_Qsa: jax.Array
    statefrequencies_Ys: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TemporalDifferenceReplicatorAlgorithm(
    StateWeightedTemporalDifferenceReplicatorAlgorithm
):
    """Temporal-difference algorithm weighted by the inverse probability of
    the played state-action pair, with estimated state frequencies."""

    frequency_learning_rate: float

    def actionrule_Xsa(self, learning_variable):
        """Return the softmax action rule of every state."""
        return softmax_actionrule_Xsa(
            learning_variable.qualities_Qsa, self.choice_intensity
        )

    def act(self, learning_variable, state, key):
        """Sample an action from the action rule of the current state."""
        return super().act(learning_variable.qualities_Qsa, state, key)

    def update(self, learning_variable, state, action, reward, next_state):
        """Update the state frequencies, then the played pair's quality."""
        qualities_Qsa, statefrequencies_Ys = learning_variable
        n_states = statefrequencies_Ys.shape[0]
        statefrequencies_Ys = statefrequencies_Ys + self.frequency_learning_rate * (
            jax.nn.one_hot(state, n_states) - statefrequencies_Ys
        )
        error = self.error(qualities_Qsa, state, reward, next_state)
        probability = (
            statefrequencies_Ys[state]
            * self.actionrule_Xsa(learning_variable)[state, action]
        )
        qualities_Qsa = qualities_Qsa.at[state, action].add(
            self.learning_rate * error / probability
        )
        return QualitiesAndFrequencies(qualities_Qsa, statefrequencies_Ys)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StateWeightedTemporalDifferenceReplicatorQualityDynamics(
    TemporalDifferenceQualityDynamics
):
    """Mean dynamics of the state-weighted variant: weight of the state only."""

    def weights_Wsa(self, qualities_Qsa, statedistribution_Ys):
        """Return the state distribution, the same for all actions."""
        return jnp.broadcast_to(
            statedistribution_Ys[:, jnp.newaxis], qualities_Qsa.shape
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TemporalDifferenceReplicatorQualityDynamics(
    TemporalDifferenceQualityDynamics
):
    """Mean dynamics of the full variant: the same weight for all pairs."""

    def weights_Wsa(self, qualities_Qsa, statedistribution_Ys):
        """Return ones: every pair is updated at the same rate."""
        return jnp.ones_like(qualities_Qsa)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TemporalDifferenceValueReplicatorDynamics:
    """Action-rule dynamics driven by the true state-action values."""

    learning_rate: float
    discount_factor: float
    choice_intensity: float

    def actionrule_Xsa(self, actionrule_Xsa):
        """Return the action rule, which is the learning variable."""
        return actionrule_Xsa

    def weights_Ws(self, statedistribution_Ys):
        """Return the weight of each state: one for every state."""
        return jnp.ones_like(statedistribution_Ys)

    def update(
        self, actionrule_Xsa, transitions_Tsas, rewards_Rsas, statedistribution_Ys
    ):
        """Reweight the action rule by the exponentiated true values."""
        Qsa = values_Qsa(
            transitions_Tsas, rewards_Rsas, actionrule_Xsa, self.discount_factor
        )
        Ws = self.weights_Ws(statedistribution_Ys)
        logits = (
            jnp.log(actionrule_Xsa)
            + self.learning_rate
            * self.choice_intensity
            * Ws[:, jnp.newaxis]
            * Qsa
        )
        return jax.nn.softmax(logits, axis=-1)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StateWeightedTemporalDifferenceValueReplicatorDynamics(
    TemporalDifferenceValueReplicatorDynamics
):
    """Action-rule dynamics in which each state's update is weighted by the
    probability of that state."""

    def weights_Ws(self, statedistribution_Ys):
        """Return the state distribution as the weight of each state."""
        return statedistribution_Ys


class ActorCritic(NamedTuple):
    """Learning variable of the state-weighted actor-critic."""

    qualities_Qsa: jax.Array
    qualities_Vs: jax.Array


class ActorCriticFrequencies(NamedTuple):
    """Learning variable of the actor-critic with estimated state frequencies."""

    qualities_Qsa: jax.Array
    qualities_Vs: jax.Array
    statefrequencies_Ys: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StateWeightedActorCriticAlgorithm:
    """Actor-critic with the importance weight of the played action."""

    learning_rate: float
    critic_learning_rate: float
    discount_factor: float
    choice_intensity: float

    def actionrule_Xsa(self, learning_variable):
        """Return the softmax action rule of the actor."""
        return softmax_actionrule_Xsa(
            learning_variable.qualities_Qsa, self.choice_intensity
        )

    def act(self, learning_variable, state, key):
        """Sample an action from the action rule of the current state."""
        return jax.random.categorical(
            key, self.choice_intensity * learning_variable.qualities_Qsa[state]
        )

    def error(self, qualities_Vs, state, reward, next_state):
        """Return the temporal-difference error, bootstrapped from the critic."""
        target = (
            (1 - self.discount_factor) * reward
            + self.discount_factor * qualities_Vs[next_state]
        )
        return target - qualities_Vs[state]

    def update(self, learning_variable, state, action, reward, next_state):
        """Move actor and critic by the same error."""
        qualities_Qsa, qualities_Vs = learning_variable
        error = self.error(qualities_Vs, state, reward, next_state)
        probability = self.actionrule_Xsa(learning_variable)[state, action]
        return ActorCritic(
            qualities_Qsa.at[state, action].add(
                self.learning_rate * error / probability
            ),
            qualities_Vs.at[state].add(self.critic_learning_rate * error),
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ActorCriticAlgorithm(StateWeightedActorCriticAlgorithm):
    """Actor-critic with the importance weight of the played state-action
    pair, using estimated state frequencies."""

    frequency_learning_rate: float

    def update(self, learning_variable, state, action, reward, next_state):
        """Update the state frequencies, then actor and critic."""
        qualities_Qsa, qualities_Vs, statefrequencies_Ys = learning_variable
        n_states = statefrequencies_Ys.shape[0]
        statefrequencies_Ys = statefrequencies_Ys + self.frequency_learning_rate * (
            jax.nn.one_hot(state, n_states) - statefrequencies_Ys
        )
        error = self.error(qualities_Vs, state, reward, next_state)
        probability = (
            statefrequencies_Ys[state]
            * self.actionrule_Xsa(learning_variable)[state, action]
        )
        return ActorCriticFrequencies(
            qualities_Qsa.at[state, action].add(
                self.learning_rate * error / probability
            ),
            qualities_Vs.at[state].add(self.critic_learning_rate * error),
            statefrequencies_Ys,
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StateWeightedActorCriticQualityDynamics:
    """Mean dynamics of the state-weighted actor-critic in the space of both
    tables. The learning variable is an ActorCritic named tuple."""

    learning_rate: float
    critic_learning_rate: float
    discount_factor: float
    choice_intensity: float

    def actionrule_Xsa(self, learning_variable):
        """Return the softmax action rule of the actor."""
        return softmax_actionrule_Xsa(
            learning_variable.qualities_Qsa, self.choice_intensity
        )

    def update(
        self, learning_variable, transitions_Tsas, rewards_Rsas, statedistribution_Ys
    ):
        """Move actor and critic by their mean errors."""
        s, a, s_ = 0, 1, 2
        qualities_Qsa, qualities_Vs = learning_variable
        actionrule_Xsa = self.actionrule_Xsa(learning_variable)
        targets_Rsa = (
            (1 - self.discount_factor)
            * rewards_Rsa(transitions_Tsas, rewards_Rsas)
            + self.discount_factor
            * jnp.einsum(
                transitions_Tsas, [s, a, s_], qualities_Vs, [s_], [s, a]
            )
        )
        actor_errors_Esa = targets_Rsa - qualities_Vs[:, jnp.newaxis]
        critic_errors_Es = (
            jnp.sum(actionrule_Xsa * targets_Rsa, axis=-1) - qualities_Vs
        )
        Ys = statedistribution_Ys
        return ActorCritic(
            qualities_Qsa
            + self.learning_rate * Ys[:, jnp.newaxis] * actor_errors_Esa,
            qualities_Vs + self.critic_learning_rate * Ys * critic_errors_Es,
        )


class SampleBatch(NamedTuple):
    """Learning variable of the sample-batch algorithms."""

    qualities_Qsa: jax.Array     # actor
    qualities_Vs: jax.Array      # critic
    errorsums_Esa: jax.Array     # summed errors of the current batch
    counts_Nsa: jax.Array        # visits in the current batch
    step: jax.Array              # steps taken in the current batch
    batcherrors_Esa: jax.Array   # divided sums of the last completed batch
    batchcounts_Nsa: jax.Array   # visits in the last completed batch


def initial_samplebatch(qualities_Qsa, qualities_Vs):
    """Start of a sample-batch learner: given tables, an empty batch."""
    zeros_Esa = jnp.zeros_like(qualities_Qsa)
    return SampleBatch(
        qualities_Qsa,
        qualities_Vs,
        zeros_Esa,
        zeros_Esa,
        jnp.array(0),
        zeros_Esa,
        zeros_Esa,
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StateWeightedSampleBatchAlgorithm(StateWeightedActorCriticAlgorithm):
    """Actor-critic whose actor changes only after each batch of steps."""

    batch_size: int

    def batcherrors_Esa(self, errorsums_Esa, counts_Nsa, actionrule_Xsa):
        """Divide the summed errors by batch size times action probability;
        zero for unvisited pairs, whose probability may be zero."""
        return jnp.where(
            counts_Nsa > 0,
            errorsums_Esa / (self.batch_size * actionrule_Xsa),
            0.0,
        )

    def update(self, learning_variable, state, action, reward, next_state):
        """Update critic, sums and counts; move the actor after the batch."""
        lv = learning_variable
        error = self.error(lv.qualities_Vs, state, reward, next_state)
        qualities_Vs = lv.qualities_Vs.at[state].add(
            self.critic_learning_rate * error
        )
        errorsums_Esa = lv.errorsums_Esa.at[state, action].add(error)
        counts_Nsa = lv.counts_Nsa.at[state, action].add(1)
        step = lv.step + 1
        batch_end = step == self.batch_size
        batcherrors_Esa = self.batcherrors_Esa(
            errorsums_Esa, counts_Nsa, self.actionrule_Xsa(lv)
        )
        qualities_Qsa = lv.qualities_Qsa + jnp.where(
            batch_end, self.learning_rate * batcherrors_Esa, 0.0
        )
        return SampleBatch(
            qualities_Qsa,
            qualities_Vs,
            jnp.where(batch_end, 0.0, errorsums_Esa),
            jnp.where(batch_end, 0.0, counts_Nsa),
            jnp.where(batch_end, 0, step),
            jnp.where(batch_end, batcherrors_Esa, lv.batcherrors_Esa),
            jnp.where(batch_end, counts_Nsa, lv.batchcounts_Nsa),
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SampleBatchAlgorithm(StateWeightedSampleBatchAlgorithm):
    """Sample-batch algorithm that divides the summed errors of each
    state-action pair by its number of visits in the batch."""

    def batcherrors_Esa(self, errorsums_Esa, counts_Nsa, actionrule_Xsa):
        """Average the errors over the visits; zero for unvisited pairs."""
        return errorsums_Esa / jnp.maximum(1.0, counts_Nsa)


class ActorModel(NamedTuple):
    """Learning variable of the model-based algorithms."""

    qualities_Qsa: jax.Array          # actor
    modeltransitions_Tsas: jax.Array  # estimated transition probabilities
    modelrewards_Rsas: jax.Array      # estimated rewards
    counts_Nsas: jax.Array            # visits of each transition


def initial_actormodel(qualities_Qsa, initial_reward=0.0):
    """Start of a model-based learner: a given actor and no experience."""
    n_states, n_actions = qualities_Qsa.shape
    shape = (n_states, n_actions, n_states)
    return ActorModel(
        qualities_Qsa,
        jnp.full(shape, 1.0 / n_states),
        jnp.full(shape, initial_reward),
        jnp.zeros(shape),
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ModelBasedAlgorithm:
    """Learner that estimates transitions and rewards from its experience."""

    learning_rate: float
    model_learning_rate: float
    discount_factor: float
    choice_intensity: float

    def actionrule_Xsa(self, learning_variable):
        """Return the softmax action rule of the actor."""
        return softmax_actionrule_Xsa(
            learning_variable.qualities_Qsa, self.choice_intensity
        )

    def act(self, learning_variable, state, key):
        """Sample an action from the action rule of the current state."""
        return jax.random.categorical(
            key, self.choice_intensity * learning_variable.qualities_Qsa[state]
        )

    def weights_Ws(self, state, n_states):
        """Return the weight of each state in the actor update: one for all."""
        return jnp.ones(n_states)

    def update_model(self, learning_variable, state, action, reward, next_state):
        """Move the estimates of the observed transition toward it."""
        lv = learning_variable
        n_states = lv.counts_Nsas.shape[0]
        counts_Nsas = lv.counts_Nsas.at[state, action, next_state].add(1)
        rate_T = jnp.maximum(
            self.model_learning_rate, 1 / counts_Nsas[state, action].sum()
        )
        rate_R = jnp.maximum(
            self.model_learning_rate, 1 / counts_Nsas[state, action, next_state]
        )
        Ts_ = lv.modeltransitions_Tsas[state, action]
        modeltransitions_Tsas = lv.modeltransitions_Tsas.at[state, action].add(
            rate_T * (jax.nn.one_hot(next_state, n_states) - Ts_)
        )
        R = lv.modelrewards_Rsas[state, action, next_state]
        modelrewards_Rsas = lv.modelrewards_Rsas.at[
            state, action, next_state
        ].add(rate_R * (reward - R))
        return modeltransitions_Tsas, modelrewards_Rsas, counts_Nsas

    def update(self, learning_variable, state, action, reward, next_state):
        """Update the model, then move the actor by the model's true values."""
        Tsas, Rsas, counts_Nsas = self.update_model(
            learning_variable, state, action, reward, next_state
        )
        actionrule_Xsa = self.actionrule_Xsa(learning_variable)
        Qsa = values_Qsa(Tsas, Rsas, actionrule_Xsa, self.discount_factor)
        Vs = jnp.sum(actionrule_Xsa * Qsa, axis=-1)
        Ws = self.weights_Ws(state, Qsa.shape[0])
        qualities_Qsa = (
            learning_variable.qualities_Qsa
            + self.learning_rate
            * Ws[:, jnp.newaxis]
            * (Qsa - Vs[:, jnp.newaxis])
        )
        return ActorModel(qualities_Qsa, Tsas, Rsas, counts_Nsas)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StateWeightedModelBasedAlgorithm(ModelBasedAlgorithm):
    """Model-based learner that moves the actor in the current state only."""

    def weights_Ws(self, state, n_states):
        """Return one for the current state and zero for the others."""
        return jax.nn.one_hot(state, n_states)



































def joint_transitions_Tss(transitions_Tsaas, actionrule_Xisa):
    """Return the state-to-state transition matrix under a joint action rule."""
    n_agents = actionrule_Xisa.shape[0]
    s, s_ = 0, n_agents + 1
    operands = [transitions_Tsaas, [s, *range(1, n_agents + 1), s_]]
    for j in range(n_agents):
        operands += [actionrule_Xisa[j], [s, j + 1]]  # agent j's action: j + 1
    return jnp.einsum(*operands, [s, s_])


def effective_transitions_Tsas(transitions_Tsaas, actionrule_Xisa, agent):
    """Return the agent's transitions, averaged over the others' action rules."""
    n_agents = actionrule_Xisa.shape[0]
    s, s_ = 0, n_agents + 1
    operands = [transitions_Tsaas, [s, *range(1, n_agents + 1), s_]]
    for j in range(n_agents):
        if j != agent:
            operands += [actionrule_Xisa[j], [s, j + 1]]
    return jnp.einsum(*operands, [s, agent + 1, s_])


def effective_rewards_Rsas(
    transitions_Tsaas, rewards_Risaas, actionrule_Xisa, agent
):
    """Return the agent's mean rewards, averaged over the next state and the
    others' action rules, repeated along a next-state axis."""
    n_agents = actionrule_Xisa.shape[0]
    s, s_ = 0, n_agents + 1
    actions = list(range(1, n_agents + 1))
    operands = [
        transitions_Tsaas,
        [s, *actions, s_],
        rewards_Risaas[agent],
        [s, *actions, s_],
    ]
    for j in range(n_agents):
        if j != agent:
            operands += [actionrule_Xisa[j], [s, j + 1]]
    Rsa = jnp.einsum(*operands, [s, agent + 1])
    n_states = transitions_Tsaas.shape[0]
    return jnp.broadcast_to(Rsa[:, :, jnp.newaxis], Rsa.shape + (n_states,))


def values_Vis(transitions_Tsaas, rewards_Risaas, actionrule_Xisa, discount_factors):
    """Return every agent's true state values under a joint action rule."""
    return jnp.stack(
        [
            values_Vs(
                effective_transitions_Tsas(transitions_Tsaas, actionrule_Xisa, i),
                effective_rewards_Rsas(
                    transitions_Tsaas, rewards_Risaas, actionrule_Xisa, i
                ),
                actionrule_Xisa[i],
                discount_factors[i],
            )
            for i in range(actionrule_Xisa.shape[0])
        ]
    )


def values_Qisa(transitions_Tsaas, rewards_Risaas, actionrule_Xisa, discount_factors):
    """Return every agent's true state-action values under a joint action rule."""
    return jnp.stack(
        [
            values_Qsa(
                effective_transitions_Tsas(transitions_Tsaas, actionrule_Xisa, i),
                effective_rewards_Rsas(
                    transitions_Tsaas, rewards_Risaas, actionrule_Xisa, i
                ),
                actionrule_Xisa[i],
                discount_factors[i],
            )
            for i in range(actionrule_Xisa.shape[0])
        ]
    )


def advantages_Aisa(
    transitions_Tsaas, rewards_Risaas, actionrule_Xisa, discount_factors
):
    """Return every agent's advantage of every action in every state."""
    Qisa = values_Qisa(
        transitions_Tsaas, rewards_Risaas, actionrule_Xisa, discount_factors
    )
    Vis = values_Vis(
        transitions_Tsaas, rewards_Risaas, actionrule_Xisa, discount_factors
    )
    return Qisa - Vis[:, :, jnp.newaxis]


def is_markov_perfect_equilibrium(
    environment, actionrule_Xisa, discount_factors, tolerance=1e-10
):
    """Return whether no agent has an action with positive advantage in any
    state, up to the tolerance."""
    advantages = advantages_Aisa(
        environment.transitions_Tsaas(),
        environment.rewards_Risaas(),
        jnp.asarray(actionrule_Xisa),
        discount_factors,
    )
    return bool(jnp.all(advantages <= tolerance))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StochasticGameEnvironment:
    """A finite stochastic game environment."""

    transition_tensor_Tsaas: jax.Array
    reward_tensor_Risaas: jax.Array
    initial_statedistribution_Ys: jax.Array
    state_labels_s: tuple = field(metadata=dict(static=True))
    action_labels_ia: tuple = field(metadata=dict(static=True))

    def transitions_Tsaas(self):
        """Return the transition tensor."""
        return jnp.asarray(self.transition_tensor_Tsaas)

    def rewards_Risaas(self):
        """Return the reward tensor."""
        return jnp.asarray(self.reward_tensor_Risaas)

    @property
    def n_agents(self):
        return len(self.action_labels_ia)

    @property
    def state_index(self):
        return label_index("StateIndex", self.state_labels_s)

    @property
    def action_index(self):
        return tuple(
            label_index("ActionIndex", labels_a)
            for labels_a in self.action_labels_ia
        )

    def reset(self, key):
        """Draw an initial state from the initial state distribution."""
        initial_statedistribution_Ys = jnp.asarray(
            self.initial_statedistribution_Ys
        )
        n_states = initial_statedistribution_Ys.shape[0]
        return jax.random.choice(key, n_states, p=initial_statedistribution_Ys)

    def step(self, state, joint_action, key):
        """Draw the next state of one transition; return it with all rewards."""
        transitions_Tsaas = self.transitions_Tsaas()
        n_states = transitions_Tsaas.shape[0]
        actions = tuple(joint_action[j] for j in range(self.n_agents))
        next_state = jax.random.choice(
            key, n_states, p=transitions_Tsaas[(state, *actions)]
        )
        rewards_Ri = self.rewards_Risaas()[
            (slice(None), state, *actions, next_state)
        ]
        return next_state, rewards_Ri

    def next_statedistribution_Ys(self, actionrule_Xisa, statedistribution_Ys):
        """Advance the state distribution by one step under a joint action rule."""
        Tss = joint_transitions_Tss(self.transitions_Tsaas(), actionrule_Xisa)
        return statedistribution_Ys @ Tss

    def effective_environment(self, actionrule_Xisa, agent):
        """Return the agent's effective Markov decision process environment."""
        return MarkovDecisionProcessEnvironment(
            effective_transitions_Tsas(
                self.transitions_Tsaas(), actionrule_Xisa, agent
            ),
            effective_rewards_Rsas(
                self.transitions_Tsaas(),
                self.rewards_Risaas(),
                actionrule_Xisa,
                agent,
            ),
            self.initial_statedistribution_Ys,
            self.state_labels_s,
            self.action_labels_ia[agent],
        )


def joint_actionrule_Xisa(learners, learning_variables):
    """Stack the action rules of all learners into one joint action rule."""
    return jnp.stack(
        [
            learner.actionrule_Xsa(learning_variable)
            for learner, learning_variable in zip(learners, learning_variables)
        ]
    )


JointTrajectory = namedtuple(
    "JointTrajectory",
    ["actionrules_Xtisa", "learning_variables", "statedistributions_Yts"],
)

JointRollout = namedtuple(
    "JointRollout",
    [
        "actionrules_Xktisa",
        "learning_variables",
        "states_Skt",
        "actions_Akti",
        "rewards_Rkti",
    ],
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MultiAgentEnvironmentInterface:
    """The multi-agent interface for stochastic games."""

    environment: StochasticGameEnvironment
    dynamics: tuple = None

    def run(self, initial_learning_variables, n_steps):
        """Deterministic run of the learning dynamics held by the interface."""
        if self.dynamics is None:
            raise ValueError("run needs an interface that holds the dynamics")
        dynamics = self.dynamics
        environment = self.environment
        transitions_Tsaas = environment.transitions_Tsaas()
        rewards_Risaas = environment.rewards_Risaas()
        initial_statedistribution_Ys = jnp.asarray(
            environment.initial_statedistribution_Ys
        )

        def loop_body(carry, _):
            learning_variables, statedistribution_Ys = carry
            actionrule_Xisa = joint_actionrule_Xisa(dynamics, learning_variables)
            next_learning_variables = tuple(
                learner.update(
                    learning_variable,
                    effective_transitions_Tsas(
                        transitions_Tsaas, actionrule_Xisa, i
                    ),
                    effective_rewards_Rsas(
                        transitions_Tsaas, rewards_Risaas, actionrule_Xisa, i
                    ),
                    statedistribution_Ys,
                )
                for i, (learner, learning_variable) in enumerate(
                    zip(dynamics, learning_variables)
                )
            )
            next_statedistribution_Ys = environment.next_statedistribution_Ys(
                actionrule_Xisa, statedistribution_Ys
            )
            record = (
                joint_actionrule_Xisa(dynamics, next_learning_variables),
                next_learning_variables,
                next_statedistribution_Ys,
            )
            return (next_learning_variables, next_statedistribution_Ys), record

        initial_learning_variables = tuple(initial_learning_variables)
        carry = (initial_learning_variables, initial_statedistribution_Ys)
        _, (actionrules, learning_variables, statedistributions) = jax.lax.scan(
            loop_body, carry, length=n_steps
        )
        return JointTrajectory(
            prepend(
                joint_actionrule_Xisa(dynamics, initial_learning_variables),
                actionrules,
            ),
            prepend(initial_learning_variables, learning_variables),
            prepend(initial_statedistribution_Ys, statedistributions),
        )

    def run_algorithmic(
        self,
        algorithms,
        initial_learning_variables,
        n_steps,
        key,
        n_members,
        record_interval=1,
    ):
        """Sampled rollouts of an ensemble of learning algorithms, one per agent."""
        if n_steps % record_interval != 0:
            raise ValueError("n_steps must be a multiple of record_interval")
        environment = self.environment
        n_agents = len(algorithms)

        def loop_body(carry, _):
            learning_variables, state, key = carry
            keys = jax.random.split(key, n_agents + 2)
            key, agent_keys, environment_key = keys[0], keys[1:-1], keys[-1]
            joint_action = jnp.stack(
                [
                    algorithm.act(learning_variable, state, agent_key)
                    for algorithm, learning_variable, agent_key in zip(
                        algorithms, learning_variables, agent_keys
                    )
                ]
            )
            next_state, rewards_Ri = environment.step(
                state, joint_action, environment_key
            )
            next_learning_variables = tuple(
                algorithm.update(
                    learning_variable,
                    state,
                    joint_action[i],
                    rewards_Ri[i],
                    next_state,
                )
                for i, (algorithm, learning_variable) in enumerate(
                    zip(algorithms, learning_variables)
                )
            )
            return (
                (next_learning_variables, next_state, key),
                (joint_action, rewards_Ri),
            )

        def record_body(carry, _):
            carry, (joint_actions, rewards) = jax.lax.scan(
                loop_body, carry, length=record_interval
            )
            learning_variables, state, _ = carry
            record = (
                joint_actionrule_Xisa(algorithms, learning_variables),
                learning_variables,
                state,
                joint_actions[-1],
                rewards[-1],
            )
            return carry, record

        initial_learning_variables = tuple(initial_learning_variables)

        def run_member(member_index):
            member_key = jax.random.fold_in(key, member_index)
            reset_key, member_key = jax.random.split(member_key)
            initial_state = environment.reset(reset_key)
            carry = (initial_learning_variables, initial_state, member_key)
            _, (actionrules, learning_variables, states, actions, rewards) = (
                jax.lax.scan(
                    record_body, carry, length=n_steps // record_interval
                )
            )
            return JointRollout(
                prepend(
                    joint_actionrule_Xisa(
                        algorithms, initial_learning_variables
                    ),
                    actionrules,
                ),
                prepend(initial_learning_variables, learning_variables),
                prepend(initial_state, states),
                actions,
                rewards,
            )

        return jax.vmap(run_member)(jnp.arange(n_members))


@dataclass(frozen=True, kw_only=True)
class EcologicalTippingEnvironment(StochasticGameEnvironment):
    """The ecological tipping game of two farmers on a shared environment."""

    collapse_leverage: float
    recovery_probability: float
    reward_intensify: float
    reward_conserve: float
    reward_degraded: float
    initial_statedistribution_Ys: tuple = (1.0, 0.0)
    state_labels_s: tuple = ("prsp", "dgrd")
    action_labels_ia: tuple = (
        ("conserve", "intensify"),
        ("conserve", "intensify"),
    )
    transition_tensor_Tsaas: None = field(default=None, init=False)
    reward_tensor_Risaas: None = field(default=None, init=False)

    def transitions_Tsaas(self):
        """Return the transition tensor, axes (state, action 1, action 2, next state)."""
        n_intensifiers_aa = jnp.array([[0, 1], [1, 2]])
        collapse_aa = self.collapse_leverage * n_intensifiers_aa / 2
        recovery = self.recovery_probability
        prosperous_aas = jnp.stack([1 - collapse_aa, collapse_aa], axis=-1)
        degraded_aas = jnp.stack(
            [jnp.full((2, 2), recovery), jnp.full((2, 2), 1 - recovery)],
            axis=-1,
        )
        return jnp.stack([prosperous_aas, degraded_aas])

    def rewards_Risaas(self):
        """Return the reward tensor, axes (agent, state, action 1, action 2, next state)."""
        own_reward_a = jnp.array([self.reward_conserve, self.reward_intensify])
        stay_iaa = jnp.stack(
            [
                jnp.tile(own_reward_a[:, jnp.newaxis], (1, 2)),  # agent 1
                jnp.tile(own_reward_a[jnp.newaxis, :], (2, 1)),  # agent 2
            ]
        )
        degraded_iaa = jnp.full((2, 2, 2), self.reward_degraded)
        prosperous_iaas = jnp.stack([stay_iaa, degraded_iaa], axis=-1)
        degraded_iaas = jnp.stack([degraded_iaa, degraded_iaa], axis=-1)
        return jnp.stack([prosperous_iaas, degraded_iaas], axis=1)


jax.tree_util.register_dataclass(
    EcologicalTippingEnvironment,
    data_fields=[
        "collapse_leverage",
        "recovery_probability",
        "reward_intensify",
        "reward_conserve",
        "reward_degraded",
        "initial_statedistribution_Ys",
    ],
    meta_fields=["state_labels_s", "action_labels_ia"],
)


def pure_actionrule_Xisa(environment, actions):
    """Return the joint action rule that plays the given action of each agent
    in the prosperous state, and both actions equally often in the degraded state."""
    prosperous = environment.state_index.prsp
    actionrule_Xisa = jnp.full((2, 2, 2), 0.5)
    for i, action in enumerate(actions):
        actionrule_Xisa = actionrule_Xisa.at[i, prosperous].set(
            jnp.eye(2)[action]
        )
    return actionrule_Xisa


def effective_game_values_Vaa(environment, discount_factor):
    """Return agent 1's true value in the prosperous state under each pure
    joint action rule, indexed by agent 1's and agent 2's action."""
    prosperous = environment.state_index.prsp
    return jnp.array(
        [
            [
                values_Vis(
                    environment.transitions_Tsaas(),
                    environment.rewards_Risaas(),
                    pure_actionrule_Xisa(environment, (a1, a2)),
                    [discount_factor, discount_factor],
                )[0, prosperous]
                for a2 in range(2)
            ]
            for a1 in range(2)
        ]
    )


REGIMES = {  # (collective optimum, greed, fear): name of the effective game
    (True, True, True): "Prisoner's Dilemma",
    (True, True, False): "Chicken",
    (True, False, True): "Stag Hunt",
    (True, False, False): "conservation harmony",
    (False, True, True): "intensification harmony",
}


def regime_conditions(values_Vaa):
    """Return the conditions collective optimum, greed and fear."""
    conserve, intensify = 0, 1
    V = values_Vaa
    return (
        V[conserve, conserve] > V[intensify, intensify],
        V[intensify, conserve] > V[conserve, conserve],
        V[conserve, intensify] < V[intensify, intensify],
    )


@dataclass(frozen=True, kw_only=True)
class MemoryOnePrisonersDilemmaEnvironment(StochasticGameEnvironment):
    """The donation game between two agents, with the last joint action as
    the state."""

    benefit: float
    cost: float
    initial_statedistribution_Ys: tuple = (1.0, 0.0, 0.0, 0.0)
    state_labels_s: tuple = ("CC", "CD", "DC", "DD")
    action_labels_ia: tuple = (
        ("cooperate", "defect"),
        ("cooperate", "defect"),
    )
    transition_tensor_Tsaas: None = field(default=None, init=False)
    reward_tensor_Risaas: None = field(default=None, init=False)

    def transitions_Tsaas(self):
        """Return the transition tensor, axes (state, action 1, action 2, next state)."""
        next_state_aa = jnp.array([[0, 1], [2, 3]])  # 2 * action 1 + action 2
        next_state_aas = jax.nn.one_hot(next_state_aa, 4)
        return jnp.broadcast_to(next_state_aas, (4, 2, 2, 4))

    def rewards_Risaas(self):
        """Return the reward tensor, axes (agent, state, action 1, action 2, next state)."""
        b, c = self.benefit, self.cost
        reward_aa = jnp.array(
            [
                [b - c, -c],  # own action, other's action
                [b, 0.0],
            ]
        )
        rewards_iaa = jnp.stack(
            [
                reward_aa,    # agent 1: rows are its actions
                reward_aa.T,  # agent 2: columns are its actions
            ]
        )
        return jnp.broadcast_to(
            rewards_iaa[:, jnp.newaxis, :, :, jnp.newaxis], (2, 4, 2, 2, 4)
        )


jax.tree_util.register_dataclass(
    MemoryOnePrisonersDilemmaEnvironment,
    data_fields=["benefit", "cost", "initial_statedistribution_Ys"],
    meta_fields=["state_labels_s", "action_labels_ia"],
)


C, D = 0, 1  # cooperate, defect
NAMED_STRATEGIES = {  # per agent: one action in each state CC, CD, DC, DD
    "ALLD": ((D, D, D, D), (D, D, D, D)),
    "ALLC": ((C, C, C, C), (C, C, C, C)),
    "Grim": ((C, D, D, D), (C, D, D, D)),
    "TFT": ((C, D, C, D), (C, C, D, D)),
    "WSLS": ((C, D, D, C), (C, D, D, C)),
}


def named_actionrule_Xisa(name):
    """Return the joint action rule of a named memory-one strategy."""
    return jax.nn.one_hot(jnp.array(NAMED_STRATEGIES[name]), 2)


def strategy_name(actionrule_Xisa, tolerance=0.01):
    """Return the name of the named strategy within the tolerance of the
    joint action rule in every entry, or 'other'."""
    for name in NAMED_STRATEGIES:
        if (
            jnp.abs(actionrule_Xisa - named_actionrule_Xisa(name)).max()
            < tolerance
        ):
            return name
    return "other"


def latin_hypercube(key, n_samples, n_dimensions):
    """Return n_samples points in the unit cube, one in each of the n_samples
    equal intervals of every coordinate. Axes (sample, coordinate)."""
    permutation_key, offset_key = jax.random.split(key)
    coordinate_keys = jax.random.split(permutation_key, n_dimensions)
    intervals_kd = jax.vmap(
        lambda k: jax.random.permutation(k, n_samples)
    )(coordinate_keys).T
    offsets_kd = jax.random.uniform(offset_key, (n_samples, n_dimensions))
    return (intervals_kd + offsets_kd) / n_samples