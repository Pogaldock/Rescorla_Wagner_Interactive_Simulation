"""
Rescorla-Wagner model helpers

Provides functions to update associative strength using the Rescorla-Wagner rule
and to simulate a sequence of trials with different reward schedules.
"""
from typing import List, Tuple, Optional
import random


def rescorla_wagner_update(V_t: float, reward_t: float, learning_rate: float = 0.1) -> float:
    """Update rule for the Rescorla-Wagner model.

    Args:
        V_t: associative strength at time t
        reward_t: reward at time t (usually 0 or 1)
        learning_rate: learning rate (alpha)

    Returns:
        V_{t+1}
    """
    prediction_error = reward_t - V_t
    V_t_plus_one = V_t + learning_rate * prediction_error
    return V_t_plus_one



def build_reward_schedule(n_trials: int, schedule_type: str = "random", **kwargs) -> List[int]:
    """Create a reward sequence for n_trials with a few schedule options.

    schedule_type:
        - 'random': Bernoulli with p=reward_probability (kwargs: reward_probability)
        - 'fixed': repeat a provided pattern (kwargs: pattern as list/str like '1,0,1')
        - 'block': alternate blocks of rewarded/unrewarded with block_size (kwargs: block_size, start_rewarded True/False)
        - 'none': all zeros
        - 'all': all ones
    """
    if schedule_type == "random":
        p = float(kwargs.get("reward_probability", 0.5))
        seed = kwargs.get("seed", None)
        if seed is not None:
            random.seed(seed)
        return [1 if random.random() < p else 0 for _ in range(n_trials)]

    if schedule_type == "fixed":
        patt = kwargs.get("pattern", None)
        if patt is None:
            raise ValueError("pattern is required for fixed schedule")
        if isinstance(patt, str):
            pattern = [int(x.strip()) for x in patt.split(",") if x.strip()]
        else:
            pattern = list(patt)
        if len(pattern) == 0:
            raise ValueError("pattern cannot be empty")
        return [pattern[i % len(pattern)] for i in range(n_trials)]

    if schedule_type == "block":
        block_size = int(kwargs.get("block_size", 5))
        start_rewarded = bool(kwargs.get("start_rewarded", True))
        seq = []
        rewarded = start_rewarded
        while len(seq) < n_trials:
            seq.extend([1 if rewarded else 0] * block_size)
            rewarded = not rewarded
        return seq[:n_trials]

    if schedule_type == "none":
        return [0] * n_trials

    if schedule_type == "all":
        return [1] * n_trials

    raise ValueError("Unknown schedule type: {}".format(schedule_type))



def simulate_rescorla_wagner(n_trials: int = 50,
                             learning_rate: float = 0.1,
                             initial_V: float = 0.0,
                             reward_schedule: Optional[List[int]] = None,
                             schedule_type: str = "random",
                             schedule_kwargs: Optional[dict] = None,
                             seed: Optional[int] = None) -> Tuple[List[float], List[int], List[float]]:
    """Simulate the Rescorla-Wagner model over n_trials.

    Returns:
        V_values: list of associative strengths after each trial
        rewards: list of reward (0/1) per trial
        prediction_errors: list of prediction errors per trial
    """
    if schedule_kwargs is None:
        schedule_kwargs = {}

    if reward_schedule is None:
        rewards = build_reward_schedule(n_trials, schedule_type=schedule_type, seed=seed, **schedule_kwargs)
    else:
        # Use the provided reward schedule; trim/pad as necessary
        rewards = list(reward_schedule)
        if len(rewards) < n_trials:
            # pad with zeros
            rewards = (rewards * ((n_trials // len(rewards)) + 1))[:n_trials]
        else:
            rewards = rewards[:n_trials]

    V_values = []
    prediction_errors = []
    V = float(initial_V)

    for reward in rewards:
        pred_error = reward - V
        V = rescorla_wagner_update(V, reward, learning_rate)
        V_values.append(V)
        prediction_errors.append(pred_error)

    return V_values, rewards, prediction_errors
