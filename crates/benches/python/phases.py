import time
from collections import defaultdict
from functools import wraps


class PhaseTimer:
    def __init__(self, synchronize):
        self.synchronize = synchronize
        self.active = False
        self.seconds = defaultdict(float)
        self.children = []

    def wrap(self, name, function):
        @wraps(function)
        def timed(*args, **kwargs):
            if not self.active:
                return function(*args, **kwargs)
            self.synchronize()
            start = time.perf_counter()
            self.children.append(0.0)
            try:
                return function(*args, **kwargs)
            finally:
                self.synchronize()
                elapsed = time.perf_counter() - start
                self.seconds[name] += max(0.0, elapsed - self.children.pop())
                if self.children:
                    self.children[-1] += elapsed

        return timed


def instrument(timer, name, function):
    return function if timer is None else timer.wrap(name, function)


def instrument_sb3(timer, model, ppo=False):
    if timer is None:
        return
    model.benchmark_phase_timer = timer
    env = model.get_env()
    env.step = timer.wrap("env_step", env.step)
    model.train = timer.wrap("learner_other" if ppo else "learner", model.train)
    if ppo:
        model.collect_rollouts = timer.wrap("rollout", model.collect_rollouts)
        buffer = model.rollout_buffer
        buffer.compute_returns_and_advantage = timer.wrap("advantage", buffer.compute_returns_and_advantage)
        predict = model.policy.predict_values
        bootstrap = timer.wrap("advantage", predict)
        model.policy.predict_values = lambda obs: bootstrap(obs) if buffer.full else predict(obs)
