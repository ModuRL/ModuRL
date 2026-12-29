import time
from collections import defaultdict
from functools import wraps


class PhaseTimer:
    def __init__(self, synchronize, mode="synchronized"):
        self.synchronize = synchronize
        self.cuda = None
        if mode == "gpu-timeline":
            from torch import cuda

            self.cuda = cuda
        self.active = False
        self.seconds = defaultdict(float)
        self.children = []

    def start_window(self):
        if self.cuda is not None:
            self.cuda.check_error(self.cuda.cudart().cudaProfilerStart())
            self.cuda.nvtx.range_push("modurl.phase.measured")
        self.active = True

    def end_window(self):
        self.active = False
        if self.cuda is not None:
            try:
                self.synchronize()
                return time.perf_counter()
            finally:
                self.cuda.nvtx.range_pop()
                self.cuda.check_error(self.cuda.cudart().cudaProfilerStop())
        return None

    def wrap(self, name, function):
        @wraps(function)
        def timed(*args, **kwargs):
            if not self.active:
                return function(*args, **kwargs)
            if self.cuda is None:
                self.synchronize()
            else:
                self.cuda.nvtx.range_push(f"modurl.phase.{name}")
            start = time.perf_counter()
            self.children.append(0.0)
            try:
                return function(*args, **kwargs)
            finally:
                if self.cuda is None:
                    self.synchronize()
                else:
                    self.cuda.nvtx.range_pop()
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
