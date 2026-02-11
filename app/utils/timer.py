import time
from contextlib import contextmanager

class Timer:
    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.duration_ms = 0

    def start(self):
        self.start_time = time.perf_counter()

    def stop(self):
        self.end_time = time.perf_counter()
        self.duration_ms = (self.end_time - self.start_time) * 1000
        return self.duration_ms

    @property
    def elapsed_ms(self):
        if self.start_time is None:
            return 0
        current = time.perf_counter()
        return (current - self.start_time) * 1000

@contextmanager
def measure_time():
    timer = Timer()
    timer.start()
    try:
        yield timer
    finally:
        timer.stop()
