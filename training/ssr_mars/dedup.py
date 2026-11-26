"""One owner for an entire group-scoped search pipeline, including retries."""
import threading
from collections import Counter
from concurrent.futures import Future


class SingleFlight:
    def __init__(self):
        self.lock = threading.Lock()
        self.entries = {}
        self.stats = Counter()

    def run(self, key, work):
        with self.lock:
            self.stats['logical_requests'] += 1
            future = self.entries.get(key)
            owner = future is None
            if owner:
                future = self.entries[key] = Future()
                self.stats['leaders'] += 1
            else:
                self.stats['completed_hits' if future.done() else 'inflight_joins'] += 1
        if owner:
            try:
                future.set_result(work())
            except BaseException as error:
                # Failed results remain group-scoped: waiters do not amplify retries.
                with self.lock:
                    self.stats['failures'] += 1
                future.set_exception(error)
        return future.result()
