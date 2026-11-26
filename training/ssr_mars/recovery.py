"""Bounded recovery of persistent auxiliary services."""
import os
import signal


class AuxiliaryRecovery:
    def __init__(self, limit=6):
        self.limit = limit
        self.attempts = {}

    def recover(self, role, process, launch):
        if process.poll() is None:
            return process
        count = self.attempts.get(role, 0)
        if role not in ('summary', 'judge') or count >= self.limit:
            raise RuntimeError(f'{role} exited {process.returncode}; recovery budget exhausted or service is not restartable')
        self.attempts[role] = count + 1
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        print(f'Restarting {role}: attempt {count + 1}/{self.limit}', flush=True)
        return launch()
