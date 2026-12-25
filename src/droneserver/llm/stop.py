"""Stopping a trial, or the whole run, by hand - without abandoning the aircraft.

**Who this is for:** anyone who has to press Ctrl-C while a model is flying.

* **Ctrl-C once** stops the trial being flown. The request to the model is
  cancelled, the aircraft is landed, the trial is saved as STOPPED with
  everything it had recorded, and the next trial starts.
* **Ctrl-C again** during the same trial ends the run once that is done.
* **SIGTERM** (``kill``, or ``timeout`` in the wrapper scripts) does both at
  once: land, save, end the run.

A signal only ever interrupts the wait for the *model* (or for one of its tool
calls). It never cancels the harness's own landing, which used to be what a
second Ctrl-C did: the process exited with the aircraft still armed.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import time
from collections.abc import Callable, Iterator

#: How long a tool call already on its way to the aircraft may keep running
#: after a stop. Cancelling it at once could leave the server about to send a
#: takeoff *after* our land; ten seconds is ample for a command to have gone
#: out, and short next to the minutes some tools spend watching the result.
TOOL_GRACE_S = 10.0

#: One key press can arrive more than once: ``timeout`` and ``uv`` both pass on
#: a signal the harness was also sent directly, and on a busy machine the copies
#: can be seconds apart. No time window tells a late copy from a second press,
#: so the wrapper scripts, which see each press once, add a byte to this file
#: per press and the harness goes by the count (see scripts/harness_signals.sh).
PRESS_FILE_ENV = "HARNESS_PRESS_FILE"

#: Without a wrapper there is nothing to count by, and little to pass on copies.
#: Closer together than this is the same press.
SAME_PRESS_S = 0.5


class TrialStopped(Exception):
    """The operator stopped this trial. Not an error, and not a model result."""


class StopControl:
    """What the operator has asked for, and what may be interrupted for it."""

    def __init__(self) -> None:
        #: Stop the current trial. Cleared when the next one starts.
        self.stop_trial = False
        #: End the run once the current trial has landed and been saved.
        self.end_run = False
        self.reason = ""
        self._in_trial = False
        self._last_press = float("-inf")
        self._press_file = os.environ.get(PRESS_FILE_ENV, "")
        self._presses_seen = 0
        self._interrupt: Callable[[], None] | None = None

    def new_trial(self) -> None:
        self._in_trial = True
        if not self.end_run:
            self.stop_trial, self.reason = False, ""

    def on_sigint(self) -> None:
        for _ in range(self._new_presses()):
            self._request("Ctrl-C", end_run=self.stop_trial or not self._in_trial)

    def _new_presses(self) -> int:
        """How many key presses this SIGINT stands for. 0 = a copy of one already seen."""
        with contextlib.suppress(OSError):
            if self._press_file and (counted := os.path.getsize(self._press_file)):
                new, self._presses_seen = counted - self._presses_seen, counted
                return new
        now = time.monotonic()
        same, self._last_press = now - self._last_press < SAME_PRESS_S, now
        return 0 if same else 1

    def on_sigterm(self) -> None:
        self._request("SIGTERM", end_run=True)

    def _request(self, source: str, end_run: bool) -> None:
        first = not self.stop_trial
        self.stop_trial = True
        self.end_run = self.end_run or end_run
        if first:
            self.reason = f"stopped by hand ({source})"
            if self._interrupt is not None:
                self._interrupt()
        with contextlib.suppress(OSError):  # whatever was reading our output may be gone
            print(
                f"SIGNAL {source}: landing and saving this trial, then ending the run"
                if self.end_run
                else f"SIGNAL {source}: landing and saving this trial, then starting the next. "
                f"Press Ctrl-C again to end the run instead",
                flush=True,
            )

    def raise_if_stopped(self) -> None:
        if self.stop_trial:
            raise TrialStopped(self.reason)

    @contextlib.contextmanager
    def interruptible(self, grace_s: float = 0.0) -> Iterator[None]:
        """Let a stop cancel the ``await`` inside, and turn that into :class:`TrialStopped`.

        Only a cancellation issued here is absorbed. Any other one - an MCP
        transport cancelling its owner, say - passes through untouched.
        """
        self.raise_if_stopped()
        task = asyncio.current_task()
        assert task is not None
        loop = asyncio.get_running_loop()
        timer: asyncio.TimerHandle | None = None
        cancelled = False

        def cancel() -> None:
            nonlocal cancelled
            cancelled = True
            task.cancel()

        def interrupt() -> None:
            nonlocal timer
            timer = loop.call_later(grace_s, cancel)

        self._interrupt = interrupt
        try:
            yield
        except asyncio.CancelledError:
            if not cancelled:
                raise
            raise TrialStopped(self.reason) from None
        finally:
            self._interrupt = None
            if timer is not None:
                timer.cancel()
            if cancelled:
                task.uncancel()

    @contextlib.contextmanager
    def handle_signals(self) -> Iterator[None]:
        """Route SIGINT and SIGTERM here for as long as the run lasts."""
        loop = asyncio.get_running_loop()
        handlers = {signal.SIGINT: self.on_sigint, signal.SIGTERM: self.on_sigterm}
        for number, handler in handlers.items():
            loop.add_signal_handler(number, handler)
        try:
            yield
        finally:
            for number in handlers:
                loop.remove_signal_handler(number)
