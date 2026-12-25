# Sourced by the wrapper scripts. Runs the LLM harness under a time limit so
# that Ctrl-C, SIGTERM and the time limit itself all reach it, and it can land
# the aircraft before it goes (see src/droneserver/llm/stop.py).
#
#   run_harness LIMIT_S GREP_PATTERN <run_llm_missions.py arguments>
#
# Returns the harness's exit code: 124 if the limit was reached, 6 if the
# operator ended the run (the caller should stop its campaign too).
#
# Four things a plain `timeout N harness | grep PATTERN` gets wrong:
#   * `timeout` puts the harness in its own process group, so Ctrl-C at the
#     terminal never reaches it. The signal is sent to that group from here.
#   * the same Ctrl-C kills `grep`, and the harness then fails on its next line
#     of output with the aircraft in the air. The filter ignores both signals.
#   * `timeout` and `uv` pass signals on, so one Ctrl-C reaches the harness
#     several times, late on a busy machine. Each real press is counted in
#     HARNESS_PRESS_FILE, and the harness goes by that.
#   * SIGTERM to a wrapper kills only the wrapper, and the harness flies on.
#
# Do NOT add --kill-after to `timeout`. It starts counting at the first signal
# of any kind, so one Ctrl-C to skip a trial would kill the run mid-flight later
# on. Without it `timeout` waits as long as the landing takes.
HARNESS_CMD="${HARNESS_CMD:-/root/.local/bin/uv run python scripts/run_llm_missions.py}"

run_harness() {
  local limit="$1" pattern="$2" pid filter rc again terminated=""
  shift 2
  export HARNESS_PRESS_FILE; HARNESS_PRESS_FILE=$(mktemp)
  exec 3> >(trap '' INT TERM; exec grep --line-buffered -E -A2 "$pattern|CUTOFF |STOPPED |SIGNAL |not in that rate")
  filter=$!
  # shellcheck disable=SC2086  # HARNESS_CMD is a command line, split on purpose
  PYTHONUNBUFFERED=1 timeout "$limit" $HARNESS_CMD "$@" >&3 2>&1 3>&- &
  pid=$!
  trap 'printf x >> "$HARNESS_PRESS_FILE"; kill -INT -- "-$pid" 2>/dev/null' INT
  trap 'terminated=1; kill -TERM -- "-$pid" 2>/dev/null' TERM
  exec 3>&-
  # A trapped signal interrupts `wait`, so wait again until it has really gone.
  while wait "$pid"; rc=$?; [ "$rc" -gt 128 ] && kill -0 "$pid" 2>/dev/null; do :; done
  if [ "$rc" -gt 128 ]; then  # it may have gone between the two checks above
    wait "$pid" 2>/dev/null; again=$?
    [ "$again" != 127 ] && rc=$again
  fi
  wait "$filter" 2>/dev/null  # let the last lines out before the caller prints
  trap - INT TERM
  rm -f "$HARNESS_PRESS_FILE"
  [ -n "$terminated" ] && return 6
  return "$rc"
}
