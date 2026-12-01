#!/bin/sh
# Runs `understudy serve`. Without --bind, it listens on 0.0.0.0:8787 only when a listener key is required
# (--require-key-env); otherwise on 127.0.0.1:8787, which a published port cannot reach, and it says so. Pass
# --bind 0.0.0.0:8787 to listen on every interface without a listener key.
# A first argument of -V, --version, -h, --help, or a subcommand runs the binary with the arguments unchanged
# (`serve` still gets the default --bind).
has_flag() {
  flag="$1"
  shift
  for a in "$@"; do
    case "$a" in
      "$flag"|"$flag"=*) return 0 ;;
    esac
  done
  return 1
}
serve() {
  if has_flag --bind "$@"; then exec understudy serve "$@"; fi
  if has_flag --require-key-env "$@"; then exec understudy serve --bind 0.0.0.0:8787 "$@"; fi
  echo "understudy: no --require-key-env, so listening on 127.0.0.1:8787 inside the container (unreachable through a published port)." >&2
  echo "understudy: set a listener key with --require-key-env VAR, or pass --bind 0.0.0.0:8787 to accept unauthenticated requests." >&2
  exec understudy serve --bind 127.0.0.1:8787 "$@"
}
case "${1:-}" in
  serve)
    shift
    serve "$@" ;;
  -V|--version|-h|--help|replay|judge|train|model|status|demo|help)
    exec understudy "$@" ;;
esac
serve "$@"
