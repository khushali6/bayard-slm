"""Entry point: python -m slm <command> ...

Commands:
  run        predictions for a jsonl file (the official test command)
  eval       score predictions against gold (Part 3 / Part 5 numbers with 95% CIs)
  loadtest   300-chat load test of the engine (Part 5)
  crossover  measure from which chat length reading ROM beats recomputing (Part 4 step 8)
  demo       pick 5 random test examples and answer them live (demo video)
"""
import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    cmd, argv = sys.argv[1], sys.argv[2:]
    if cmd == "run":
        from .infer.run import main as m
    elif cmd == "eval":
        from .eval.evaluate import main as m
    elif cmd == "loadtest":
        from .engine.loadtest import main as m
    elif cmd == "crossover":
        from .engine.crossover import main as m
    elif cmd == "demo":
        from .eval.demo import main as m
    else:
        raise SystemExit(f"unknown command {cmd!r}\n{__doc__}")
    m(argv)


if __name__ == "__main__":
    main()
