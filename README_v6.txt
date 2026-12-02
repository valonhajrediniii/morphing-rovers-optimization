TAMRO v6 LONG RUN - ESA SpOC-2 Morphing Rovers

Starting point: verified TAMRO v5.6 (3.998486280).

Commands from project root in Git Bash, Python 3.12 venv active:
  python -m py_compile solution/tamro_v6.py run_v6.py
  python run_v6.py --rounds 1 --trials 18 --finalists 4 --seed 2043 --target 3.9
  python run_v6.py --rounds 40 --trials 40 --finalists 8 --target 3.9 --max-hours 4

Full fitness in 30 ESA scenarios always decides whether to accept a record.
Partial quick/balanced scores are only screening proxies.

Restarting reruns incomplete rounds, but retains the most recent verified best.
State and best saved to solution/results/tamro_v6_state.npz and tamro_v6_best.npy.
Never delete solution/results before resuming. The original v5.6 checkpoint is untouched.
--max-hours is approximate: it checks after each complete round, not hard kill.
You can interrupt Ctrl+C, and resume with the same command.
Do not commit experimental results until official independent re-verification.
