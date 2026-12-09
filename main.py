"""Run the SCRAP model for the cases reported in the paper.

    python main.py                      all 19 runs, one after another
    python main.py S03                  the reference case only
    python main.py S03 Ore_low          selected runs
    python main.py --group h2price      one group (scrap, h2price, oreprice, window, quality)
    python main.py --list               list the runs and exit

Each run writes its results to results/<code>/ and overwrites what is there.
The published runs took 0.5-2 h each on a workstation (Window_1yr: 6 h), about
26 h for all 19. Their results are already included in results/, so
plots.ipynb works without solving anything.
"""


import argparse
import os
import sys
import traceback
from datetime import datetime

from scenarios import GROUPS, RUNS

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def list_runs():
    print(f"{'code':<20}{'group':<10}description")
    print('-' * 78)
    for code, run in RUNS.items():
        print(f"{code:<20}{run['group']:<10}{run['description']}")


def main():
    parser = argparse.ArgumentParser(description='Run the SCRAP model for the cases in the paper.')
    parser.add_argument('codes', nargs='*', metavar='CODE', help='run codes, e.g. S03 Ore_low')
    parser.add_argument('--group', choices=sorted(GROUPS), help='run every code in one group')
    parser.add_argument('--list', action='store_true', help='list all runs and exit')
    args = parser.parse_args()

    if args.list:
        list_runs()
        return 0

    codes = GROUPS[args.group] if args.group else (args.codes or list(RUNS))
    unknown = [c for c in codes if c not in RUNS]
    if unknown:
        raise SystemExit(f"Unknown run code(s): {', '.join(unknown)}. Use --list to see all runs.")

    # Imported here so that --list does not have to load the input data
    import model

    summary = []
    for i, code in enumerate(codes, 1):
        run = RUNS[code]
        results_dir = os.path.join(RESULTS_DIR, code)
        start = datetime.now()
        print(f"\n{'=' * 78}\nRun {i}/{len(codes)}: {code} - {run['description']}\n{'=' * 78}")
        try:
            m = model.build_model(run)
            solution = model.solve_model(m, run, results_dir)
            if model.is_feasible(solution):
                model.save_results(m, results_dir)
            status = model.save_status(run, results_dir, start, solution, m)
        except Exception as e:
            traceback.print_exc()
            status = model.save_status(run, results_dir, start, error=e)
        summary.append(status)
        print(f"{code}: {status['status']} after {status['elapsed_seconds'] / 3600:.1f} h")

    print(f"\n{'code':<20}{'status':<12}{'hours':>7}{'objective':>16}")
    for s in summary:
        obj = s.get('objective_value')
        obj = f'{obj:,.0f}' if obj is not None else '-'
        print(f"{s['code']:<20}{s['status']:<12}{s['elapsed_seconds'] / 3600:>7.1f}{obj:>16}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
