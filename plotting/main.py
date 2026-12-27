"""
Loads the results once and writes paper figures to figures/.

    python main.py                                    # all 15 paper figures on g.DATASETS
    PLOTS=main python main.py                         # main paper figures only (all|main|appendix|ablation)
    python main.py --plots appendix                   # same via CLI flag
    DATASETS=paper python main.py                     # MS MARCO + SciFact only
    RESULTS_DIR=/some/other/dir python main.py        # override results root
"""

import argparse
import os

import best_configs
import globals as g
import load_results
import plot_bins_ablation_grid
import plot_bins_ablation_split
import plot_bins_ablation_stacked
import plot_bins_vec_db
import plot_dataset_costs
import plot_fixed_dbsize_bars
import plot_fixed_fraction
import plot_fixed_mrr
import plot_fixed_recall
import plot_fixed_storage
import plot_pareto_single
import plot_pareto_sweep
import plot_pareto_vs_latency
import plot_query_terms
import plot_tree_stages

VALID_GROUPS = ('all', 'main', 'appendix', 'ablation')


def run(group='all'):
    if group not in VALID_GROUPS:
        raise ValueError(f"PLOTS={group!r}: expected one of {', '.join(VALID_GROUPS)}")

    g.setup_logging()
    g.setup_style()
    g.INCLUDE_PREPROC = True

    data = load_results.load_results(g.RESULTS_DIR)
    best_configs.best_configs(data)

    if group in ('all', 'main'):
        plot_pareto_single.make_plots(data, datasets=['msmarco'])
        plot_pareto_vs_latency.make_plots(load_results.with_server_time(data))
        plot_pareto_sweep.make_plots(data, score='mrr')
        plot_fixed_dbsize_bars.make_plots(data)

    if group in ('all', 'appendix'):
        plot_fixed_storage.make_plots(data)
        plot_dataset_costs.make_plots(data)
        plot_fixed_mrr.make_plots(data)
        plot_fixed_recall.make_plots(data)
        plot_fixed_fraction.make_plots(data)
        plot_pareto_sweep.make_plots(data, score='recall')

    if group in ('all', 'ablation'):
        plot_bins_ablation_stacked.plot_bins_ablation_stacked(data)
        plot_query_terms.make_plots(data)
        plot_bins_ablation_grid.make_plots(data)
        plot_bins_ablation_split.make_plots(data)
        plot_bins_vec_db.make_plots(data)
        plot_tree_stages.make_plots(data)

    print(f"Done, figures in {g.FIGURE_DIR}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plots', default=os.environ.get('PLOTS', 'all'), choices=VALID_GROUPS,
                    help='Which figure group to generate (default: $PLOTS or all)')
    args = ap.parse_args()
    run(args.plots)
