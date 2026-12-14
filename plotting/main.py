"""
Loads the results once and writes every figure to figures/. Comment out a line
to skip a figure; each plot file also runs on its own (python plot_db_size.py).

    python main.py                         # g.DATASETS, by default all of them (g.ALL_DATASETS)
    DATASETS=paper python main.py          # MS MARCO + SciFact only
    DATASETS=new python main.py            # nq, fever, msmarco-v2-25m / -50m / full
    DATASETS=nq,msmarco-v2-25m python main.py   (groups: paper, new, v2, all; see globals.py)
    RESULTS_DIR=/some/other/dir python main.py
"""

import best_configs
import globals as g
import load_results
import plot_bins_ablation
import plot_bins_ablation_grid
import plot_bins_ablation_split
import plot_bins_ablation_stacked
import plot_bins_comm_vs_bs
import plot_bins_vec_db
import plot_dataset_costs
import plot_fixed_dbsize_bars
import plot_fixed_fraction
import plot_fixed_mrr
import plot_fixed_storage
import plot_fixed_dbsize
import plot_fixed_recall
import plot_bins_client_storage
import plot_bins_client_storage_split
import plot_pareto_grid
import plot_pareto_single
import plot_pareto_sweep
import plot_pareto_vs_latency
import plot_query_terms
import plot_tree_stages
import plot_rebuttal_bars

if __name__ == '__main__':
    g.setup_logging()
    g.setup_style()

    # every run (the fixed-MRR plots/tables want as many MRR@10 values as possible, e.g. the tree's SWEEP=lowmrr
    # extras), and the current grid only (plotting/current_grid.txt) for everything else; ONLY_CURRENT_GRID=0 makes
    # the two the same
    g.INCLUDE_TEXT_BINS = False
    g.INCLUDE_PREPROC = True
    all_data = load_results.load_results(g.RESULTS_DIR, only_grid=False)
    nested_data = load_results.current_grid_only(all_data) if g.ONLY_CURRENT_GRID else all_data

    best_configs.best_configs(nested_data)            # terminal: the 5 picks per method/dataset and their stats
                                                      # (also figures/best_configs.csv)
    # This is the one for the main results.

    # ============================================== MAIN PAPER ==============================================
    # plot_pareto_single.make_plots(nested_data, datasets=['msmarco'])
    # SERVER_TIME_IN_WAN = True   # WAN latency = network + the real server computation, for this plot only (every other
    # plot_pareto_vs_latency.make_plots(load_results.with_server_time(nested_data) if SERVER_TIME_IN_WAN else nested_data)
    plot_pareto_sweep.make_plots(all_data, score='mrr')
    # plot_fixed_dbsize_bars.make_plots(all_data)             # WAN vs database size (V1 8.8M, V2 25M / 50M) at 75% of

    # ================================================ APPENDIX ==============================================

    plot_fixed_storage.make_plots(nested_data)
    # plot_bins_ablation_grid.make_plots(nested_data)  # bins: WAN, LAN, compute, comm vs bs and vs dpb (old Nov ablation grid)
    # plot_bins_ablation_split.make_plots(nested_data)  # bins: storage, preproc, quality, a dataset each
    # plot_bins_vec_db.make_plots(nested_data)         # bins: the embedding DB, quality and cost (old Nov ablation grid)
    # plot_bins_ablation_stacked.plot_bins_ablation_stacked(nested_data)
    plot_dataset_costs.make_plots(nested_data)   # per dataset: MRR/Recall vs WAN, LAN, client storage -> figures/dataset_costs_<dataset>.pdf
    # plot_fixed_mrr.make_plots(all_data)
    # plot_fixed_recall.make_plots(all_data)
    # plot_fixed_fraction.make_plots(all_data)
    # plot_pareto_sweep.make_plots(all_data, score='recall')
    # plot_query_terms.make_plots(nested_data)

    # plot_pareto_grid.make_plots(nested_data)
    # plot_pareto_grid.make_comparison_plot(nested_data)  # client storage vs MRR/Recall, a column per dataset

    # =================================================== ABLATION =============================================

    # the one-PDF-per-metric versions the two grids above replace
    # plot_db_size.make_plots(nested_data)             # bins DB size vs PACMANN baseline
    # plot_bins_ablation.make_plots(nested_data)       # bins: every metric vs bs / dpb
    # plot_bins_comm_vs_bs.make_plots(nested_data)     # bins: communication vs bs, dpb=10
    # plot_bins_stages.make_plots(nested_data)         # bins: 1-stage vs 2-stage
    # plot_bins_client_storage.make_plots(nested_data)  # bins: client storage, vec0 vs vec1
    # plot_bins_client_storage_split.make_plots(nested_data)  # bins: client storage, vec1 vs vec0 and vec0's ID / embedding DB hints
    # plot_tree_stages.make_plots(nested_data)          # tree: latency split by PIR stage
    # plot_quality_vs_cost.make_plots(nested_data)      # all: quality vs preproc/storage cost
    # fixed_recall.fixed_recall(all_data)            # tables: each method's cost at one shared recall



    print(f"Done, figures in {g.FIGURE_DIR}")
