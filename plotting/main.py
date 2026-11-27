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
import plot_best_histograms
import plot_bins_ablation
import plot_bins_ablation_grid
import plot_bins_ablation_split
import plot_bins_ablation_stacked
import plot_bins_comm_vs_bs
import plot_bins_stages
import plot_bins_vec_db
import fixed_recall
import fixed_score
import rebuttal_numbers
import rebuttal_tables
import plot_dataset_costs
import plot_fixed_mrr
import plot_fixed_storage
import plot_fixed_recall
import plot_fixed_fraction
import plot_db_size
import plot_metric_vs_latency
import plot_bins_client_storage
import plot_bins_client_storage_split
import plot_pareto_grid
import plot_pareto_single
import plot_quality_vs_cost
import plot_tree_stages
import plot_pareto_frontier
import plot_pareto_vs_latency
import plot_best_mrr
import plot_query_terms
import plot_rebuttal_bars
import rebuttal_final

if __name__ == '__main__':
    g.setup_logging()
    g.setup_style()

    # every run (the fixed-MRR plots/tables want as many MRR@10 values as possible, e.g. the tree's SWEEP=lowmrr
    # extras), and the current grid only (plotting/current_grid.txt) for everything else; ONLY_CURRENT_GRID=0 makes
    # the two the same
    all_data = load_results.load_results(g.RESULTS_DIR, only_grid=False)
    nested_data = load_results.current_grid_only(all_data) if g.ONLY_CURRENT_GRID else all_data

    best_configs.best_configs(nested_data)            # terminal: the 5 picks per method/dataset and their stats
                                                      # (also figures/best_configs.csv)
    # This is the one for the main results.

    # plot_pareto_grid.make_comparison_plot(nested_data)  # client storage vs MRR/Recall, a column per dataset
    # plot_pareto_vs_latency.make_plots(nested_data)    # quality vs latency, per dataset

    # plot_best_histograms.make_plots(nested_data)     # best of the selected configs, per metric
    # plot_pareto_frontier.plot_pareto_frontier(nested_data)
    # plot_pareto_single.make_plots(nested_data)        # one figure per dataset per plot_pareto_single.PAIRS
    # plot_bins_ablation_grid.make_plots(nested_data)  # bins: WAN, LAN, compute, comm vs bs and vs dpb
    # plot_bins_ablation_split.make_plots(nested_data)  # bins: storage, preproc, quality, a dataset each
    # plot_bins_vec_db.make_plots(nested_data)         # bins: the embedding DB, quality and cost
    # plot_bins_ablation_stacked.plot_bins_ablation_stacked(nested_data)
    # plot_pareto_grid.make_plots(nested_data)
    # plot_dataset_costs.make_plots(nested_data)   # per dataset: MRR/Recall vs WAN, LAN, client storage -> figures/dataset_costs_<dataset>.pdf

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

    # rebuttal: best 5 configs per method/dataset on each cost knee (client storage, WAN, LAN) -> figures/rebuttal_best5_k10.md
    # rebuttal_tables.make_tables(nested_data)
    # rebuttal: every [FILL] number existing results can give (items A-K, incl. fixed_score's equal-quality
    # comparison) -> figures/rebuttal_numbers.md; per-query files it still needs are listed at the end
    # rebuttal_numbers._add_stage3_batch(nested_data)
    # rebuttal_numbers.rebuttal_numbers(nested_data)

    # ---------------------------------------------------------------- final rebuttal / camera-ready results
    # Default filters (globals.py): simulated runs only; runs whose client storage is >= the embedding DB are never
    # loaded, except on SciFact. Every call below prints the exact numbers it draws (paste them to the LLM).
    # Every table, clean numbers first, then a dashed line, then the details -> figures/rebuttal_final.md
    # rebuttal_final.report(nested_data)
    # best MRR@10 per method, BM25 / dense / fused hybrid as dotted lines -> figures/best_mrr_<dataset>.pdf, best_mrr_grid.pdf
    # plot_best_mrr.make_plots(nested_data)
    # costs at fixed MRR@10 (0.10 Bin, 0.15 Tree, 0.05 scale) and at fixed client storage (0.5 / 1 / 1.5 GB)
    # -> figures/fixed_mrr_bin.pdf, fixed_mrr_tree.pdf, scale.pdf, fixed_storage_<S>gb.pdf
    # plot_rebuttal_bars.make_plots(nested_data)
    # PILLAR-Tree MRR@10 vs number of query terms, a line per dataset -> figures/query_terms.pdf
    # plot_query_terms.make_plots(nested_data)
    # "<dataset> Comparison": MRR@10 / Recall@10 vs WAN, LAN, data sent, every config -> figures/pareto_costs_<dataset>.pdf
    # (cost_keys=['client_storage_mb'] or any other run key for other columns; frontier points -> *_frontier.md)
    # plot_pareto_grid.make_cost_grids(nested_data)
    # one cost, the six datasets side by side -> figures/pareto_<x>.pdf
    # plot_pareto_grid.make_comparison_plot(nested_data, x_key='lan_time')
    # plot_pareto_grid.make_comparison_plot(nested_data, x_key='comm_kb')
    # WAN at a sweep of fixed MRR@10 values (lowest WAN within +/- 0.01), two datasets per figure
    # -> figures/fixed_mrr_sweep_<d1>_<d2>.pdf
    # plot_fixed_mrr.make_plots(all_data)
    # WAN and MRR@10 at a sweep of fixed client storage (Bin vs PACMANN, MS MARCO + v2 25M/50M) -> figures/fixed_storage_sweep_wan_time.pdf + _mrr.pdf
    # plot_fixed_storage.make_plots(nested_data)
    # plot_fixed_recall.make_plots(all_data)
    # one cost (metric, also what picks the config) at 50/70/90/95 % of exact dense's MRR@10 or Recall@10, one bar
    # panel per dataset (FIGURE_GROUPS: 4 + 3 datasets, one PDF each); terminal: every stat of each pick + a LaTeX table
    # -> figures/fixed_fraction_<score>_<metric>_msmarco_scifact_fever_nq.pdf, ..._msmarco-v2-25m_msmarco-v2-50m_msmarco-v2.pdf
    plot_fixed_fraction.make_plots(all_data, score='mrr', metric='wan_time')
    # plot_fixed_fraction.make_plots(all_data, score='recall', metric='client_storage_mb')

    print(f"Done, figures in {g.FIGURE_DIR}")
