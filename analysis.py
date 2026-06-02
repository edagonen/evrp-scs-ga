"""
Statistical Analysis & Visualization for EVRP-SCS GA Results
"""

import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from ga_evrp import (generate_instance, GAConfig, run_ga,
                     BENCHMARK_INSTANCES, GA_CONFIGS)


def run_full_study(n_runs=5, output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    all_results, all_ga = {}, {}

    for (name, nc, ns, nv, seed) in BENCHMARK_INSTANCES:
        print(f"\n{'='*60}\n{name}  ({nc} customers, {ns} stations)\n{'='*60}")
        inst     = generate_instance(name, nc, ns, nv, seed)
        cfg_base = GA_CONFIGS["small"] if nc <= 50 else GA_CONFIGS["large"]
        runs, ga_list = [], []

        for run in range(n_runs):
            cfg = GAConfig(**{**cfg_base.__dict__, 'seed': cfg_base.seed + run})
            print(f"  Run {run+1}/{n_runs} ...", end=' ', flush=True)
            r = run_ga(inst, cfg)
            runs.append({"run": run+1, "best_cost": r.best_cost,
                         "feasible": r.feasible, "cpu_time": r.cpu_time})
            ga_list.append(r)
            print(f"cost={r.best_cost:.2f} feas={r.feasible} t={r.cpu_time:.1f}s")

        costs = [r["best_cost"] for r in runs]
        times = [r["cpu_time"]  for r in runs]
        all_results[name] = {
            "runs": runs,
            "best":  float(np.min(costs)),
            "worst": float(np.max(costs)),
            "mean":  float(np.mean(costs)),
            "std":   float(np.std(costs)),
            "cv":    float(np.std(costs)/np.mean(costs)*100),
            "mean_cpu": float(np.mean(times)),
            "num_customers": nc,
        }
        all_ga[name] = ga_list

    with open(f"{output_dir}/results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    _plot_convergence(all_ga, output_dir)
    _plot_boxplot(all_results, output_dir)
    _plot_summary_table(all_results, output_dir)
    _statistical_tests(all_results, output_dir)

    print(f"\nAll outputs saved to '{output_dir}/'")
    return all_results


def _plot_convergence(all_ga, output_dir):
    n = len(all_ga)
    fig, axes = plt.subplots(1, n, figsize=(6*n, 5))
    if n == 1: axes = [axes]
    for ax, (name, ga_list) in zip(axes, all_ga.items()):
        for i, r in enumerate(ga_list):
            ax.plot(r.best_cost_history, alpha=0.45, lw=1, label=f"Run {i+1}")
        ml = min(len(r.best_cost_history) for r in ga_list)
        mean = np.mean([r.best_cost_history[:ml] for r in ga_list], axis=0)
        ax.plot(mean, 'k--', lw=2.5, label='Mean')
        ax.set_title(f"Convergence – {name}", fontweight='bold')
        ax.set_xlabel("Generation"); ax.set_ylabel("Best Cost")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/convergence.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  → convergence.png")


def _plot_boxplot(all_results, output_dir):
    labels = list(all_results.keys())
    data   = [[r["best_cost"] for r in all_results[n]["runs"]] for n in labels]
    fig, ax = plt.subplots(figsize=(10, 6))
    bp = ax.boxplot(data, patch_artist=True)
    colors = plt.cm.Set2(np.linspace(0, 0.8, len(labels)))
    for patch, c in zip(bp['boxes'], colors): patch.set_facecolor(c)
    ax.set_xticks(range(1, len(labels)+1)); ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("Objective Value"); ax.grid(axis='y', alpha=0.3)
    ax.set_title("GA Solution Quality Distribution", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/boxplot.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  → boxplot.png")


def _plot_summary_table(all_results, output_dir):
    fig, ax = plt.subplots(figsize=(13, 2.5))
    ax.axis('off')
    cols = ["Instance","#Cust","Best","Worst","Mean","Std","CV(%)","CPU(s)"]
    rows = [[n, str(r["num_customers"]), f"{r['best']:.2f}", f"{r['worst']:.2f}",
             f"{r['mean']:.2f}", f"{r['std']:.2f}", f"{r['cv']:.1f}",
             f"{r['mean_cpu']:.2f}"] for n, r in all_results.items()]
    t = ax.table(cellText=rows, colLabels=cols, loc='center', cellLoc='center')
    t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.9)
    for c in range(len(cols)):
        t[0,c].set_facecolor('#2C3E50'); t[0,c].set_text_props(color='w', fontweight='bold')
    ax.set_title("Computational Results Summary", fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/summary_table.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  → summary_table.png")


def _statistical_tests(all_results, output_dir):
    names   = list(all_results.keys())
    samples = [[r["best_cost"] for r in all_results[n]["runs"]] for n in names]
    lines   = ["Pairwise Mann-Whitney U Tests (alpha=0.05)\n",
               f"{'A':<15}{'B':<15}{'U':>10}{'p':>10}{'Sig?':>6}\n",
               "-"*56+"\n"]
    if len(samples) >= 2:
        stat, p = stats.kruskal(*samples)
        print(f"  Kruskal-Wallis H={stat:.4f} p={p:.4f}")
        lines.insert(0, f"Kruskal-Wallis H={stat:.4f}, p={p:.4f}\n\n")
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            u, p = stats.mannwhitneyu(samples[i], samples[j], alternative='two-sided')
            sig  = "Yes" if p < 0.05 else "No"
            line = f"{names[i]:<15}{names[j]:<15}{u:>10.2f}{p:>10.4f}{sig:>6}"
            print("  "+line); lines.append(line+"\n")
    with open(f"{output_dir}/statistical_tests.txt","w") as f:
        f.writelines(lines)
    print("  → statistical_tests.txt")


if __name__ == "__main__":
    run_full_study(n_runs=5, output_dir="results")
