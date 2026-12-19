"""Build the evaluation report: tables, figures and reports/results.md.

Run after training:  python scripts/evaluate.py

Everything is computed on the held-out TEST split (thresholds were chosen on the validation
split, calibration was fitted on the calibration split). Writes to reports/.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from credit_risk import calibration, data, explain, fairness, gbm, metrics, profit  # noqa: E402
from credit_risk.bundle import load_bundle  # noqa: E402
from credit_risk.features import EXT_COLS  # noqa: E402

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
logger = logging.getLogger("evaluate")


def md(df: pd.DataFrame, floatfmt: str = ".4f", index: bool = False) -> str:
    """Markdown table without needing the `tabulate` package."""
    if index:
        df = df.reset_index()

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else (f"{v:,.0f}" if abs(v) >= 1e5 else format(v, floatfmt))
        return "" if v is None else str(v)

    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def plot_roc(test: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for col, name in (("p_scorecard", "WoE scorecard"), ("p_gbm_cal", "LightGBM (calibrated)")):
        fpr, tpr, _ = roc_curve(test["y"], test[col])
        ax.plot(fpr, tpr, label=f"{name} (AUC {metrics.auc(test['y'], test[col]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve (test)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_profit_curve(curve: pd.DataFrame, marks: dict[str, float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve["threshold"], curve["profit_per_applicant"], lw=2)
    for (name, thr), style in zip(marks.items(), ("--", ":", "-.")):
        ax.axvline(thr, ls=style, color="gray", label=f"{name} ({thr:.3f})")
    ax.set_xlabel("PD threshold (approve if PD <= threshold)")
    ax.set_ylabel("Realized profit per applicant")
    ax.set_title("Profit vs approval threshold (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fairness(tables: dict[str, pd.DataFrame], min_size: int, path: Path) -> None:
    fig, axes = plt.subplots(1, len(tables), figsize=(4.2 * len(tables), 3.8), squeeze=False)
    for ax, (attr, t) in zip(axes[0], tables.items()):
        t = t[t["n"] >= min_size]
        ax.bar(t["group"].astype(str), t["approval_rate"])
        ax.set_title(attr, fontsize=9)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
    axes[0][0].set_ylabel("Approval rate")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def policy_row(name, approve, y, pd_, amount, groups, base_profit, margin, lgd, fcfg) -> dict:
    table = fairness.group_metrics(y, pd_, ~approve, groups)
    s = fairness.summarize_attribute(table, fcfg["min_group_size"], fcfg["adverse_impact_min"])
    p = profit.realized_profit(y, approve, amount, margin, lgd)
    return {"policy": name, "approval_rate": float(approve.mean()),
            "adverse_impact_ratio": s["adverse_impact_ratio"], "tpr_gap": s["tpr_gap"],
            "fpr_gap": s["fpr_gap"], "realized_profit": p,
            "profit_change_pct": 100.0 * (p - base_profit) / abs(base_profit)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--business", default="configs/business.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

    cfg = data.load_config(args.config, args.business)
    models_dir, reports = Path(cfg["paths"]["models_dir"]), Path(cfg["paths"]["reports_dir"])
    fig_dir = reports / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_bundle(models_dir / "bundle.joblib")
    ev = joblib.load(Path(cfg["paths"]["processed_dir"]) / "eval_data.joblib")
    train_meta = json.loads((models_dir / "metrics.json").read_text())
    valid, test, X_valid, X_test = ev["valid"], ev["test"], ev["X_valid"], ev["X_test"]
    margin, lgd = bundle.business["interest_margin"], bundle.business["lgd"]
    thr = bundle.threshold
    y, pdt, amt = test["y"].to_numpy(), test["p_gbm_cal"].to_numpy(), test["amount"].to_numpy()
    out: list[str] = ["# Evaluation report (test split)\n"]
    if train_meta.get("synthetic_data"):
        out.append("> **Synthetic demo data.** These numbers only show that the pipeline runs; "
                   "they say nothing about real credit performance.\n")

    # ---- 1. model comparison
    comp = metrics.metrics_table(y, {
        "WoE scorecard": test["p_scorecard"], "LightGBM (raw)": test["p_gbm_raw"],
        "LightGBM (calibrated)": test["p_gbm_cal"]})
    comp.to_csv(reports / "model_comparison.csv", index=False)
    plot_roc(test, fig_dir / "roc.png")
    calibration.plot_reliability({
        "WoE scorecard": (y, test["p_scorecard"].to_numpy()),
        "LightGBM raw": (y, test["p_gbm_raw"].to_numpy()),
        "LightGBM calibrated": (y, pdt)}, fig_dir / "reliability.png")
    out += ["## 1. Model comparison\n", md(comp), "",
            "![ROC](figures/roc.png) ![Reliability](figures/reliability.png)\n",
            "Calibration method selection (out-of-fold, calibration split):\n",
            md(pd.DataFrame(train_meta["calibration"])), ""]

    # ---- 2. profit-based decisioning
    thresholds = {"breakeven": bundle.breakeven_pd,
                  "empirical": train_meta["thresholds"]["empirical"],
                  "f1_optimal": train_meta["thresholds"]["f1_optimal"]}
    policies = profit.compare_policies(y, pdt, amt, margin, lgd, thresholds)
    policies.to_csv(reports / "profit_policies.csv", index=False)
    curve = profit.profit_curve(y, pdt, amt, margin, lgd)
    plot_profit_curve(curve, {"chosen": thr, "breakeven": bundle.breakeven_pd,
                              "f1-optimal": thresholds["f1_optimal"]}, fig_dir / "profit_curve.png")
    grid = profit.sensitivity_grid(
        (valid["y"].to_numpy(), valid["p_gbm_cal"].to_numpy(), valid["amount"].to_numpy()),
        (y, pdt, amt), cfg["business"]["margin_grid"], cfg["business"]["lgd_grid"])
    grid.to_csv(reports / "profit_sensitivity.csv", index=False)
    out += [f"## 2. Profit-based decisioning\n\nAssumptions: margin {margin:.0%}, LGD {lgd:.0%}, "
            f"break-even PD {bundle.breakeven_pd:.3f}. These are placeholders, see "
            "`configs/business.yaml`. Chosen threshold (selected on the validation split): "
            f"**{thr:.4f}**.\n",
            md(policies), "", "![Profit curve](figures/profit_curve.png)\n",
            "Sensitivity of the cutoff to the profit assumptions (thresholds fitted on validation, "
            "profit measured on test):\n", md(grid), ""]

    # ---- 3. fairness
    fcfg = cfg["fairness"]
    audit_cols = [c for c in fcfg["attributes"] if c in test.columns]
    tables, summary = fairness.audit(y, pdt, thr, test[audit_cols], fcfg["min_group_size"],
                                     fcfg["adverse_impact_min"])
    summary.to_csv(reports / "fairness_summary.csv", index=False)
    pd.concat([t.assign(attribute=a) for a, t in tables.items()]).to_csv(
        reports / "fairness_audit.csv", index=False)
    plot_fairness(tables, fcfg["min_group_size"], fig_dir / "fairness_approval_rates.png")
    proxy = {a: fairness.proxy_check(X_test, test[a], fcfg["min_group_size"]) for a in audit_cols}
    out += ["## 3. Fairness audit\n",
            "Sensitive attributes are not model inputs. The adverse impact ratio is the lowest "
            f"group approval rate divided by the highest; below {fcfg['adverse_impact_min']:.2f} "
            "fails the four-fifths guideline.\n", md(summary), "",
            "![Approval rates](figures/fairness_approval_rates.png)\n"]
    for attr, table in tables.items():
        out += [f"**{attr}**\n", md(table), ""]
    out += ["Proxy check (AUC of predicting the attribute from the allowed features; 0.5 = no "
            "leakage):\n",
            md(pd.DataFrame({"attribute": list(proxy), "proxy_auc": list(proxy.values())})), ""]

    mit_attr = fcfg["mitigation_attribute"]
    if mit_attr in test.columns:
        mit, group_thr = fairness.mitigation_report(
            y, pdt, amt, test[mit_attr], thr, margin, lgd, fcfg["min_group_size"],
            fcfg["adverse_impact_min"])
        try:
            decline = fairness.fairlearn_equalized_odds(y, pdt, test[mit_attr])
            base_profit = float(mit.loc[0, "realized_profit"])
            mit = pd.concat([mit, pd.DataFrame([policy_row(
                "fairlearn_equalized_odds", ~decline, y, pdt, amt, test[mit_attr], base_profit,
                margin, lgd, fcfg)])], ignore_index=True)
        except Exception as exc:  # optional dependency / API drift: report and continue
            logger.warning("Fairlearn mitigation skipped: %s", exc)
        mit.to_csv(reports / "fairness_mitigation.csv", index=False)
        out += [f"## 4. Mitigation experiment on `{mit_attr}`\n",
                "Group thresholds equalize approval rates; they would be disparate treatment in "
                "many jurisdictions, so this only quantifies the fairness/profit trade-off.\n",
                md(mit), "",
                "Group thresholds: " + ", ".join(f"{g}: {t:.4f}" for g, t in group_thr.items())
                + "\n"]

    # ---- 5. explainability
    sample = X_test.sample(min(5000, len(X_test)), random_state=0)
    contrib = explain.tree_contributions(bundle.gbm, sample)
    kind = explain.shap_summary_plot(contrib, sample, fig_dir / "shap_summary.png")
    imp = explain.global_importance(contrib)
    imp.to_csv(reports / "global_importance.csv", index=False)
    worst = np.argsort(-pdt)[:3]  # positions: eval frames and X_test share row order
    ex_X = X_test.iloc[worst]
    ex_codes = explain.build_reason_codes(
        explain.tree_contributions(bundle.gbm, ex_X), ex_X, bundle.top_k_reasons)
    out += ["## 5. Explainability\n", f"Global importance ({kind} plot):\n",
            "![SHAP](figures/shap_summary.png)\n", md(imp.head(15)), "",
            "Reason codes for the three highest-risk test applicants:\n"]
    for i, codes in zip(worst, ex_codes):
        out.append(f"- Applicant {test[cfg['data']['id_col']].iloc[i]} (PD {pdt[i]:.3f}): "
                   + "; ".join(f"{c['code']} {c['reason']}" for c in codes))
    out.append("")

    # ---- 6. drift monitoring demo
    top = gbm.feature_importance(bundle.gbm, bundle.feature_cols).head(10)["feature"]
    feat_psi = pd.DataFrame({
        "feature": top,
        "psi_valid_vs_test": [metrics.psi(X_valid[f], X_test[f]) if
                              pd.api.types.is_numeric_dtype(X_valid[f]) else np.nan for f in top]})
    stressed = X_test.copy()
    for c in EXT_COLS:
        if c in stressed.columns:
            stressed[c] = stressed[c] * 0.85  # simulate worse external scores
    pd_stress = bundle.predict(stressed)["pd"]
    drift = pd.DataFrame([
        {"scenario": "test vs valid (no shift)", "pd_psi": metrics.psi(valid["p_gbm_cal"], pdt),
         "approval_rate": float((pdt <= thr).mean())},
        {"scenario": "external scores x 0.85", "pd_psi": metrics.psi(valid["p_gbm_cal"], pd_stress),
         "approval_rate": float((pd_stress <= thr).mean())}])
    drift.to_csv(reports / "drift_demo.csv", index=False)
    out += ["## 6. Drift monitoring demo\n",
            "PSI < 0.10 stable, 0.10 to 0.25 moderate, > 0.25 significant.\n", md(drift), "",
            md(feat_psi), ""]

    (reports / "results.md").write_text("\n".join(out))
    print(f"Wrote {reports / 'results.md'} and figures to {fig_dir}")


if __name__ == "__main__":
    main()
