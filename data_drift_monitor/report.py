"""Render a drift report as plain text for the terminal."""

from __future__ import annotations


def render_text(report: dict) -> str:
    lines = []
    verdict = report["verdict"].upper()
    lines.append(f"Overall verdict: {verdict}")
    lines.append(
        f"Reference rows: {report['reference_rows']}  "
        f"New rows: {report['new_rows']}"
    )
    if report.get("drifted_features"):
        lines.append("Drifted: " + ", ".join(report["drifted_features"]))
    if report.get("watch_features"):
        lines.append("Watch: " + ", ".join(report["watch_features"]))
    if report.get("skipped_columns"):
        lines.append(
            "Skipped (in only one dataset): " + ", ".join(report["skipped_columns"])
        )
    lines.append("")
    for feature in report["features"]:
        lines.append(f"{feature['feature']} ({feature['type']})  {feature['verdict']}")
        if feature["type"] == "numeric":
            parts = [f"PSI {feature['psi']}"]
            if "ks_statistic" in feature:
                parts.append(f"KS {feature['ks_statistic']} (p={feature['ks_pvalue']})")
            if "wasserstein" in feature:
                parts.append(f"Wasserstein {feature['wasserstein']}")
            lines.append("  " + "  ".join(parts))
            lines.append(
                f"  Mean {feature['reference_mean']} -> {feature['new_mean']} "
                f"({feature['mean_shift_pct']:+.2f}%)  "
                f"Std {feature['reference_std']} -> {feature['new_std']}"
            )
        else:
            lines.append(
                f"  PSI {feature['psi']}  Jensen-Shannon {feature['jensen_shannon']}"
            )
            if feature.get("new_categories"):
                lines.append(
                    "  New categories: " + ", ".join(feature["new_categories"])
                )
            if feature.get("missing_categories"):
                lines.append(
                    "  Missing categories: " + ", ".join(feature["missing_categories"])
                )
            shares = feature["new_shares"]
            ref = feature["reference_shares"]
            for category in sorted(set(ref) | set(shares)):
                lines.append(
                    f"    {category}: {ref.get(category, 0):.3f} -> "
                    f"{shares.get(category, 0):.3f}"
                )
        if feature.get("note"):
            lines.append(f"  Note: {feature['note']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
