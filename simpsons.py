import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_shannon_wiener(counts):
    """Compute Shannon-Wiener index H' for an array of counts.
    Excludes NaN and zero counts before calculation. Returns float.
    """
    counts = np.array(counts, dtype=float)
    mask = (~np.isnan(counts)) & (counts != 0)
    counts = counts[mask]
    if len(counts) == 0:
        return 0.0
    proportions = counts / counts.sum()
    return -float(np.sum(proportions * np.log(proportions)))



def calculate_simpson(counts):
    """Calculate Simpson's D (dominance) = sum(p_i^2).
    Excludes NaN and zero counts. Returns float.
    """
    counts = np.array(counts, dtype=float)
    mask = (~np.isnan(counts)) & (counts != 0)
    counts = counts[mask]
    if len(counts) == 0:
        return 0.0
    props = counts / counts.sum()
    D = np.sum(props * props)
    return float(D)


def load_and_clean(csv_path="Makdi.csv"):
    # Load with two header rows
    df = pd.read_csv(csv_path, header=[0, 1])

    # Remove completely empty columns
    df = df.dropna(axis=1, how="all")

    # Extract original top/bottom header rows
    orig_day = df.columns.get_level_values(0)
    orig_site = df.columns.get_level_values(1)

    # Species names are in the first (left-most) column
    species_series = df.iloc[:, 0]

    # Numeric observations are the remaining columns
    num_df = df.iloc[:, 1:].copy()

    # Parse Day labels from the top header and forward-fill to cover Site 2
    day_level = orig_day[1:].str.extract(r"(Day\s*\d+)")[0].ffill()
    site_level = orig_site[1:].str.strip()

    # Assign a clean MultiIndex to numeric columns
    num_df.columns = pd.MultiIndex.from_arrays([day_level, site_level])

    # Preserve original NaN in species_series so we can drop truly blank rows
    species = species_series.copy()

    # Build mask to drop blanks and summary rows like TOTAL
    mask_blank = species.isna() | (species.astype(str).str.strip() == "")
    mask_total = species.astype(str).str.upper().str.strip().str.startswith("TOTAL")
    mask_drop = mask_blank | mask_total

    # Set species as index (do not cast 'nan' string; keep original NaN behavior)
    num_df.index = species.values
    num_df.index.name = "Species"

    # Drop summary/blank rows
    if mask_drop.any():
        num_df = num_df.loc[~mask_drop.values]

    # Convert to numeric, keep NaN for empty/non-numeric cells
    num_df = num_df.apply(pd.to_numeric, errors="coerce")

    # Combine duplicate species by summing counts
    num_df = num_df.groupby(num_df.index).sum()

    return num_df


def compute_metrics(df):
    results = []
    for (day, site) in df.columns:
        counts = df[(day, site)].values
        present_mask = (~np.isnan(counts)) & (counts != 0)
        richness = int(np.sum(present_mask))
        shannon = calculate_shannon_wiener(counts)
        simpson_d = calculate_simpson(counts)
        simpson_1_minus = 1.0 - simpson_d
        simpson_recip = (1.0 / simpson_d) if simpson_d > 0 else np.nan
        density = counts[present_mask].sum() / 81.0

        results.append({
            "Day": day,
            "Site": site,
            "Diversity (H')": shannon,
            "Richness (S)": richness,
            "Density (N/81m²)": density,
            "Simpson D": simpson_d,
            "Simpson (1-D)": simpson_1_minus,
            "Simpson (1/D)": simpson_recip,
        })

    results_df = pd.DataFrame(results)
    results_df = results_df.dropna(subset=["Day"])
    valid_days = [d for d in results_df["Day"].unique() if isinstance(d, str)]
    results_df["Day"] = pd.Categorical(
        results_df["Day"],
        categories=sorted(valid_days, key=lambda x: int(x.split()[1])),
        ordered=True,
    )
    return results_df


def compute_detailed_table(df):
    """Return a long table with Day, Site, Species, Count, Proportion, LogProportion."""
    rows = []
    for (day, site) in df.columns:
        counts = df[(day, site)]
        # preserve species index
        species = counts.index.astype(str)
        counts_arr = counts.values.astype(float)
        # Only positive (non-zero, non-NaN) counts contribute to total for proportions
        mask = (~np.isnan(counts_arr)) & (counts_arr != 0)
        total = counts_arr[mask].sum()
        for sp, cnt in zip(species, counts_arr):
            if np.isnan(cnt) or cnt == 0:
                prop = 0.0
                logp = np.nan
            else:
                prop = float(cnt) / float(total) if total > 0 else 0.0
                logp = float(np.log(prop)) if prop > 0 else np.nan
            rows.append({
                "Day": day,
                "Site": site,
                "Species": sp,
                "Count": cnt,
                "Proportion": prop,
                "LogProportion": logp,
            })
    detail_df = pd.DataFrame(rows)
    # ensure categorical ordering for Day
    valid_days = [d for d in detail_df["Day"].unique() if isinstance(d, str)]
    detail_df["Day"] = pd.Categorical(detail_df["Day"], categories=sorted(valid_days, key=lambda x: int(x.split()[1])), ordered=True)
    return detail_df


def plot_metrics(results_df, save_prefix="diversity"):
    sns.set_style("whitegrid")

    # Shannon-related plots
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    def plot_metric(ax, y_col, title, ylabel):
        sns.lineplot(
            data=results_df,
            x="Day",
            y=y_col,
            hue="Site",
            style="Site",
            markers=True,
            dashes=False,
            linewidth=2.5,
            ax=ax,
        )
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_xlabel("")
        ax.legend(title=None)

    plot_metric(axes[0], "Diversity (H')", "Shannon Diversity vs Days", "Shannon Index (H')")
    plot_metric(axes[1], "Richness (S)", "Family Richness vs Days", "Number of Families (S)")
    plot_metric(axes[2], "Density (N/81m²)", "Spider Density vs Days", "Density (Ind/81m²)")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_prefix), exist_ok=True)
    shannon_file = f"{save_prefix}_shannon.png"
    fig.savefig(shannon_file, dpi=300)

    # Simpson-related plots
    fig2, axes2 = plt.subplots(1, 3, figsize=(20, 6))
    plot_metric(axes2[0], "Simpson D", "Similarity (Ds) vs Days", "Similarity")
    plot_metric(axes2[1], "Simpson (1-D)", "Simpson's Dissimilarity (1 - D) vs Days", "Simpson's Dissimilarity (1 - D)")
    plot_metric(axes2[2], "Simpson (1/D)", "Simpson's Dominance (1 / D) vs Days", "Simpson's Dominance (1/D)")

    plt.tight_layout()
    simpson_file = f"{save_prefix}_simpson.png"
    fig2.savefig(simpson_file, dpi=300)

    return shannon_file, simpson_file


def plot_rank_abundance(df, save_path=None):
    """Create rank-abundance plots (rank vs. relative abundance) per Day with Site lines.

    df: DataFrame with MultiIndex columns (Day, Site) and species index.
    save_path: full file path to write PNG. If None, writes to 'outputs/rank_abundance.png'.
    """
    # Build rank-abundance long table
    rows = []
    for (day, site) in df.columns:
        counts = df[(day, site)].astype(float)
        mask = (~np.isnan(counts)) & (counts != 0)
        counts = counts[mask]
        if counts.sum() <= 0:
            continue
        props = counts / counts.sum()
        # sort descending and assign ranks
        sorted_props = props.sort_values(ascending=False)
        ranks = range(1, len(sorted_props) + 1)
        for r, (sp, val) in zip(ranks, sorted_props.items()):
            rows.append({"Day": day, "Site": site, "Rank": r, "Abundance": float(val), "Species": sp})

    if len(rows) == 0:
        print("No non-zero counts found to produce rank-abundance plot.")
        return None

    rank_df = pd.DataFrame(rows)
    # Order Days if possible
    valid_days = [d for d in rank_df["Day"].unique() if isinstance(d, str)]
    rank_df["Day"] = pd.Categorical(rank_df["Day"], categories=sorted(valid_days, key=lambda x: int(x.split()[1])), ordered=True)

    # Plot: one subplot per Day
    days = list(rank_df["Day"].cat.categories)
    n = len(days)
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    for idx, day in enumerate(days):
        r = idx // ncols
        c = idx % ncols
        ax = axes[r][c]
        sub = rank_df[rank_df["Day"] == day]
        sns.lineplot(data=sub, x="Rank", y="Abundance", hue="Site", style="Site", markers=True, dashes=False, ax=ax)
        ax.set_yscale("log")
        # Improve y-axis readability: set sensible limits and more tick values
        try:
            from matplotlib.ticker import LogLocator, LogFormatter

            # determine positive abundances in this subset
            pos = sub["Abundance"][sub["Abundance"] > 0]
            if len(pos) > 0:
                min_pos = float(pos.min())
                max_pos = float(pos.max())
                lower = max(min_pos / 10.0, 1e-9)
                upper = max_pos * 1.1
                ax.set_ylim(lower, upper)
                # Major ticks at 1,2,5 x 10^n
                ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=[1.0, 2.0, 5.0]))
                ax.yaxis.set_major_formatter(LogFormatter(base=10.0, labelOnlyBase=False))
                # Minor ticks for intermediate values
                ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=[1,2,3,4,5,6,7,8,9], numticks=12))
        except Exception:
            pass

        ax.set_title(f"Rank-Abundance - {day}")
        ax.set_xlabel("Rank")
        ax.set_ylabel("Relative abundance (log scale)")
        ax.legend(title=None)

    # turn off empty axes
    total_axes = nrows * ncols
    for empty_idx in range(n, total_axes):
        r = empty_idx // ncols
        c = empty_idx % ncols
        axes[r][c].axis("off")

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join("outputs", "rank_abundance.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print("Saved rank-abundance plot:", save_path)
    return save_path


def plot_total_density_bar(results_df, save_path=None):
    """Plot grouped bar chart of total density (N/81m²) for each Day, with separate bars for each Site."""
    sns.set_style("whitegrid")
    if save_path is None:
        save_path = os.path.join("outputs", "total_density.png")

    # Ensure Day ordering if categorical
    df = results_df.copy()
    if isinstance(df.get("Day"), pd.CategoricalDtype) or pd.api.types.is_categorical_dtype(df["Day"]):
        day_order = list(df["Day"].cat.categories)
    else:
        # try to infer Day order from strings like 'Day 1'
        try:
            day_order = sorted([d for d in df["Day"].unique() if isinstance(d, str)], key=lambda x: int(x.split()[1]))
        except Exception:
            day_order = list(df["Day"].unique())

    # Pivot to wide format: index=Day, columns=Site
    pivot = df.pivot(index="Day", columns="Site", values="Density (N/81m²)")
    # Reindex to ensure day order
    try:
        pivot = pivot.reindex(day_order)
    except Exception:
        pass

    # Plot grouped bars
    fig, ax = plt.subplots(figsize=(8, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("Density (N/81m²)")
    ax.set_title("Total Density per Day (Site 1 vs Site 2)")
    ax.legend(title=None)
    plt.xticks(rotation=0)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print("Saved total density barplot:", save_path)
    return save_path


def compute_whittaker_turnover(df):
    """Compute Whittaker turnover between consecutive days for each Site.

    Uses presence/absence (counts > 0). Returns DataFrame with columns:
    DayPair, Site, WhittakerTurnover
    Whittaker turnover (pairwise) = (S_total / mean(S1, S2)) - 1
    """
    # extract ordered days from columns
    days = [d for d in df.columns.get_level_values(0).unique() if isinstance(d, str)]
    try:
        days = sorted(days, key=lambda x: int(x.split()[1]))
    except Exception:
        pass

    sites = [s for s in df.columns.get_level_values(1).unique() if isinstance(s, str) and s != ""]
    rows = []
    for site in sites:
        for i in range(len(days) - 1):
            d1 = days[i]
            d2 = days[i + 1]
            col1 = (d1, site)
            col2 = (d2, site)
            if col1 not in df.columns or col2 not in df.columns:
                continue
            counts1 = df[col1]
            counts2 = df[col2]
            pres1 = set(counts1[ (~np.isnan(counts1)) & (counts1 != 0) ].index.astype(str))
            pres2 = set(counts2[ (~np.isnan(counts2)) & (counts2 != 0) ].index.astype(str))
            S1 = len(pres1)
            S2 = len(pres2)
            S_total = len(pres1.union(pres2))
            meanS = (S1 + S2) / 2.0
            if meanS > 0:
                beta_w = (S_total / meanS) - 1.0
            else:
                beta_w = np.nan
            # Compute shared species and dissimilarities
            shared = len(pres1.intersection(pres2))
            # Jaccard dissimilarity = 1 - (|A ∩ B| / |A ∪ B|)
            if S_total > 0:
                jaccard = 1.0 - (shared / S_total)
            else:
                jaccard = np.nan
            # Sørensen dissimilarity = 1 - (2 * |A ∩ B| / (|A| + |B|))
            denom_sor = (S1 + S2)
            if denom_sor > 0:
                sorensen = 1.0 - (2.0 * shared / denom_sor)
            else:
                sorensen = np.nan

            rows.append({
                "DayPair": f"{d1}-{d2}",
                "Site": site,
                "S1": S1,
                "S2": S2,
                "S_total": S_total,
                "Shared": shared,
                "WhittakerTurnover": beta_w,
                "JaccardDissimilarity": jaccard,
                "SorensenDissimilarity": sorensen,
            })

    return pd.DataFrame(rows)


def plot_whittaker_turnover(turn_df, save_path=None):
    """Plot Whittaker turnover DataFrame produced by compute_whittaker_turnover."""
    if turn_df is None or turn_df.empty:
        print("No Whittaker turnover data to plot.")
        return None
    if save_path is None:
        save_path = os.path.join("outputs", "whittaker_turnover.png")

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    # Ensure DayPair ordering
    try:
        order = list(turn_df["DayPair"].unique())
    except Exception:
        order = turn_df["DayPair"].unique()

    sns.lineplot(data=turn_df, x="DayPair", y="WhittakerTurnover", hue="Site", marker="o", sort=False, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("Whittaker Turnover")
    ax.set_title("Whittaker Pairwise Turnover Between Consecutive Days")
    plt.xticks(rotation=30)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print("Saved Whittaker turnover plot:", save_path)
    return save_path


def plot_beta_metrics(turn_df, save_path=None):
    """Plot Whittaker, Jaccard and Sorensen metrics in a 1x3 panel."""
    if turn_df is None or turn_df.empty:
        print("No turnover data to plot.")
        return None
    if save_path is None:
        save_path = os.path.join("outputs", "beta_turnover.png")

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    def plot_metric(ax, ycol, title, ylabel):
        sns.lineplot(data=turn_df, x="DayPair", y=ycol, hue="Site", marker="o", sort=False, ax=ax)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis='x', rotation=30)
        ax.legend(title=None)

    plot_metric(axes[0], "WhittakerTurnover", "Whittaker Turnover", "Whittaker")
    plot_metric(axes[1], "JaccardDissimilarity", "Jaccard Dissimilarity", "Jaccard")
    plot_metric(axes[2], "SorensenDissimilarity", "Sørensen Dissimilarity", "Sørensen")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print("Saved beta turnover plot:", save_path)
    return save_path


def main():
    csv_path = "Makdi.csv"
    print("Loading and cleaning:", csv_path)
    df = load_and_clean(csv_path)
    print("Parsed data shape:", df.shape)

    results_df = compute_metrics(df)
    print("Results:")
    pd.set_option('display.float_format', lambda x: '%.6f' % x)
    print(results_df.to_string(index=False))

    # Compute detailed per-species proportions & log-proportions
    detail_df = compute_detailed_table(df)

    # Ensure outputs folder exists
    out_dir = os.path.join("outputs")
    os.makedirs(out_dir, exist_ok=True)

    # Save aggregated results with headers
    agg_csv = os.path.join(out_dir, "aggregated_results.csv")
    results_df.to_csv(agg_csv, index=False)
    print("Saved aggregated CSV:", agg_csv)

    # Save detailed table CSV
    detail_csv = os.path.join(out_dir, "detailed_counts_proportions.csv")
    detail_df.to_csv(detail_csv, index=False)
    print("Saved detailed CSV:", detail_csv)

    # Also save an HTML report with both tables for visually-pleasant viewing
    try:
        html_path = os.path.join(out_dir, "tables_report.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write("<html><head><meta charset='utf-8'><title>Diversity Results</title>")
            f.write("<style>table{border-collapse:collapse;font-family:Arial;} td,th{border:1px solid #ddd;padding:6px;} th{background:#f4f4f4;}</style>")
            f.write("</head><body>")
            f.write("<h2>Aggregated results (per Day & Site)</h2>")
            f.write(results_df.to_html(index=False, classes='agg', float_format='%.6f'))
            f.write("<h2>Detailed counts and proportions (per Species)</h2>")
            f.write(detail_df.to_html(index=False, classes='detail', float_format='%.6f'))
            f.write("</body></html>")
        print("Saved HTML report:", html_path)
    except Exception as e:
        print("Warning: failed to write HTML report:", e)

    # Export to Excel (.xlsx) with two sheets: Aggregated and Detailed
    excel_path = os.path.join(out_dir, "diversity_tables.xlsx")
    try:
        # Try openpyxl engine first (allows column width tuning)
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            results_df.to_excel(writer, sheet_name="Aggregated", index=False)
            detail_df.to_excel(writer, sheet_name="Detailed", index=False)
            # Try to adjust column widths using openpyxl utilities
            try:
                from openpyxl.utils import get_column_letter
                wb = writer.book
                for sheet_name, df_sheet in [("Aggregated", results_df), ("Detailed", detail_df)]:
                    ws = wb[sheet_name]
                    for i, col in enumerate(df_sheet.columns, 1):
                        max_len = max(df_sheet[col].astype(str).map(len).max(), len(str(col))) + 2
                        ws.column_dimensions[get_column_letter(i)].width = max_len
            except Exception:
                pass
        print("Saved Excel file:", excel_path)
    except Exception as e:
        print("Excel export (openpyxl) failed:", e)
        # Fallback to xlsxwriter if available
        try:
            with pd.ExcelWriter(excel_path, engine="xlsxwriter") as writer:
                results_df.to_excel(writer, sheet_name="Aggregated", index=False)
                detail_df.to_excel(writer, sheet_name="Detailed", index=False)
                workbook = writer.book
                for sheet_name, df_sheet in [("Aggregated", results_df), ("Detailed", detail_df)]:
                    worksheet = writer.sheets[sheet_name]
                    for i, col in enumerate(df_sheet.columns):
                        max_len = max(df_sheet[col].astype(str).map(len).max(), len(str(col))) + 2
                        worksheet.set_column(i, i, max_len)
                # Apply numeric format to proportion columns if present
                try:
                    num_fmt = workbook.add_format({"num_format": "0.000000"})
                    if "Proportion" in detail_df.columns:
                        p_idx = list(detail_df.columns).index("Proportion")
                        worksheet = writer.sheets["Detailed"]
                        worksheet.set_column(p_idx, p_idx, 12, num_fmt)
                except Exception:
                    pass
            print("Saved Excel file (xlsxwriter):", excel_path)
        except Exception as e2:
            print("Excel export failed with xlsxwriter as well:", e2)
            print("To enable Excel export, install 'openpyxl' or 'xlsxwriter' (e.g. pip install openpyxl xlsxwriter)")

    out_prefix = os.path.join(out_dir, "simpson")
    shannon_file, simpson_file = plot_metrics(results_df, save_prefix=out_prefix)
    print("Saved plots:", shannon_file, simpson_file)
    # Rank-abundance plot
    rank_path = os.path.join(out_dir, "rank_abundance.png")
    try:
        ra_file = plot_rank_abundance(df, save_path=rank_path)
        if ra_file:
            print("Saved rank-abundance plot:", ra_file)
    except Exception as e:
        print("Failed to create rank-abundance plot:", e)
    # Total density bar plot (grouped by Site)
    try:
        td_path = os.path.join(out_dir, "total_density.png")
        td_file = plot_total_density_bar(results_df, save_path=td_path)
        if td_file:
            print("Saved total density plot:", td_file)
    except Exception as e:
        print("Failed to create total density bar plot:", e)
    # Whittaker family turnover (pairwise between consecutive days)
    try:
        wt_df = compute_whittaker_turnover(df)
        wt_csv = os.path.join(out_dir, "whittaker_turnover.csv")
        wt_df.to_csv(wt_csv, index=False)
        print("Saved Whittaker turnover CSV:", wt_csv)
        wt_path = os.path.join(out_dir, "whittaker_turnover.png")
        plot_whittaker_turnover(wt_df, save_path=wt_path)
        # Also create combined beta turnover figure (Whittaker, Jaccard, Sorensen)
        beta_path = os.path.join(out_dir, "beta_turnover.png")
        plot_beta_metrics(wt_df, save_path=beta_path)
    except Exception as e:
        print("Failed to compute or plot Whittaker turnover:", e)


if __name__ == "__main__":
    main()
