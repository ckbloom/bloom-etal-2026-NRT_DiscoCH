"""
compare.py

Plots the seasonal course of discoloration of several years on one
month/day axis (e.g. 2018 vs 2026): one line per year, or per year and
region when regions of a zone layer (e.g. forest districts) are chosen.

Each dataset is either a folder of mosaics, counted with
disco_statistics.discoloration_stats(), or a table that function (or
disco_statistics.summarize_discoloration()) already returned -- so a year that
was just summarized isn't counted again. Every date is moved onto the
common year 2000 (a leap year, so 29 Feb is safe) to line the seasons up.

  - layout="overlay": everything on one axis; the colour shows the region
    and the line style the year (with one region, colour = year).
  - layout="panels": one panel per region, with the years in the same
    colours in every panel -- easier to read than an overlay of many
    districts.
  - layout="summary": (A) all of Switzerland on top, (B) one panel per
    region below in the region's colour, the year shown by line style --
    the layout of clear_sky.plot_clear_sky().

Replaces plot_discoloration_comparison() of plot_discoloration_timeseries.py.
Differences:
  - any number of years, and regions from a zone layer;
  - larger text (font_scale);
  - one threshold for every dataset counted here, or per dataset with a
    "threshold" key in its dict (e.g. a lower one for a smoother series);
    tables passed in keep the threshold they were counted with;
  - the per-date hectare CSV is the long table of disco_statistics.py, written
    only with output_dir.

Usage (notebook):

    from src.disco_ch_operational.compare import plot_year_comparison

    plot_year_comparison({
        "2018": dict(mosaic_dir=mosaics_2018, pattern="Proba_mosaic_*.tif", year=2018),
        "2026": stats_2026,             # summarize_discoloration() result
    }, threshold=4000, output_dir=stats_output)

    # Per district (regions must be in every dataset, so count the 2018
    # mosaics with the same zones):
    plot_year_comparison({...}, zones=districts, zone_field="bzname",
                         regions=["Bezirk Aarau", "Bezirk Baden"], layout="panels")

    # National + biogeographic regions:
    plot_year_comparison({...}, zones=biogeo_regions, zone_field="DERegionNa",
                         region_names=BIOGEO_NAMES_EN, region_colors=BIOGEO_COLORS,
                         layout="summary", linestyles={"2018": "--", "2026": "-"})
"""

import os

import numpy as np
import pandas as pd

from src.disco_ch_operational.disco_statistics import TOTAL, discoloration_stats

LINESTYLES = ["-", "--", "-.", ":"]

# Biogeographic regions (DERegionNa of N2020_Revision_BiogeoRegion.shp): English names and colours
BIOGEO_NAMES_EN = {
    "Jura": "Jura",
    "Mittelland": "Plateau",
    "Alpennordflanke": "Northern Pre-Alps",
    "Alpensüdflanke": "Southern Pre-Alps",
    "Östliche Zentralalpen": "Eastern Central Alps",
    "Westliche Zentralalpen": "Western Central Alps",
}
BIOGEO_COLORS = {
    "Jura": "#cadde2",
    "Plateau": "#e3c575",
    "Northern Pre-Alps": "#e1885e",
    "Southern Pre-Alps": "#cb5d58",
    "Eastern Central Alps": "#5c80af",
    "Western Central Alps": "#7ea3b9",
}


def rc_params(font_scale=1.4):
    """matplotlib rcParams for larger text (12 pt x font_scale), black on
    white. The foreground colours are set too, so a dark IDE/notebook theme
    (white text and axes) can't leave them invisible on the white background."""
    from cycler import cycler
    from matplotlib import colormaps

    base = 12 * font_scale
    return {
        "font.size": base, "axes.titlesize": base * 1.35, "axes.labelsize": base * 1.15,
        "xtick.labelsize": base, "ytick.labelsize": base, "legend.fontsize": base,
        "legend.title_fontsize": base, "figure.titlesize": base * 1.5,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "text.color": "black", "axes.labelcolor": "black", "axes.titlecolor": "black",
        "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
        "grid.color": "#b0b0b0", "legend.facecolor": "white", "legend.edgecolor": "0.8",
        "legend.labelcolor": "black", "savefig.edgecolor": "white",
        "axes.prop_cycle": cycler(color=colormaps["tab10"].colors),
    }


A4_PORTRAIT = (8.27, 11.69)   # inches


def national_region_figure(regions, ncols=3, figsize=None, top_ratio=1.4):
    """Figure with (A) one wide panel on top (the national total) and (B)
    one panel per region below, ncols per row, the region panels sharing
    the y axis and every panel the x axis.

    :param figsize: (width, height) in inches, e.g. A4_PORTRAIT; None =
        6.5 in per column and 4.6 in per row of regions.
    :param top_ratio: height of panel A relative to one row of region panels.
    :return: (fig, ax_a, axes_b, ncols_used)
    """
    import matplotlib.pyplot as plt

    nrows = -(-len(regions) // ncols) if regions else 0
    ncols_used = min(ncols, len(regions)) if regions else 1
    fig = plt.figure(figsize=figsize or (6.5 * max(ncols_used, 2), 6.5 + 4.6 * nrows))
    gs = fig.add_gridspec(1 + nrows, ncols_used, height_ratios=[top_ratio] + [1] * nrows)
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_title("A", loc="left", fontweight="bold")
    ax_a.set_title("Switzerland")
    axes_b = []
    for i, r in enumerate(regions):
        ax = fig.add_subplot(gs[1 + i // ncols_used, i % ncols_used], sharex=ax_a,
                             sharey=axes_b[0] if axes_b else None)
        ax.set_title(r)
        axes_b.append(ax)
    if axes_b:
        axes_b[0].set_title("B", loc="left", fontweight="bold")
    return fig, ax_a, axes_b, ncols_used


def style_season_axes(axes, guides=True, percent=False, bottom_only=None, xlim=None):
    """Month/day x axis (major ticks at month starts, minor on the 15th,
    both labelled, rotated), y from 0, light grid. bottom_only: (axes, ncols) of a
    panel grid whose x labels are shown only on the bottom panel of each
    column. xlim: (start, end) dates of the x axis (year 2000), or None."""
    import matplotlib.dates as mdates
    import matplotlib.ticker as mtick

    for ax in axes:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonthday=15))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_minor_formatter(mdates.DateFormatter("%b %d"))   # the 15th labelled too
        if percent:
            ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        if xlim is not None:
            ax.set_xlim(*xlim)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        if guides:
            ax.grid(axis="x", which="major", color="0.8", linewidth=0.8)
            ax.grid(axis="x", which="minor", color="0.9", linewidth=0.6)
            ax.set_axisbelow(True)
        ax.tick_params(axis="x", which="both", labelbottom=True)
        for t in ax.get_xticklabels(which="both"):
            t.set_rotation(45)
            t.set_ha("right")
    if bottom_only:
        grid, ncols = bottom_only
        for i, ax in enumerate(grid):
            if i + ncols < len(grid):
                ax.tick_params(axis="x", which="both", labelbottom=False)


def _marker_kw(markers, label):
    """Plot keywords marking a dataset's data points: {} when `markers` has
    no entry for it, else that marker at a size that sits on a 2 pt line."""
    m = (markers or {}).get(label)
    return {} if m is None else dict(marker=m, markersize=4.5)


def _plot_summary(data, labels, regions, value, region_color, year_style, ylabel, heading, ncols,
                  guides, is_prop, figsize=A4_PORTRAIT, top_ratio=1.8, national_color=None,
                  national_style=None, national_only=(), regions_like_national=False, xlim=None,
                  markers=None):
    """layout="summary" of plot_year_comparison(): (A) "All" in black, or
    with national_color / national_style ({label: ...}) each dataset in its
    own colour and line style; (B) one panel per region in its colour, the
    line style is the dataset, or with regions_like_national each dataset
    styled as in (A); datasets in national_only are drawn in (A) only.
    markers ({label: marker}) marks each dataset's data points in both.
    heading None = no figure title."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mk = lambda lab: _marker_kw(markers, lab)
    a_color = {lab: (national_color or {}).get(lab, "black") for lab in labels}
    a_style = {lab: (national_style or {}).get(lab, year_style[lab]) for lab in labels}
    b_labels = [lab for lab in labels if lab not in set(national_only)]
    zones = [r for r in regions if r != TOTAL]
    fig, ax_a, axes_b, ncols_used = national_region_figure(zones, ncols, figsize, top_ratio)
    for ax, r in [(ax_a, TOTAL)] + list(zip(axes_b, zones)):
        for lab in (labels if r == TOTAL else b_labels):
            d = data[(data.dataset == lab) & (data.zone == r)].sort_values("season_date")
            if d.empty:
                continue
            color, ls = ((a_color[lab], a_style[lab]) if r == TOTAL or regions_like_national
                         else (region_color[r], year_style[lab]))
            ax.plot(d.season_date, d[value], color=color, linestyle=ls, linewidth=2.2, **mk(lab))
    ax_a.set_ylabel(ylabel)
    for i, ax in enumerate(axes_b):
        if i % ncols_used == 0:
            ax.set_ylabel(ylabel)
    style_season_axes([ax_a] + axes_b, guides, is_prop, (axes_b, ncols_used), xlim)
    handle = lambda c, ls, lab: Line2D([], [], color=c, linestyle=ls, linewidth=2.2, **mk(lab))
    ax_a.legend([handle(a_color[lab], a_style[lab], lab) for lab in labels], labels,
                loc="upper left", handlelength=3)
    b_key = axes_b and not regions_like_national and (any(a_style[lab] != year_style[lab] for lab in b_labels)
                        or len(b_labels) < len(labels))
    if heading:
        fig.suptitle(heading)
    xlabel = fig.supxlabel("Date (month/day)")
    fig.tight_layout()
    if b_key:
        # panel B draws the datasets in other line styles than A: their own key, directly
        # under the date label (below the figure's edge; saved with bbox_inches="tight")
        fig.canvas.draw()
        bottom = xlabel.get_window_extent().transformed(fig.transFigure.inverted()).y0
        fig.legend([handle("black", year_style[lab], lab) for lab in b_labels], b_labels,
                   loc="upper center", bbox_to_anchor=(0.5, bottom), ncol=len(b_labels),
                   handlelength=3, frameon=False)
    return fig


def collect_stats(datasets, threshold=4000, zones=None, zone_field="bzname", **stats_kw):
    """One long table (disco_statistics.discoloration_stats() columns plus
    "dataset" and "threshold") from {label: DataFrame | dict(mosaic_dir=...,
    pattern=..., year=..., nodata=..., threshold=...)}; dict entries are
    counted with their own "threshold" if given, else `threshold`, and with
    `zones`, plus stats_kw (chunk_size, max_workers). A DataFrame keeps its
    "threshold" column if it has one, else the threshold is unknown (NaN)."""
    tables = []
    for label, src in datasets.items():
        if isinstance(src, pd.DataFrame):
            df = src.copy()
            thr = df["threshold"] if "threshold" in df else np.nan
        else:
            src = dict(src) if isinstance(src, dict) else {"mosaic_dir": src}
            thr = src.pop("threshold", threshold)
            df = discoloration_stats(threshold=thr, zones=zones, zone_field=zone_field,
                                     **src, **stats_kw)
        df["date"] = pd.to_datetime(df["date"])
        df["threshold"] = thr
        df.insert(0, "dataset", str(label))
        tables.append(df)
    return pd.concat(tables, ignore_index=True)


def plot_year_comparison(datasets, threshold=4000, zones=None, zone_field="bzname", regions=None,
                         layout="overlay", ncols=3, font_scale=None, value="proportion",
                         title=None, output_dir=None, output_name=None, show=True, linestyles=None,
                         colors=None, region_names=None, region_colors=None, guides=True,
                         figsize=A4_PORTRAIT, top_ratio=1.8, national_colors=None,
                         national_linestyles=None, national_only=(), regions_like_national=False,
                         season=None, markers=None, **stats_kw):
    """Plots `value` of each dataset against month/day.

    :param datasets: {label: DataFrame or dict(mosaic_dir, pattern, year,
        nodata) or mosaic_dir} -- see collect_stats(). Labels are the
        legend entries, e.g. "2018".
    :param threshold: for the datasets counted here (stored value, 4000 =
        40 %); a dataset dict's own "threshold" key overrides it, e.g.
        {"Retro": dict(mosaic_dir=..., year=2026, threshold=2000)}. The
        title shows one threshold, or each dataset's when they differ.
    :param zones, zone_field: zone layer for the datasets counted here.
    :param regions: region names to plot (e.g. ["All", "Bezirk Aarau"]);
        None = those present in every dataset: "All" plus every zone when
        all datasets were counted with the same zones, else just "All".
        In an overlay "All" is drawn in black.
    :param linestyles: {label: line style} per dataset, e.g. {"2018": "--"}
        (default: "-", "--", "-.", ":" in order). In an overlay of several
        regions the colour is the region and the line style the dataset,
        with a separate legend for each.
    :param markers: {label: matplotlib marker} marking that dataset's data
        points on its line and in its legend entry, e.g. {"2026": "o"};
        datasets not listed are plain lines.
    :param colors: {label: colour} per dataset, e.g. {"2018": "0.55"}
        (default: tab10). Used where the colour is the dataset (one region,
        panels) and in the dataset legend of a region overlay.
    :param region_names: {zone name: display name}, e.g. BIOGEO_NAMES_EN;
        applied to the table first, so `regions` and region_colors use the
        display names.
    :param region_colors: {region: colour}, e.g. BIOGEO_COLORS; its order is
        the legend order. Other regions get tab10 colours.
    :param guides: light vertical guide lines at the month starts and the
        15th.
    :param layout: "overlay" (one axis), "panels" (one per region) or
        "summary": (A) "All" in black on top, (B) one panel per other
        region below in its region colour, the dataset shown by line style
        (pass e.g. linestyles={"2018": "--", "2026": "-"}).
    :param ncols: panels per row.
    :param font_scale: text size relative to 12 pt; None = 0.85 for
        "summary" (A4), 1.4 otherwise.
    :param figsize, top_ratio: layout="summary" only: figure size in inches
        (default A4 portrait; None = sized by the number of panels) and the
        height of panel A relative to one row of region panels.
    :param national_colors, national_linestyles: layout="summary" only:
        {label: colour / line style} for panel A (Switzerland), e.g. NRT grey
        and Retro black, both solid; default black in `linestyles`. When they
        differ from `linestyles`, the first region panel gets its own key.
    :param national_only: layout="summary" only: labels drawn in panel A
        only, e.g. a run at a second threshold.
    :param regions_like_national: layout="summary" only: the region panels
        draw each dataset in its panel A colour and line style (no region
        colours, no separate key) instead of the region colour.
    :param season: ("MM-DD", "MM-DD") clips the plot to that part of the
        season, e.g. ("06-01", "09-15") for June to mid September (both
        days included); None = every date. The returned table and the
        saved csv keep every date.
    :param title: figure title; None = the default heading (with the
        threshold), "" = no title.
    :param value: "proportion" (shown as %), "discolored_ha" or a
        statistics column.
    :param output_dir: saves <output_name>.png and the counts as
        <output_name>.csv there; output_name defaults to
        discoloration_comparison_<labels>.
    :return: the long table of every dataset.
    """
    import matplotlib.pyplot as plt

    stats = collect_stats(datasets, threshold, zones, zone_field, **stats_kw)
    if region_names:
        stats["zone"] = stats["zone"].replace(region_names)
    region_colors = dict(region_colors or {})
    labels = [str(k) for k in datasets]
    if regions is None:
        common = set.intersection(*(set(stats.loc[stats.dataset == lab, "zone"]) for lab in labels))
        regions = (([TOTAL] if TOTAL in common else []) + [r for r in region_colors if r in common]
                   + sorted(common - {TOTAL} - set(region_colors)))
    else:
        regions = [regions] if isinstance(regions, str) else list(regions)
        missing = {(lab, r) for lab in labels for r in regions
                   if not ((stats.dataset == lab) & (stats.zone == r)).any()}
        if missing:
            print("  Not in the data (no line): " + ", ".join(f"{r} [{lab}]" for lab, r in sorted(missing)))
    if layout not in ("overlay", "panels", "summary"):
        raise ValueError(f"layout must be 'overlay', 'panels' or 'summary', got {layout!r}")

    data = stats[stats.zone.isin(regions)].copy()
    data["season_date"] = data["date"].map(lambda d: d.replace(year=2000))
    xlim = None
    if season is not None:
        xlim = tuple(pd.Timestamp(f"2000-{md}") for md in season)
        data = data[data.season_date.between(*xlim)]
    is_prop = value == "proportion"
    ylabel = {"proportion": "Beech forest discolored",
              "discolored_ha": "Discolored beech forest (ha)"}.get(value, value)

    palette = rc_params()["axes.prop_cycle"].by_key()["color"]
    colors = colors or {}
    year_color = {lab: colors.get(lab, palette[i % len(palette)]) for i, lab in enumerate(labels)}
    zone_names = [r for r in regions if r != TOTAL and r not in region_colors]
    region_color = {r: palette[i % len(palette)] for i, r in enumerate(zone_names)}
    region_color.update(region_colors)
    region_color[TOTAL] = "black"
    linestyles = linestyles or {}
    year_style = {lab: linestyles.get(lab, LINESTYLES[i % len(LINESTYLES)])
                  for i, lab in enumerate(labels)}

    # Threshold note: one value for all, or per dataset when they differ
    # (datasets passed as tables without a threshold column are left out).
    thr_by_label = {lab: stats.loc[stats.dataset == lab, "threshold"].dropna().unique() for lab in labels}
    thr_by_label = {lab: t[0] for lab, t in thr_by_label.items() if len(t) == 1}
    if not is_prop or not thr_by_label:
        thr = None
    elif len(set(thr_by_label.values())) == 1:
        thr = f"threshold ≥ {next(iter(thr_by_label.values())) / 10000:g}"
    else:
        thr = "thresholds: " + ", ".join(f"{lab} ≥ {t / 10000:g}" for lab, t in thr_by_label.items())
    if title == "":                     # no title (e.g. a figure with a caption)
        heading = thr = ""
    else:
        heading = title or ("Proportion of European beech forest discolored" if is_prop else ylabel)

    if font_scale is None:
        font_scale = 0.85 if layout == "summary" else 1.4
    with plt.rc_context(rc_params(font_scale)):
        if layout == "summary":
            fig = _plot_summary(data, labels, regions, value, region_color, year_style, ylabel,
                                heading + (f"\n({thr})" if thr else ""), ncols, guides, is_prop,
                                figsize, top_ratio, national_colors, national_linestyles,
                                national_only, regions_like_national, xlim, markers)
        elif layout == "panels" and len(regions) > 1:
            ncols = min(ncols, len(regions))
            nrows = -(-len(regions) // ncols)
            fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.8 * nrows),
                                     sharex=True, sharey=True, squeeze=False)
            panels = dict(zip(regions, axes.ravel()))
            for ax in axes.ravel()[len(regions):]:
                ax.set_visible(False)
        else:
            fig, ax = plt.subplots(figsize=(13, 7))
            panels = {r: ax for r in regions}

        if layout != "summary":
            for r, ax in panels.items():
                for lab in labels:
                    d = data[(data.dataset == lab) & (data.zone == r)].sort_values("season_date")
                    if d.empty:
                        continue
                    ls = year_style[lab]
                    if layout == "panels" or len(regions) == 1:
                        kw = dict(color=year_color[lab], linestyle=ls, label=lab)
                    else:
                        kw = dict(color=region_color[r], linestyle=ls, label=f"{r} ({lab})")
                    ax.plot(d.season_date, d[value], linewidth=2, **kw, **_marker_kw(markers, lab))
                if layout == "panels" and len(regions) > 1:
                    ax.set_title(r)

            all_axes = list(dict.fromkeys(panels.values()))
            style_season_axes(all_axes, guides, is_prop, xlim=xlim)

            if len(all_axes) == 1:
                ax = all_axes[0]
                if heading:
                    ax.set_title(heading + (f"\n({thr})" if thr else ""))
                ax.set_xlabel("Date (month/day)")
                ax.set_ylabel(ylabel)
                if len(regions) > 1:
                    # two untitled legends in the plot: colour = region, line style = dataset
                    from matplotlib.lines import Line2D
                    small = plt.rcParams["legend.fontsize"] * 0.85
                    reg = ax.legend([Line2D([], [], color=region_color[r], linewidth=3) for r in regions],
                                    regions, loc="upper left", fontsize=small)
                    ax.add_artist(reg)
                    # dataset legend just right of the region legend (curves are still low there)
                    fig.canvas.draw()
                    right = ax.transAxes.inverted().transform(reg.get_window_extent())[1, 0]
                    ax.legend([Line2D([], [], color=year_color[lab], linewidth=2, linestyle=year_style[lab],
                                      **_marker_kw(markers, lab))
                               for lab in labels],
                              labels, loc="upper left", bbox_to_anchor=(right + 0.01, 1),
                              fontsize=small, handlelength=3)
                else:
                    ax.legend(loc="upper left")
            else:
                if heading:
                    fig.suptitle(heading + (f" ({thr})" if thr else ""))
                fig.supxlabel("Date (month/day)")
                fig.supylabel(ylabel)
                all_axes[0].legend(loc="upper left")
            fig.tight_layout()

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            name = output_name or "discoloration_comparison_" + "_vs_".join(
                lab.replace(" ", "") for lab in labels)
            png = os.path.join(output_dir, name + ".png")
            fig.savefig(png, dpi=200, bbox_inches="tight")
            stats.to_csv(os.path.join(output_dir, name + ".csv"), index=False,
                         date_format="%Y-%m-%d", encoding="utf-8-sig")
            print(f"Saved {png} and {name}.csv")
        if show:
            plt.show()
        plt.close(fig)
    return stats
