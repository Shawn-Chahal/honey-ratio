import os
from collections import Counter

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import matthews_corrcoef
from sklearn.neighbors import KernelDensity
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import source.utilities.functions as src_func
from source.utilities.constants import *

mpl.rcParams['mathtext.default'] = 'regular'


def add_subplot_id(ax, idx, x_pos=(-0.02), y_pos=1.03, fontsize=12):
    if x_pos > 0.0:
        ha = "left"
    else:
        ha = "right"

    if y_pos > 1.0:
        va = "bottom"
    else:
        va = "top"

    ax.text(x_pos, y_pos, f"({LETTERS[idx]})", color="black", transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize)


def rank_to_swarm(x_rank):
    if x_rank.size == 0:
        return x_rank

    x_rank = x_rank - np.amin(x_rank)
    set_rank = np.unique(x_rank)

    map_swarm_idx = []

    idx_low = 0
    idx_high = len(set_rank) - 1
    for i in range(len(set_rank)):
        map_swarm_idx.append(idx_low)
        map_swarm_idx.append(idx_high)
        idx_low += 1
        idx_high -= 1

    map_swarm_idx = map_swarm_idx[:len(set_rank)]

    map_swarm = {}
    for idx_key in range(set_rank.size):
        idx_value = map_swarm_idx[idx_key]
        map_swarm[set_rank[idx_key]] = set_rank[idx_value]

    x_swarm = np.zeros_like(x_rank)
    for i in range(x_rank.size):
        x_swarm[i] = map_swarm[x_rank[i]]

    return x_swarm


def swarm_plot(ax, x, y, features, n_markers_per_col=5, plot_mean=False, plot_median=False,
               plot_lod=False, label_zeros=False, alpha=0.3, dict_thresholds=None, kwargs_threshold=None, markersize=2):
    ft_unique = np.unique(y)
    ft_width = WIDTH_SWARM / ft_unique.size
    interswarm_width_offset = np.round(n_markers_per_col / 8)

    ax.set_xlim(-0.5, len(features) - 0.5)

    for idx_feature, feature in enumerate(features):
        ax.axvline(idx_feature + 0.5, linewidth=1, linestyle="-", color="black", alpha=0.1)

        x_feature = x[:, idx_feature]

        if dict_thresholds is not None:
            thresholds = dict_thresholds[feature]

            kwargs_threshold_base = dict(linewidth=1, linestyle="--", color="black", alpha=0.7)
            if kwargs_threshold is None:
                kwargs_threshold = kwargs_threshold_base
            else:
                for key in kwargs_threshold_base.keys():
                    if key not in kwargs_threshold.keys():
                        kwargs_threshold[key] = kwargs_threshold_base[key]

            for threshold in thresholds:
                width_threshold = np.mean([WIDTH_SWARM, 1])
                x_threshold = [idx_feature - width_threshold / 2, idx_feature + width_threshold / 2]
                y_threshold = [threshold, threshold]

                ax.plot(x_threshold, y_threshold, **kwargs_threshold)

        for i, ft in enumerate(ft_unique):

            mask = (y == ft)
            x_ft = x_feature[mask]

            mask_undefined = np.isnan(x_ft)
            mask_defined = ~mask_undefined
            n_undefined_samples = np.sum(mask_undefined)

            x_ft = x_ft[mask_defined]

            y_plot = np.sort(x_ft)

            width_marker = ft_width / n_markers_per_col
            x_rank = (np.arange(y_plot.size) % (n_markers_per_col - interswarm_width_offset)) * width_marker
            x_swarm = rank_to_swarm(x_rank)
            x_plot = (idx_feature - WIDTH_SWARM / 2) + i * ft_width + x_swarm

            kwargs_scatter = dict(s=markersize, color=COLORS[i], marker=MARKERS[i], alpha=alpha, edgecolors='none')

            if (idx_feature == 0) and not plot_mean:
                label = src_func.sentence_case(ft)
                if n_undefined_samples > 0:
                    label += f" ({n_undefined_samples})"

                ax.scatter(x_plot, y_plot, label=label, **kwargs_scatter)
            else:
                ax.scatter(x_plot, y_plot, **kwargs_scatter)

            if x_plot.size > 0:

                x_left = np.amin(x_plot)
                x_right = np.amax(x_plot)
                x_range = x_right - x_left
                x_mid = (x_left + x_right) / 2

                box_width = 0.9 * (x_range + ft_width) / 2

                if plot_median:
                    props_boxplot = dict(color=COLORS[i], linewidth=1, alpha=0.9)
                    ax.boxplot(y_plot, positions=[x_mid], widths=box_width, showfliers=False, capprops=props_boxplot,
                               boxprops=props_boxplot, whiskerprops=props_boxplot, medianprops=props_boxplot)

                if plot_mean:
                    feature_mean = np.mean(x_ft)
                    feature_sd = np.std(x_ft)

                    ax.errorbar([x_mid], [feature_mean], yerr=feature_sd, ecolor=COLORS[i], elinewidth=1.5, capsize=3,
                                capthick=1.5, linestyle="", alpha=0.9, zorder=0)

                    kwargs_mean = dict(s=20, color=COLORS[i], marker=MARKERS[i], edgecolors='black', linewidths=1,
                                       alpha=0.9, zorder=1)

                    if idx_feature == 0:
                        ax.scatter([x_mid], [feature_mean], label=src_func.sentence_case(ft), **kwargs_mean)
                    else:
                        ax.scatter([x_mid], [feature_mean], **kwargs_mean)

                if label_zeros:
                    n_zeros = np.sum(y_plot == 0)

                    offset = 0.15 * FONTSIZE_ND
                    ax.text(x_mid, -offset, s=f"{n_zeros}", color=COLORS[i], fontsize=FONTSIZE_ND,
                            ha="center", va="top")
                    ax.set_ylim(bottom=-0.55 * FONTSIZE_ND)

    if plot_lod:
        ax.axhline(0, linewidth=1, linestyle="-", color="black", alpha=0.1)


""" Single-Core """


def plot_feature_kde(dataset, floral_type, feature, compound):
    fontsize_title = 6
    fontsize_xy_label = 6
    fontsize_legend = 4
    fontsize_ticks = 5

    kwargs_subplot_id = dict(y_pos=0.975, fontsize=6)

    data = src_func.get_data(dataset, remove_blanks=True)

    idx_feature = np.argmax(data.features == feature)
    x_feature = data.x[:, idx_feature]
    y_ft = np.where(data.y == floral_type, 1, 0)

    fts = np.unique(data.y)

    x_ranges = []
    for ft in fts:
        mask = (data.y == ft)
        x_ft = x_feature[mask]

        x_ft_mean = np.mean(x_ft)
        x_ft_sd = np.std(x_ft)

        x_ranges.append(x_ft_mean - 3 * x_ft_sd)
        x_ranges.append(x_ft_mean + 3 * x_ft_sd)

    x_ranges.append(np.amin(x_feature))
    x_ranges.append(np.amax(x_feature))

    xlim_left = np.amin(x_ranges)
    xlim_right = np.amax(x_ranges)
    x_resolution = 1000
    x_plot = np.expand_dims(np.linspace(xlim_left, xlim_right, x_resolution), axis=1)

    fig, axs = plt.subplots(1, 2, figsize=(WIDTH_SINGLE, 1.75), dpi=DPI, layout="constrained")

    bins = int(np.sqrt(x_feature.size) + 1)

    y_pdf = []
    y_all = []
    dict_kde = {}
    for i, ft in enumerate(fts):
        mask = (data.y == ft)
        x_ft = np.expand_dims(x_feature[mask], axis=1)

        bandwidth = 1.06 * np.std(x_ft) * (x_ft.size ** (-0.2))
        kde = KernelDensity(bandwidth=bandwidth, kernel='gaussian')
        kde.fit(x_ft)
        dict_kde[ft] = kde
        y_plot = np.exp(kde.score_samples(x_plot))

        y_pdf.append(y_plot)

        if ft == floral_type:
            n, _, _ = axs[0].hist(x_feature[mask], bins=bins, range=(xlim_left, xlim_right), density=True,
                                  color=COLORS[i], alpha=0.2, zorder=0)
            y_all.append(np.max(n))

        # print(f"{ft:20s}: {x_plot[np.argmax(y_plot), 0]:5.1f}")
        axs[0].plot(x_plot, y_plot, color=COLORS[i], label=src_func.sentence_case(ft), linewidth=1, alpha=0.9, zorder=1)

        y_all.append(np.max(y_plot))

    title = f"{dataset[:3]}: {int(dataset[3:])} | {src_func.sentence_case(floral_type)} | {compound}"
    axs[0].set_title(title, fontsize=fontsize_title)
    axs[0].set_xlabel(r"$log_2$-scaled intensity", fontsize=fontsize_xy_label)
    axs[0].set_ylabel("Probability density", fontsize=fontsize_xy_label)
    axs[0].legend(loc="upper left", ncols=1, fontsize=fontsize_legend)
    axs[0].set_xlim(left=xlim_left, right=xlim_right)
    axs[0].set_ylim(bottom=0, top=1.35 * np.max(y_all))
    axs[0].tick_params(axis='both', which='major', labelsize=fontsize_ticks)
    # axs[0].set_box_aspect(1)

    add_subplot_id(axs[0], 0, x_pos=0.87, **kwargs_subplot_id)

    """ ROC on axs[1] """
    x_unique = np.unique(x_feature)
    search_thresholds = (x_unique[:-1] + x_unique[1:]) / 2

    thresholds = [x_unique[0] - (x_unique[1] - x_unique[0]) / 2]
    thresholds += list(search_thresholds)
    thresholds += [x_unique[-1] + (x_unique[-1] - x_unique[-2]) / 2]
    thresholds = np.unique(thresholds)

    axs[1].plot([0, 1], [0, 1], linewidth=0.5, linestyle="--", color="tab:grey", alpha=0.5, zorder=0)

    tprs_all = []
    fprs_all = []
    for fold_id_test in range(K_FOLDS):
        fold_ids_train = [i for i in range(K_FOLDS) if i != fold_id_test]
        fold_ids_test = [fold_id_test]

        mask_fold_train = src_func.get_folds_mask(fold_ids_train, data.fold_ids)
        mask_fold_test = src_func.get_folds_mask(fold_ids_test, data.fold_ids)

        x_train = x_feature[mask_fold_train]
        y_train = y_ft[mask_fold_train]

        x_test = x_feature[mask_fold_test]
        y_test = y_ft[mask_fold_test]

        tprs = []
        fprs = []
        for threshold in thresholds:
            y_pred = np.where(x_test > threshold, 1, 0)

            tpr, fpr = src_func.get_tpr_fpr(y_test, y_pred)

            tprs.append(tpr)
            fprs.append(fpr)

        axs[1].plot(fprs, tprs, label=f"Fold {fold_id_test}", color=COLORS[fold_id_test], linewidth=1, linestyle="-",
                    alpha=0.1, zorder=2)

        tprs_all.append(tprs)
        fprs_all.append(fprs)

    tprs_all = np.array(tprs_all)
    fprs_all = np.array(fprs_all)

    tprs_mean = np.mean(tprs_all, axis=0)
    fprs_mean = np.mean(fprs_all, axis=0)

    tprs_sd = np.std(tprs_all, axis=0)

    tprs_upper = tprs_mean + tprs_sd
    tprs_lower = tprs_mean - tprs_sd

    axs[1].plot(fprs_mean, tprs_mean, label="Mean", color="black", linewidth=1.5, linestyle="-", alpha=0.9, zorder=3)
    axs[1].fill_between(fprs_mean, tprs_lower, tprs_upper, label=r"$\pm$ 1 SD", color="tab:grey", edgecolor=None,
                        alpha=0.3, zorder=1)

    # axs[1].set_aspect('equal')

    mass, rt = src_func.numerical_mass_rt(feature)

    title = f"{mass} Da @ {rt:.3f} min"
    axs[1].set_title(title, fontsize=fontsize_title)
    axs[1].set_xlabel("False positive rate", fontsize=fontsize_xy_label)
    axs[1].set_ylabel("True positive rate", fontsize=fontsize_xy_label)
    axs[1].legend(loc="best", ncols=1, fontsize=fontsize_legend)
    axs[1].set_xlim(right=1)
    axs[1].set_ylim(bottom=0)
    axs[1].tick_params(axis='both', which='major', labelsize=fontsize_ticks)
    # axs[1].set_box_aspect(1)
    add_subplot_id(axs[1], 1, x_pos=0.02, **kwargs_subplot_id)

    title = f"{dataset[:3]}: {int(dataset[3:])} | {src_func.sentence_case(floral_type)} | {compound} | "
    title += f"{mass} Da @ {rt:.3f} min"
    # fig.suptitle(title, fontsize=fontsize_suptitle)

    suffix = "_".join(feature.split("@"))
    filename = src_func.get_filename(PREFIX_FIGURE, TAG_FEATURE_KDE, dataset, floral_type, "png", suffix)

    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)

    print(filename)


def plot_compare_speed():
    fig, ax = plt.subplots(1, 1, figsize=(WIDTH_SINGLE, 3.2), dpi=DPI, layout="constrained")

    marker_types = (MT_BINARY, MT_THRESHOLD, MT_INTERVAL_BF, MT_INTERVAL_DT, MT_INTERVAL_C)

    df = pd.read_csv(os.path.join(DIR_TABLES, f"{PREFIX_TABLE}_{TAG_COMPARE_SPEED}.csv"))

    x_min = []
    x_max = []

    y_min = []
    y_max = []

    for i, marker_type in enumerate(marker_types):
        mask = df.loc[:, COL_MARKER_TYPE] == marker_type
        df_mt = df.loc[mask, :]
        df_mt = df_mt.sort_values(by=[COL_SAMPLE_SIZE])

        x_plot = df_mt.loc[:, COL_SAMPLE_SIZE].to_numpy()
        y_plot = (df_mt.loc[:, COL_TIME_S].to_numpy() / df_mt.loc[:, COL_N_ITERATIONS].to_numpy())

        x_min.append(np.min(x_plot))
        x_max.append(np.max(x_plot))

        y_min.append(np.min(y_plot))
        y_max.append(np.max(y_plot))

        ax.scatter(x_plot, y_plot, color=COLORS[i], marker=MARKERS[i], label=marker_type, alpha=0.7, s=6,
                   edgecolors="none", zorder=i)

    x_min = np.min(x_min)
    x_max = np.max(x_max)

    y_min = 10 ** np.floor(np.log10(np.min(y_min)))
    y_max = 10 ** np.ceil(np.log10(np.max(y_max)))

    ax.set_xlim(left=x_min, right=x_max)
    ax.set_ylim(bottom=y_min, top=y_max)

    ax.set_xlabel("Number of samples", fontsize=FONTSIZE_XY_LABEL)
    ax.set_ylabel("Computation time [s]", fontsize=FONTSIZE_XY_LABEL)
    ax.legend(fontsize=FONTSIZE_LEGEND)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE_TICKS)

    ax.set_xscale("log")
    ax.set_yscale('log')

    filename = f"{PREFIX_FIGURE}_{TAG_COMPARE_SPEED}.png"

    fig.savefig(os.path.join(DIR_FIGURES, filename))

    plt.close(fig)

    print(filename)


def plot_floral_type_distribution():
    data = src_func.get_data(DS_PHT03000, remove_blanks=True)
    counter = Counter(data.y)
    fts = np.unique(data.y)
    tags = []
    x = []
    for ft in fts:
        ft_count = counter[ft]
        ft_frac = counter[ft] / data.y.size
        tag = f"{ft}\n{ft_count} ({ft_frac:.0%})"
        tags.append(tag)
        x.append(ft_frac)

    colors = COLORS[:len(x)]
    wedgeprops = dict(width=0.5, edgecolor="black", linewidth=1.5)
    bbox = dict(boxstyle="square,pad=0.3", fc="white", ec="black", lw=1)
    arrowprops = dict(arrowstyle="-", connectionstyle="arc3,rad=0")
    r = 1.4

    fig, ax = plt.subplots(1, 1, figsize=(WIDTH_DOUBLE, 4.0), dpi=DPI, layout="constrained")
    wedges, _ = ax.pie(x, colors=colors, wedgeprops=wedgeprops, startangle=-90, normalize=True)

    for tag, p in zip(tags, wedges):
        ang = (p.theta2 - p.theta1) / 2. + p.theta1
        y = np.sin(np.deg2rad(ang))
        x = np.cos(np.deg2rad(ang))
        ax.annotate(tag, xy=(x, y), xytext=(r * x, r * y), horizontalalignment="center", arrowprops=arrowprops,
                    bbox=bbox, zorder=0, va="center")

    filename = f"{PREFIX_FIGURE}_{TAG_FLORAL_TYPE_DISTRIBUTION}.png"

    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)

    print(filename)


def plot_mass_rt():
    mass_all = []
    rt_all = []

    fig, axs = plt.subplots(1, 2, figsize=(WIDTH_DOUBLE, 3.5), dpi=DPI, layout="constrained")

    for subplot_id, (ax, dataset) in enumerate(zip(axs, DATASETS)):

        data = src_func.get_data(dataset, remove_blanks=False)
        data_ex_blanks = src_func.get_data(dataset, remove_blanks=True)

        features_honey = list(data_ex_blanks.features)
        features_blank = [feature for feature in data.features if feature not in features_honey]

        mass_honey = []
        rt_honey = []

        for feature in features_honey:
            mass, rt = src_func.numerical_mass_rt(feature)
            mass_honey.append(mass)
            rt_honey.append(rt)

        mass_blank = []
        rt_blank = []

        for feature in features_blank:
            mass, rt = src_func.numerical_mass_rt(feature)
            mass_blank.append(mass)
            rt_blank.append(rt)

        mass_all.extend(mass_honey + mass_blank)
        rt_all.extend(rt_honey + rt_blank)

        kwargs_scatter = dict(alpha=0.1, s=4, edgecolors='none')
        ax.scatter(rt_honey, mass_honey, label="Honey", color=COLORS[0], marker=MARKERS[0], **kwargs_scatter)
        ax.scatter(rt_blank, mass_blank, label="Blank", color=COLORS[1], marker=MARKERS[1], **kwargs_scatter)

        title = f"{dataset[:3]}: {int(dataset[3:])} | {data.features.size} features"

        ax.set_title(title, fontsize=FONTSIZE_TITLE)
        ax.set_xlabel("Retention time [min]", fontsize=FONTSIZE_XY_LABEL)
        ax.set_ylabel("Mass [Da]", fontsize=FONTSIZE_XY_LABEL)
        ax.tick_params(axis='both', which='major', labelsize=FONTSIZE_TICKS)
        ax.legend(fontsize=FONTSIZE_LEGEND)

        add_subplot_id(ax, subplot_id)

        """ PLOT END """

    buffer = 0.05

    rt_min = np.amin(rt_all)
    rt_max = np.amax(rt_all)
    rt_range = rt_max - rt_min

    mass_min = 0.0
    mass_max = np.amax(mass_all)
    mass_range = mass_max - mass_min

    x_left = rt_min - buffer * rt_range
    x_right = rt_max + buffer * rt_range

    y_bottom = mass_min - buffer * mass_range
    y_top = mass_max + buffer * mass_range

    for ax in axs:
        ax.set_xlim(left=x_left, right=x_right)
        ax.set_ylim(bottom=y_bottom, top=y_top)

    filename = f"{PREFIX_FIGURE}_{TAG_MASS_RT}.png"

    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)

    print(filename)


def plot_required_fold_change():
    y_all = []

    fig, axs = plt.subplots(1, 2, figsize=(WIDTH_DOUBLE, 3.5), dpi=DPI, layout="constrained")

    for i, (ax, dataset) in enumerate(zip(axs, DATASETS)):
        df = pd.read_csv(os.path.join(DIR_DATASETS, f"{TAG_FOLD_CHANGE_DERIVATIVES}_{dataset}.csv"))

        x_plot = df.loc[:, COL_LOG10_FC].to_numpy()

        y = df.loc[:, COL_Y].to_numpy()
        y_d1 = df.loc[:, COL_Y_D1].to_numpy()
        y_d2 = df.loc[:, COL_Y_D2].to_numpy()

        y_plots = [y, y_d1, y_d2]
        labels = ["y = fraction of\nfeatures eliminated", "y'", "y''"]

        for j, (y_plot, label) in enumerate(zip(y_plots, labels)):
            ax.plot(x_plot, y_plot, label=label, linestyle="-", linewidth=1, color=COLORS[j], marker=MARKERS[j],
                    markersize=3, markeredgecolor="none", alpha=0.7, zorder=0)

            y_all.extend(y_plot)

        mask = x_plot > 0.
        fc_threshold = x_plot[mask][np.argmax(y_d2[mask]) - 1]

        ax.axvline(fc_threshold, linewidth=1, linestyle="--", color="black", alpha=0.7, zorder=1)

        ax.set_title(f"PHT: {int(dataset[3:])}", fontsize=FONTSIZE_TITLE)
        ax.set_xlabel(r"$log_{10}$(fold change) sample vs blank", fontsize=FONTSIZE_XY_LABEL)

        ax.set_xlim(left=max(-2., np.min(x_plot)), right=np.max(x_plot))
        ax.tick_params(axis='both', which='major', labelsize=FONTSIZE_TICKS)

        ax.legend(fontsize=FONTSIZE_LEGEND)
        add_subplot_id(ax, i)

    y_min = np.min(y_all)
    y_max = np.max(y_all)
    y_range = y_max - y_min
    y_top = y_max + 0.05 * y_range
    y_bottom = y_min - 0.05 * y_range

    for ax in axs:
        ax.set_ylim(bottom=y_bottom, top=y_top)

    filename = f"{PREFIX_FIGURE}_{TAG_REQUIRED_FOLD_CHANGE}.png"

    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)

    print(filename)


def plot_log_scaling_comparison():
    fig, axs = plt.subplots(len(DATASETS), 2, figsize=(WIDTH_DOUBLE, 6), dpi=DPI, layout='constrained')
    n_list = []
    for i, dataset in enumerate(DATASETS):
        data = src_func.get_data(dataset, remove_blanks=True)

        x_log2 = data.x
        x_raw = np.where(x_log2 > 0, 2 ** x_log2, 0.0)

        scaler = StandardScaler()

        z_log2 = scaler.fit_transform(x_log2)
        z_raw = scaler.fit_transform(x_raw)

        max_z = 4

        labels = ("Raw intensity", r"$log_2$-scaled intensity")

        x_norm = np.linspace(-max_z, max_z, 1000)

        for j, label in enumerate(labels):
            z_scores = (z_raw.ravel(), z_log2.ravel())

            n_bins = int(np.sqrt(z_scores[j].size))

            n, bins, _ = axs[i, j].hist(z_scores[j], bins=n_bins, range=(-max_z, max_z), color=COLORS[j],
                                        edgecolor="none",
                                        density=True, alpha=1, zorder=0)

            axs[i, j].plot(x_norm, norm.pdf(x_norm), linestyle="-", color="black", linewidth=2, alpha=0.7, zorder=1)

            axs[i, j].set_xlim(left=-max_z, right=max_z)
            axs[i, j].set_title(f"{dataset[:3]}: {int(dataset[3:])} | {label}", fontsize=FONTSIZE_TITLE)

            n_list.append(n)

            add_subplot_id(axs[i, j], 2 * i + j)

        y_max = 1.05 * np.amax(np.concatenate(n_list))

        for ax in axs.ravel():
            ax.set_ylim(top=y_max)
            ax.set_xlabel("z-score", fontsize=FONTSIZE_XY_LABEL)
            ax.set_ylabel("Probability density", fontsize=FONTSIZE_XY_LABEL)
            ax.tick_params(axis='both', which='major', labelsize=FONTSIZE_TICKS)

    filename = f"{PREFIX_FIGURE}_{TAG_LOG_SCALING_COMPARISON}.png"

    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)
    print(filename)


def plot_cv_folds():
    plot_n_pcs = 6

    fig, axs = plt.subplots(len(DATASETS), 1, figsize=(WIDTH_DOUBLE, 6), dpi=DPI, layout="constrained")

    for i, dataset in enumerate(DATASETS):
        data = src_func.get_data(dataset, remove_blanks=True)

        pipe = make_pipeline(StandardScaler(), PCA(random_state=RANDOM_STATE))

        x_pca = pipe.fit_transform(data.x)
        features_plot = []

        for idx_pca in range(plot_n_pcs):
            x_groups = []

            for fold_id in np.unique(data.fold_ids):
                fold_mask = (data.fold_ids == fold_id)
                x_groups.append(x_pca[fold_mask, idx_pca])

            p_value = src_func.get_p_value(x_groups, paired_test=False)

            evr = pipe["pca"].explained_variance_ratio_[idx_pca]

            features_plot.append(f"PC{idx_pca + 1}\n({evr:.1%})\np = {p_value:.3f}")

        y_fold = np.zeros((x_pca.shape[0],), dtype=object)

        for fold_id in np.unique(data.fold_ids):
            fold_mask = (data.fold_ids == fold_id)
            y_fold[fold_mask] = f"Fold {fold_id:.0f}"

        x_plot = x_pca[:, :plot_n_pcs]

        """ PLOT START """

        swarm_plot(axs[i], x_plot, y_fold, features_plot, n_markers_per_col=5, plot_mean=True)
        axs[i].axhline(0, linewidth=1, linestyle="-", color="black", alpha=0.1)

        xticks = np.arange(len(features_plot))
        xticklabels = features_plot
        axs[i].set_xticks(xticks, xticklabels, fontsize=FONTSIZE_TICKS)

        y_min = np.amin(x_plot)
        y_max = np.amax(x_plot)
        y_range = y_max - y_min
        axs[i].set_ylim(top=1.25 * y_range + y_min)

        axs[i].set_title(f"{dataset[:3]}: {int(dataset[3:])}", fontsize=FONTSIZE_TITLE)
        axs[i].set_ylabel("Principal component value")
        axs[i].legend(loc="upper center", ncols=np.unique(y_fold).size, fontsize=FONTSIZE_LEGEND)

        add_subplot_id(axs[i], i)

        """ PLOT END """

    filename = f"{PREFIX_FIGURE}_{TAG_CV_FOLDS}.png"

    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)

    print(filename)


def plot_dimensionality_reduction():
    fig, axs = plt.subplots(len(DATASETS), len(DR_TYPES), figsize=(WIDTH_DOUBLE, 6), dpi=DPI, layout="constrained")

    for i, dataset in enumerate(DATASETS):
        data = src_func.get_data(dataset, remove_blanks=True)

        for j, dr_type in enumerate(DR_TYPES):

            if dr_type == DR_PCA:
                pipe_dr = make_pipeline(StandardScaler(),
                                        PCA(random_state=RANDOM_STATE))

            elif dr_type == DR_TSNE:
                pipe_dr = make_pipeline(StandardScaler(),
                                        TSNE(perplexity=30, method="exact", random_state=RANDOM_STATE, n_jobs=N_JOBS))

            else:
                pipe_dr = None

            x_dr = pipe_dr.fit_transform(data.x)

            y_min = np.amin(x_dr[:, 1])
            y_max = np.amax(x_dr[:, 1])
            y_range = y_max - y_min
            y_top = 1.4 * y_range + y_min

            fts = np.unique(data.y)
            for k, ft in enumerate(fts):
                mask = (data.y == ft)
                x_plot = x_dr[mask, 0]
                y_plot = x_dr[mask, 1]

                axs[i, j].scatter(x_plot, y_plot, label=src_func.sentence_case(ft), color=COLORS[k], marker=MARKERS[k],
                                  s=9, alpha=0.5, edgecolors='none')

            if dr_type == DR_PCA:
                axs[i, j].set_xlabel(f"PC1 ({pipe_dr['pca'].explained_variance_ratio_[0]:.1%})",
                                     fontsize=FONTSIZE_XY_LABEL)
                axs[i, j].set_ylabel(f"PC2 ({pipe_dr['pca'].explained_variance_ratio_[1]:.1%})",
                                     fontsize=FONTSIZE_XY_LABEL)
            else:
                axs[i, j].set_xlabel(f"{dr_type}1", fontsize=FONTSIZE_XY_LABEL)
                axs[i, j].set_ylabel(f"{dr_type}2", fontsize=FONTSIZE_XY_LABEL)

            axs[i, j].set_ylim(top=y_top)

            axs[i, j].set_title(f"{dataset[:3]}: {int(dataset[3:])} | {data.features.size} features",
                                fontsize=FONTSIZE_TITLE)
            axs[i, j].tick_params(axis='both', which='major', labelsize=FONTSIZE_TICKS)
            axs[i, j].legend(loc="upper center", ncols=np.unique(data.y).size // 3, fontsize=FONTSIZE_LEGEND)

            add_subplot_id(axs[i, j], len(DR_TYPES) * i + j)

    filename = f"{PREFIX_FIGURE}_{TAG_DIMENSIONALITY_REDUCTION}.png"

    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)

    print(filename)


def plot_pht_feature_density():
    fig, ax = plt.subplots(1, 1, figsize=(WIDTH_SINGLE, 3.0), dpi=DPI, layout='constrained')

    dmlis_all = []
    dict_dmlis = {}
    for dataset in DATASETS:
        data = src_func.get_data(dataset, remove_blanks=True)
        dmli = [src_func.get_dmli(data.x[:, j]) for j in range(data.x.shape[1])]
        dict_dmlis[dataset] = np.array(dmli)
        dmlis_all.extend(dmli)

    x_min = np.min(dmlis_all)
    x_max = np.max(dmlis_all)
    x_range = x_max - x_min

    x_buffer = 0.1

    x_left = x_min - x_buffer * x_range
    x_right = x_max + x_buffer * x_range

    y_max = []
    for i, dataset in enumerate(DATASETS):
        dmlis = dict_dmlis[dataset]

        n_bins = int(np.sqrt(dmlis.size))

        label = f"{dataset[:3]}: {int(dataset[3:]):5d}"

        n, bins, _ = ax.hist(dmlis, bins=n_bins, range=(x_left, x_right), color=COLORS[i], label=label,
                             edgecolor="none", density=False, alpha=0.5, zorder=0)

        y_max.append(np.max(n))

    ax.set_xlim(left=x_left, right=x_right)
    ax.set_ylim(bottom=0.0, top=1.1 * np.max(y_max))
    ax.legend(loc="upper right", ncols=1, fontsize=FONTSIZE_LEGEND)

    ax.set_xlabel("DMLI", fontsize=FONTSIZE_XY_LABEL)
    ax.set_ylabel("Number of features", fontsize=FONTSIZE_XY_LABEL)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE_TICKS)

    filename = f"{PREFIX_FIGURE}_{TAG_PHT_FEATURE_DENSITY}.png"

    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)
    print(filename)


""" Multi-Core """


def plot_pht_comparison(floral_type):
    fontsize_legend = 6.2
    datasets = DATASETS
    marker_types = (MT_BINARY, MT_THRESHOLD)

    markers = ["+", "x", "s", "D"]
    markersizes = 30 * np.array([1.5, 1, 2, 2])
    facecolors = [COLORS[0], COLORS[1], "none", "none"]

    fig, ax = plt.subplots(1, 1, figsize=(WIDTH_SINGLE, 3.5), dpi=DPI, layout="constrained")

    y_mass_all = []
    x_rt_all = []

    for i, marker_type in enumerate(marker_types):
        for j, dataset in enumerate(datasets):

            df_sub = src_func.get_df_sub_n_better_candidates(dataset, floral_type, F_SINGLE, marker_type)

            mask = src_func.get_candidate_markers_mask(df_sub)

            y_mass = []
            x_rt = []
            for feature in df_sub.loc[mask, COL_FEATURE].tolist():
                mass, rt = src_func.numerical_mass_rt(feature)

                y_mass.append(mass)
                x_rt.append(rt)

            y_mass_all.extend(y_mass)
            x_rt_all.extend(x_rt)

            label = f"{marker_type} - {dataset[:3]}: {int(dataset[3:]):5d}"
            k = i * len(datasets) + j
            ax.scatter(x_rt, y_mass, label=label, color=COLORS[k], marker=markers[k], alpha=0.7, s=markersizes[k],
                       facecolors=facecolors[k])

            """
            print(dataset, marker_type)
            for rt_, mass_ in zip(x_rt, y_mass):
                print(rt_, mass_)
            """

    ax.set_xlabel("Retention time [min]", fontsize=FONTSIZE_XY_LABEL)
    ax.set_ylabel("Mass [Da]", fontsize=FONTSIZE_XY_LABEL)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE_TICKS)
    ax.set_title(src_func.sentence_case(floral_type), fontsize=FONTSIZE_TITLE)
    lgnd = ax.legend(loc="upper center", ncols=2, fontsize=fontsize_legend)

    legend_markersize = 0.5 * np.min(markersizes)
    for handle in lgnd.legend_handles:
        handle.set_sizes([legend_markersize])

    if len(set(y_mass_all)) > 1:
        buffer = 0.1
        buffer_top = 0.25

        mass_min = np.amin(y_mass_all)
        mass_max = np.amax(y_mass_all)
        mass_range = mass_max - mass_min

        y_min = mass_min - buffer * mass_range
        y_max = mass_max + buffer_top * mass_range

        rt_min = np.amin(x_rt_all)
        rt_max = np.amax(x_rt_all)
        rt_range = rt_max - rt_min

        x_min = rt_min - buffer * rt_range
        x_max = rt_max + buffer * rt_range

        x_min = np.floor(x_min)
        x_max = np.ceil(x_max)

        ax.set_xlim(left=x_min, right=x_max)
        ax.set_ylim(bottom=y_min, top=y_max)

    filename = src_func.get_filename(PREFIX_FIGURE, TAG_PHT_COMPARISON, "_".join(datasets),
                                     floral_type, "png")

    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)

    print(filename)


def plot_interval_classifier_comparison(dataset, floral_type):
    fontsize_suptitle = 10
    fontsize_subplot_id = 10
    fontsize_ticks = 9
    fontsize_xy_label = 10
    fontsize_text = 8
    fontsize_legend = 5

    marker_types = (MT_INTERVAL_C, MT_INTERVAL_BF, MT_INTERVAL_DT)

    filename = src_func.get_filename(PREFIX_TABLE, TAG_IC_COMPARISON, dataset, floral_type, "csv")

    df = pd.read_csv(os.path.join(DIR_TABLES, filename))

    mcc = {}

    for marker_type in marker_types:
        col = f"{COL_CV_MCC_MEAN}_{marker_type}"
        mcc[marker_type] = df.loc[:, col].to_numpy()

    colors = [
        "tab:green",
        "black",
        "tab:red"
    ]

    zorders = [
        1,
        2,
        0
    ]

    comparisons = [
        (MT_INTERVAL_C, MT_INTERVAL_BF),
        (MT_INTERVAL_C, MT_INTERVAL_DT)
    ]

    n_rows = len(comparisons)
    n_cols = 2

    fig, axs = plt.subplots(n_rows, n_cols, figsize=(WIDTH_DOUBLE, 6), dpi=DPI, layout="constrained")

    for i, (mt_y, mt_x) in enumerate(comparisons):

        labels = [
            f"{mt_y} > {mt_x}",
            f"{mt_y} = {mt_x}",
            f"{mt_y} < {mt_x}"
        ]

        mcc_y = mcc[mt_y]
        mcc_x = mcc[mt_x]

        p_value = src_func.get_p_value([mcc_y, mcc_x], paired_test=True)

        mcc_delta = mcc_y - mcc_x
        hist_range = np.amax(np.abs(mcc_delta))
        mcc_delta_mean = np.mean(mcc_delta)
        mcc_delta_sd = np.std(mcc_delta)

        mask_y_better = mcc_y > mcc_x
        mask_y_equal = mcc_y == mcc_x
        mask_y_worse = mcc_y < mcc_x

        masks = [
            mask_y_better,
            mask_y_equal,
            mask_y_worse
        ]

        for mask, label, color, zorder in zip(masks, labels, colors, zorders):
            axs[i, 0].scatter(mcc_x[mask], mcc_y[mask], label=label, color=color, marker=MARKERS[1],
                              alpha=0.1, s=2, edgecolors="none", zorder=zorder)

        axs[i, 0].set_xlabel(f"MCC ({mt_x})", fontsize=fontsize_xy_label)
        axs[i, 0].set_ylabel(f"MCC ({mt_y})", fontsize=fontsize_xy_label)
        axs[i, 0].tick_params(axis='both', which='major', labelsize=fontsize_ticks)
        axs[i, 0].legend(fontsize=fontsize_legend)

        add_subplot_id(axs[i, 0], i * n_cols + 0, fontsize=fontsize_subplot_id)

        bins = int(np.sqrt(mcc_delta.size))
        if bins % 2 == 0:
            bins += 1

        mcc_deltas = [mcc_delta[mask] for mask in masks]
        axs[i, 1].hist(mcc_deltas, bins=bins, range=(-hist_range, hist_range), label=labels, stacked=True,
                       density=False, color=colors, edgecolor="black", linewidth=0.5, alpha=1.0)

        axs[i, 1].set_xlabel(r"$\Delta$" + f" MCC ({mt_y} - {mt_x})", fontsize=fontsize_xy_label)
        axs[i, 1].set_ylabel("Number of features", fontsize=fontsize_xy_label)
        axs[i, 1].tick_params(axis='both', which='major', labelsize=fontsize_ticks)
        axs[i, 1].legend(loc="upper right", fontsize=fontsize_legend)

        stats_text = f"Mean: {mcc_delta_mean:7.4f}\nSD:   {mcc_delta_sd:7.4f}\np = {p_value:.2E}\nN = {mcc_delta.size}"
        axs[i, 1].text(0.04, 0.95, stats_text, color="black", transform=axs[i, 1].transAxes, ha="left", va="top",
                       fontsize=fontsize_text, fontfamily="monospace")

        add_subplot_id(axs[i, 1], i * n_cols + 1, fontsize=fontsize_subplot_id)

    filename = src_func.get_filename(PREFIX_FIGURE, TAG_IC_COMPARISON, dataset, floral_type, "png")

    suptitle = f"{dataset[:3]}: {int(dataset[3:])} | {src_func.sentence_case(floral_type)}"
    fig.suptitle(suptitle, fontsize=fontsize_suptitle)
    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)

    print(filename)


def plot_candidate_single_markers(dataset, floral_type):
    fontsize_legend = 5
    fontsize_xy_label = 6
    fontsize_ticks = 6
    fontsize_subplot_id = 6
    fontsize_title = 6
    fontsize_xticks_features = 5

    subplot_types = (MT_BINARY, MT_THRESHOLD)

    dict_cf = {}

    fig = plt.figure(figsize=(WIDTH_DOUBLE, 4.0), dpi=DPI, layout="constrained")
    gs = gridspec.GridSpec(2, 4, fig)
    axs = [
        fig.add_subplot(gs[0, :1]),
        fig.add_subplot(gs[0, 1:2]),
        fig.add_subplot(gs[0, 2:]),
        fig.add_subplot(gs[1, :]),
    ]

    """ PLOT START """
    for i, (ax, subplot_type) in enumerate(zip(axs[:len(subplot_types)], subplot_types)):
        df_sub = src_func.get_df_sub_n_better_candidates(dataset, floral_type, F_SINGLE, subplot_type)

        kwargs_scatter = dict(s=8, edgecolors='none')
        x_plot = df_sub.loc[:, COL_CV_MCC_MEAN].to_numpy()
        y_plot = df_sub.loc[:, COL_DMLI].to_numpy()

        ax.scatter(x_plot, y_plot, label=f"{y_plot.size} features", color="tab:orange", marker=MARKERS[0], alpha=0.1,
                   **kwargs_scatter)

        mask = src_func.get_candidate_markers_mask(df_sub)

        x_plot_cm = df_sub.loc[mask, COL_CV_MCC_MEAN].to_numpy()
        y_plot_cm = df_sub.loc[mask, COL_DMLI].to_numpy()

        ax.scatter(x_plot_cm, y_plot_cm, label=f"Top {np.sum(mask)} candidate markers", color="black",
                   marker=MARKERS[1], alpha=0.5, **kwargs_scatter)

        dict_cf[subplot_type] = df_sub.loc[mask, COL_FEATURE].to_numpy()

        title = f"{subplot_type}"

        ax.set_title(title, fontsize=fontsize_title)
        ax.set_xlabel("MCC", fontsize=fontsize_xy_label)
        ax.set_ylabel("DMLI", fontsize=fontsize_xy_label)

        ax.tick_params(axis='both', which='major', labelsize=fontsize_ticks)
        ax.legend(loc="upper center", ncols=1, fontsize=fontsize_legend)
        add_subplot_id(ax, i, fontsize=fontsize_subplot_id)

        if np.unique(y_plot).size > 1:
            y_min = np.amin(y_plot)
            y_max = np.amax(y_plot)
            y_range = y_max - y_min

            ax.set_ylim(top=(y_max + 0.3 * y_range), bottom=(y_min - 0.05 * y_range))

        xlim = ax.get_xlim()

        xticks = np.linspace(-1, 1, 9)
        ax.set_xticks(xticks)

        ax.set_xlim(xlim)

    data = src_func.get_data(dataset, remove_blanks=True)
    y_ft = np.where(data.y == floral_type, 1, 0)
    y_swarm = np.array([src_func.sentence_case(ft) for ft in data.y])

    n_rows_list = (2, 1)
    y_buffers = (1.35, 1.2)
    iterator = zip(axs[len(subplot_types):], subplot_types, n_rows_list, y_buffers)
    for i, (ax, subplot_type, n_rows, y_buffer) in enumerate(iterator):
        df_sub = src_func.get_df_sub_n_better_candidates(dataset, floral_type, F_SINGLE, subplot_type)

        candidate_features = dict_cf[subplot_type]

        if candidate_features.size > 0:

            n_markers_per_col = 4

            kwargs_swarm_plot = dict(n_markers_per_col=n_markers_per_col, plot_lod=True, plot_median=True,
                                     label_zeros=True)
            x_sub, features_sub = src_func.get_features_subset(data.x, data.features, candidate_features)

            if subplot_type == MT_THRESHOLD:
                dict_thresholds = {}

                for feature in features_sub:
                    idx_feature = np.argmax(features_sub == feature)
                    x_feature = x_sub[:, idx_feature]

                    clf = src_func.get_classifier(MT_THRESHOLD)
                    clf.fit(x_feature, y_ft)

                    dict_thresholds[feature] = [clf.threshold_]

                swarm_plot(ax, x_sub, y_swarm, features_sub, dict_thresholds=dict_thresholds, **kwargs_swarm_plot)
            else:
                dict_thresholds = {}

                for feature in features_sub:
                    idx_feature = np.argmax(features_sub == feature)
                    x_feature = x_sub[:, idx_feature]
                    mask = (data.y == floral_type)
                    threshold = np.median(x_feature[mask])

                    dict_thresholds[feature] = [threshold]

                threshold_color = COLORS[np.argmax(np.unique(data.y) == floral_type)]
                kwargs_threshold = dict(linewidth=1, linestyle="-", color=threshold_color, alpha=0.2)

                swarm_plot(ax, x_sub, y_swarm, features_sub, dict_thresholds=dict_thresholds,
                           kwargs_threshold=kwargs_threshold, **kwargs_swarm_plot)

            y_max = y_buffer * np.nanmax(x_sub)
            ax.set_ylim(top=y_max)

            xticks = np.arange(len(features_sub))
            xticklabels = []
            for feature in features_sub:
                idx = df_sub.index[np.argmax(df_sub.loc[:, COL_FEATURE] == feature)]
                mcc_mean = df_sub.at[idx, COL_CV_MCC_MEAN]
                mcc_sd = df_sub.at[idx, COL_CV_MCC_SD]
                mass, rt = src_func.numerical_mass_rt(feature)
                xticklabel = f"{mass} Da\n{rt:.3f} min"
                xticklabel += f"\nMCC: {mcc_mean:.2f}" + r"$\pm$" + f"{mcc_sd:.2f}"

                xticklabels.append(xticklabel)

            ax.set_xticks(xticks, xticklabels, fontsize=fontsize_xticks_features, ha="center", va="top")

            y_increment = 5
            yticks = [i for i in range(0, int(2 * (y_max + y_increment)), y_increment)]
            yticklabels = [str(ytick) for ytick in yticks]
            yticklabels[0] = S_NOT_DETECTED

            ylim = ax.get_ylim()
            ax.set_yticks(yticks, yticklabels, fontsize=fontsize_ticks)
            ax.set_ylim(ylim)
            ax.set_ylabel(r"$log_2$-scaled intensity", fontsize=fontsize_xy_label)

            title = f"{dataset[:3]}: {int(dataset[3:])} | {src_func.sentence_case(floral_type)} | {subplot_type}"
            ax.set_title(title, fontsize=fontsize_title)
            ax.legend(loc="upper center", ncols=np.unique(data.y).size // n_rows, fontsize=fontsize_legend)
            add_subplot_id(ax, 2 + i, fontsize=fontsize_subplot_id)

    """ PLOT END """
    filename = src_func.get_filename(PREFIX_FIGURE, TAG_CANDIDATE_MARKERS, dataset, floral_type, "png", F_SINGLE)

    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)

    print(filename)


def plot_candidate_ratio_markers(dataset, floral_type):
    fontsize_title = FONTSIZE_TITLE
    fontsize_xy_label = FONTSIZE_XY_LABEL
    fontsize_ticks = FONTSIZE_TICKS
    fontsize_legend = 5.5
    fontsize_subplot_id = 9
    markersize = 7
    alpha_cd = 0.4

    subplot_types = (COL_FRAC_DEFINED_SAMPLES, COL_MASS_WINDOW_PPM, COL_RT_WINDOW_PPM)

    data = src_func.get_data(dataset, remove_blanks=True)

    for subplot_type in subplot_types:
        df_sub = src_func.get_df_sub_n_better_candidates(dataset, floral_type, F_RATIO, subplot_type)
        mask_cms = src_func.get_candidate_markers_mask(df_sub)
        candidate_features = df_sub.loc[mask_cms, COL_FEATURE].to_numpy()

        for candidate_feature in candidate_features:
            fig, axs = plt.subplots(2, 2, figsize=(WIDTH_DOUBLE, 5.0), dpi=DPI, layout='constrained')
            axs = axs.ravel()

            """ axs[0] """

            x_plot = df_sub.loc[:, COL_CV_MCC_MEAN].to_numpy()
            y_plot = df_sub.loc[:, subplot_type].to_numpy()

            axs[0].scatter(x_plot, y_plot, label=f"{y_plot.size} features", color="tab:orange", marker=MARKERS[0],
                           alpha=0.1, s=8, edgecolors='none')

            x_plot_cms = df_sub.loc[mask_cms, COL_CV_MCC_MEAN].to_numpy()
            y_plot_cms = df_sub.loc[mask_cms, subplot_type].to_numpy()

            axs[0].scatter(x_plot_cms, y_plot_cms, label=f"Top {np.sum(mask_cms)} candidate markers", color="black",
                           marker=MARKERS[1], alpha=0.5, s=8, edgecolors='none')

            idx_cm = df_sub.index[np.argmax(df_sub.loc[:, COL_FEATURE] == candidate_feature)]

            x_plot_cm = [df_sub.at[idx_cm, COL_CV_MCC_MEAN]]
            y_plot_cm = [df_sub.at[idx_cm, subplot_type]]

            axs[0].scatter(x_plot_cm, y_plot_cm, label=f"Candidate marker (Fig bcd)",
                           marker='o', facecolors='none', edgecolors='red', alpha=0.5, s=32)

            if y_plot.size > 0:
                y_bottom, y_top = src_func.get_plot_lims(y_plot, buffer_lower=0, buffer_upper=0.4)
                axs[0].set_ylim(bottom=y_bottom, top=y_top)

            axs[0].set_xlim(left=np.min(x_plot))

            axs[0].set_xlabel("MCC", fontsize=fontsize_xy_label)

            ylabel = subplot_type.replace("_", " ").replace("ppm", "[ppm]").replace("frac ", "").replace("rt", "RT")
            ylabel = src_func.sentence_case(ylabel)

            axs[0].set_ylabel(ylabel, fontsize=fontsize_xy_label)

            """ axs[0, 1] """
            n_markers_per_col = 7

            feature_a, feature_b = candidate_feature.split("_")
            x_a = data.x[:, np.argmax(data.features == feature_a)]
            x_b = data.x[:, np.argmax(data.features == feature_b)]
            x_ratio = src_func.get_x_ratio(x_a, x_b)

            x_groups = []
            r_groups = []
            for ft_id, ft in enumerate(list(np.unique(data.y))):
                mask_ft_defined = (data.y == ft) * ~np.isnan(x_ratio)
                x_group = x_ratio[mask_ft_defined]
                x_groups.append(x_group)

                r_group = (x_a[mask_ft_defined] + x_b[mask_ft_defined]) / 2
                r_groups.append(r_group)

                n_undefined_samples = np.sum(data.y == ft) - np.sum(mask_ft_defined)
                label = src_func.sentence_case(ft)
                if n_undefined_samples > 0:
                    label += f" ({n_undefined_samples})"

                axs[2].scatter(r_group, x_group, label=label, color=COLORS[ft_id],
                               marker=MARKERS[ft_id], s=markersize, alpha=alpha_cd, edgecolors='none')

                axs[2].set_xlabel(r"$log_2(\sqrt{I_AI_B})$", fontsize=fontsize_xy_label)
                axs[2].set_ylabel(r"$log_2(\frac{I_A}{I_B})$", fontsize=fontsize_xy_label)

                axs[3].scatter(x_b[mask_ft_defined], x_a[mask_ft_defined], label=label, color=COLORS[ft_id],
                               marker=MARKERS[ft_id], s=markersize, alpha=alpha_cd, edgecolors='none')

                axs[3].set_xlabel(r"$log_2(I_B)$", fontsize=fontsize_xy_label)
                axs[3].set_ylabel(r"$log_2(I_A)$", fontsize=fontsize_xy_label)

            swarm_plot(axs[1], np.expand_dims(x_ratio, axis=1), data.y, [candidate_feature],
                       n_markers_per_col=n_markers_per_col, plot_median=True, markersize=markersize)

            clf = src_func.get_classifier(MT_INTERVAL_C)
            y_ft = np.where(data.y == floral_type, 1, 0)
            clf.fit(x_ratio, y_ft)

            interval = clf.threshold_
            interval_width = 0.95
            x_interval = interval_width * np.array([-0.5, 0.5, 0.5, -0.5, -0.5])
            y_interval = np.array([interval[1], interval[1], interval[0], interval[0], interval[1]])

            axs[1].plot(x_interval, y_interval, linestyle="--", linewidth=1, color="black", alpha=0.7)

            mask_interval = (clf.predict(x_ratio) == 1)

            z_gap = 2
            x_r = (x_a[mask_interval] + x_b[mask_interval]) / 2
            interval_r = [np.mean(x_r) - z_gap * np.std(x_r), np.mean(x_r) + z_gap * np.std(x_r)]
            x_interval = np.array([interval_r[0], interval_r[1], interval_r[1], interval_r[0], interval_r[0]])

            axs[2].plot(x_interval, y_interval, linestyle="--", linewidth=1, color="black", alpha=0.7)

            """
            I_low < log(A / B) < I_high
            I_low < log(A) - log(B) < I_high
            
            Ir_low < (log(A) + log(B)) / 2 < Ir_high
            2 * Ir_low < log(A) + log(B) < 2 * Ir_high
            
            line 1: log(A) > I_low + log(B)
            line 2: log(A) < I_high + log(B)
            line 3: log(A) > 2 * Ir_low - log(B)
            line 4: log(A) < 2 * Ir_high - log(B)
            """
            resolution = 10000
            x_bound_low = 0
            x_bound_high = 2 * np.max(x_b[~np.isnan(x_ratio)])
            x_bounds = np.linspace(x_bound_low, x_bound_high, resolution)
            y_bound_1 = interval[0] + x_bounds
            y_bound_2 = interval[1] + x_bounds
            y_bound_3 = 2 * interval_r[0] - x_bounds
            y_bound_4 = 2 * interval_r[1] - x_bounds

            y_upper = np.min(np.array([y_bound_2, y_bound_4]), axis=0)
            y_lower = np.max(np.array([y_bound_1, y_bound_3]), axis=0)
            mask = np.where(y_upper > y_lower, True, False)
            axs[3].plot(x_bounds[mask], y_upper[mask], linestyle="--", linewidth=1, color="black", alpha=0.7)
            axs[3].plot(x_bounds[mask], y_lower[mask], linestyle="--", linewidth=1, color="black", alpha=0.7)

            """
            if candidate_feature == "263.1005@1.3940052_447.1629@1.3739948":
                for log2_xb, log2_xa_lower, log2_xa_upper in zip(x_bounds[mask], y_lower[mask], y_upper[mask]):
                    print(f"log2(Ib) = {log2_xb:.3f} | "
                          f"{log2_xa_lower:.3f} < log2(Ia) < {log2_xa_upper:.3f} | "
                          f"range = {log2_xa_upper - log2_xa_lower:.3f}")
            """

            idx = df_sub.index[np.argmax(df_sub.loc[:, COL_FEATURE] == candidate_feature)]
            mcc_mean = df_sub.at[idx, COL_CV_MCC_MEAN]
            mcc_sd = df_sub.at[idx, COL_CV_MCC_SD]

            feature_a, feature_b = candidate_feature.split("_")

            mass, rt = src_func.numerical_mass_rt(feature_a)
            feature_a = f"{mass} Da @ {rt:.3f} min"
            mass, rt = src_func.numerical_mass_rt(feature_b)
            feature_b = f"{mass} Da @ {rt:.3f} min"

            xticklabel = f"MCC: {mcc_mean:.3f} " + r"$\pm$" + f" {mcc_sd:.3f}"

            xticks = [0]
            xticklabels = [xticklabel]

            axs[1].set_xticks(xticks, xticklabels, ha="center")
            axs[1].set_ylabel(r"$log_2(\frac{I_A}{I_B})$", fontsize=fontsize_xy_label)

            buffer_right = 0.6

            y_bottom, y_top = src_func.get_plot_lims(x_ratio, buffer_lower=0.1, buffer_upper=0.3)
            axs[1].set_ylim(bottom=y_bottom, top=y_top)

            xlims = src_func.get_plot_lims(np.concatenate(r_groups), buffer_lower=0.1, buffer_upper=buffer_right)
            axs[2].set_xlim(left=xlims[0], right=xlims[1])

            ylims = src_func.get_plot_lims(np.concatenate(x_groups), buffer_lower=0.1, buffer_upper=0.1)
            axs[2].set_ylim(bottom=ylims[0], top=ylims[1])

            xlims = src_func.get_plot_lims(x_b[~np.isnan(x_ratio)], buffer_lower=0.1, buffer_upper=buffer_right)
            axs[3].set_xlim(left=xlims[0], right=xlims[1])

            y_values_ax_3 = np.concatenate([x_a[~np.isnan(x_ratio)], y_upper[mask], y_lower[mask]])
            ylims = src_func.get_plot_lims(y_values_ax_3, buffer_lower=0.1, buffer_upper=0.1)
            axs[3].set_ylim(bottom=ylims[0], top=ylims[1])

            axs[0].legend(loc="upper right", ncols=1, fontsize=fontsize_legend)
            axs[1].legend(loc="upper right", ncols=np.unique(data.y).size // 2, fontsize=fontsize_legend)
            axs[2].legend(loc="upper right", ncols=1, fontsize=fontsize_legend)
            axs[3].legend(loc="upper right", ncols=1, fontsize=fontsize_legend)

            for i, ax in enumerate(axs):
                add_subplot_id(ax, i, x_pos=0.01, y_pos=0.97, fontsize=fontsize_subplot_id)
                ax.tick_params(axis='both', which='major', labelsize=fontsize_ticks)

            filename = src_func.get_filename(PREFIX_FIGURE, TAG_CANDIDATE_MARKERS, dataset, floral_type, "png",
                                             f"{F_RATIO}_{subplot_type.split('_')[0]}_{candidate_feature}")

            suptitle = f"{dataset[:3]}: {int(dataset[3:])} | {src_func.sentence_case(floral_type)} | "
            suptitle += f"A: {feature_a} | B: {feature_b}"

            fig.suptitle(suptitle, fontsize=fontsize_title)

            fig.savefig(os.path.join(DIR_FIGURES, filename))
            plt.close(fig)

            print(filename)


""" TOC """


def plot_toc():
    fontsize = 6
    fontsize_legend = 4.25

    dataset = DS_PHT03000
    floral_type = FT_BLUEBERRY
    feature_a = "263.1005@1.3940052"
    feature_b = "447.1629@1.3739948"
    candidate_feature = f"{feature_a}_{feature_b}"
    ratio_features = [feature_a, feature_b]

    df_sub = src_func.get_df_sub_n_better_candidates(dataset, floral_type, F_RATIO, COL_FRAC_DEFINED_SAMPLES)

    data = src_func.get_data(dataset, remove_blanks=False)

    fig = plt.figure(figsize=(3.25, 1.75), dpi=DPI, layout="constrained")
    gs_sizes = [3, 1, 4]
    gs = gridspec.GridSpec(1, sum(gs_sizes), fig)
    axs = [
        fig.add_subplot(gs[0, :gs_sizes[0]]),
        fig.add_subplot(gs[0, gs_sizes[0]:(sum(gs_sizes[:2]))]),
        fig.add_subplot(gs[0, -gs_sizes[-1]:]),
    ]

    """ axs[0] """

    mass_honey = []
    rt_honey = []

    for feature in data.features:
        mass, rt = src_func.numerical_mass_rt(feature)
        mass_honey.append(mass)
        rt_honey.append(rt)

    mass_ratio = []
    rt_ratio = []

    for feature in ratio_features:
        mass, rt = src_func.numerical_mass_rt(feature)
        mass_ratio.append(mass)
        rt_ratio.append(rt)

    axs[0].scatter(rt_honey, mass_honey, color="tab:grey", marker='o', alpha=0.15, s=2, edgecolors='none', zorder=0)

    colors = ["tab:pink", "tab:olive"]
    letters = ["A", "B"]

    for i, feature in enumerate(ratio_features):
        mass, rt = src_func.numerical_mass_rt(feature)
        axs[0].scatter([rt], [mass], color=colors[i], marker="o", alpha=1.0, s=9, edgecolors='black', zorder=1)
        x_pos = rt + 0.25
        y_pos = mass + 15
        axs[0].text(x_pos, y_pos, letters[i], color=colors[i],
                    weight='bold', ha="left", va="bottom", fontsize=fontsize,
                    path_effects=[pe.withStroke(linewidth=2, foreground="black")], zorder=3)

    axs[0].set_xlabel("Retention time [min]", fontsize=fontsize)
    axs[0].set_ylabel("Mass [Da]", fontsize=fontsize)
    axs[0].tick_params(axis='both', which='major', labelsize=fontsize)
    axs[0].set_xticks([i for i in range(9)])
    axs[0].set_xlim(left=1, right=5)
    axs[0].set_ylim(bottom=100, top=600)

    """ axs[1] """
    axs[1].axis('off')

    """ axs[2] """

    x_a = data.x[:, np.argmax(data.features == feature_a)]
    x_b = data.x[:, np.argmax(data.features == feature_b)]
    x_ratio = src_func.get_x_ratio(x_a, x_b)

    x_groups = []
    r_groups = []
    for ft_id, ft in enumerate(list(np.unique(data.y))):
        mask_ft_defined = (data.y == ft) * ~np.isnan(x_ratio)
        x_group = x_ratio[mask_ft_defined]
        x_groups.append(x_group)

        r_group = (x_a[mask_ft_defined] + x_b[mask_ft_defined]) / 2
        r_groups.append(r_group)

        n_undefined_samples = np.sum(data.y == ft) - np.sum(mask_ft_defined)
        label = f"{ft}"
        if n_undefined_samples > 0:
            label += f" ({n_undefined_samples})"

    swarm_plot(axs[2], np.expand_dims(x_ratio, axis=1), data.y, [candidate_feature],
               n_markers_per_col=5, plot_median=True, markersize=5)

    clf = src_func.get_classifier(MT_INTERVAL_C)
    y_ft = np.where(data.y == floral_type, 1, 0)
    clf.fit(x_ratio, y_ft)

    interval = clf.threshold_
    interval_width = 0.95
    x_interval = interval_width * np.array([-0.5, 0.5, 0.5, -0.5, -0.5])
    y_interval = np.array([interval[1], interval[1], interval[0], interval[0], interval[1]])

    idx = df_sub.index[np.argmax(df_sub.loc[:, COL_FEATURE] == candidate_feature)]
    mcc_mean = df_sub.at[idx, COL_CV_MCC_MEAN]
    mcc_sd = df_sub.at[idx, COL_CV_MCC_SD]

    xticklabel = f"MCC: {mcc_mean:.3f} " + r"$\pm$" + f" {mcc_sd:.3f}"

    y_bottom, y_top = src_func.get_plot_lims(x_ratio, buffer_lower=0.1, buffer_upper=0.375)

    axs[2].plot(x_interval, y_interval, linestyle="--", linewidth=1, color="black", alpha=0.7)
    axs[2].set_xticks([0], [xticklabel], ha="center")
    axs[2].set_yticks([i for i in range(-2, 10, 1)])
    # axs[2].set_ylabel(r"$log_2(\frac{I_A}{I_B})$", fontsize=fontsize)
    axs[2].set_ylim(bottom=y_bottom, top=y_top)
    axs[2].tick_params(axis='both', which='major', labelsize=fontsize)
    axs[2].legend(loc="upper center", ncols=2, fontsize=fontsize_legend)

    filename = f"{PREFIX_FIGURE}_TOC.png"

    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)

    print(filename)


def plot_toc_confusion_matrix():
    fontsize_label = 8

    dataset = DS_PHT03000
    floral_type = FT_BLUEBERRY
    feature_a = "263.1005@1.3940052"
    feature_b = "447.1629@1.3739948"
    data = src_func.get_data(dataset, remove_blanks=False)

    x_a = data.x[:, np.argmax(data.features == feature_a)]
    x_b = data.x[:, np.argmax(data.features == feature_b)]

    x_ratio = src_func.get_x_ratio(x_a, x_b)
    y_ft = np.where(data.y == floral_type, 1, 0)

    clf = src_func.get_classifier(MT_INTERVAL_C)

    mcc_scores = []
    y_pred_all = []
    y_true_all = []

    for fold_id_test in range(K_FOLDS):
        fold_ids_train = [i for i in range(K_FOLDS) if i != fold_id_test]
        fold_ids_test = [fold_id_test]

        mask_fold_train = src_func.get_folds_mask(fold_ids_train, data.fold_ids)
        mask_fold_test = src_func.get_folds_mask(fold_ids_test, data.fold_ids)

        x_train = x_ratio[mask_fold_train]
        y_train = y_ft[mask_fold_train]

        x_test = x_ratio[mask_fold_test]
        y_test = y_ft[mask_fold_test]

        clf.fit(x_train, y_train)

        y_pred = clf.predict(x_test)

        mcc_score = matthews_corrcoef(y_test, y_pred)

        mcc_scores.append(mcc_score)
        y_pred_all.extend(list(y_pred))
        y_true_all.extend(list(y_test))

    map_name = {
        1: f"{floral_type}",
        0: f"not {floral_type}",
        -1: "unknown"
    }

    y_actual_new = []
    y_pred_new = []
    for y_a, y_p in zip(y_true_all, y_pred_all):
        y_actual_new.append(map_name[y_a])
        y_pred_new.append(map_name[y_p])

    y_actual = list(y_actual_new)
    y_pred = list(y_pred_new)

    label_actual = np.array([map_name[1], map_name[0]])
    label_pred = np.array(list(label_actual))

    idx_actual = {label: idx for idx, label in enumerate(label_actual)}
    idx_pred = {label: idx for idx, label in enumerate(label_pred)}

    confusion_matrix = np.zeros((label_actual.size, label_pred.size))

    for y_a, y_p in zip(y_actual, y_pred):
        idx_a = idx_actual[y_a]
        idx_p = idx_pred[y_p]

        confusion_matrix[idx_a, idx_p] += 1

    width = 1

    colors_label = ["gold", "goldenrod"]

    fig, ax = plt.subplots(1, 1, figsize=(4, 5), dpi=DPI, layout="constrained")

    for i in range(confusion_matrix.shape[0]):
        j = -1

        x = width * j
        y = - width * i

        x_text = x + width / 2
        y_text = y - width / 2

        ax.add_patch(
            Rectangle(xy=(x, y), width=width, height=-width, edgecolor="black", facecolor=colors_label[i])
        )

        ax.text(x_text, y_text, f"{label_actual[i]}", color="black", ha="center", va="center", fontsize=fontsize_label)

        j = confusion_matrix.shape[1]

        x = width * j
        y = - width * i

        x_text = x + width / 2
        y_text = y - width / 2

        frac_row = confusion_matrix[i, i] / np.sum(confusion_matrix[i, :])

        color_r = 1 - frac_row
        color_g = 1 - frac_row
        color_b = 1
        color = np.array([color_r, color_g, color_b])
        color = color ** 0.5

        ax.add_patch(
            Rectangle(xy=(x, y), width=width, height=-width, edgecolor="black", facecolor=color)
        )

        if color[0] > 0.5:
            color = "black"
        else:
            color = "white"

        ax.text(x_text, y_text, f"{frac_row:.1%}", color=color, ha="center", va="center", fontsize=FONTSIZE_XY_LABEL)

    for j in range(confusion_matrix.shape[1]):
        i = -1

        x = width * j
        y = - width * i

        x_text = x + width / 2
        y_text = y - width / 2

        ax.add_patch(
            Rectangle(xy=(x, y), width=width, height=-width, edgecolor="black", facecolor=colors_label[j])
        )

        ax.text(x_text, y_text, f"{label_pred[j]}", color="black", ha="center", va="center", fontsize=fontsize_label)

        i = confusion_matrix.shape[0]

        x = width * j
        y = - width * i

        x_text = x + width / 2
        y_text = y - width / 2

        if j < confusion_matrix.shape[0]:
            frac_col = confusion_matrix[j, j] / np.sum(confusion_matrix[:, j])

            color_r = 1 - frac_col
            color_g = 1 - frac_col
            color_b = 1
            color = np.array([color_r, color_g, color_b])
            color = color ** 0.5

            ax.add_patch(
                Rectangle(xy=(x, y), width=width, height=-width, edgecolor="black", facecolor=color)
            )

            if color[0] > 0.5:
                color = "black"
            else:
                color = "white"

            ax.text(x_text, y_text, f"{frac_col:.1%}", color=color, ha="center", va="center",
                    fontsize=FONTSIZE_XY_LABEL)

    for i in range(confusion_matrix.shape[0]):
        for j in range(confusion_matrix.shape[1]):
            x = width * j
            y = - width * i

            x_text = x + width / 2
            y_text = y - width / 2

            frac_row = confusion_matrix[i, j] / np.sum(confusion_matrix[i, :])

            if i == j:
                color_r = 1 - frac_row
                color_g = 1
                color_b = 1 - frac_row
                color = np.array([color_r, color_g, color_b])
                color = color ** 0.5

            else:
                color_r = 1
                color_g = 1 - frac_row
                color_b = 1 - frac_row
                color = np.array([color_r, color_g, color_b])
                color = color ** 2

            ax.add_patch(
                Rectangle(xy=(x, y), width=width, height=-width, edgecolor="black", facecolor=color)
            )

            ax.text(x_text, y_text, f"{confusion_matrix[i, j]:.0f}", color="black", ha="center", va="center",
                    fontsize=FONTSIZE_XY_LABEL)

    ax.set_xlim(left=-width, right=width * (confusion_matrix.shape[1] + 1))
    ax.set_ylim(bottom=-width * (confusion_matrix.shape[0] + 1), top=width)

    ax.set_xticks([], [])
    ax.set_yticks([], [])

    ax.xaxis.set_label_position('top')
    ax.set_xlabel("Predicted Value", fontsize=FONTSIZE_XY_LABEL)
    ax.set_ylabel("Actual Value", fontsize=FONTSIZE_XY_LABEL)

    mcc_mean = np.mean(mcc_scores)
    mcc_sd = np.std(mcc_scores)

    mass_a, rt_a = src_func.numerical_mass_rt(feature_a)
    mass_b, rt_b = src_func.numerical_mass_rt(feature_b)

    title = f"Feature A: {mass_a:.4f} Da @ {rt_a:.3f} min\n"
    title += f"Feature B: {mass_b:.4f} Da @ {rt_b:.3f} min\n"
    title += f"MCC: {mcc_mean:.3f}" + r"$\pm$" + f"{mcc_sd:.3f}\n"
    ax.set_title(title, fontsize=FONTSIZE_TITLE)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)

    filename = f"{PREFIX_FIGURE}_TOC_ConfusionMatrix.png"

    fig.savefig(os.path.join(DIR_FIGURES, filename))
    plt.close(fig)

    print(filename)
