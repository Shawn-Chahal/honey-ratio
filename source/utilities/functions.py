import os
from collections import namedtuple, Counter

import numpy as np
import pandas as pd
from scipy.stats import bartlett, kruskal, f_oneway, ttest_rel, wilcoxon

from source.utilities.classes import BinaryMarkerClassifier, IntervalMarkerClassifier, ThresholdMarkerClassifier
from source.utilities.constants import *


def get_data(dataset, remove_blanks, group_others=True):
    filename_samples = f"{PREFIX_DATASET}_{dataset}_{TAG_SAMPLES}.csv"
    filename_target = f"{TAG_SAMPLE_LIST}.csv"

    df_samples = pd.read_csv(os.path.join(DIR_DATASETS, filename_samples))
    df_target = pd.read_csv(os.path.join(DIR_DATASETS, filename_target), index_col=COL_LCMS_SIMPLE_SAMPLE_ID)

    if remove_blanks:
        df_fcd = pd.read_csv(os.path.join(DIR_DATASETS, f"{TAG_FOLD_CHANGE_DERIVATIVES}_{dataset}.csv"))

        log10_fc = df_fcd.loc[:, COL_LOG10_FC].to_numpy()
        y_d2 = df_fcd.loc[:, COL_Y_D2].to_numpy()

        mask = log10_fc > 0.

        log10_fc = log10_fc[mask]
        y_d2 = y_d2[mask]

        fc_threshold = 10 ** log10_fc[np.argmax(y_d2) - 1]

        df_rfc = pd.read_csv(os.path.join(DIR_DATASETS, f"{TAG_REQUIRED_FOLD_CHANGE}_{dataset}.csv"))
        mask = df_rfc.loc[:, COL_REQUIRED_FOLD_CHANGE] > fc_threshold

        features = df_rfc.loc[mask, COL_FEATURE].to_numpy()

    else:
        features = np.array(df_samples.columns[1:])

    for idx in df_samples.index:
        sample_id = df_samples.at[idx, COL_SAMPLE_ID]
        df_samples.at[idx, COL_FOLD_ID] = df_target.at[sample_id, COL_FOLD_ID]
        df_samples.at[idx, COL_FLORAL_TYPE] = df_target.at[sample_id, COL_FLORAL_TYPE]

    mask_defined = [(str(df_samples.at[idx, COL_FLORAL_TYPE]) not in FTS_UNDEFINED) for idx in df_samples.index]
    df_samples = df_samples.loc[mask_defined, :]

    if group_others:
        counter = Counter(df_samples.loc[:, COL_FLORAL_TYPE].tolist())

        for idx in df_samples.index:
            ft = df_samples.at[idx, COL_FLORAL_TYPE]
            if counter[ft] < MIN_SAMPLES_PER_FT:
                df_samples.at[idx, COL_FLORAL_TYPE] = FT_OTHERS

    x = df_samples.loc[:, features].to_numpy()
    y = df_samples.loc[:, COL_FLORAL_TYPE].to_numpy()
    fold_ids = df_samples.loc[:, COL_FOLD_ID].to_numpy(dtype=int)
    sample_id = df_samples.loc[:, COL_SAMPLE_ID].to_numpy(dtype=int)

    Data = namedtuple('Data', ['x', 'y', 'fold_ids', 'features', 'sample_id'])
    data = Data(x, y, fold_ids, features, sample_id)

    return data


def get_classifier(marker_type):
    if marker_type == MT_BINARY:
        clf = BinaryMarkerClassifier()

    elif marker_type == MT_THRESHOLD:
        clf = ThresholdMarkerClassifier()

    elif marker_type == MT_INTERVAL_BF:
        clf = IntervalMarkerClassifier("brute_force")

    elif marker_type == MT_INTERVAL_DT:
        clf = IntervalMarkerClassifier("decision_tree")

    elif marker_type == MT_INTERVAL_C:
        clf = IntervalMarkerClassifier("convolutional")

    else:
        clf = None

    return clf


def get_filename(prefix, tag_analysis, dataset, floral_type, file_type, suffix=None):
    filename = f"{prefix}_{tag_analysis}_{dataset}"

    if floral_type is not None:
        filename += f"_{floral_type}"

    if suffix is not None:
        filename += f"_{suffix}"

    filename += f".{file_type}"

    return filename


def get_folds_mask(use_fold_ids, fold_ids):
    mask = None

    for fold_id in use_fold_ids:
        if mask is None:
            mask = (fold_ids == fold_id)
        else:
            mask += (fold_ids == fold_id)

    return mask


def get_x_ratio(x_a, x_b):
    mask_zeros_a = (x_a == 0)
    mask_zeros_b = (x_b == 0)
    mask_undefined = mask_zeros_a + mask_zeros_b  # feature A and B must be nonzero
    x_ratio = x_a - x_b
    x_ratio[mask_undefined] = np.nan

    return x_ratio


def numerical_mass_rt(feature):
    feature_split = feature.split(":")[0].split("@")
    mass = float(feature_split[0])
    rt = float(feature_split[1])
    return mass, rt


def get_features_subset(x, features, features_subset):
    mask = np.array([(feature in features_subset) for feature in features])
    x_sub = x[:, mask]
    features_sub = features[mask]
    return x_sub, features_sub


def get_ratio_features_subset(x, features, features_subset):
    x_sub = []
    features_sub = []

    for feature_subset in features_subset:
        feature_a, feature_b = feature_subset.split("_")
        x_a = x[:, np.argmax(features == feature_a)]
        x_b = x[:, np.argmax(features == feature_b)]
        x_ratio = get_x_ratio(x_a, x_b)

        x_sub.append(np.expand_dims(x_ratio, axis=1))
        features_sub.append(feature_subset)

    x_sub = np.concatenate(x_sub, axis=1)
    features_sub = np.array(features_sub)
    return x_sub, features_sub


def get_df_sub_n_better_candidates(dataset, floral_type, feature_type, subplot_type):
    suffix = f"{feature_type}_{subplot_type}"
    filename = get_filename(PREFIX_TABLE, TAG_CANDIDATE_MARKERS, dataset, floral_type, "csv", suffix)
    df_sub = pd.read_csv(os.path.join(DIR_TABLES, filename))

    return df_sub


def get_candidate_markers_mask(df_sub, depth=1):
    mask_nbc = df_sub.loc[:, COL_N_BETTER_CANDIDATES] < depth
    mask_rm = df_sub.loc[:, COL_CV_MCC_MEAN] > MIN_MCC
    mask = mask_nbc * mask_rm

    return mask


def get_p_value(x_groups, paired_test):
    _, p_value_bartlett = bartlett(*x_groups)

    if p_value_bartlett < ALPHA_SIG:
        if paired_test:
            result = wilcoxon(x_groups[0], x_groups[1])
        else:
            result = kruskal(*x_groups)
    else:
        if paired_test:
            result = ttest_rel(x_groups[0], x_groups[1])
        else:
            result = f_oneway(*x_groups)

    return result.pvalue


def get_tpr_fpr(y_true, y_pred):
    tp = np.sum((y_true == 1) * (y_pred == 1))
    fn = np.sum((y_true == 1) * (y_pred == 0))
    fp = np.sum((y_true == 0) * (y_pred == 1))
    tn = np.sum((y_true == 0) * (y_pred == 0))

    ap = tp + fn
    an = fp + tn

    tpr = tp / ap

    fpr = fp / an

    return tpr, fpr


def get_plot_lims(y, buffer_lower=0.1, buffer_upper=0.4):
    y_max = np.nanmax(y)
    y_min = np.nanmin(y)
    y_range = y_max - y_min
    y_top = y_max + buffer_upper * y_range
    y_bottom = y_min - buffer_lower * y_range

    return y_bottom, y_top


def get_dmli(x_feature):
    mask = (x_feature > 0)
    if np.sum(mask) > 0:
        dmli = np.mean(x_feature[mask])
    else:
        dmli = 0

    return dmli


def sentence_case(text):
    result = text[:1].upper() + text[1:]

    return result
