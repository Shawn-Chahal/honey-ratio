import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

import source.utilities.functions as src_func
from source.utilities.constants import *


def compare_speed():
    resolution = 101
    rng = np.random.default_rng(seed=RANDOM_STATE)
    marker_types = (MT_BINARY, MT_THRESHOLD, MT_INTERVAL_BF, MT_INTERVAL_DT, MT_INTERVAL_C)

    n_iterations_warm_up = 10

    n_iteration_min = 100
    n_iterations = {marker_type: 1000 for marker_type in marker_types}

    duration_target = 1.0  # s

    max_sample_size_ibf = 400

    sample_sizes = np.unique((10 ** np.linspace(1.0, 4.0, resolution)).astype(int))

    mean_0 = 16
    sd_0 = 4
    frac_0 = 0.4

    mean_1 = 20
    sd_1 = 4
    frac_1 = 0.5

    mean_2 = 24
    sd_2 = 4

    dict_report = {
        COL_SAMPLE_SIZE: [],
        COL_N_ITERATIONS: [],
        COL_MARKER_TYPE: [],
        COL_TIME_S: [],
    }

    for sample_size in sample_sizes:
        sample_size_0 = int(frac_0 * sample_size)
        sample_size_1 = int(frac_1 * sample_size)
        sample_size_2 = sample_size - sample_size_0 - sample_size_1

        x_0 = rng.normal(mean_0, sd_0, sample_size_0)
        y_0 = np.zeros_like(x_0)

        x_1 = rng.normal(mean_1, sd_1, sample_size_1)
        y_1 = np.ones_like(x_1)

        x_2 = rng.normal(mean_2, sd_2, sample_size_2)
        y_2 = np.zeros_like(x_2)

        x = np.concatenate((x_2, x_1, x_0), axis=0)
        y = np.concatenate((y_2, y_1, y_0), axis=0)
        # concatenated backwards to maximize the degree of sorting required

        print("------------------------------------------------------------------------")
        print(f"sample_size: {sample_size:5d} | max_sample_size: {sample_sizes[-1]:5d}")

        for marker_type in marker_types:
            if marker_type == MT_INTERVAL_BF:
                measure_speed = (sample_size <= max_sample_size_ibf)
            else:
                measure_speed = True

            clf = src_func.get_classifier(marker_type)

            if measure_speed:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore")

                    for _ in range(n_iterations_warm_up):
                        clf.fit(x, y)

                    start_time = time.time()

                    for _ in range(n_iterations[marker_type]):
                        clf.fit(x, y)

                    end_time = time.time()

                    duration = end_time - start_time

                dict_report[COL_SAMPLE_SIZE].append(x.shape[0])
                dict_report[COL_N_ITERATIONS].append(n_iterations[marker_type])
                dict_report[COL_MARKER_TYPE].append(marker_type)
                dict_report[COL_TIME_S].append(duration)

                real_time = duration / n_iterations[marker_type]

                print(f"marker_type: {marker_type:15s} | real_time: {real_time:10.2e} s | "
                      f"duration: {duration:10.3f} s | n_iterations: {n_iterations[marker_type]:10d}")

                n_iterations[marker_type] = max(int(duration_target / real_time), n_iteration_min)

        print("------------------------------------------------------------------------")

    filename = f"{PREFIX_TABLE}_{TAG_COMPARE_SPEED}.csv"
    df_report = pd.DataFrame.from_dict(dict_report)
    df_report.to_csv(os.path.join(DIR_TABLES, filename), index=False)

    print(filename)


def get_feature_evaluation_record(x, y, fold_ids, feature, marker_type, feature_type):
    clf = src_func.get_classifier(marker_type)

    cv_scores = []

    for fold_id_test in range(K_FOLDS):
        fold_ids_train = [i for i in range(K_FOLDS) if i != fold_id_test]
        fold_ids_test = [fold_id_test]

        mask_fold_train = src_func.get_folds_mask(fold_ids_train, fold_ids)
        mask_fold_test = src_func.get_folds_mask(fold_ids_test, fold_ids)

        x_train = x[mask_fold_train]
        y_train = y[mask_fold_train]

        x_test = x[mask_fold_test]
        y_test = y[mask_fold_test]

        clf.fit(x_train, y_train)

        y_pred = clf.predict(x_test)

        cv_score = matthews_corrcoef(y_test, y_pred)

        cv_scores.append(cv_score)

    mcc_mean = np.mean(cv_scores)
    mcc_sd = np.std(cv_scores)

    k_folds = np.unique(fold_ids).size

    if feature_type == F_SINGLE:
        dmli = src_func.get_dmli(x)

        record = (feature, mcc_mean, mcc_sd, k_folds, marker_type,
                  dmli)

    elif feature_type == F_RATIO:
        feature_a, feature_b = feature.split("_")
        mass_a, rt_a = src_func.numerical_mass_rt(feature_a)
        mass_b, rt_b = src_func.numerical_mass_rt(feature_b)
        mass_window_ppm = (10 ** 6) * (np.abs(mass_a - mass_b) / np.amin([mass_a, mass_b]))
        rt_window_ppm = (10 ** 6) * (np.abs(rt_a - rt_b) / np.amin([rt_a, rt_b]))

        mask_defined = ~np.isnan(x)
        frac_defined_samples = np.mean(mask_defined)

        record = (feature, mcc_mean, mcc_sd, k_folds, marker_type,
                  frac_defined_samples, mass_window_ppm, rt_window_ppm)

    else:
        record = None

    return record


def interval_classifier_comparison(dataset, floral_type):
    verbose_limit = 1000

    n_compare = 10000

    filename = src_func.get_filename(PREFIX_TABLE, TAG_FEATURE_EVALUATION, dataset, floral_type, "csv", F_RATIO)

    df = pd.read_csv(os.path.join(DIR_TABLES, filename))
    df = df.sort_values(by=[COL_CV_MCC_MEAN, COL_CV_MCC_SD], ascending=[False, True])

    data = src_func.get_data(dataset, remove_blanks=True)

    y_ft = np.where(data.y == floral_type, 1, 0)

    indices_idxs = np.unique(((np.linspace(0., 1., n_compare) ** 3) * (len(df.index) - 1)).astype(int))
    indices = df.index[indices_idxs]
    features_compare = df.loc[indices, COL_FEATURE].to_numpy()

    columns = [COL_FEATURE]

    marker_types = [MT_INTERVAL_BF, MT_INTERVAL_DT, MT_INTERVAL_C]

    for marker_type in marker_types:
        columns.append(f"{COL_CV_MCC_MEAN}_{marker_type}")
        columns.append(f"{COL_CV_MCC_SD}_{marker_type}")

    records = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")

        for verbose_count, feature_compare in enumerate(features_compare):
            feature_a, feature_b = str(feature_compare).split("_")

            x_a = data.x[:, np.argmax(data.features == feature_a)]
            x_b = data.x[:, np.argmax(data.features == feature_b)]

            x_ratio = src_func.get_x_ratio(x_a, x_b)

            record = [feature_compare]

            for marker_type in marker_types:
                clf = src_func.get_classifier(marker_type)

                cv_scores = []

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

                    cv_score = matthews_corrcoef(y_test, y_pred)

                    cv_scores.append(cv_score)

                mcc_mean = np.mean(cv_scores)
                mcc_sd = np.std(cv_scores)

                record.append(mcc_mean)
                record.append(mcc_sd)

            records.append(tuple(record))

            if verbose_count % verbose_limit == 0:
                progress_n = len(records)
                progress_d = features_compare.size
                progress = progress_n / progress_d
                print(f"{dataset} | {floral_type:15s} | progress: {progress:7.1%} ({progress_n:10d} / {progress_d})")

    filename = src_func.get_filename(PREFIX_TABLE, TAG_IC_COMPARISON, dataset, floral_type, "csv")

    df_report = pd.DataFrame.from_records(records, columns=columns)
    df_report.to_csv(os.path.join(DIR_TABLES, filename), index=False)

    print(filename)


def candidate_single_markers(dataset, floral_type, marker_type):
    filename = src_func.get_filename(PREFIX_TABLE, TAG_FEATURE_EVALUATION, dataset, floral_type, "csv", F_SINGLE)

    df = pd.read_csv(os.path.join(DIR_TABLES, filename))

    mask = (df.loc[:, COL_MARKER_TYPE] == marker_type)
    mask *= (df.loc[:, COL_DMLI] > 0)
    df = df.loc[mask, :]

    df = df.sort_values(by=[COL_CV_MCC_MEAN], ascending=[False])

    list_n_better_candidates = []

    for idx in df.index:
        mcc = df.at[idx, COL_CV_MCC_MEAN]
        intensity = df.at[idx, COL_DMLI]

        mask_mcc = (df.loc[:, COL_CV_MCC_MEAN] >= mcc)
        mask_mcc_self = (df.loc[:, COL_CV_MCC_MEAN] == mcc)

        mask_intensity = df.loc[:, COL_DMLI] >= intensity
        mask_intensity_self = (df.loc[:, COL_DMLI] == intensity)

        mask_top = mask_mcc * mask_intensity
        mask_self = mask_mcc_self * mask_intensity_self

        n_better_candidates = np.sum(mask_top) - np.sum(mask_self)

        list_n_better_candidates.append(n_better_candidates)

    df.loc[:, COL_N_BETTER_CANDIDATES] = list_n_better_candidates

    suffix = f"{F_SINGLE}_{marker_type}"
    filename = src_func.get_filename(PREFIX_TABLE, TAG_CANDIDATE_MARKERS, dataset, floral_type, "csv", suffix)

    df.to_csv(os.path.join(DIR_TABLES, filename), index=False)

    print(filename)


def candidate_ratio_markers(dataset, floral_type, candidate_type):
    verbose_limit = 10000

    filename = src_func.get_filename(PREFIX_TABLE, TAG_FEATURE_EVALUATION, dataset, floral_type, "csv", F_RATIO)

    df = pd.read_csv(os.path.join(DIR_TABLES, filename))

    mask = df.loc[:, COL_CV_MCC_MEAN].to_numpy() > MIN_MCC
    mask *= df.loc[:, COL_FRAC_DEFINED_SAMPLES].to_numpy() > MIN_FRAC_DEFINED

    if candidate_type == COL_MASS_WINDOW_PPM:
        mask *= df.loc[:, candidate_type].to_numpy() < MAX_MASS_WINDOW_PPM

    elif candidate_type == COL_RT_WINDOW_PPM:
        mask *= df.loc[:, candidate_type].to_numpy() < MAX_RT_WINDOW_PPM

    df = df.loc[mask, :]

    list_n_better_candidates = []

    for count, idx in enumerate(df.index):
        mcc = df.at[idx, COL_CV_MCC_MEAN]
        subplot_type_value = df.at[idx, candidate_type]
        mask_mcc = df.loc[:, COL_CV_MCC_MEAN] >= mcc
        mask_mcc_self = (df.loc[:, COL_CV_MCC_MEAN] == mcc)

        if candidate_type in (COL_MASS_WINDOW_PPM, COL_RT_WINDOW_PPM):
            mask_subplot = df.loc[:, candidate_type] <= subplot_type_value
            mask_subplot_self = (df.loc[:, candidate_type] == subplot_type_value)
        elif candidate_type in (COL_FRAC_DEFINED_SAMPLES,):
            mask_subplot = df.loc[:, candidate_type] >= subplot_type_value
            mask_subplot_self = (df.loc[:, candidate_type] == subplot_type_value)
        else:
            mask_subplot = None
            mask_subplot_self = None

        mask_top = mask_mcc * mask_subplot
        mask_self = mask_mcc_self * mask_subplot_self

        n_better_candidates = np.sum(mask_top) - np.sum(mask_self)
        list_n_better_candidates.append(n_better_candidates)

        if count % verbose_limit == 0:
            if len(df.index) > verbose_limit:
                print(f"{candidate_type:25s} | {count:10d} / {len(df.index)}")

    df.loc[:, COL_N_BETTER_CANDIDATES] = list_n_better_candidates

    suffix = f"{F_RATIO}_{candidate_type}"
    filename = src_func.get_filename(PREFIX_TABLE, TAG_CANDIDATE_MARKERS, dataset, floral_type, "csv", suffix)

    df.to_csv(os.path.join(DIR_TABLES, filename), index=False)

    print(filename)
