import os

import numpy as np
import pandas as pd

from source.utilities.constants import *


def strip_df_entries(df):
    for idx in df.index:
        for col in df.columns:
            if df.at[idx, col] is not None:
                df.at[idx, col] = str(df.at[idx, col]).strip()


def compile_sample_list():
    df_export = pd.read_csv(os.path.join(DIR_SAMPLE_ID, f"{PREFIX_SAMPLE_ID}_PurchaseList_20230222.csv"))
    df_lcms = pd.read_csv(os.path.join(DIR_SAMPLE_ID, f"{PREFIX_SAMPLE_ID}_LCMS_20221216.csv"))

    strip_df_entries(df_export)
    strip_df_entries(df_lcms)

    mask_sample = [("Sample" in df_lcms.at[idx, COL_LCMS_SAMPLE_ID]) for idx in df_lcms.index]
    df_lcms = df_lcms.loc[mask_sample, :]

    export_map = {}
    for idx in df_export.index:
        export_map[df_export.at[idx, COL_HONEY_ID]] = idx
        export_map[df_export.at[idx, COL_HONEY_ID_ALIAS]] = idx

    for idx in df_lcms.index:
        honey_id = df_lcms.at[idx, COL_HONEY_ID]
        lcms_sample_id = df_lcms.at[idx, COL_LCMS_SAMPLE_ID]
        lcms_simple_sample_id = int(lcms_sample_id.split(" ")[-1])

        idx_export = export_map[honey_id]
        df_export.at[idx_export, COL_LCMS_SAMPLE_ID] = lcms_sample_id
        df_export.at[idx_export, COL_LCMS_SIMPLE_SAMPLE_ID] = lcms_simple_sample_id

    df_export = df_export.dropna(subset=[COL_LCMS_SIMPLE_SAMPLE_ID])
    df_export.sort_values(by=[COL_FLORAL_TYPE, COL_LCMS_SIMPLE_SAMPLE_ID], inplace=True)

    fold_ids = [i % K_FOLDS for i in range(len(df_export.index))]
    df_export.loc[:, COL_FOLD_ID] = fold_ids

    col_order = [
        COL_HONEY_ID,
        COL_HONEY_ID_ALIAS,
        COL_LCMS_SAMPLE_ID,
        COL_LCMS_SIMPLE_SAMPLE_ID,
        COL_FOLD_ID,
        COL_FLORAL_TYPE_PURCHASE_LIST,
        COL_FLORAL_TYPE
    ]

    df_export = df_export.loc[:, col_order]
    df_export.sort_values(by=[COL_HONEY_ID], inplace=True)

    filename = f"{TAG_SAMPLE_LIST}.csv"
    df_export.to_csv(os.path.join(DIR_DATASETS, filename), index=False)
    print(filename)


def compile_dataset(dataset):
    remove_blanks = ["10", "11", "12", "7", "8", "9"]  # There was a known error with these blanks
    prefix_sample = "Sample"
    prefix_blank = "blank"

    if dataset == DS_PHT03000:
        data_raw_dataset = "PHT03000_230111TLEX3MPPFeatureList"

    elif dataset == DS_PHT10000:
        data_raw_dataset = "PHT10000_221207EX3RerunFeatureList"

    else:
        data_raw_dataset = None

    data_file_path = os.path.join(DIR_RAW_DATA, f"{PREFIX_RAW_DATA}_{data_raw_dataset}.csv")
    df_data = pd.read_csv(data_file_path, index_col="Compound")

    df_iv = df_data.transpose(copy=True)

    mask_samples = np.array(([False] * len(df_iv.index)))
    mask_blanks = np.array(([False] * len(df_iv.index)))

    for i, sample_name in enumerate(df_iv.index):
        if "Rex" in sample_name:
            pass
        elif "re ex" in sample_name:
            pass
        elif prefix_sample in sample_name:
            mask_samples[i] = True
        elif prefix_blank in sample_name:
            start_idx = sample_name.find(prefix_blank)
            start_idx += len(prefix_blank)
            blank_id = sample_name[start_idx:].strip().split(":")[0]

            mask_blanks[i] = (blank_id not in remove_blanks)

    df_samples = df_iv.loc[mask_samples, :].copy()
    df_blanks = df_iv.loc[mask_blanks, :].copy()

    export_columns_samples = [COL_SAMPLE_ID] + list(df_samples.columns)

    for sample_name in df_samples.index:
        start_idx = sample_name.find(prefix_sample)
        start_idx += len(prefix_sample)
        sample_id = sample_name[start_idx:].strip()[:3]

        df_samples.at[sample_name, COL_SAMPLE_ID] = sample_id

    df_samples = df_samples.loc[:, export_columns_samples]

    filename = f"{PREFIX_DATASET}_{dataset}_{TAG_SAMPLES}.csv"
    df_samples.to_csv(os.path.join(DIR_DATASETS, filename), index=False)
    print(filename)

    export_columns_blank = [COL_BLANK_ID] + list(df_blanks.columns)

    for blank_name in df_blanks.index:
        start_idx = blank_name.find(prefix_blank)
        start_idx += len(prefix_blank)
        blank_id = blank_name[start_idx:].strip().split(":")[0]

        df_blanks.at[blank_name, COL_BLANK_ID] = blank_id

    df_blanks = df_blanks.loc[:, export_columns_blank]

    filename = f"{PREFIX_DATASET}_{dataset}_{TAG_BLANKS}.csv"
    df_blanks.to_csv(os.path.join(DIR_DATASETS, filename), index=False)
    print(filename)

    df_target = pd.read_csv(os.path.join(DIR_DATASETS, f"{TAG_SAMPLE_LIST}.csv"), index_col=COL_LCMS_SIMPLE_SAMPLE_ID)

    features = np.array(df_samples.columns[1:])

    for idx in df_samples.index:
        sample_id = int(df_samples.at[idx, COL_SAMPLE_ID])
        df_samples.at[idx, COL_FOLD_ID] = df_target.at[sample_id, COL_FOLD_ID]
        df_samples.at[idx, COL_FLORAL_TYPE] = df_target.at[sample_id, COL_FLORAL_TYPE]

    mask_defined = [(str(df_samples.at[idx, COL_FLORAL_TYPE]) not in FTS_UNDEFINED) for idx in df_samples.index]
    df_samples = df_samples.loc[mask_defined, :]

    y = df_samples.loc[:, COL_FLORAL_TYPE].to_numpy()

    x_samples = df_samples.loc[:, features].to_numpy()
    x_blanks = df_blanks.loc[:, features].to_numpy()

    x_samples_raw = 2 ** x_samples
    x_blanks_raw = 2 ** x_blanks

    mean_blanks = np.mean(x_blanks_raw, axis=0, keepdims=True)
    fold_changes = []
    for ft in set(y):
        mask_ft = (y == ft)
        mean_samples_ft = np.mean(x_samples_raw[mask_ft, :], axis=0, keepdims=True)
        mean_fold_change = mean_samples_ft / mean_blanks
        fold_changes.append(mean_fold_change)

    fold_changes = np.concatenate(fold_changes, axis=0)
    required_fold_change = np.max(fold_changes, axis=0)

    dict_report = {
        COL_FEATURE: list(features),
        COL_REQUIRED_FOLD_CHANGE: list(required_fold_change)
    }

    df_rfc = pd.DataFrame.from_dict(dict_report)

    filename = f"{TAG_REQUIRED_FOLD_CHANGE}_{dataset}.csv"
    df_rfc.to_csv(os.path.join(DIR_DATASETS, filename), index=False)
    print(filename)

    dx = 0.2
    edge_order = 2

    df_rfc = df_rfc.sort_values(by=[COL_REQUIRED_FOLD_CHANGE], ascending=[True])
    req_fc = df_rfc.loc[:, COL_REQUIRED_FOLD_CHANGE].to_numpy()

    x_log_start = np.floor(np.log10(np.min(req_fc)))
    x_log_end = np.ceil(np.log10(np.max(req_fc)))
    resolution = int((x_log_end - x_log_start) / dx + 1)

    x_plot = np.linspace(x_log_start, x_log_end, resolution)

    n_features_eliminated = []
    for fc_log in x_plot:
        fc = 10 ** fc_log
        n_features_eliminated.append(np.mean(req_fc <= fc))

    y = np.array(n_features_eliminated)
    y_d1 = np.gradient(y, x_plot, edge_order=edge_order)
    y_d2 = np.gradient(y_d1, x_plot, edge_order=edge_order)

    dict_fcd = {
        COL_LOG10_FC: list(x_plot),
        COL_Y: list(y),
        COL_Y_D1: list(y_d1),
        COL_Y_D2: list(y_d2)
    }

    df_fcd = pd.DataFrame.from_dict(dict_fcd)

    filename = f"{TAG_FOLD_CHANGE_DERIVATIVES}_{dataset}.csv"
    df_fcd.to_csv(os.path.join(DIR_DATASETS, filename), index=False)
    print(filename)
