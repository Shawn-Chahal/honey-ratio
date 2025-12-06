import numpy as np
import os
import pandas as pd
from multiprocessing import Pool

import source.core.analysis as src_a
import source.utilities.functions as src_func
from source.utilities.constants import *

PROCESSES = os.cpu_count()
BATCH_SIZE = 128 * 1024

COLUMNS_SINGLE = [COL_FEATURE, COL_CV_MCC_MEAN, COL_CV_MCC_SD, COL_K_FOLDS, COL_MARKER_TYPE,
                  COL_DMLI]

MARKER_TYPES_SINGLE = (MT_BINARY, MT_THRESHOLD)

COLUMNS_RATIO = [COL_FEATURE, COL_CV_MCC_MEAN, COL_CV_MCC_SD, COL_K_FOLDS, COL_MARKER_TYPE,
                 COL_FRAC_DEFINED_SAMPLES, COL_MASS_WINDOW_PPM, COL_RT_WINDOW_PPM]

CANDIDATE_TYPES_RATIO = (COL_FRAC_DEFINED_SAMPLES, COL_MASS_WINDOW_PPM, COL_RT_WINDOW_PPM)

if __name__ == '__main__':

    src_a.compare_speed()

    filename_tags = []

    for floral_type in FLORAL_TYPE_ARGS:
        for dataset in DATASETS:
            for feature_type in FEATURE_TYPES:
                filename_tags.append((dataset, floral_type, feature_type))

    for dataset, floral_type, feature_type in filename_tags:
        data = src_func.get_data(dataset, remove_blanks=True)
        y_ft = np.where((data.y == floral_type), 1, 0)

        if feature_type == F_SINGLE:

            pool_args = []
            for idx_feature, feature in enumerate(data.features):
                x_feature = data.x[:, idx_feature]

                for marker_type in MARKER_TYPES_SINGLE:
                    pool_arg = (x_feature, y_ft, data.fold_ids, feature, marker_type, feature_type)
                    pool_args.append(pool_arg)

            with Pool(PROCESSES) as pool:
                fe_records = pool.starmap(src_a.get_feature_evaluation_record, pool_args, chunksize=16)

            df_report = pd.DataFrame.from_records(fe_records, columns=COLUMNS_SINGLE)

        elif feature_type == F_RATIO:
            marker_types = (MT_INTERVAL_C,)

            n_samples = data.x.shape[0]
            n_ratio_features = (data.x.shape[1] ** 2 - data.x.shape[1]) // 2
            n_ratios_evaluated = 0

            fe_records = []
            pool_args = []

            idx_a_end = data.features.size - 2
            idx_b_end = data.features.size - 1

            for idx_a, feature_a in enumerate(data.features):
                for idx_b, feature_b in enumerate(data.features):
                    if idx_a < idx_b:
                        n_ratios_evaluated += 1

                        feature_ratio = f"{feature_a}_{feature_b}"

                        x_a = data.x[:, idx_a]
                        x_b = data.x[:, idx_b]

                        x_ratio = src_func.get_x_ratio(x_a, x_b)

                        for marker_type in marker_types:
                            pool_arg = (x_ratio, y_ft, data.fold_ids, feature_ratio, marker_type, feature_type)
                            pool_args.append(pool_arg)

                        if (len(pool_args) >= BATCH_SIZE) or ((idx_a, idx_b) == (idx_a_end, idx_b_end)):
                            with Pool(PROCESSES) as pool:
                                fe_records_batch = pool.starmap(src_a.get_feature_evaluation_record, pool_args,
                                                                chunksize=512)

                            fe_records.extend(fe_records_batch)
                            pool_args = []

                            progress = n_ratios_evaluated / n_ratio_features
                            print(f"{dataset} | feature_type: {feature_type} | {floral_type} | "
                                  f"Progress: {progress:6.1%} ({n_ratios_evaluated:8d} / {n_ratio_features:8d})")

            df_report = pd.DataFrame.from_records(fe_records, columns=COLUMNS_RATIO)

        else:
            df_report = None

        filename = src_func.get_filename(PREFIX_TABLE, TAG_FEATURE_EVALUATION, dataset, floral_type, "csv",
                                         feature_type)

        df_report.to_csv(os.path.join(DIR_TABLES, filename), index=False)

        print(filename)

        if feature_type == F_SINGLE:
            for marker_type in MARKER_TYPES_SINGLE:
                src_a.candidate_single_markers(dataset, floral_type, marker_type)
                pass

        elif feature_type == F_RATIO:
            src_a.interval_classifier_comparison(dataset, floral_type)

            for candidate_type in CANDIDATE_TYPES_RATIO:
                src_a.candidate_ratio_markers(dataset, floral_type, candidate_type)
                pass
