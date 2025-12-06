import os
from multiprocessing import Pool

import source.core.visualization as src_v
from source.utilities.constants import *

PROCESSES = os.cpu_count()


def pool_args_dataset():
    pool_args = []
    for dataset in DATASETS:
        pool_arg = (dataset,)
        pool_args.append(pool_arg)

    return pool_args


def pool_args_dataset_ft():
    pool_args = []
    for dataset in DATASETS:
        for floral_type in FLORAL_TYPE_ARGS:
            pool_arg = (dataset, floral_type)
            pool_args.append(pool_arg)

    return pool_args


def pool_args_ft():
    pool_args = []
    for floral_type in FLORAL_TYPE_ARGS:
        pool_arg = (floral_type,)
        pool_args.append(pool_arg)

    return pool_args


if __name__ == '__main__':
    src_v.plot_toc_confusion_matrix()
    src_v.plot_toc()
    src_v.plot_feature_kde(DS_PHT10000, FT_BLUEBERRY, "123.0316@1.9390057", "Niacin")
    src_v.plot_compare_speed()
    src_v.plot_floral_type_distribution()
    src_v.plot_mass_rt()
    src_v.plot_required_fold_change()
    src_v.plot_log_scaling_comparison()
    src_v.plot_dimensionality_reduction()
    src_v.plot_cv_folds()
    src_v.plot_pht_feature_density()

    with Pool(PROCESSES) as pool:
        pool.starmap(src_v.plot_pht_comparison, pool_args_ft(), chunksize=1)
        pool.starmap(src_v.plot_interval_classifier_comparison, pool_args_dataset_ft(), chunksize=1)
        pool.starmap(src_v.plot_candidate_single_markers, pool_args_dataset_ft(), chunksize=1)
        pool.starmap(src_v.plot_candidate_ratio_markers, pool_args_dataset_ft(), chunksize=1)
        pass
