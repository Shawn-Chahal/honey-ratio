import os
from multiprocessing import Pool

import source.core.compile_datasets as sc_cd
from source.utilities.constants import *

PROCESSES = os.cpu_count()

if __name__ == '__main__':
    sc_cd.compile_sample_list()

    with Pool(PROCESSES) as pool:
        pool.map(sc_cd.compile_dataset, DATASETS, chunksize=1)
