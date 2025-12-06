""" Constants """

""" Directories """
DIR_SAMPLE_ID = "0_sample_id"
DIR_RAW_DATA = "0_raw_data"
DIR_DATASETS = "1_datasets"
DIR_TABLES = "2_tables"
DIR_FIGURES = "3_figures"

""" Prefixes """
PREFIX_SAMPLE_ID = "SampleID"
PREFIX_RAW_DATA = "RawData"
PREFIX_DATASET = "Dataset"
PREFIX_TABLE = "Table"
PREFIX_FIGURE = "Figure"

""" Datasets """
DS_PHT03000 = f"PHT{3000:05d}"
DS_PHT10000 = f"PHT{10000:05d}"

DATASETS = (
    DS_PHT03000,
    DS_PHT10000
)

""" Floral types """
FT_BLUEBERRY = "blueberry"
FT_BUCKWHEAT = "buckwheat"
FT_CLOVER = "clover"
FT_GOLDENROD = "goldenrod"
FT_LINDEN = "linden"
FT_OTHERS = "others"

FT_AMBIGUOUS = "ambiguous"
FT_BIFLORAL = "bifloral"
FT_POLYFLORAL = "polyfloral"

FTS_UNDEFINED = {
    FT_AMBIGUOUS,
    FT_BIFLORAL,
    FT_POLYFLORAL
}

""" Dimensionality Reduction types"""
DR_PCA = "PCA"
DR_TSNE = "TSNE"

DR_TYPES = (DR_PCA, DR_TSNE)

""" Feature types """
F_SINGLE = "Single"
F_RATIO = "Ratio"

FEATURE_TYPES = (F_SINGLE, F_RATIO)

""" Tags """
TAG_SAMPLE_LIST = "SampleList"
TAG_SAMPLES = "Samples"
TAG_BLANKS = "Blanks"
TAG_FEATURE_EVALUATION = "FeatureEvaluation"
TAG_CANDIDATE_MARKERS = "CandidateMarkers"
TAG_COMPARE_SPEED = "CompareSpeed"
TAG_FEATURE_KDE = "FeatureKDE"
TAG_PHT_COMPARISON = "PHTComparison"
TAG_FB_COMPARISON = "FilterBlanksComparison"
TAG_TC_COMPARISON = "TCComparison"
TAG_IC_COMPARISON = "ICComparison"
TAG_CV_FOLDS = "CVFolds"
TAG_FLORAL_TYPE_DISTRIBUTION = "FloralTypeDistribution"
TAG_MASS_RT = "MassRT"
TAG_LOG_SCALING_COMPARISON = "LogScalingComparison"
TAG_REQUIRED_FOLD_CHANGE = "RequiredFoldChange"
TAG_FOLD_CHANGE_DERIVATIVES = "FoldChangeDerivatives"
TAG_DIMENSIONALITY_REDUCTION = "DimensionalityReduction"
TAG_PHT_FEATURE_DENSITY = "PHTFeatureDensity"

""" Columns """
COL_LCMS_SAMPLE_ID = "LCMS_sample_id"
COL_HONEY_ID = "honey_id"
COL_LCMS_SIMPLE_SAMPLE_ID = "LCMS_simple_sample_id"
COL_HONEY_ID_ALIAS = "honey_id_alias"
COL_FLORAL_TYPE_PURCHASE_LIST = "floral_type_purchase_list"
COL_FLORAL_TYPE = "floral_type"
COL_FOLD_ID = "fold_id"
COL_SAMPLE_ID = "sample_id"
COL_BLANK_ID = "blank_id"
COL_CV_MCC_MEAN = "cv_mcc_mean"
COL_CV_MCC_SD = "cv_mcc_sd"
COL_MARKER_TYPE = "marker_type"
COL_DMLI = "dmli"
COL_N_BETTER_CANDIDATES = "n_better_candidates"
COL_FEATURE = "feature"
COL_K_FOLDS = "k_folds"
COL_THRESHOLD_VALUES = "threshold_values"
COL_DIRECTION_VALUES = "direction_values"
COL_USE_PCA = "use_pca"
COL_MODEL_CLASS = "model_class"
COL_HYPERPARAMETERS = "hyperparameters"
COL_N_FEATURES = "n_features"
COL_FEATURES = "features"
COL_PEAK_HEIGHT_THRESHOLD = "peak_height_threshold"
COL_SAMPLE_SIZE = "sample_size"
COL_N_ITERATIONS = "n_iterations"
COL_TIME_S = "time_s"
COL_DATASET = "dataset"
COL_FILTER_BLANKS = "filter_blanks"
COL_REMOVE_OUTLIERS = "remove_outliers"
COL_CLASSIFIER = "classifier"
COL_MS_TYPE = "model_selection_type"
COL_NESTED_CV_MCC_MEAN = "nested_cv_mcc_mean"
COL_NESTED_CV_MCC_SD = "nested_cv_mcc_sd"
COL_CLASSIFIER_TEST = "classifier_test"
COL_CLASSIFIER_RFE = "classifier_rfe"
COL_MASS_WINDOW_PPM = "mass_window_ppm"
COL_RT_WINDOW_PPM = "rt_window_ppm"
COL_FRAC_DEFINED_SAMPLES = "frac_defined_samples"
COL_REQUIRED_FOLD_CHANGE = "required_fold_change"

COL_FEATURE_03000 = "feature_03000"
COL_FEATURE_10000 = "feature_10000"
COL_LOSS = "loss"
COL_LOG10_FC = "log10_fc"
COL_Y = "y"
COL_Y_D1 = "y_d1"
COL_Y_D2 = "y_d2"

""" Marker Types """
MT_BINARY = "Binary"
MT_THRESHOLD = "Threshold"
MT_INTERVAL_BF = "Interval-BF"
MT_INTERVAL_DT = "Interval-DT"
MT_INTERVAL_C = "Interval-C"

""" Args """
FLORAL_TYPE_ARGS = (
    FT_BLUEBERRY,
    # FT_BUCKWHEAT,
    # FT_CLOVER,
    # FT_GOLDENROD,
    # FT_LINDEN
)

""" Numerical constants """
RANDOM_STATE = 0
N_JOBS = 1
K_FOLDS = 5
MIN_MCC = 0.5
MIN_FRAC_DEFINED = 0.8
MAX_MASS_WINDOW_PPM = 100
MAX_RT_WINDOW_PPM = 30000
MIN_SAMPLES_PER_FT = 2 * K_FOLDS

ALPHA_SIG = 0.05

CLF_IC_MODES = [
    "convolutional",
    "decision_tree",
    "brute_force"
]

""" Figure constants """
DPI = 600
WIDTH_SINGLE = 240 / 72
WIDTH_DOUBLE = 504 / 72

FONTSIZE_MIN = 4.5
FONTSIZE_ND = 4.5
FONTSIZE_LEGEND = 7
FONTSIZE_TICKS = 9
FONTSIZE_XY_LABEL = 10
FONTSIZE_TITLE = 10

WIDTH_SWARM = 0.85

MARKERS = ["o", "D", "s", "^", "X", "P", "*", "v"]
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:gray", "tab:olive"]
LETTERS = "abcdefghijklmnopqrstuvwxyz"

S_NOT_DETECTED = "ND"

READABLE_BOOL = {
    False: "No",
    True: "Yes"
}
