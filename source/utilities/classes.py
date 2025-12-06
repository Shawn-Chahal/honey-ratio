import numpy as np
from sklearn.metrics import matthews_corrcoef
from sklearn.tree import DecisionTreeClassifier


class BinaryMarkerClassifier:

    def __init__(self):
        self.threshold_ = 0
        self.direction_ = None

    def fit(self, x, y):
        b = np.where(x > self.threshold_, 1, 0)
        mcc_score = matthews_corrcoef(y, b)

        if mcc_score >= 0:
            self.direction_ = 1
        else:
            self.direction_ = -1

        return None

    def predict(self, x):
        if self.direction_ == 1:
            y_predict = np.where(x > self.threshold_, 1, 0)
        else:
            y_predict = np.where(x <= self.threshold_, 1, 0)

        return y_predict


class ThresholdMarkerClassifier:

    def __init__(self):
        self.threshold_ = None
        self.clf_dt = DecisionTreeClassifier(max_depth=1, class_weight="balanced", random_state=0)

    def fit(self, x, y):
        self.clf_dt.fit(np.expand_dims(x, axis=1), y)
        self.threshold_ = self.clf_dt.tree_.threshold[0]

        return None

    def predict(self, x):
        return self.clf_dt.predict(np.expand_dims(x, axis=1))


class IntervalMarkerClassifier:
    s_brute_force = "brute_force"
    s_convolutional = "convolutional"
    s_decision_tree = "decision_tree"

    def __init__(self, mode, max_iter=5):
        self.threshold_ = None
        self.direction_ = None
        self.mode_ = mode
        self.max_iter_ = max_iter

        if mode == self.s_decision_tree:
            self.clf_dt = DecisionTreeClassifier(max_leaf_nodes=3, class_weight="balanced", random_state=0)
        else:
            self.clf_dt = None

    def fit(self, x, y):
        mask_defined = ~np.isnan(x)
        x = x[mask_defined]
        y = y[mask_defined]

        if self.mode_ == self.s_convolutional:
            return self.fit_convolutional(x, y)

        elif self.mode_ == self.s_decision_tree:
            return self.fit_sklearn(x, y)

        elif self.mode_ == self.s_brute_force:
            return self.fit_brute_force(x, y)

    def predict(self, x):
        y_predict = np.where(x > self.threshold_[0], 1, 0) * np.where(x < self.threshold_[1], 1, 0)

        return y_predict

    def fit_convolutional(self, x, y):
        n_defined_samples = x.shape[0]
        kernel_size = 2 * int(np.log2(n_defined_samples + 1) / 2) + 1
        min_samples = kernel_size + 1

        if n_defined_samples > min_samples:
            x_argsort = np.argsort(x)

            x_sort = x[x_argsort]
            y_sort = y[x_argsort]

            y_convolve = self.apply_convolutions(y_sort, kernel_size)

            idxs = np.argwhere(y_convolve == 1)

            if idxs.size > 0:
                idx_start = idxs[0, 0]
                idx_end = idxs[-1, 0]
            else:
                idx_start = 0
                idx_end = len(y_convolve) - 1

            delta_buffer = 0.01

            if idx_start > 0:
                delta = x_sort[idx_start] - x_sort[idx_start - 1]
            else:
                delta = x_sort[idx_start + 1] - x_sort[idx_start]

            threshold_low = x_sort[idx_start] - delta_buffer * delta

            if idx_end < (len(y_convolve) - 1):
                delta = x_sort[idx_end + 1] - x_sort[idx_end]
            else:
                delta = x_sort[idx_end] - x_sort[idx_end - 1]

            threshold_high = x_sort[idx_end] + delta_buffer * delta

            self.threshold_ = (threshold_low, threshold_high)

        else:
            self.threshold_ = (0.0, 0.0)

        return None

    def fit_sklearn(self, x, y):
        threshold_1 = 0.0
        threshold_2 = 0.0

        if x.size > 0:
            x_expanded = np.expand_dims(x, axis=1)

            self.clf_dt.fit(x_expanded, y)

            if self.clf_dt.tree_.threshold.size > 3:
                if self.clf_dt.tree_.children_left[1] != self.clf_dt.tree_.children_right[1]:
                    threshold_1 = self.clf_dt.tree_.threshold[0]
                    threshold_2 = self.clf_dt.tree_.threshold[1]
                elif self.clf_dt.tree_.children_left[2] != self.clf_dt.tree_.children_right[2]:
                    threshold_1 = self.clf_dt.tree_.threshold[0]
                    threshold_2 = self.clf_dt.tree_.threshold[2]

        if threshold_1 < threshold_2:
            self.threshold_ = (threshold_1, threshold_2)
        else:
            self.threshold_ = (threshold_2, threshold_1)

        return None

    def fit_brute_force(self, x, y):
        x_unique = np.unique(x)

        if x_unique.size < 2:
            self.threshold_ = (np.mean(x_unique) - 1, np.mean(x_unique) + 1)

        else:
            buffer_left = 0.01 * (x_unique[1] - x_unique[0])
            buffer_right = 0.01 * (x_unique[-1] - x_unique[-2])

            threshold_initial = x_unique[0] - buffer_left
            threshold_final = x_unique[-1] + buffer_right

            search_thresholds = [threshold_initial] + list((x_unique[:-1] + x_unique[1:]) / 2) + [threshold_final]
            search_thresholds_low = []
            search_thresholds_high = []

            for search_threshold_low in search_thresholds:
                for search_threshold_high in search_thresholds:
                    if search_threshold_low < search_threshold_high:
                        cond_1 = (search_threshold_low == search_thresholds[0])
                        cond_2 = (search_threshold_high == search_thresholds[-1])

                        if not (cond_1 and cond_2):
                            search_thresholds_low.append(search_threshold_low)
                            search_thresholds_high.append(search_threshold_high)

            thresholds_block_low, x_block = np.meshgrid(search_thresholds_low, x)
            thresholds_block_high, _ = np.meshgrid(search_thresholds_high, x)

            y_low = np.where(x_block > thresholds_block_low, 1, 0)
            y_high = np.where(x_block < thresholds_block_high, 1, 0)
            y_pred_block = y_low * y_high

            mcc_block = self.calculate_mcc_block(y, y_pred_block)
            idx_optimized = np.argmax(mcc_block)

            self.threshold_ = (search_thresholds_low[idx_optimized], search_thresholds_high[idx_optimized])

        return None

    def apply_convolutions(self, y_convolve, kernel_size):
        kernel = np.ones((kernel_size,)) / kernel_size
        y_convolve_last = y_convolve

        for _ in range(self.max_iter_):
            y_convolve = np.convolve(y_convolve, kernel, mode="same")
            y_convolve = np.where(y_convolve > 0.5, 1, 0)

            if np.array_equal(y_convolve, y_convolve_last):
                break

            y_convolve_last = y_convolve

        return y_convolve

    @staticmethod
    def calculate_mcc_block(y_actual, y_pred_block):
        y_actual = np.expand_dims(y_actual, axis=1)

        tp = np.sum((y_actual == 1) * (y_pred_block == 1), axis=0)
        fn = np.sum((y_actual == 1) * (y_pred_block == 0), axis=0)
        fp = np.sum((y_actual == 0) * (y_pred_block == 1), axis=0)
        tn = np.sum((y_actual == 0) * (y_pred_block == 0), axis=0)

        ap = tp + fn
        an = fp + tn
        pp = tp + fp
        pn = fn + tn

        tpr = tp / ap
        tnr = tn / an
        fnr = fn / ap
        fpr = fp / an

        ppv = tp / pp
        npv = tn / pn
        for_ = fn / pn
        fdr = fp / pp

        mcc_block = np.sqrt(ppv * tpr * tnr * npv) - np.sqrt(fdr * fnr * fpr * for_)

        return mcc_block
