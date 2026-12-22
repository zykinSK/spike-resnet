"""FP32 and BF16 reference operands shared by the three ResNet depths."""
import ml_dtypes
import numpy as np


class ReferenceFormat:
    def __init__(self, mode):
        if mode not in ("stock", "bf16"):
            raise ValueError(mode)
        self.mode = mode
        self.weights = {}

    def prepare(self, layer, weights, patches):
        if self.mode == "stock":
            return np.ascontiguousarray(weights), np.ascontiguousarray(patches)
        if layer not in self.weights:
            self.weights[layer] = self.round(weights)
        return self.weights[layer], self.round(patches)

    @staticmethod
    def round(values):
        return np.ascontiguousarray(values.astype(ml_dtypes.bfloat16).astype(np.float32))
