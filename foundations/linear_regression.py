import numpy as np
from numpy.typing import NDArray

class Solution:

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        # X is (n, m), weights is (m,) -> return (n,) predictions
        model_prediction = np.dot(X,weights)
        #n = satır m = sutun sayısı
        # Round to 5 decimal places
        return np.round(model_prediction,5)
        pass

    def get_error(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64]) -> float:
        # Compute mean squared error between predictions and ground truth
        Mse= np.mean(np.square(model_prediction-ground_truth))
        # Round to 5 decimal places

        return np.round(Mse,5)
        pass
