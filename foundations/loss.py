import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        y_pred=np.clip(y_pred , 1e-7,1-1e-7)
        L= -np.mean(y_true * np.log(y_pred)+ (1- y_true)*np.log(1-y_pred)) 
        return np.round(L,4)
        # return round(your_answer, 4)
        pass

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        y_pred=np.clip(y_pred , 1e-7,1-1e-7)
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        L= y_true * np.log(y_pred) # Burda classlar için kotu 0 etiketli classlar yok oluyor
        total=np.sum(L,axis = 1) #anladım stuunları tek satıra ekliyip sum ile topluyoruz axis 0 yapsaydık 3 tek stuun kalırdı ve sum bişeyi toplamazdı
        ort= -np.mean(total)
        ort= np.round(ort,4)
        return ort

        
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        pass
