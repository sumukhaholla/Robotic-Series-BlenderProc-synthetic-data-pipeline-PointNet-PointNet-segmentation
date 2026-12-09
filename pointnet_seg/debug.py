import numpy as np

# DEBUG - 1
cm = np.load('weights/best_confusion.npy')
print(cm)
print(np.round(cm / cm.sum(1, keepdims=True), 3))    # row = true class, as fractions

# DEBUG - 2
# d = np.load('.../scenes/sceneXXXXX_f0.npy')
# print(np.unique(d[:, 3], return_counts=True))