"""Central configuration for all three classifier approaches."""

LOGISTIC_REGRESSION_SETTINGS = {
    "l1_ratio": 0,
    "class_weight": "balanced",
    "random_state": 131,
    "solver": "saga",
}

RBF_SVM_SETTINGS = {
    "C": 3.0,
    "gamma": 0.001,
    "kernel": "rbf",
    "class_weight": "balanced",
    "cache_size": 6000,
}

KERAS_MLP_SETTINGS = {
    "hidden_units": (128, 32),
    "dropout": 0.30,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "batch_size": 64,
    "max_epochs": 100,
    "patience": 12,
    "seed": 42,
}
