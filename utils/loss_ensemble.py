import numpy as np


def mae(ens, hr):
    # ens: (ensemble, H, W), hr: (H, W)
    return np.abs(ens - hr).sum(axis=0) / ens.shape[0]


def mae_mean(ens, hr):
    return np.abs(ens.mean(axis=0) - hr)


def mae_median(ens, hr):
    return np.abs(np.median(ens, axis=0) - hr)


def bias(ens, hr):
    return (ens - hr).sum(axis=0) / ens.shape[0]


def bias_median(ens, hr):
    return np.median(ens, axis=0) - hr


def bias_relative(ens, hr, constant=1):
    return (np.mean(ens, axis=0) - hr) / (constant + hr)


def bias_relative_median(ens, hr, constant=1):
    return (np.median(ens, axis=0) - hr) / (constant + hr)


def rmse(ens, hr):
    return np.sqrt(((ens - hr) ** 2).sum(axis=0) / ens.shape[0])
