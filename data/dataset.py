import os
import random
from datetime import timedelta, date
import numpy as np
import xarray as xr
import cv2
import torch
from torch.utils.data import Dataset

from config import LR_SIZE, ENSEMBLE_MEMBERS
from utils.helpers import date_range
import utils.data_processing as dpt


class ACCESS_AWAP_GAN(Dataset):
    def __init__(self, start_date, end_date, regin="AUS", lr_transform=None,
                 hr_transform=None, shuffle=True):
        print(f"=> ACCESS_S1 & AWAP loading")
        print(f"=> from {start_date.strftime('%Y/%m/%d')} to {end_date.strftime('%Y/%m/%d')}")
        self.file_ACCESS_dir = "../access/"
        self.file_AWAP_dir = "../awap/"

        self.start_date = start_date
        self.end_date = end_date
        self.lr_transform = lr_transform
        self.hr_transform = hr_transform
        self.leading_time_we_use = 7
        self.ensemble = list(ENSEMBLE_MEMBERS)

        self.dates = date_range(start_date, end_date)
        self.filename_list = self.get_filename_with_time_order(self.file_ACCESS_dir)

        if not os.path.exists(self.file_ACCESS_dir):
            print("no file or no permission in ", self.file_ACCESS_dir)

        if shuffle:
            random.shuffle(self.filename_list)

    def __len__(self):
        return len(self.filename_list)

    def get_filename_with_time_order(self, rootdir):
        _files = []
        for en in self.ensemble:
            for d in self.dates:
                access_path = os.path.join(rootdir, en, f"da_pr_{d.strftime('%Y%m%d')}_{en}.nc")
                if os.path.exists(access_path):
                    for i in range(self.leading_time_we_use):
                        if d == self.end_date and i == 1:
                            break
                        awap_date = d + timedelta(i)
                        _files.append([en, d, awap_date, i])
        return _files

    def __getitem__(self, idx):
        en, access_date, awap_date, time_leading = self.filename_list[idx]
        lr = read_access_data(self.file_ACCESS_dir, en, access_date, time_leading, "pr")
        hr = read_awap_data(self.file_AWAP_dir, awap_date)
        return lr, hr, awap_date.strftime("%Y%m%d"), time_leading


class ACCESS_AWAP_eval(Dataset):
    def __init__(self, start_date=date(1990, 1, 1), end_date=date(1990, 12, 31), regin="AUS",
                 lr_transform=None, hr_transform=None, shuffle=True, args=None):
        self.file_AWAP_dir = args.file_AWAP_dir
        self.file_ACCESS_dir = args.file_ACCESS_dir
        self.args = args

        self.lr_transform = lr_transform
        self.hr_transform = hr_transform
        self.start_date = start_date
        self.end_date = end_date
        self.regin = regin
        self.leading_time_we_use = args.leading_time_we_use
        self.ensemble = ENSEMBLE_MEMBERS[:args.ensemble]

        self.dates = date_range(start_date, end_date)
        self.filename_list = self.get_filename_with_time_order(self.file_ACCESS_dir)

        if not os.path.exists(self.file_ACCESS_dir):
            print(self.file_ACCESS_dir)
            print("no file or no permission")

        en, cali_date, date_for_AWAP, time_leading = self.filename_list[0]
        if shuffle:
            random.shuffle(self.filename_list)

        data_awap = dpt.read_awap_data_fc_get_lat_lon(self.file_AWAP_dir, date_for_AWAP)
        self.lat_awap = data_awap[1]
        self.lon_awap = data_awap[2]

    def __len__(self):
        return len(self.filename_list)

    def get_filename_with_time_order(self, rootdir):
        _files = []
        for d in self.dates:
            for i in range(self.leading_time_we_use, self.leading_time_we_use + 1):
                for en in self.ensemble:
                    access_path = os.path.join(rootdir, en, f"{d.strftime('%Y-%m-%d')}_{en}.nc")
                    if os.path.exists(access_path):
                        if d == self.end_date and i == 1:
                            break
                        awap_date = d + timedelta(i)
                        _files.append([en, d, awap_date, i])
        return _files

    def __getitem__(self, idx):
        en, access_date, awap_date, time_leading = self.filename_list[idx]
        lr = dpt.read_access_data_calibrataion(self.file_ACCESS_dir, en, access_date, time_leading, "pr")
        label = dpt.read_awap_data_fc(self.file_AWAP_dir, awap_date)
        return (
            np.array(lr),
            np.array(label),
            torch.tensor(int(en[1:])),
            torch.tensor(int(access_date.strftime("%Y%m%d"))),
            torch.tensor(time_leading),
        )


def read_awap_data(root_dir, date_time):
    filename = os.path.join(root_dir, date_time.strftime("%Y%m%d") + ".nc")
    with xr.open_dataset(filename) as dataset:
        dataset = dataset.fillna(0)
        var = dataset.isel(time=0)['precip'].values
    var = (np.log1p(var)) / 7
    return var[np.newaxis, :, :].astype(np.float32)  # CxLATxLON


def read_access_data(root_dir, en, date_time, leading, var_name="pr"):
    filename = os.path.join(root_dir, en, f"da_pr_{date_time.strftime('%Y%m%d')}_{en}.nc")
    with xr.open_dataset(filename) as dataset:
        dataset = dataset.fillna(0)
        var = dataset.isel(time=leading)['pr'].values * 86400
    var = np.clip(var, 0, 1000)
    var = (np.log1p(var)) / 7
    var = cv2.resize(var, LR_SIZE, interpolation=cv2.INTER_CUBIC)
    return var[np.newaxis, :, :].astype(np.float32)  # CxLATxLON
