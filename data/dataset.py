import os
import random
from datetime import timedelta
import time
import numpy as np
import xarray as xr
import cv2
from torch.utils.data import Dataset
from utils.helpers import date_range


class ACCESS_AWAP_GAN(Dataset):
    def __init__(self, start_date, end_date, regin="AUS", lr_transform=None,
                 hr_transform=None, shuffle=True):
        print("=> ACCESS_S1 & AWAP loading")
        print("=> from " + start_date.strftime("%Y/%m/%d") + " to " + end_date.strftime("%Y/%m/%d") + "")
        self.file_ACCESS_dir = "./access/"
        self.file_AWAP_dir = "./awap/"

        # self.regin = regin
        self.start_date = start_date
        self.end_date = end_date

        self.lr_transform = lr_transform
        self.hr_transform = hr_transform

        self.leading_time_we_use = 7

        self.ensemble = ['e01', 'e02', 'e03', 'e04', 'e05', 'e06', 'e07', 'e08', 'e09', 'e10', 'e11']

        self.dates = date_range(start_date, end_date)

        print(self.file_ACCESS_dir)
        print(os.listdir(self.file_ACCESS_dir))
        self.filename_list = self.get_filename_with_time_order(self.file_ACCESS_dir)
        if not os.path.exists(self.file_ACCESS_dir):
            print(self.file_ACCESS_dir)
            print("no file or no permission")

        _, _, date_for_AWAP, time_leading = self.filename_list[0]
        if shuffle:
            random.shuffle(self.filename_list)

    def __len__(self):
        return len(self.filename_list)

    def get_filename_with_no_time_order(self, rootdir):
        '''get filename first and generate label '''
        _files = []
        list = os.listdir(rootdir)  # 列出文件夹下所有的目录与文件
        for i in range(0, len(list)):
            path = os.path.join(rootdir, list[i])
            if os.path.isdir(path):
                _files.extend(self.get_filename_with_no_time_order(path))
            if os.path.isfile(path):
                if path[-3:] == ".nc":
                    _files.append(path)
        return _files

    def get_filename_with_time_order(self, rootdir):
        '''get filename first and generate label ,one different w'''
        _files = []
        for en in self.ensemble:
            for date in self.dates:
                access_path = rootdir + en + "/da_pr_" + date.strftime("%Y%m%d") + "_" + en + ".nc"
                # print(access_path)
                if os.path.exists(access_path):
                    print("exist: "+access_path)
                    for i in range(self.leading_time_we_use):
                        if date == self.end_date and i == 1:
                            break
                        path = [en]
                        AWAP_date = date + timedelta(i)
                        path.append(date)
                        path.append(AWAP_date)
                        path.append(i)
                        _files.append(path)

        # 最后去掉第一行，然后shuffle
        return _files

    def mapping(self, X, min_val=0., max_val=255.):
        Xmin = np.min(X)
        Xmax = np.max(X)
        # 将数据映射到[-1,1]区间 即a=-1，b=1
        a = min_val
        b = max_val
        Y = a + (b - a) / (Xmax - Xmin) * (X - Xmin)
        return Y

    def __getitem__(self, idx):
        '''
        from filename idx get id
        return lr,hr
        '''
        t = time.time()

        # read_data filemame[idx]
        en, access_date, awap_date, time_leading = self.filename_list[idx]

        lr = read_access_data(self.file_ACCESS_dir, en, access_date, time_leading, "pr")

        hr = read_awap_data(self.file_AWAP_dir, awap_date)

        return lr, hr, awap_date.strftime("%Y%m%d"), time_leading


def read_awap_data(root_dir, date_time):
    filename = root_dir + date_time.strftime("%Y%m%d") + ".nc"
    dataset = xr.open_dataset(filename)
    dataset = dataset.fillna(0)

    # rescale to [0,1]
    var = dataset.isel(time=0)['precip'].values
    var = (np.log1p(var)) / 7
    var = var[np.newaxis, :, :].astype(np.float32)  # CxLATxLON
    dataset.close()
    return var


def read_access_data(root_dir, en, date_time, leading, var_name="pr"):
    filename = root_dir + en + "/da_pr_" + date_time.strftime("%Y%m%d") + "_" + en + ".nc"
    dataset = xr.open_dataset(filename)
    dataset = dataset.fillna(0)

    # rescale to [0,1]
    var = dataset.isel(time=leading)['pr'].values * 86400
    var = np.clip(var, 0, 1000)
    var = (np.log1p(var)) / 7

    var = cv2.resize(var, (110, 86), interpolation=cv2.INTER_CUBIC)
    var = var[np.newaxis, :, :].astype(np.float32)  # CxLATxLON
    dataset.close()
    return var
