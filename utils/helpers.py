from datetime import timedelta
import torch
import numpy as np
import cv2
import os


### COMMON FUNCTIONS ###
def dumplicatearray(data, num_repeats):
    return np.dstack([data] * num_repeats)


def im2tensor(image, imtype=np.uint8, cent=1., factor=255. / 2.):
    return torch.Tensor((image / factor - cent)
                        [:, :, :, np.newaxis].transpose((3, 2, 0, 1)))


def _flip_axis(x, axis):
    x = np.asarray(x).swapaxes(axis, 0)
    x = x[::-1, ...]
    x = x.swapaxes(0, axis)
    return x


def date_range(start_date, end_date):
    """This function takes a start date and an end date as datetime date objects.
    It returns a list of dates for each date in order starting at the first date and ending with the last date"""
    return [start_date + timedelta(x) for x in range((end_date - start_date).days + 1)]


def SaveCheckpoint(model_G, model_D, opt_G, opt_D, i, exp_name, version, start_iter, best=False):
    """
    Saves the state_dict of models and optimizers to avoid class-dependency issues.
    """
    str_best = '_best' if best else ''
    # Calculate current step
    current_i = i + start_iter + 1

    # Define save directory
    save_dir = os.path.join(exp_name, 'checkpoint', f'v{version}')
    os.makedirs(save_dir, exist_ok=True)

    # Define file paths
    def get_path(name):
        return os.path.join(save_dir, f'{name}_i{current_i:06d}{str_best}.pth')

    # Save state_dicts instead of whole models
    torch.save(model_G.state_dict(), get_path('model_G'))
    torch.save(model_D.state_dict(), get_path('model_D'))
    torch.save(opt_G.state_dict(), get_path('opt_G'))
    torch.save(opt_D.state_dict(), get_path('opt_D'))

    write_log(f"Checkpoint saved at: {save_dir}")


def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = np.int(W * cut_rat)
    cut_h = np.int(H * cut_rat)

    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def write_log(log, version):
    print(log)
    if not os.path.exists("./save/"):
        os.mkdir("./save/")
    if not os.path.exists("./save/" + version + "/"):
        os.mkdir("./save/" + version + "/")
    my_log_file = open("./save/" + version + '/train.txt', 'a')
    my_log_file.write(log + '\n')
    my_log_file.close()
    return

def date_range(start_date, end_date):
    """This function takes a start date and an end date as datetime date objects.
    It returns a list of dates for each date in order starting at the first date and ending with the last date"""
    return [start_date + timedelta(x) for x in range((end_date - start_date).days + 1)]