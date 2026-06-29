import torch
from datetime import date

# Data range
START_TIME = date(2002, 1, 1)
END_TIME = date(2002, 12, 31)

# Experiment
EXP_NAME = "DESRGAN"
VERSION = "3"

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Architecture
UPSCALE = 8         # upscaling factor

# Training
NB_BATCH = 2        # mini-batch size
NB_ITERATION = 10
PATCH_SIZE = 128    # training patch size
NB_THREADS = 0
START_ITER = 0      # set 0 to train from scratch

# Learning rates
LR_G = 1e-5
LR_D = 1e-5

# Loss weights
L_ADV = 1e-3        # adversarial loss scale
L_FM = 1            # feature matching loss scale
L_LPIPS = 1e-3      # LPIPS loss scale

# Domain (Australia bounding box)
LON_MIN, LON_MAX = 111.975, 156.275
LAT_MIN, LAT_MAX = -44.525, -9.975

# Grid sizes (cv2 convention: width × height)
LR_SIZE = (110, 86)      # model input after downsampling
HR_SIZE = (886, 691)     # model output

# Training data grid dimensions (for patch sampling bounds)
HR_GRID_H = 688
HR_GRID_W = 880

# Ensemble members
ENSEMBLE_MEMBERS = [f'e{i:02d}' for i in range(1, 12)]
