import torch
from datetime import date

# Training Settings
START_TIME = date(2002, 1, 1)
END_TIME = date(2002, 12, 31)
EXP_NAME = "DESRGAN"
VERSION = "3"
UPSCALE = 8         # upscaling factor

# Hyperparameters
NB_BATCH = 3        # mini-batch
NB_Iteration = 10
PATCH_SIZE = 576    # Training patch size
NB_THREADS = 4
START_ITER = 0      # Set 0 for from scratch, else will load saved params and trains further

# Learning Rates & Loss Weights
L_ADV = 1e-3        # Scaling params for the Adv loss
L_FM = 1            # Scaling params for the feature matching loss
L_LPIPS = 1e-3      # Scaling params for the LPIPS loss
LR_G = 1e-5         # Learning rate for the generator
LR_D = 1e-5         # Learning rate for the discriminator

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")