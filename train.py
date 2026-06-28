import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable

import numpy as np
import time
from os import mkdir
from os.path import isdir

from torch.utils.data import random_split, DataLoader

from datetime import date
from torchvision import transforms

import config
from data.dataset import ACCESS_AWAP_GAN
from utils.loss import Huber, RMSE
from utils.helpers import rand_bbox,SaveCheckpoint, write_log
from models.discriminator import UnetD

import cv2


best_avg_rmses = 1

### Device setup ###
# Picks CUDA if available (Linux/NVIDIA), MPS if on Apple Silicon, else CPU.
if torch.cuda.is_available():
    device = torch.device("cuda:0")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print("===> Using device: {}".format(device))


### Generator ###
## ESRGAN for x8
from models import generator

model_G = generator.RRDBNetx4x2(1, 1, 64, 23, gc=32).to(device)

if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    write_log("!!!Let's use" + str(torch.cuda.device_count()) + "GPUs!", config.VERSION)
    model_G = nn.DataParallel(model_G, range(torch.cuda.device_count()))


model_D = UnetD().to(device)

## Optimizers
params_G = list(filter(lambda p: p.requires_grad, model_G.parameters()))
opt_G = optim.Adam(params_G, lr=config.LR_G)

params_D = list(filter(lambda p: p.requires_grad, model_D.parameters()))
opt_D = optim.Adam(params_D, lr=config.LR_D)

## Load saved params
if config.START_ITER > 0:
    lm = torch.load('{}/checkpoint/v{}/model_G_i{:06d}.pth'.format(config.EXP_NAME, str(config.VERSION), config.START_ITER), map_location=device)
    model_G.load_state_dict(lm.state_dict(), strict=True)

lr_transforms = transforms.Compose([
    transforms.ToTensor()
])

hr_transforms = transforms.Compose([
    transforms.ToTensor()
])
data_set = ACCESS_AWAP_GAN(config.START_TIME, config.END_TIME, lr_transform=lr_transforms, hr_transform=hr_transforms)
write_log("Total Dataset: " + str(len(data_set)), config.VERSION)

train_data, val_data = random_split(data_set, [int(len(data_set) * 0.8), len(data_set) - int(len(data_set) * 0.8)])

#######################################################################
train_dataloders = DataLoader(train_data, batch_size=config.NB_BATCH, shuffle=True, num_workers=config.NB_THREADS)
val_dataloders = DataLoader(val_data, batch_size=config.NB_BATCH, shuffle=True, num_workers=config.NB_THREADS)

## Prepare directories
if not isdir('{}'.format(config.EXP_NAME)):
    mkdir('{}'.format(config.EXP_NAME))
if not isdir('{}/checkpoint'.format(config.EXP_NAME)):
    mkdir('{}/checkpoint'.format(config.EXP_NAME))
if not isdir('{}/result'.format(config.EXP_NAME)):
    mkdir('{}/result'.format(config.EXP_NAME))
if not isdir('{}/checkpoint/v{}'.format(config.EXP_NAME, str(config.VERSION))):
    mkdir('{}/checkpoint/v{}'.format(config.EXP_NAME, str(config.VERSION)))
if not isdir('{}/result/v{}'.format(config.EXP_NAME, str(config.VERSION))):
    mkdir('{}/result/v{}'.format(config.EXP_NAME, str(config.VERSION)))

## Some preparations
print('===> Training start')
l_accum = [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]
l_accum_n = 0.
dT = 0.
rT = 0.
n_mix = 0
accum_samples = 0


### TRAINING
for itera in range(config.NB_Iteration):

    for batch, (lr, hr, _, _) in enumerate(train_dataloders):

        model_G.train()
        model_D.train()

        # crop size 576
        np.random.seed(batch)
        hh = np.random.randint(0, 688 - config.PATCH_SIZE + 1)
        hw = np.random.randint(0, 880 - config.PATCH_SIZE + 1)

        hr = hr[:, :, hh:(hh + config.PATCH_SIZE), hw:(hw + config.PATCH_SIZE)]
        lr = lr[:, :, int(hh / config.UPSCALE):int((hh + config.PATCH_SIZE) / config.UPSCALE),
             int(hw / config.UPSCALE):int((hw + config.PATCH_SIZE) / config.UPSCALE)]

        ## TRAIN D
        st = time.time()

        batch_L = Variable(lr).to(device)
        batch_H = Variable(hr).to(device)

        dT += time.time() - st

        st = time.time()
        opt_G.zero_grad()
        opt_D.zero_grad()

        # G
        batch_S = model_G(batch_L).detach()

        # D
        e_S, d_S, _, _ = model_D(batch_S)
        e_H, d_H, _, _ = model_D(batch_H)

        # D Loss, for encoder end and decoder end
        loss_D_Enc_S = torch.nn.ReLU()(1.0 + e_S).mean()
        loss_D_Enc_H = torch.nn.ReLU()(1.0 - e_H).mean()

        loss_D_Dec_S = torch.nn.ReLU()(1.0 + d_S).mean()
        loss_D_Dec_H = torch.nn.ReLU()(1.0 - d_H).mean()

        loss_D = loss_D_Enc_H + loss_D_Dec_H

        # CutMix for consistency loss
        batch_S_CutMix = batch_S.clone()

        # probability of doing cutmix
        p_mix = batch / 100000
        if p_mix > 0.5:
            p_mix = 0.5

        if torch.rand(1) <= p_mix:
            n_mix += 1
            r_mix = torch.rand(1)  # real/fake ratio

            bbx1, bby1, bbx2, bby2 = rand_bbox(batch_S_CutMix.size(), r_mix)
            batch_S_CutMix[:, :, bbx1:bbx2, bby1:bby2] = batch_H[:, :, bbx1:bbx2, bby1:bby2]
            # adjust lambda to exactly match pixel ratio
            r_mix = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (batch_S_CutMix.size()[-1] * batch_S_CutMix.size()[-2]))

            e_mix, d_mix, _, _ = model_D(batch_S_CutMix)

            loss_D_Enc_S = torch.nn.ReLU()(1.0 + e_mix).mean()
            loss_D_Dec_S = torch.nn.ReLU()(1.0 + d_mix).mean()

            d_S[:, :, bbx1:bbx2, bby1:bby2] = d_H[:, :, bbx1:bbx2, bby1:bby2]
            loss_D_Cons = F.mse_loss(d_mix, d_S)

            loss_D += loss_D_Cons
            l_accum[5] += torch.mean(loss_D_Cons).item()

        loss_D += loss_D_Enc_S + loss_D_Dec_S

        # Update
        loss_D.backward()
        torch.nn.utils.clip_grad_norm_(params_D, 0.1)
        opt_D.step()
        rT += time.time() - st

        # for monitoring
        l_accum[0] += loss_D.item()
        l_accum[1] += torch.mean(e_H).item()
        l_accum[2] += torch.mean(e_S).item()
        l_accum[3] += torch.mean(d_H).item()
        l_accum[4] += torch.mean(d_S).item()

        ## TRAIN G
        st = time.time()

        batch_H = Variable(hr).to(device)
        batch_L = Variable(lr).to(device)

        batch_L = torch.clamp(batch_L, 0, 1)

        dT += time.time() - st

        st = time.time()
        opt_G.zero_grad()
        opt_D.zero_grad()

        batch_S = model_G(batch_L)

        # Pixel loss
        loss_Pixel = Huber(batch_S, batch_H)
        loss_G = loss_Pixel

        # GAN losses
        e_S, d_S, e_Ss, d_Ss = model_D(batch_S)
        _, _, e_Hs, d_Hs = model_D(batch_H)

        loss_Advs = []
        loss_Advs += [torch.nn.ReLU()(1.0 - e_S).mean() * config.L_ADV]
        loss_Advs += [torch.nn.ReLU()(1.0 - d_S).mean() * config.L_ADV]
        loss_Adv = torch.mean(torch.stack(loss_Advs))

        loss_G += loss_Adv

        # For monitoring
        l_accum[9] += loss_Adv.item()

        # Update
        loss_G.backward()
        torch.nn.utils.clip_grad_norm_(params_G, 0.1)
        opt_G.step()
        rT += time.time() - st

        # For monitoring
        l_accum[6] += loss_Pixel.item()
        l_accum[10] += loss_G.item()
        accum_samples += config.NB_BATCH

    # Show information
    write_log(
        "{} {} | Iter:{:6d}, Sample:{:6d}, D:{:.2e}, DEnc(1/-1):{:.2f}/{:.2f}, DDec(1/-1):{:.2f}/{:.2f}, "
        "nMix:{:2d}, Dcons:{:.2e}, GPixel:{:.2e}, GLPIPS:{:.2e}, GFM:{:.2e}, GAdv:{:.2e}, G:{:.2e}, dT:{:.4f}, "
        "rT:{:.4f}".format(
            config.EXP_NAME, config.VERSION, batch, accum_samples, l_accum[0] / len_dataset, l_accum[1] / len_dataset,
                                                     l_accum[2] / len_dataset, l_accum[3] / len_dataset,
                                                     l_accum[4] / len_dataset, n_mix, l_accum[5] / (n_mix + 1e-12),
            (l_accum[6] - l_accum[7] - l_accum[8] - l_accum[9]) / len_dataset, l_accum[7] / len_dataset,
                                                     l_accum[8] / len_dataset, l_accum[9] / len_dataset,
            l_accum[10] / len_dataset, dT / len_dataset, rT / len_dataset), config.VERSION)
    l_accum = [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]
    l_accum_n = 0.
    n_mix = 0
    dT = 0.
    rT = 0.

    ## Save models per iteration
    SaveCheckpoint(itera)

    ## Validate per Iteration
    with torch.no_grad():
        model_G.eval()

        # Test for validation nc
        rmses = []
        lpips = []

        # Load test image
        for i_val, (lr_val, hr_val, _, _) in enumerate(val_dataloders):
            batch_H = np.asarray(hr_val).astype(np.float32)  # HxWxC
            batch_L = np.asarray(lr_val).astype(np.float32)


            # Data
            # batch_H = Variable(torch.from_numpy(val_H)).to(device)
            batch_L = Variable(torch.from_numpy(batch_L)).to(device)
            batch_L = torch.clamp(batch_L, 0., 1.)
            # batch_L = torch.clamp(torch.round(batch_L * 255) / 255.0, 0, 1)

            # Forward
            batch_Out = model_G(batch_L)

            # Output
            batch_Out = batch_Out.cpu().data.numpy()
            batch_Out = np.clip(batch_Out, 0., 1.)  # BXCxHxW 16*1*688*880
            batch_Out = np.squeeze(batch_Out)  # 16*688*880
            batch_Out = np.transpose(batch_Out, [1, 2, 0])

            batch_Out = cv2.resize(batch_Out, (886, 691), interpolation=cv2.INTER_CUBIC)
            batch_Out = np.transpose(batch_Out, [2, 0, 1])


            # RMSE
            img_gt = np.squeeze(batch_H)
            img_gt = np.expm1(img_gt * 7)
            img_target = np.expm1(batch_Out * 7)

            rmses.append(RMSE(img_gt, img_target, 0))

    write_log('AVG RMSE: Validation: {}'.format(np.mean(np.asarray(rmses))), config.VERSION)

    # Save best model
    if np.mean(np.asarray(rmses)) < best_avg_rmses:
        best_avg_rmses = np.mean(np.asarray(rmses))
        SaveCheckpoint( model_G, model_D, opt_G, opt_D,itera, config.config.EXP_NAME, config.VERSION, config.START_ITER,best=True)