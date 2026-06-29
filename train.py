import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import numpy as np
import time

from torch.utils.data import random_split, DataLoader
from torchvision import transforms

from config import (
    START_TIME, END_TIME, EXP_NAME, VERSION, DEVICE as device,
    UPSCALE, NB_BATCH, NB_ITERATION, PATCH_SIZE, NB_THREADS, START_ITER,
    L_ADV, LR_G, LR_D,
    HR_GRID_H, HR_GRID_W, HR_SIZE,
)
from data.dataset import ACCESS_AWAP_GAN
from utils.loss import Huber, RMSE
from utils.helpers import rand_bbox
from models.discriminator import UnetD

import cv2

_LOG_DIR = os.path.join(EXP_NAME, "log", f"v{VERSION}")


def write_log(log):
    print(log)
    os.makedirs(_LOG_DIR, exist_ok=True)
    with open(os.path.join(_LOG_DIR, "train.txt"), "a") as f:
        f.write(log + "\n")


def main():
    best_avg_rmses = 1

    from models import generator
    model_G = generator.RRDBNetx4x2(1, 1, 64, 23, gc=32).to(device)

    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        write_log(f"Using {torch.cuda.device_count()} GPUs")
        model_G = nn.DataParallel(model_G, range(torch.cuda.device_count()))

    model_D = UnetD().to(device)

    params_G = list(filter(lambda p: p.requires_grad, model_G.parameters()))
    opt_G = optim.Adam(params_G, lr=LR_G)

    params_D = list(filter(lambda p: p.requires_grad, model_D.parameters()))
    opt_D = optim.Adam(params_D, lr=LR_D)

    if START_ITER > 0:
        lm = torch.load(
            f"{EXP_NAME}/checkpoint/v{VERSION}/model_G_i{START_ITER:06d}.pth",
            map_location=device,
        )
        model_G.load_state_dict(lm.state_dict(), strict=True)

    lr_transforms = transforms.Compose([transforms.ToTensor()])
    hr_transforms = transforms.Compose([transforms.ToTensor()])

    data_set = ACCESS_AWAP_GAN(START_TIME, END_TIME, lr_transform=lr_transforms, hr_transform=hr_transforms)
    len_dataset = len(data_set)
    write_log(f"Total Dataset: {len_dataset}")

    train_data, val_data = random_split(
        data_set, [int(len_dataset * 0.8), len_dataset - int(len_dataset * 0.8)]
    )
    train_dataloaders = DataLoader(train_data, batch_size=NB_BATCH, shuffle=True, num_workers=NB_THREADS)
    val_dataloaders = DataLoader(val_data, batch_size=NB_BATCH, shuffle=True, num_workers=NB_THREADS)

    os.makedirs(f"{EXP_NAME}/checkpoint/v{VERSION}", exist_ok=True)
    os.makedirs(f"{EXP_NAME}/result/v{VERSION}", exist_ok=True)

    print("===> Training start")
    l_accum = [0.] * 12
    dT = 0.
    rT = 0.
    n_mix = 0
    accum_samples = 0

    def save_checkpoint(i, best=False):
        str_best = "_best" if best else ""
        idx = i + START_ITER + 1
        base = f"{EXP_NAME}/checkpoint/v{VERSION}"
        torch.save(model_G, f"{base}/model_G_i{idx:06d}{str_best}.pth")
        torch.save(model_D, f"{base}/model_D_i{idx:06d}{str_best}.pth")
        torch.save(opt_G, f"{base}/opt_G_i{idx:06d}{str_best}.pth")
        torch.save(opt_D, f"{base}/opt_D_i{idx:06d}{str_best}.pth")
        write_log("Checkpoint saved")

    for itera in range(NB_ITERATION):
        for batch, (lr, hr, _, _) in enumerate(train_dataloaders):
            model_G.train()
            model_D.train()

            hh = np.random.randint(0, HR_GRID_H - PATCH_SIZE + 1)
            hw = np.random.randint(0, HR_GRID_W - PATCH_SIZE + 1)

            hr = hr[:, :, hh:(hh + PATCH_SIZE), hw:(hw + PATCH_SIZE)]
            lr = lr[:, :, hh // UPSCALE:(hh + PATCH_SIZE) // UPSCALE,
                    hw // UPSCALE:(hw + PATCH_SIZE) // UPSCALE]

            ## TRAIN D
            st = time.time()
            batch_L = lr.to(device)
            batch_H = hr.to(device)
            dT += time.time() - st

            st = time.time()
            opt_G.zero_grad()
            opt_D.zero_grad()

            batch_S = model_G(batch_L).detach()

            e_S, d_S, _, _ = model_D(batch_S)
            e_H, d_H, _, _ = model_D(batch_H)

            loss_D_Enc_S = torch.nn.ReLU()(1.0 + e_S).mean()
            loss_D_Enc_H = torch.nn.ReLU()(1.0 - e_H).mean()
            loss_D_Dec_S = torch.nn.ReLU()(1.0 + d_S).mean()
            loss_D_Dec_H = torch.nn.ReLU()(1.0 - d_H).mean()

            loss_D = loss_D_Enc_H + loss_D_Dec_H

            # CutMix for consistency loss
            batch_S_CutMix = batch_S.clone()
            p_mix = min(batch / 100000, 0.5)

            if torch.rand(1) <= p_mix:
                n_mix += 1
                r_mix = torch.rand(1)

                bbx1, bby1, bbx2, bby2 = rand_bbox(batch_S_CutMix.size(), r_mix)
                batch_S_CutMix[:, :, bbx1:bbx2, bby1:bby2] = batch_H[:, :, bbx1:bbx2, bby1:bby2]
                r_mix = 1 - (
                    (bbx2 - bbx1) * (bby2 - bby1)
                    / (batch_S_CutMix.size()[-1] * batch_S_CutMix.size()[-2])
                )

                e_mix, d_mix, _, _ = model_D(batch_S_CutMix)
                loss_D_Enc_S = torch.nn.ReLU()(1.0 + e_mix).mean()
                loss_D_Dec_S = torch.nn.ReLU()(1.0 + d_mix).mean()

                d_S[:, :, bbx1:bbx2, bby1:bby2] = d_H[:, :, bbx1:bbx2, bby1:bby2]
                loss_D_Cons = F.mse_loss(d_mix, d_S)
                loss_D += loss_D_Cons
                l_accum[5] += torch.mean(loss_D_Cons).item()

            loss_D += loss_D_Enc_S + loss_D_Dec_S

            loss_D.backward()
            torch.nn.utils.clip_grad_norm_(params_D, 0.1)
            opt_D.step()
            rT += time.time() - st

            l_accum[0] += loss_D.item()
            l_accum[1] += torch.mean(e_H).item()
            l_accum[2] += torch.mean(e_S).item()
            l_accum[3] += torch.mean(d_H).item()
            l_accum[4] += torch.mean(d_S).item()

            ## TRAIN G
            st = time.time()
            batch_H = hr.to(device)
            batch_L = torch.clamp(lr.to(device), 0, 1)
            dT += time.time() - st

            st = time.time()
            opt_G.zero_grad()
            opt_D.zero_grad()

            batch_S = model_G(batch_L)

            loss_Pixel = Huber(batch_S, batch_H)
            loss_G = loss_Pixel

            e_S, d_S, e_Ss, d_Ss = model_D(batch_S)
            _, _, e_Hs, d_Hs = model_D(batch_H)

            loss_Adv = torch.mean(torch.stack([
                torch.nn.ReLU()(1.0 - e_S).mean() * L_ADV,
                torch.nn.ReLU()(1.0 - d_S).mean() * L_ADV,
            ]))
            loss_G += loss_Adv

            l_accum[9] += loss_Adv.item()

            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(params_G, 0.1)
            opt_G.step()
            rT += time.time() - st

            l_accum[6] += loss_Pixel.item()
            l_accum[10] += loss_G.item()
            accum_samples += NB_BATCH

        n = len_dataset
        write_log(
            f"{EXP_NAME} {VERSION} | Iter:{batch:6d}, Sample:{accum_samples:6d}, "
            f"D:{l_accum[0]/n:.2e}, "
            f"DEnc(1/-1):{l_accum[1]/n:.2f}/{l_accum[2]/n:.2f}, "
            f"DDec(1/-1):{l_accum[3]/n:.2f}/{l_accum[4]/n:.2f}, "
            f"nMix:{n_mix:2d}, Dcons:{l_accum[5]/(n_mix + 1e-12):.2e}, "
            f"GPixel:{l_accum[6]/n:.2e}, GAdv:{l_accum[9]/n:.2e}, G:{l_accum[10]/n:.2e}, "
            f"dT:{dT/n:.4f}, rT:{rT/n:.4f}"
        )
        l_accum = [0.] * 12
        n_mix = 0
        dT = 0.
        rT = 0.

        save_checkpoint(itera)

        with torch.no_grad():
            model_G.eval()
            rmses = []

            for i_val, (lr_val, hr_val, _, _) in enumerate(val_dataloaders):
                batch_H = np.asarray(hr_val).astype(np.float32)
                batch_L = torch.clamp(
                    torch.from_numpy(np.asarray(lr_val).astype(np.float32)).to(device), 0., 1.
                )

                batch_Out = model_G(batch_L).cpu().data.numpy()
                batch_Out = np.clip(batch_Out, 0., 1.)
                batch_Out = cv2.resize(
                    np.transpose(np.squeeze(batch_Out), [1, 2, 0]),
                    HR_SIZE, interpolation=cv2.INTER_CUBIC,
                )
                batch_Out = np.transpose(batch_Out, [2, 0, 1])

                img_gt = np.expm1(np.squeeze(batch_H) * 7)
                img_target = np.expm1(batch_Out * 7)
                rmses.append(RMSE(img_gt, img_target, 0))

        avg_rmse = float(np.mean(rmses))
        write_log(f"AVG RMSE: Validation: {avg_rmse}")

        if avg_rmse < best_avg_rmses:
            best_avg_rmses = avg_rmse
            save_checkpoint(itera, best=True)


if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()
