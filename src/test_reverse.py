from src.models.backbone import LeVJEPABackbone
from src.data.video import load_clip
from src.utils.config import load_config
from time import time
import torch
import os
import random
import matplotlib.pyplot as plt
from pathlib import Path



cfg = load_config("configs/model.yaml")
backbone = LeVJEPABackbone.from_config(cfg).to("cuda")
clip = load_clip("parkour2.avi", cfg["num_frames"], cfg["image_size"], cfg["mean"], cfg["std"], cfg["target_fps"])
clip_reverse = torch.flip(clip, dims=(0,))
out = backbone(torch.stack([clip,clip_reverse], dim=0))                  # input (B, T, C, H, W)
print(out.cls.shape)                               # (2, 1024)
print(out.patches.shape)                           # (2, 16, 14, 14, 1024)



def reverse_compare(data_path,data_to_reverse_path,n_samples=20, batch_size=4):
    data_path = Path(data_path)
    data_to_reverse_path = Path(data_to_reverse_path)
    n_samples = min((len(os.listdir(data_path)), len(os.listdir(data_to_reverse_path)), n_samples))
    n = (n_samples // batch_size) * batch_size
    # data1 = random.sample(os.listdir(data_path), n)
    # data2 = random.sample(os.listdir(data_to_reverse_path), n)
    data1 = os.listdir(data_path)[:n]
    data2 = os.listdir(data_to_reverse_path)[:n]
    out1 = []
    out2 = []
    for i in range(n//batch_size):
        batch1 = data1[i*batch_size: (i+1)*batch_size]
        batch2 = data2[i*batch_size: (i+1)*batch_size]
        clips1 = torch.stack( [load_clip(data_path/clip, cfg["num_frames"], cfg["image_size"], cfg["mean"], cfg["std"], cfg["target_fps"]) for clip in batch1], dim=0)
        clips2 = torch.stack( [load_clip(data_to_reverse_path/clip, cfg["num_frames"], cfg["image_size"], cfg["mean"], cfg["std"], cfg["target_fps"]) for clip in batch2], dim=0)
        clips2 = torch.flip(clips2, dims=(1,))
        cls1 = backbone(clips1).cls #(batch_size,1024)
        cls2 = backbone(clips2).cls #(batch_size,1024)
        out1.append(cls1)
        out2.append(cls2)
    out1 = torch.cat(out1, dim=0)
    out2 = torch.cat(out2, dim=0)
    out_cat = torch.cat((out1,out2),dim=0) #(2*n_samples,D)
    out_cat = out_cat / torch.linalg.vector_norm(out_cat, dim=1, keepdim = True)
    sim = out_cat @ out_cat.T
    s = sim.float().cpu()
    plt.imshow(s, cmap="viridis", vmin=s.min(), vmax=s.max())
    plt.colorbar()
    plt.axhline(n - 0.5, color="red", linewidth=2)
    plt.axvline(n - 0.5, color="red", linewidth=2)
    plt.savefig("reverse_sim.png", dpi=150, bbox_inches="tight")
    plt.close()



reverse_compare(data_path="/Data/aurelien.castillon/UCF101/UCF-101/ApplyEyeMakeup", data_to_reverse_path="/Data/aurelien.castillon/UCF101/UCF-101/ApplyEyeMakeup",n_samples=8)
    













# UCF101/UCF-101/ApplyEyeMakeup
# v_ApplyEyeMakeup_g06_c06.avi  v_ApplyEyeMakeup_g13_c01.avi  v_ApplyEyeMakeup_g20_c01.avi
# v_ApplyEyeMakeup_g06_c07.avi  v_ApplyEyeMakeup_g13_c02.avi  v_ApplyEyeMakeup_g20_c02.avi

# UCF-101/ApplyLipstick
# v_ApplyLipstick_g05_c04.avi  v_ApplyLipstick_g11_c01.avi  v_ApplyLipstick_g16_c02.avi  v_ApplyLipstick_g21_c02.avi  v_ApplyLipstick_g25_c04.avi
# v_ApplyLipstick_g05_c05.avi  v_ApplyLipstick_g11_c02.avi  v_ApplyLipstick_g16_c03.avi  v_ApplyLipstick_g21_c03.avi



# UCF101/UCF-101/Bowling
# v_Bowling_g05_c03.avi  v_Bowling_g09_c01.avi  v_Bowling_g13_c02.avi  v_Bowling_g17_c06.avi  v_Bowling_g21_c06.avi  v_Bowling_g25_c05.avi
# v_Bowling_g05_c04.avi  v_Bowling_g09_c02.avi  v_Bowling_g13_c03.avi  v_Bowling_g17_c07.avi  v_Bowling_g22_c01.avi


# UCF101/UCF-101/Basketball
# v_Basketball_g05_c03.avi  v_Basketball_g11_c04.avi  v_Basketball_g16_c05.avi  v_Basketball_g21_c03.avi  v_Basketball_g25_c07.avi
# v_Basketball_g05_c04.avi  v_Basketball_g11_c05.avi  v_Basketball_g16_c06.avi  v_Basketball_g21_c04.avi