from src.models.backbone import LeVJEPABackbone
from src.data.video import load_clip
from src.utils.config import load_config
from time import time
import torch
import json
import matplotlib.pyplot as plt
from pathlib import Path



cfg = load_config("configs/model.yaml")
backbone = LeVJEPABackbone.from_config(cfg).to("cuda")
clip = load_clip("parkour2.avi", cfg["num_frames"], cfg["image_size"], cfg["mean"], cfg["std"], cfg["target_fps"])
clip_reverse = torch.flip(clip, dims=(0,))
out = backbone(torch.stack([clip,clip_reverse], dim=0))                  # input (B, T, C, H, W)
print(out.cls.shape)                               # (2, 1024)
print(out.patches.shape)                           # (2, 16, 14, 14, 1024)



def reverse_compare(files,files_to_reverse,n_samples=20, batch_size=4):
    n_samples = min((len(files), len(files_to_reverse), n_samples))
    n = (n_samples // batch_size) * batch_size
    data1 = files[:n]
    data2 = files_to_reverse[:n]
    out1 = []
    out2 = []
    out3 = []
    for i in range(n//batch_size):
        batch1 = data1[i*batch_size: (i+1)*batch_size]
        batch2 = data2[i*batch_size: (i+1)*batch_size]
        clips1 = torch.stack( [load_clip(clip, cfg["num_frames"], cfg["image_size"], cfg["mean"], cfg["std"], cfg["target_fps"]) for clip in batch1], dim=0)
        clips2 = torch.stack( [load_clip(clip, cfg["num_frames"], cfg["image_size"], cfg["mean"], cfg["std"], cfg["target_fps"]) for clip in batch2], dim=0)
        clips3 = torch.flip(clips2, dims=(1,))
        cls1 = backbone(clips1).cls #(batch_size,1024)
        cls2 = backbone(clips2).cls #(batch_size,1024)
        cls3 = backbone(clips3).cls
        out1.append(cls1)
        out2.append(cls2)
        out3.append(cls3)
    out1 = torch.cat(out1, dim=0)
    out2 = torch.cat(out2, dim=0)
    out3 = torch.cat(out3, dim=0)
    out_cat = torch.cat((out2,out3),dim=0) #(2*n_samples,D)
    out_cat = out_cat / torch.linalg.vector_norm(out_cat, dim=1, keepdim = True)
    out1 = out1 / torch.linalg.vector_norm(out1, dim=1, keepdim = True)
    sim = out1 @ out_cat.T
    s = sim.float().cpu()
    plt.imshow(s, cmap="viridis", vmin=s.min(), vmax=s.max())
    plt.colorbar()
    plt.axvline(n - 0.5, color="red", linewidth=2)
    plt.ylabel("Input data 1")
    plt.xlabel("Input data 2 | Input data 2 reversed")
    plt.savefig("reverse_sim.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Average similarity: {s[:,:n].mean()}")
    print(f"Average similarity reversed: {s[:,n:2*n].mean()}")


path = "/Data/aurelien.castillon/SSv2/20bn-something-something-v2/"

with open("/Data/aurelien.castillon/SSv2/labels/train_classes.json") as f:
    train_classes = json.loads(f.read())

label1 = "46"
label2 = "5"

files = [path+str(file)+".webm" for file in train_classes[label1]]
files_to_reverse = [path+str(file)+".webm" for file in train_classes[label2]]

reverse_compare(files=files, files_to_reverse=files_to_reverse, n_samples=32)
    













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