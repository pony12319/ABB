import os
import cv2
import torch
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from models.cnn_regressor_se import CNNRegressor

#配置
video_path = "data/RobotStudio8-9_1.mp4"       # 输入视频路径
output_path = "outputs/new.csv"
batch_size = 32                       # 批量大小，越大越快，但别超显存
window_size = 5                       # 平滑窗口大小

#模型加载
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNNRegressor().to(device)
model.load_state_dict(torch.load("models/cnn_regressor_epoch50.pth", map_location=device))
model.eval()

#图像预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

#视频读取
cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

frames_list = []
frame_names = []
results = []

with torch.no_grad():
    for idx in tqdm(range(total_frames), desc="预测中", unit="frame"):
        ret, frame = cap.read()
        if not ret:
            break
        # BGR → RGB → PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        frames_list.append(transform(pil_img))
        frame_names.append(f"C_{idx:06d}.jpg")

        # 批量推理
        if len(frames_list) == batch_size or idx == total_frames - 1:
            batch_tensor = torch.stack(frames_list).to(device)
            preds = model(batch_tensor).cpu().numpy()
            results.extend(preds)
            frames_list.clear()

cap.release()

#平滑处理
results = np.array(results)
smoothed = []
for i in range(len(results)):
    start = max(0, i - window_size)
    end = min(len(results), i + window_size + 1)
    smoothed.append(results[start:end].mean(axis=0))

#保存结果
df = pd.DataFrame(smoothed, columns=[f"angle_{i}" for i in range(6)])
df.insert(0, "frame", frame_names)
os.makedirs(os.path.dirname(output_path), exist_ok=True)
df.to_csv(output_path, index=False)

print(f"平滑预测完成，结果已保存到：{output_path}")
