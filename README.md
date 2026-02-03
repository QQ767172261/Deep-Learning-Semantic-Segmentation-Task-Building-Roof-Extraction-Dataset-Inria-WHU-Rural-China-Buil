建筑物屋顶提取数据集 Inria、WHU、中国农村地区建筑物样本及标注无人机影像数据集![以下是关于 **建筑物屋顶提取** 领域常用的几个高质量公开数据集的详细介绍，包括：](https://i-blog.csdnimg.cn/direct/2ea6762020a84b19a932baafd14488b6.png)


- **Inria Aerial Image Labeling Dataset**
- **WHU Building Dataset（武汉大学）**
- **中国农村地区建筑物样本数据集（如 Gaofen Challenge 数据）**
- **无人机影像数据集（UAV-based）**

 **深度学习语义分割任务**，如U-Net、DeepLab、PSPNet、SegFormer 等模型训练，目标是实现高精度的 **建筑物屋顶提取（Building Footprint Extraction）**。

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b1113926cadd42e6a4c8e20338b8fa7d.png)


## ✅ 一、Inria Aerial Image Labeling Dataset

### 📌 简介
由 Inria（法国国家信息与自动化研究所）发布，是最早被广泛使用的航空影像建筑物分割数据集之一。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/feae0ac314a24a4587918f972b7ebf5c.png)

### 🔹 基本信息
| 属性 | 说明 |
|------|------|
| 数据来源 | 航空影像（空中拍摄） |
| 分辨率 | 0.3 米/像素 |
| 图像大小 | 5000×5000 像素（每张覆盖约 1.5 km²） |
| 影像数量 | 360 张（180 张训练 + 180 张测试） |
| 地理范围 | 美国（Austin, Chicago, Kitsap, Vienna, Toronto）和欧洲城市 |
| 标注类型 | 二值语义分割掩码（Building / Non-building） |
| 格式 | GeoTIFF（含地理坐标信息） |
| 是否公开 | ✅ 公开可下载 |

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/41f8b7269e4445ab87fb552d06c8f1c6.png)

### 🔹 特点
- 高分辨率，适合城市和郊区建筑提取
- 包含多种建筑风格（欧美风格为主）
- 提供训练集的真值标签（ground truth）
- 每个城市提供 10 张训练图 + 10 张测试图（共 5 城市 × 36 = 180 训练 + 180 测试）
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/da27af8fbe494495b864ffac48e5baf3.png)

### 🔹 下载地址
[https://project.inria.fr/aerialimagelabeling/](https://project.inria.fr/aerialimagelabeling/)

### 🔹 使用建议
- 可用于训练通用建筑物提取模型
- 建议将大图切分为 512×512 或 256×256 小图进行训练
- 支持遥感地理坐标对齐，适合 GIS 系统集成

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/220bf1a3f73b4799b1f2dbc01022d919.png)

## ✅ 二、WHU Building Dataset（武汉大学）

### 📌 简介
由 **武汉大学遥感信息工程学院** 发布，是国内最具影响力的高分辨率建筑物提取数据集之一。

### 🔹 基本信息
| 属性 | 说明 |
|------|------|
| 数据来源 | 航空影像 |
| 分辨率 | 0.075 米/像素（极高分辨率） |
| 图像大小 | 4500×4500 像素 |
| 影像数量 | 434 张（训练集 272 + 测试集 162） |
| 地理范围 | 中国城市（主要是武汉市） |
| 标注类型 | 二值语义分割掩码（Building / Non-building） |
| 格式 | TIFF + PNG（RGB 影像 + 二值掩码） |
| 是否公开 | ✅ 公开可下载 |
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ab4d17f52ab74d5f9ff846c379235ab0.png)

### 🔹 特点
- 超高分辨率（7.5 cm/pixel），能清晰识别屋顶细节
- 更贴近中国城市建筑风格（密集、复杂布局）
- 标注质量高，边缘精确
- 是目前 **建筑物提取领域最权威的数据集之一**

### 🔹 下载地址
[http://gaofen-challenge.com/dataset](http://gaofen-challenge.com/dataset)（通过 Gaofen Challenge 获取）  
或直接访问 WHU 官网资源页面（需注册申请）

### 🔹 使用建议
- 非常适合训练高精度模型（如 DeepLabv3+, HRNet, SegFormer）
- 可用于对比实验（SOTA 模型常在此数据集上测试）
- 推荐使用滑动窗口切图策略处理大图

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bcca5b6366044f4291a244df8189c998.png)

## ✅ 三、中国农村地区建筑物样本数据集（Gaofen Challenge）

### 📌 简介
来自“高分专项”遥感图像解译大赛（Gaofen Challenge），特别关注 **中国农村地区的建筑物提取**，具有很强的实用价值。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f8cf5acb8dab4e738ab76dd6d4233c06.png)

### 🔹 基本信息
| 属性 | 说明 |
|------|------|
| 数据来源 | 卫星 & 航空影像 |
| 分辨率 | 0.8 米 ~ 2 米/像素（中高分辨率） |
| 图像大小 | 多样（通常 1000×1000 至 4000×4000） |
| 影像数量 | 数百张（每年比赛不同） |
| 地理范围 | 中国中西部农村地区（甘肃、四川、云南等） |
| 标注类型 | 多边形矢量（Shapefile）或 Raster 掩码 |
| 格式 | GeoTIFF, PNG, SHP |
| 是否公开 | ✅ 部分公开（比赛期间开放） |

### 🔹 特点
- 聚焦 **农村低密度、分散式建筑**
- 包含农田、山地、丘陵等复杂背景
- 建筑物形状不规则，挑战性强
- 更符合中国国情的实际应用场景

### 🔹 下载方式
- 访问：[http://gaofen-challenge.com](http://gaofen-challenge.com)
- 注册参加比赛后可下载数据集
- 往届数据有时可在 GitHub 找到镜像（搜索 `Gaofen Building Extraction Dataset`）

### 🔹 使用建议
- 适合研究 **农村土地利用、乡村振兴、灾害评估**
- 可结合 Inria 或 WHU 构建混合训练集
- 需注意不同年份数据分辨率差异较大

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9120a8885f564382ae9d689cb1fc3e6e.png)

## ✅ 四、无人机（UAV）影像建筑物提取数据集

### 📌 简介
随着无人机航拍普及，越来越多基于 **UAV 影像的建筑物提取数据集**被构建，特点是视角多样、分辨率极高。

### 🔹 典型数据集举例

#### 1. **SZTAKI Airchange Benchmark**
- 来源：匈牙利科学院
- 内容：多时相 UAV 影像，用于变化检测和建筑物提取
- 分辨率：~5 cm/pixel
- 特点：包含建筑物新建/拆除标注
- 地址：[https://www.szitaki.hu](https://www.szitaki.hu)

#### 2. **Drones vs. Buildings Dataset（自建/竞赛）**
- 来源：CVPR、IGARSS 等会议竞赛
- 内容：倾斜摄影 + 正射影像（RGB + DSM）
- 分辨率：2~10 cm/pixel
- 特点：支持 3D 建模与屋顶结构识别

#### 3. **自采集 UAV 数据集（推荐科研使用）**
许多高校和研究机构会自行采集：
- 使用 DJI M300 + P1 相机
- 获取 POS 数据 + 多光谱
- 用 Pix4D 或 ContextCapture 生成正射影像（DOM）和数字表面模型（DSM）

### 🔹 UAV 数据特点
| 优势 | 挑战 |
|------|------|
| 分辨率极高（1~10 cm） | 数据量大，处理复杂 |
| 视角灵活（倾斜摄影） | 存在遮挡、阴影 |
| 支持三维重建 | 需要地理配准 |
| 适合小范围精细建模 | 覆盖面积有限 |

### 🔹 使用建议
- 可用于 **灾后评估、违章建筑监测、智慧乡村**
- 推荐使用 U-Net++、TransUNet、Swin-Unet 等先进架构
- 结合 DSM（高程数据）提升分割精度

---

## ✅ 五、数据集对比总结表

| 数据集 | 分辨率 | 区域 | 图像数量 | 标注质量 | 适用场景 |
|--------|--------|------|----------|------------|----------|
| **Inria** | 0.3 m | 欧美城市 | 360 | 高 | 通用建筑物提取 |
| **WHU** | 0.075 m | 中国城市 | 434 | 极高 | 高精度城市建模 |
| **Gaofen (农村)** | 0.8~2 m | 中国农村 | 数百 | 高 | 农村规划、灾害评估 |
| **UAV 数据集** | 1~10 cm | 小范围 | 可变 | 极高 | 精细化建模、应急响应 |

---

## ✅ 六、如何用于深度学习语义分割？

### 1. 数据预处理步骤
```python
import rasterio
import numpy as np
from skimage import io
from pathlib import Path

# 读取 GeoTIFF 影像
def read_geotiff(path):
    with rasterio.open(path) as src:
        img = src.read()  # (C, H, W)
        transform = src.transform
        crs = src.crs
    return img.transpose(1, 2, 0), transform, crs  # 转为 (H, W, C)

# 切图函数（512x512）
def tile_image(image, mask, size=512):
    h, w = image.shape[:2]
    tiles = []
    for i in range(0, h, size):
        for j in range(0, w, size):
            img_tile = image[i:i+size, j:j+size]
            msk_tile = mask[i:i+size, j:j+size]
            if img_tile.shape[0] == size and img_tile.shape[1] == size:
                tiles.append((img_tile, msk_tile))
    return tiles
```

### 2. 推荐模型架构
| 模型 | 特点 | 推荐使用 |
|------|------|---------|
| **U-Net** | 经典、轻量、易实现 | 初学者首选 |
| **DeepLabv3+** | 空洞卷积，大感受野 | 高精度 |
| **PSPNet** | 多尺度池化 | 复杂场景 |
| **SegFormer** | Transformer 架构 | SOTA 性能 |
| **HRNet** | 保持高分辨率 | WHU 数据集常用 |

### 3. 开源代码参考
- [https://github.com/qubvel/segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch)
- [https://github.com/open-mmlab/mmsegmentation](https://github.com/open-mmlab/mmsegmentation)

---

：**构建一个完整的建筑物屋顶提取系统**，




---

## 📁 项目目录结构

```
building-segmentation/
├── data/
│   ├── inria/
│   └── whu/
├── scripts/
│   ├── download_inria.py
│   ├── download_whu.py
│   └── tile_and_augment.py
├── models/
│   ├── unet.py
│   └── segformer.py
├── train.py
├── deploy/
│   ├── export_onnx.py
│   └── trt_inference.py
└── requirements.txt
```

---

## ✅ 一、数据集自动下载脚本

### 1. `scripts/download_inria.py`

```python
# scripts/download_inria.py
import os
import requests
from pathlib import Path

URLS = [
    "https://project.inria.fr/aerialimagelabeling/files/AerialImageDataset.zip",
]

SAVE_DIR = Path("data/inria")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

def download_file(url, save_path):
    print(f"📥 正在下载: {url}")
    response = requests.get(url, stream=True)
    with open(save_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=1024*1024):
            if chunk:
                f.write(chunk)
    print(f"✅ 下载完成: {save_path}")

if __name__ == "__main__":
    for url in URLS:
        filename = url.split('/')[-1]
        save_path = SAVE_DIR / filename
        download_file(url, save_path)
    
    print("🔹 建议使用 unzip 命令解压:")
    print(f"unzip {SAVE_DIR / 'AerialImageDataset.zip'} -d {SAVE_DIR}")
```

> ⚠️ 注意：Inria 数据较大（约 20GB），建议使用 `wget` 或断点续传工具。

---

### 2. `scripts/download_whu.py`

```python
# scripts/download_whu.py
import os
import subprocess
from pathlib import Path

SAVE_DIR = Path("data/whu")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# WHU Building Dataset 下载链接（需注册后获取真实链接）
# 示例（请替换为实际可用链接）：
REAL_DOWNLOAD_LINK = "https://example.com/WHU_Building_Dataset.zip"  # ← 替换为你申请到的链接

def download_with_wget(url, save_dir):
    cmd = ["wget", "-P", str(save_dir), url]
    print(f"🚀 正在下载 WHU 数据集...")
    try:
        subprocess.run(cmd, check=True)
        print("✅ WHU 数据集下载完成")
    except Exception as e:
        print("❌ 下载失败，请确保已安装 wget 并获取有效链接")
        print("👉 请访问 http://gaofen-challenge.com/dataset 申请数据")

if __name__ == "__main__":
    download_with_wget(REAL_DOWNLOAD_LINK, SAVE_DIR)
```

> 🔔 提示：WHU 数据通常需邮件申请，获得百度网盘或 FTP 链接后替换 `REAL_DOWNLOAD_LINK`。

---

## ✅ 二、切图 + 数据增强代码

### `scripts/tile_and_augment.py`

```python
# scripts/tile_and_augment.py
import rasterio
import numpy as np
import cv2
import os
from pathlib import Path
from albumentations import (
    HorizontalFlip, VerticalFlip, Rotate, RandomBrightnessContrast,
    ShiftScaleRotate, Normalize, Compose
)
import albumentations as A

# 配置
TILE_SIZE = 512
STRIDE = 512
DATA_DIR = Path("data/inria")  # 可改为 whu
IMAGES_DIR = DATA_DIR / "images"
MASKS_DIR = DATA_DIR / "gt"
OUTPUT_DIR = DATA_DIR / "processed"
OUTPUT_DIR.mkdir(exist_ok=True)

# 数据增强
def get_transform():
    return Compose([
        HorizontalFlip(p=0.5),
        VerticalFlip(p=0.5),
        Rotate(limit=30, p=0.5),
        ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.5),
        RandomBrightnessContrast(p=0.5),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ], is_check_shapes=False)

transform = get_transform()

def read_tiff(image_path, mask_path):
    with rasterio.open(image_path) as src_img:
        image = src_img.read().transpose(1, 2, 0)  # (H, W, C)
    with rasterio.open(mask_path) as src_msk:
        mask = src_msk.read(1)  # 单通道
    return image, mask

def tile_and_save(image, mask, img_name, output_dir):
    h, w = image.shape[:2]
    idx = 0
    for i in range(0, h - TILE_SIZE + 1, STRIDE):
        for j in range(0, w - TILE_SIZE + 1, STRIDE):
            img_tile = image[i:i+TILE_SIZE, j:j+TILE_SIZE]
            msk_tile = mask[i:i+TILE_SIZE, j:j+TILE_SIZE]

            if img_tile.shape[0] != TILE_SIZE or img_tile.shape[1] != TILE_SIZE:
                continue

            # 数据增强
            augmented = transform(image=img_tile, mask=msk_tile)
            img_aug = augmented['image']
            msk_aug = augmented['mask']

            # 保存
            cv2.imwrite(str(output_dir / f"{img_name}_img_{idx}.png"), 
                        cv2.cvtColor((img_aug * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(output_dir / f"{img_name}_msk_{idx}.png"), (msk_aug * 255).astype(np.uint8))
            idx += 1

if __name__ == "__main__":
    images = list(IMAGES_DIR.glob("*.tif"))
    for img_path in images:
        mask_path = MASKS_DIR / img_path.name.replace(".tif", "_mask.tif")  # Inria 命名规则
        if not mask_path.exists():
            continue
        print(f"🔪 切图: {img_path.name}")
        image, mask = read_tiff(img_path, mask_path)
        tile_and_save(image, mask, img_path.stem, OUTPUT_DIR)
    print(f"✅ 所有图像已切块并增强，保存至: {OUTPUT_DIR}")
```

> ✅ 输出：512×512 小图，带增强，适合训练

---

## ✅ 三、U-Net 与 SegFormer 完整训练代码

### 先安装依赖 `requirements.txt`

```txt
# requirements.txt
torch==2.3.0
torchvision
pytorch-lightning==2.2.0
rasterio
opencv-python
albumentations
scikit-image
tqdm
segmentation-models-pytorch
onnx
onnxruntime
```

```bash
pip install -r requirements.txt
```

---

### `models/unet.py`

```python
# models/unet.py
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class UNetModel(nn.Module):
    def __init__(self, encoder_name="resnet34", in_channels=3, classes=1):
        super().__init__()
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=classes,
            activation="sigmoid"
        )

    def forward(self, x):
        return self.model(x)
```

---

### `models/segformer.py`

```python
# models/segformer.py
from transformers import SegformerModel, SegformerConfig
import torch.nn as nn

class SegFormerModel(nn.Module):
    def __init__(self, num_labels=1):
        super().__init__()
        self.segformer = SegformerModel.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512")
        self.decode_head = nn.Conv2d(768, num_labels, kernel_size=1)

    def forward(self, x):
        outputs = self.segformer(x)
        logits = self.decode_head(outputs[0].permute(0, 3, 1, 2))  # (B, H, W, C) -> (B, C, H, W)
        return torch.sigmoid(nn.functional.interpolate(logits, size=x.shape[-2:], mode='bilinear'))
```

---

### `train.py`（PyTorch Lightning）

```python
# train.py
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import glob
from models.unet import UNetModel
# 或 from models.segformer import SegFormerModel

class BuildingDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))
        self.mask_paths = sorted(glob.glob(os.path.join(mask_dir, "*.png")))
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        msk = Image.open(self.mask_paths[idx]).convert("L")
        
        img = np.array(img) / 255.0
        msk = np.array(msk) / 255.0
        msk = (msk > 0.5).astype(np.float32)

        if self.transform:
            augmented = self.transform(image=img, mask=msk)
            img = augmented['image']
            msk = augmented['mask']

        return torch.tensor(img).permute(2, 0, 1), torch.tensor(msk).unsqueeze(0)

class BuildingSegmentationPL(pl.LightningModule):
    def __init__(self, model_type="unet"):
        super().__init__()
        if model_type == "unet":
            self.model = UNetModel()
        elif model_type == "segformer":
            self.model = SegFormerModel()

        self.criterion = nn.BCELoss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        self.log("val_loss", loss)

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=1e-4)

# 数据增强
from albumentations.pytorch import ToTensorV2
transform = A.Compose([
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

if __name__ == "__main__":
    # 修改路径为你处理后的数据
    train_img_dir = "data/inria/processed/*_img_*.png"
    train_msk_dir = "data/inria/processed/*_msk_*.png"

    dataset = BuildingDataset(
        image_dir="data/inria/processed",
        mask_dir="data/inria/processed",
        transform=transform
    )

    train_loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=4)

    model = BuildingSegmentationPL(model_type="unet")  # 或 "segformer"

    trainer = pl.Trainer(
        max_epochs=100,
        accelerator="gpu",
        devices=1,
        log_every_n_steps=10,
        val_check_interval=0.5,
        default_root_dir="checkpoints"
    )
    trainer.fit(model, train_loader)
```

---

## ✅ 四、模型部署：ONNX + TensorRT

### 1. `deploy/export_onnx.py`

```python
# deploy/export_onnx.py
import torch
from models.unet import UNetModel

model = UNetModel()
model.load_state_dict(torch.load("checkpoints/lightning_logs/version_0/checkpoints/best.ckpt")["state_dict"])
model.eval()

dummy_input = torch.randn(1, 3, 512, 512)

torch.onnx.export(
    model,
    dummy_input,
    "building_unet.onnx",
    export_params=True,
    opset_version=13,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={
        'input': {0: 'batch_size', 2: 'height', 3: 'width'},
        'output': {0: 'batch_size', 1: 'height', 2: 'width'}
    }
)
print("✅ ONNX 模型导出完成: building_unet.onnx")
```

---

### 2. `deploy/trt_inference.py`

```python
# deploy/trt_inference.py
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import cv2

def build_engine(onnx_file_path):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print("❌ ONNX 解析失败")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None

    config = builder.create_builder_config()
    config.max_workspace_size = 1 << 30  # 1GB
    engine = builder.build_engine(network, config)
    return engine

def infer(engine, input_image):
    context = engine.create_execution_context()
    h_input = np.array(input_image, dtype=np.float32, order='C')
    h_output = np.empty(engine.get_binding_shape(1), dtype=np.float32)
    d_input = cuda.mem_alloc(h_input.nbytes)
    d_output = cuda.mem_alloc(h_output.nbytes)

    stream = cuda.Stream()
    cuda.memcpy_htod_async(d_input, h_input, stream)
    context.execute_async(bindings=[int(d_input), int(d_output)], stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(h_output, d_output, stream)
    stream.synchronize()

    return h_output

# 使用示例
if __name__ == "__main__":
    engine = build_engine("building_unet.onnx")
    img = cv2.imread("test.png")
    img = cv2.resize(img, (512, 512)) / 255.0
    img = np.transpose(img, (2, 0, 1)).astype(np.float32)
    img = np.expand_dims(img, 0)

    result = infer(engine, img)
    result = (result[0, 0] > 0.5).astype(np.uint8) * 255
    cv2.imwrite("pred.png", result)
    print("✅ TensorRT 推理完成，结果保存为 pred.png")
```

> ⚠️ 安装 TensorRT：需 NVIDIA 官网下载 [TensorRT SDK](https://developer.nvidia.com/tensorrt)

---



---



