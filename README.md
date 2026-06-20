# 基于 YOLOv8 的水下鱼类目标检测系统

本项目是一个面向水下图像的鱼类目标检测与分析系统。系统以 YOLOv8s 为检测模型，通过 Streamlit 提供可视化操作界面，并结合水下图像增强、多尺度推理、原图与增强图集成、高召回补检、重复框抑制和结果稳定化策略，提升复杂水下环境中小目标、密集鱼群、遮挡目标及低质量图像的检测效果。

项目包含完整的训练数据、训练与测试脚本、模型权重、实验结果和 Web 演示程序，可用于课程设计、目标检测实验、水下生物监测原型和 YOLOv8 工程实践。

![系统流程图](diagram-flowchart.png)

## 主要功能

- 检测水下图像中的鱼类目标，并输出类别、置信度和边界框。
- 支持 13 个鱼类科属类别。
- 自动进行白平衡、绿色偏色抑制、CLAHE、亮度拉伸、Gamma 校正和锐化。
- 联合原图与增强图进行多路推理。
- 使用多尺度推理和切片补检提高小目标与密集鱼群召回率。
- 按类别执行 NMS，并过滤过小、过大、边缘低置信度和疑似背景误检框。
- 对检测结果进行类别稳定化和跨类别重复框过滤。
- 展示原图、增强图、检测结果图和检测明细表。
- 根据检测置信度及图像亮度、对比度变化生成 Agent 分析报告。
- 自动保存上传原图和检测结果图。
- 提供模型支持类别的中文简介、示例图片和百科来源入口。

## 系统流程

```text
上传 JPG / JPEG / PNG 图像
          │
          ├── 原图质量分析
          │
          └── 水下图像增强
                    │
          原图 + 增强图联合推理
                    │
        YOLOv8 多尺度主检与补检
                    │
      面积过滤、NMS、去重与稳定化
                    │
     结果可视化、表格统计、Agent 分析
                    │
          保存原图和检测结果图
```

Web 界面当前默认采用“高召回鱼群”模式，使用原图与增强图联合检测，默认置信度阈值为 `0.25`，推理尺寸为 `1280`。

## 可检测类别

数据集和模型包含以下 13 类：

| ID | 英文类别 | 中文名称 |
|---:|---|---|
| 0 | Acanthuridae (Surgeonfishes) | 刺尾鱼科 |
| 1 | Balistidae (Triggerfishes) | 鳞鲀科 |
| 2 | Carangidae (Jacks) | 鲹科 |
| 3 | Ephippidae (Spadefishes) | 白鲳科 |
| 4 | Labridae (Wrasse) | 隆头鱼科 |
| 5 | Lutjanidae (Snappers) | 笛鲷科 |
| 6 | Pomacanthidae (Angelfishes) | 盖刺鱼科 |
| 7 | Pomacentridae (Damselfishes) | 雀鲷科 |
| 8 | Scaridae (Parrotfishes) | 鹦嘴鱼科 |
| 9 | Scombridae (Tunas) | 鲭科 |
| 10 | Serranidae (Groupers) | 鮨科 |
| 11 | Shark (Selachimorpha) | 鲨鱼 |
| 12 | Zanclidae (Moorish Idol) | 镰鱼科 |

## 技术栈

- Python
- Ultralytics YOLOv8
- PyTorch
- Streamlit
- OpenCV
- NumPy
- Pandas
- Pillow

仓库中的主要依赖版本包括：

| 依赖 | 版本 |
|---|---:|
| ultralytics | 8.4.26 |
| torch | 2.8.0 |
| torchvision | 0.23.0 |
| streamlit | 1.50.0 |
| opencv-python | 4.13.0.92 |
| numpy | 2.0.2 |
| pandas | 2.3.3 |
| pillow | 11.3.0 |

## 项目结构

```text
fish_agent_detection/
├─ app.py                    # Streamlit Web 系统入口
├─ train_yolo.py             # YOLOv8 训练脚本
├─ test_predict.py           # 测试集批量推理脚本
├─ requirements.txt          # 当前开发环境完整依赖
├─ weights/
│  └─ best.pt                # Web 系统默认加载的最佳模型
├─ src/
│  ├─ detector.py            # 检测、多尺度补检、切片、NMS 与结果过滤
│  ├─ enhance.py             # 水下图像增强与质量计算
│  └─ agent_report.py        # 检测结果分析报告生成
├─ dataset/
│  ├─ data.yaml              # YOLO 数据集配置和类别定义
│  ├─ train/                 # 训练集图像与标签
│  ├─ valid/                 # 验证集图像与标签
│  └─ test/                  # 测试集图像与标签
├─ runs/detect/              # 训练、验证与预测实验产物
├─ output/
│  ├─ uploaded/              # Web 系统保存的上传原图
│  └─ detected/              # Web 系统保存的检测结果图
├─ result/                   # 示例结果
├─ diagram-flowchart.png     # 项目流程图
```

`main.py` 是 IDE 自动生成的示例文件，不是项目运行入口。

## 快速开始

### 1. 创建虚拟环境

建议使用 Python 3.9 或兼容版本。

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. 安装依赖

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` 是当前开发环境的完整依赖快照，其中包含部分与核心检测功能无关的工具包。如果只需要运行本项目，可安装核心依赖：

```powershell
pip install ultralytics==8.4.26 streamlit==1.50.0 opencv-python==4.13.0.92 pandas==2.3.3 pillow==11.3.0
```

PyTorch 的 CPU 或 CUDA 版本应根据本机环境选择。若需要 GPU 加速，请参考 PyTorch 官方安装方式安装与 CUDA 匹配的版本。

### 3. 检查模型

确认以下文件存在：

```text
weights/best.pt
```

Web 程序在 `app.py` 中默认加载该权重。

### 4. 启动系统

```powershell
streamlit run app.py
```

启动后在浏览器打开终端显示的本地地址，通常为：

```text
http://localhost:8501
```

进入检测系统后上传 `jpg`、`jpeg` 或 `png` 图像，系统会自动完成增强、检测、结果分析和文件保存。

## 模型训练

当前仓库中的 `train_yolo.py` 使用 YOLOv8n、`416 × 416` 输入和 50 个 epoch，适合作为基础训练示例：

```powershell
python train_yolo.py
```

项目保存的最佳模型来自另一组 YOLOv8s 实验，其主要参数为：

| 参数 | 设置 |
|---|---|
| 基础模型 | `yolov8s.pt` |
| 输入尺寸 | 640 |
| Epoch | 80 |
| Batch size | 4 |
| 训练设备 | CPU |
| 数据配置 | `dataset/data.yaml` |
| 实验目录 | `runs/detect/fish_yolov8s_640_80/` |

如需复现实验，可以将 `train_yolo.py` 中的模型及训练参数修改为：

```python
model = YOLO("yolov8s.pt")

model.train(
    data="dataset/data.yaml",
    epochs=80,
    imgsz=640,
    batch=4,
    name="fish_yolov8s_640_80",
)
```

注意：`dataset/data.yaml` 当前使用 Windows 绝对路径：

```yaml
train: D:/fish_agent_detection/dataset/train/images
val: D:/fish_agent_detection/dataset/valid/images
test: D:/fish_agent_detection/dataset/test/images
```

如果项目目录发生变化，需同步修改这三个路径；也可以改为适合当前环境的相对路径。

## 测试集推理

批量检测测试集：

```powershell
python test_predict.py
```

该脚本加载 `weights/best.pt`，并将结果保存到 Ultralytics 自动创建的 `runs/detect/fish_test_predict/` 目录。

## 数据集

数据集采用 YOLOv8 标注格式，来源于 Roboflow Universe 的 Fish 数据集，许可证为 Public Domain。

- 数据集页面：<https://universe.roboflow.com/shiqi-fei/fish-aqzos-ypvhr>
- 任务类型：目标检测
- 类别数：13
- 标注格式：YOLOv8
- 目录中图像划分：训练集 476 张、验证集 136 张、测试集 67 张

数据来源及导出信息也记录在：

- `README.dataset.txt`
- `README.roboflow.txt`

## 实验结果

`runs/detect/fish_yolov8s_640_80/results.csv` 中记录的最佳 `mAP@0.5:0.95` 出现在第 76 轮：

| 指标 | 数值 |
|---|---:|
| Precision | 0.8615 |
| Recall | 0.6061 |
| mAP@0.5 | 0.6565 |
| mAP@0.5:0.95 | 0.4914 |

训练曲线、混淆矩阵、PR 曲线、F1 曲线和验证集预测图位于：

```text
runs/detect/fish_yolov8s_640_80/
```

上述指标来自当前仓库保存的验证记录，实际表现会受到图像清晰度、目标尺寸、遮挡程度、场景分布和推理参数影响。

## 检测实现说明

### 图像增强

`src/enhance.py` 按以下顺序处理水下图像：

1. 灰度世界白平衡。
2. 绿色偏色抑制。
3. LAB 色彩空间 CLAHE 局部对比度增强。
4. 亮度通道百分位拉伸。
5. Gamma 校正。
6. 反锐化掩模增强边缘。

系统同时计算增强前后的平均亮度和对比度，为结果分析提供依据。

### 高召回检测

`src/detector.py` 提供三类检测流程：

- `detect`：单图常规检测，可选切片模式。
- `detect_ensemble`：合并多张输入图的预测结果。
- `detect_recall_boost`：执行主检、多个输入尺寸补检和切片补检。

高召回流程会对候选框进行面积过滤、边缘框过滤、同类 NMS、跨类别重叠去重、低质量误检过滤及优势类别稳定化。

### 结果输出

每次通过 Web 界面检测后，系统会生成：

- 上传原图：`output/uploaded/`
- 带检测框的结果图：`output/detected/`
- 页面内检测统计和边界框明细
- 基于置信度、亮度及对比度变化的 Agent 分析报告

## 使用注意事项

- 默认高召回模式计算量较大，在 CPU 环境下处理高分辨率图片可能耗时较长。
- Web 页面中的鱼类介绍图片来自外部百科链接，离线环境下可能无法显示，但不影响本地检测。
- `weights/best.pt` 与数据集类别顺序必须一致。
- 如果检测结果偏少，可适当降低置信度阈值或启用多尺度、切片检测。
- 如果误检偏多，可提高置信度阈值、降低最大框面积比例或使用“精准少误检”参数。
- `output/` 和 `runs/` 中包含运行产物，长期使用时建议定期整理。


## 许可证说明

数据集标注文件声明其来源数据采用 Public Domain 许可。YOLOv8、PyTorch、Streamlit、OpenCV 等第三方组件分别遵循各自许可证。若将本项目用于发布、部署或商业用途，请自行核对模型、代码、图片来源及所有第三方依赖的许可要求。
