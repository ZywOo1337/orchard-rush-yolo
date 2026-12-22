# Orchard Rush · 基于 YOLO 的自动切水果实验

Orchard Rush 是 Python / Pygame-CE 编写的本地单机游戏，包含五种水果、炸弹、三种速度与生成密度，以及三套背景。游戏画面和素材由项目代码绘制。Plix 网页版在本次核查中返回 HTTP 403，未找到可离线使用的游戏包，本实验使用这里的原创离线游戏。[Plix 游戏页面](https://plix.gg/zh-cn/games/fruit-ninja)

- [实验报告（Word）](deliverables/实验报告.docx)
- [自动切水果演示（MP4）](deliverables/demo.mp4)
- [YOLO 最佳权重](weights/best.pt) · [检测指标](runs/orchard/metrics.json) · [逐局评估数据](results/application.csv)

## Windows 双击运行

双击 `启动项目.bat`，输入菜单编号。

| 编号 | 操作 |
| --- | --- |
| 1 | 手动游戏。按空格开局，按住鼠标左键拖动切水果。结束后按 R 重开。 |
| 2 | YOLO 自动演示。默认使用 `weights/best.pt`，等待窗口打开后会自动切割。 |
| 3 | 标注复核。检查或修改每张截图中的目标框，按 Enter 确认。 |
| 4 | Windows 屏幕自动切水果。优先加载新版 Plix 权重。 |
| 5 | 在 LabelImg 中检查 Plix 录屏标注。 |

按 Esc 关闭游戏或标注窗口。启动器按顺序使用 `ORCHARD_PYTHON` 指定的 Python、项目内的 `.venv`、本机的 `D:\anaconda\envs\timegan\python.exe`，然后尝试系统 Python。

在 PowerShell 里可以检查依赖，也可以直接打开指定功能。

```powershell
.\启动项目.bat --check
.\启动项目.bat human
.\启动项目.bat auto
.\启动项目.bat labels
```

### 在另一台电脑安装

安装 64 位 Python 3.12 后，在项目目录执行以下命令。已有可用环境时，CLI 示例中的 `$python` 也可以直接指向那个环境的 `python.exe`。

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
```

有支持 CUDA 13.0 的 NVIDIA 驱动时，可在安装 `requirements.txt` **之前**用下面这条命令装 GPU 版 PyTorch。CPU 也能推理，实际帧率取决于处理器。[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v291)

```powershell
& $python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
```

### 直接运行

```powershell
$python = "D:\anaconda\envs\timegan\python.exe"
& $python game.py --difficulty normal --theme grove --seconds 60
& $python autoplay.py play --difficulty normal --theme grove --seconds 60
```

难度可改为 `easy`、`normal` 或 `hard`，场景可改为 `grove`、`dusk` 或 `lagoon`。自动演示在独立游戏进程抓取画面，将 YOLO 检测框转换为拖动轨迹，并把鼠标事件送入游戏的同一输入处理函数。它使用游戏内虚拟鼠标，桌面光标可以继续使用。游戏只在回合结束后返回统计计数。

要演示 Windows 系统光标控制，可在第一个终端启动 `game.py`，在第二个终端运行 `& $python native_autoplay.py`。模型预热后切换到游戏窗口，按 **F8** 启用自动切割，按 **Space** 开局。再次按 F8 可暂停，**F12** 退出控制。游戏窗口失焦或移动时会自动停用，重新聚焦后可按 F8 启用。

## 数据集和人工标注

`dataset/` 包含本地游戏的 **360 张实际渲染截图**，来自 30 局，每局采样 12 张。按整局划分训练、验证和测试集，分别为 **252 / 72 / 36** 张。类别是苹果、橙子、柠檬、猕猴桃、西瓜和炸弹。`manifest.csv` 记录截图所属局、种子、难度和场景，`collection.json` 记录数量与标注来源，`data.yaml` 用于 YOLO 训练。

随附的 `dataset/labels/` 是根据游戏渲染生成的**预标注**，当前训练和评估可以用它复现。课程要求人工标注，提交前须完成逐图检查与修正，或者由本人从空标注开始画框。复核工具保留退出前已确认的图像。在预标注复核模式中，可删除不合适的框并重新绘制。

- 左键拖动创建框，单击选中，右键删除，按 **1–6** 选择类别或修改选中框。
- **B** 显隐框，**U** 载入初始框，左右方向键翻页，**Enter** 确认当前图并继续。
- 全部 360 张确认后，工具生成训练需要的 `data.yaml` 和新的标签来源记录。默认输出 `dataset_reviewed/`。

```powershell
# 使用预标注逐图核对
& $python label.py
# 如果课程要求独立手绘，从空框开始，使用另一个输出目录
& $python label.py --blank --output dataset_manual
# 如需重新采集，使用新目录
& $python dataset.py --output dataset_recaptured
```

## 复现训练和应用评估

下面使用新的结果目录，保留随项目提供的训练文件。正式复核数据准备好后，将训练命令中的 `--data` 改成 `dataset_reviewed/data.yaml` 或 `dataset_manual/data.yaml`。

```powershell
& $python train.py --data dataset/data.yaml --model weights/yolo11n.pt --device 0 --epochs 35 --imgsz 512 --batch 12 --amp --output runs/reproduction --best-out weights/reproduction.pt
& $python autoplay.py benchmark --weights weights/reproduction.pt --seconds 24 --repeats 3 --output results/reproduction.csv
& $python autoplay.py demo --weights weights/reproduction.pt --seconds 72 --output deliverables/reproduction.mp4
```

CPU 训练可用 `--device cpu --batch 4`，并移除 `--amp`。预训练模型为 Ultralytics YOLO11n。[模型文档](https://docs.ultralytics.com/models/yolo11/)

- `runs/orchard/train/results.csv` 记录训练损失和逐轮验证指标。相同目录下的 `results.png` 可查看曲线。
- `runs/orchard/metrics.json` 记录独立验证集和测试集的 Precision、Recall、mAP@50、mAP@50:95 及各类别指标。
- `results/application.csv` 每行记录一个实际回合的水果总数、切中数、漏切数、炸弹数、误触数、得分和检测延迟中位数。在相同难度与种子下配对比较 `direct` 与 `avoid`。两种策略都通过 YOLO 找水果，`avoid` 额外用炸弹预测框筛选拖动路径。

水果切中率和漏切率以生成的水果数为分母，炸弹误触率以生成的炸弹数为分母。固定步长基准运行用于控制游戏帧间隔和比较策略，实时演示用于展示实际运行效果。

## 用 Plix 录屏训练 Windows 屏幕版

### 屏幕版更新

针对已经显示识别框却没有出刀的情况，菜单 **4** 现在同时检查单帧位移和短时间内的连续移动。运行后可在 `results/plix_screen_activity.log` 查看每 30 帧的等待原因与出刀耗时。详见[漏切排查与回放结果](runs/obs_20261213/reliability/README.md)。

12 月 13 日更新了屏幕推理与瞄准。退出旧版再选菜单 **4**，启动时看到“已启用 CUDA Graph 截图推理加速”即表示已启用。原权重和识别尺寸不变，不支持加速时自动使用普通推理。新增 [连续帧回放和提速对照](runs/obs_20261213/README.md)。

启动菜单 **4** 优先加载 [plix_self_trained.pt](weights/plix_self_trained.pt)，缺少时再找 [plix_v2.pt](weights/plix_v2.pt) 和旧版权重。按 **F8** 开始或暂停。启动时若出现“已启用桃子、橙子、芒果二次分类和切开碎片过滤”，说明 [局部复核模型](weights/fruit_check.onnx) 已加载。新版将 [复核水果](fruit_review.py)、[轨迹和瞄准](screen_policy.py)、[出刀复查](screen_autoplay.py) 与 [鼠标拖动](screen_region.py) 分开处理。详见 [本次录屏对照结果](runs/obs_20261212/precision/README.md)。

菜单 **5** 打开新版 LabelImg 项目。v2 数据补入第三段 OBS 录屏和 5 次石榴事件，数据共 547 张，训练、验证、测试分别为 395、84、68 张。第三段普通场景的回放测试使用 131–151 秒的留出片段。石榴以完整事件分组，同一事件只出现在一个集合。标注仍有 AI 辅助。

以下提速对照使用 416 像素推理，比较了缩短 Windows 鼠标拖动并按实测推理耗时调整前置距离的效果。两个都已确认且路径安全的水果可以一刀处理。炸弹短暂消失时仍保留预测避让区，石榴停在屏幕上后采用限频连切。

在同一段 21 秒留出录屏上，提速前后可接触的目标轨迹分别为 27／36 和 31／36。两版均可接触的 25 条轨迹，其模拟首刀中位时间从 150.4 ms 降到 96.0 ms。这项回放使用估计的截图至拖动时延及几何相交。完整对照见 [plix_speed_eval_pipeline.json](results/plix_speed_eval_pipeline.json)。

~~~powershell
& $python plix_speed_eval.py 'E:/OBS录制/2026-12-07 12-25-14.mp4' --updated-imgsz 416 --labels plix_dataset_v2 --output results/plix_speed_reproduction.json
~~~

新版结果见 [检测指标](runs/plix_v2/metrics.json)、[动作对照](results/plix_policy_eval_v2.json) 和 [石榴回放](deliverables/plix_v2_replay.mp4)。动作对照在录屏上模拟规划，两版都没有在游戏中执行鼠标动作。

~~~powershell
& $python build_plix_v2.py --labelimg-python 'D:\anaconda\envs\labelimg\python.exe'
& $python train.py --data plix_dataset_v2 --model weights/plix.pt --epochs 24 --imgsz 512 --batch 16 --device 0 --amp --output runs/plix_v2_reproduction --best-out weights/plix_v2_reproduction.pt
~~~

### 第一版数据与复现

第一版 Plix 数据位于 [plix_dataset](plix_dataset)，来自两段 OBS 录屏。252 张训练、72 张验证、36 张测试按 7∶2∶1 分配，第二段整局作为独立测试来源，第一段按带时间间隔的区段划分训练和验证。标注由画面候选框、AI 视觉核查和补框产生，通过 LabelImg 保存为 YOLO 格式，课程要求的人工复核仍待完成。

第一版报告和识别回放见 [deliverables](deliverables)，逐类指标和最佳权重见 [metrics.json](runs/plix/metrics.json) 与 [plix.pt](weights/plix.pt)。回放上的检测框和候选路径来自模型，果实切割和原始鼠标来自 OBS 素材。

训练和验证之间分别留出约 3 秒和 9.8 秒的时间间隔。应用置信度通过验证集选择，水果为 0.24，炸弹为 0.21。对应留出检测计数见 [plix_screen_thresholds.json](results/plix_screen_thresholds.json)。

人工复核完成后，可以在保存全部标注的前提下导入到新目录。

~~~powershell
& $python labelimg_bridge.py import --dataset plix_dataset --workspace labelimg_workspace_plix --output plix_dataset_human --annotation-source manual --confirm-reviewed
~~~

一段 MP4 可以录多局。建议保持游戏区域在视频里的位置和尺寸固定，覆盖约 10 局，其中包含完整水果、炸弹、多目标重叠和切割特效。保留每局的开始或结算画面，方便按实际局次划分。精确的裁剪坐标和每局起止时间从收到的录屏中确定。

下面以已裁准的区域和三段示例时间演示命令。录制约十局便于按整局做 7∶2∶1 划分。抽帧后还要人工筛除菜单、暂停和无效画面。

~~~powershell
& $python extract_screen_video.py "Plix录屏.mp4" --crop 150,175,1760,990 --round 6:47 --round 54:96 --round 102:150
& $python screen_dataset.py
& $python labelimg_bridge.py export
& 'D:\anaconda\envs\labelimg\Scripts\labelImg.exe' .\labelimg_workspace\images .\labelimg_workspace\classes.txt .\labelimg_workspace\annotations
~~~

在 LabelImg 中切换到 YOLO 格式，按水果品种框住完整水果，并框住炸弹。果汁和已经切开的果块留作背景。每张有目标的图有对应的 TXT。逐张确认没有目标的图可以保存空 TXT，或把图片文件名写到 labelimg_workspace/negative_images.txt，每行一张。

~~~powershell
& $python labelimg_bridge.py import --confirm-reviewed
& $python train.py --data screen_dataset_reviewed --epochs 35 --imgsz 640 --batch 8 --device 0 --amp --output runs/plix --best-out weights/plix.pt
& $python screen_autoplay.py --dry-run
& $python screen_autoplay.py
~~~

打开 Plix 水果忍者并开局，保持该页面在前台，按 **F8** 启用整屏识别。再按 **F8** 暂停。程序自动抓取游戏所在显示器的整屏画面，只在前台游戏窗口内拖动鼠标。切换窗口、标签页或改变窗口位置时会自动暂停。`screen_autoplay.py --check-crop results/plix_preview.png` 可通过 F8 保存一张整屏截图。

程序优先沿水果中心短划，同时检查移到起点的路线和按住鼠标后的划切路线。出刀前会再抓取一次画面检查炸弹。两条路线均通过检查才移动鼠标。

能从新截图确认炸弹在移动时，程序还会逐段检查鼠标与炸弹是否在同一时刻经过同一区域。发现交汇会复查反向划切，两个方向都不安全就等下一帧。

两颗炸弹和多颗水果同时上升时，已连续确认且始终与两颗炸弹留有间距的外侧水果可以进入避弹复查。贴弹或夹在中间的水果需要等到分开。出刀前被拦下的目标会暂时降序，给其他可切水果机会。

截图和 YOLO 识别都在后台持续运行。一次划切完成后，程序直接使用当时最新的识别结果继续找水果。暂停或切换窗口时会丢弃旧识别结果。

启动菜单 **6** 自动跑多轮避弹验证。在真实标注图和果弹遮挡模拟上比较局部复查图块和阈值组合，在验证集上选择候选配置，再用独立留出图验证。只有危险路线放行更少且安全路线通过率的下降在限定范围内，才写入新配置。菜单 **4** 重启时加载已通过验证的配置。详情见 [避弹优化报告](results/plix_bomb_guard_optimization.json)。这项测试评估出刀前的 CNN 复查，游戏得分和误切率需在实机统计。

菜单 **7** 会自动玩经典模式，在局间从已锁定的游戏棋盘中挖掘漏检样本并微调 YOLO，然后继续下一局。菜单 **8** 只观察，玩家自行操作。两种模式均在游戏前台按 **F8** 开始或暂停。未知类别样本写入 `runs/self_train/review/`，自动补框样本和训练记录写入 `runs/self_train/`。通过验证和测试的权重另存为 `weights/plix_self_trained.pt`，菜单 7 和 8 会继续从它学习。自动补框可作为人工复核的起点。

水果短暂漏检时，程序会在约 0.12 秒内用相邻截图匹配移动中的水果纹理。当前画面中通过检查的普通水果优先获得第一刀。香蕉和柠檬重新检测到且仍在移动时，可以继续补切。其他普通水果通常最多补切两次。若最近两次检测框大小稳定、置信度足够且水果持续飞行，程序可以重新判断偏小的旧框，最多再尝试两次。每刀都要通过避弹检查。

菜单 **4** 出现识别框却没有出刀时，按 **F8** 暂停。控制台汇总扣除爆炸停刀画面后至少可见 5 帧的普通水果轨迹，并列出未登记拖动、可见时间最长的 3 条轨迹和主要原因。打开 [运行日志](results/plix_screen_activity.log)，从末尾的“未登记编号”查找对应的“轨迹”行，可查看每 30 帧及暂停前的完整记录。石榴连切单独统计。同一颗水果在漏检或分类变化后可能得到新编号。

本轮修改后需要先退出旧版再启动。新窗口会显示“已启用底边测速修正和爆炸画面停刀”。上抛水果刚露出底边时，程序结合检测框上沿和中心的位移估算速度。若底边被截断且图像重复，会等待位置更新。屏幕有炸弹并出现大面积跨边缘白光时暂停划切。完整对照见 [出刀、碎片和避弹复测](runs/obs_20261213/audit/README.md)。

慢果可用最近 9 个刻度确认运动，瞄准仍用最近 5 个刻度。对画面中央颜色均匀的旋转水果，程序还会检查外缘的像素变化。水果和炸弹并排、斜向分开或预计在抬起鼠标之后才交汇时，程序会结合实测速度和间距尝试安全路线。石榴的路线被拦下后，下一帧会换角度重新检查。详见 [出刀专项回放记录](runs/obs_20261213/complete/README.md)。

| 日志示例 | 含义 |
| --- | --- |
| `#12 peach 可见8 规划0 拖动0 累计登记0 位移不足8` | 这条桃子轨迹还没出过刀。本次统计的 8 帧都未达到位移要求。 |
| `#12 peach 可见1 规划1 拖动0 累计登记0 炸弹拦截1` | 选出了刀路，出刀前复查发现炸弹，取消了鼠标拖动。 |
| `#12 peach 可见2 规划0 拖动0 累计登记1 补切冷却2` | 该轨迹先前已登记过一次拖动，本次统计中仍在等待补切间隔。 |

“拖动”只记录程序完成的鼠标动作。双果共用一条线时，两条记录都会标出“双果共用”。预计位置已经离开刀路的水果会标出“未登记”，仍可获得第一刀。游戏是否计分需要单独观察。

关闭运行窗口即可退出。定时实验可用 `screen_autoplay.py --seconds 120`，按启用后的累计运行时间停止。

需要从随附结果重新生成 Word 报告时，可先安装报告依赖。下面输出一个副本，保留交付的报告文件。

```powershell
& $python -m pip install python-docx
& $python report.py --output deliverables/reproduction_report.docx
```

为新的训练与评估结果生成报告时，用 `--run`、`--benchmark` 和 `--demo-frame` 指定对应的训练目录、逐局 CSV 和演示截图。采用人工标注数据时，同时用 `--dataset` 指向该数据集目录，例如 `dataset_manual`。
