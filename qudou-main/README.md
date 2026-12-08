# 人脸祛痘：配对残差 U-Net 基线

当前实现保留轻量残差 U-Net：`prediction = input + UNet(input)`，默认使用带正常区域梯度保持的 `--loss region-detail`，同时保留 `--loss region` 和 `--loss l1` 作为对照。未加入痘痘检测器或 GAN。仓库未包含训练图像或预训练权重。

## 服务器运行环境

以下命令均在 `codes/` 目录执行（先执行 `cd codes`），示例中的 `data/` 和 `runs/` 路径也相对此目录。

本地不准备运行环境。SSH 登录 NVIDIA GPU 服务器后，使用 Python 3.10+，先根据服务器驱动选择并安装 PyTorch 官方 CUDA 构建，再安装本项目依赖：

```sh
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"
```

PyTorch CUDA 构建选择见 https://pytorch.org/get-started/locally/ 。requirements.txt 不固定 CUDA 下载源，以便匹配服务器。训练和验证默认使用 CUDA，CUDA 不可用时直接报错。

## 数据与划分

```text
data/
  ffhq/00000/00000.png
  ffhq/00000/00001.png
  ffhqr/00000/00000.png
  ffhqr/00000/00001.png
  splits/train.txt
  splits/val.txt
  splits/test.txt
```

输入和目标根目录下递归查找 PNG/JPG/JPEG，按文件名去掉扩展名后的编号配对。每个编号必须唯一，图像尺寸必须一致。不要把缩略图混入数据目录。
每个划分文件一行一个编号，例如 `00001`，保留前导零，不写路径或扩展名。使用课程统一文件列表，当前不自动生成真实数据划分。
程序拒绝训练/验证编号重叠、缺失配对、重复编号和尺寸不一致；相同尺寸不保证实际对齐，仍需人工抽查。

## 训练

```sh
python train.py \
  --input-root data/ffhq --target-root data/ffhqr \
  --train-list data/splits/train.txt --val-list data/splits/val.txt \
  --output runs/baseline --epochs 50 --batch-size 8 \
  --crop-size 256 --width 32 --lr 0.0001 --device cuda --workers 4
```

训练同步随机裁剪与水平翻转，像素范围 [0,1]，Adam 优化，输出在计算训练损失前不裁剪。网络内部补齐至 8 的倍数并恢复原尺寸。验证使用完整图像、batch size 1，无随机增强，输出裁剪至 [0,1]。
默认使用 CUDA。显存不足时先降低 batch size 或 width；完整图验证仍需足够显存。没有实现切块推理。

输出包含：
- `last.pt`：最新模型、优化器、随机状态和划分。
- `best.pt`、`best_psnr.pt`：按完整验证集平均 PSNR 选择的最佳模型，前者保留旧路径兼容。
- `best_repair.pt`：正常区域平均改动不超过设定上限、且修复区误差优于原图的候选中，修复区误差最低的模型。没有符合条件的轮次时不会生成此文件。
- `config.json`、`splits.json`、`history.jsonl`：配置、编号与每轮指标。
- `validation/epoch_XXXX/`：逐图指标与前 8 张对比图，顺序是原图、预测、参考。

断点续训示例（其他结构、采样、优化器参数保持原设置，epochs 是总轮数）：

```sh
python train.py \
  --input-root data/ffhq --target-root data/ffhqr \
  --train-list data/splits/train.txt --val-list data/splits/val.txt \
  --output runs/baseline --epochs 100 --batch-size 8 \
  --crop-size 256 --width 32 --lr 0.0001 --device cuda --workers 4 \
  --resume runs/baseline/last.pt
```

恢复 epoch 边界的随机状态，不承诺跨设备、软件版本或非确定 GPU 算子逐位一致。仅加载本项目可信检查点。

## 独立验证 / 最终测试

```sh
python validate.py \
  --input-root data/ffhq --target-root data/ffhqr \
  --list data/splits/test.txt --checkpoint runs/baseline/best.pt \
  --output runs/test --device cuda
```

验证集用于选模型，测试集应仅用于最终报告。程序拒绝评估列表与检查点训练编号重叠。
PSNR 按每张 RGB 图像的 MSE 计算后取图像平均（数值上限 120 dB）。SSIM 使用 11×11、sigma=1.5 高斯窗口，valid 边界，RGB 通道平均；图像至少 11×11。输入基准指标也会记录，方便检查模型是否优于原图。
`mean_change` 是全图平均绝对修改量，不是正常区域指标，也不能单独衡量去痘质量。最终还需局部瑕疵、正常皮肤和失败样例检查。

## 无数据流程测试

```sh
python -m unittest discover -s tests -v
```

测试只在临时目录创建合成图像，检查配对、梯度、训练、续训与独立验证，不下载人脸数据。通过不代表真实祛痘效果已得到验证。

官方资源与数据下载说明见 `../resources/README.md`。


## 区域与细节保持损失

网络结构和推理流程不变，默认新实验使用 `--loss region-detail`。本次先强化正常区域的像素与梯度保持，不同时加入多尺度局部项，以便区分每项改动的作用。

以输入 x、参考 y、预测 p 定义：

```
D = mean_RGB(abs(x - y))
M = clamp((D - mask_low) / (mask_high - mask_low), 0, 1)
L_global   = mean(abs(p - y))
L_repair   = sum(M * abs(p - y)) / (3 * sum(M))
L_preserve = sum((1-M) * abs(p - x)) / (3 * sum(1-M))
T = 1 - max_pool_3x3(float(M > 0))
L_gradient = sum(T * abs(Sobel(p) - Sobel(x))) / (6 * sum(T))
L = L_global + 2 * L_repair + L_preserve + 0.2 * L_gradient
```

Sobel 对 RGB 每个通道分别计算水平和垂直梯度，共 6 个通道，核除以 8，图像边界用 replicate padding。T 仅保留整个 3×3 邻域都没有修复权重的位置，即排除修复区及其一像素邻域。这样梯度约束不会要求保留痘痘边缘，也不会跨修复边界干扰修复。梯度项保持正常区域纹理，不鼓励无约束锐化；它不能替代约束亮度/颜色改动的像素保持项。

区域项先逐图归一化，再对 batch 平均。空区域项为 0，分母以 1e-6 截断。M、T 不参与梯度计算，推理时不需要参考图或权重图。原版区域损失仍使用软权重 1-M 进行像素保持，梯度保持采用更保守的 T。

默认新实验参数：

```sh
--loss region-detail --global-weight 1 --repair-weight 2 \
--preserve-weight 1 --gradient-weight 0.2 \
--mask-low 0.01568627450980392 --mask-high 0.06274509803921569 \
--repair-preserve-limit 0.002
```

阈值为 4/255 和 16/255，按 RGB 平均差计算。保持项从旧版 0.5 提高至 1，梯度项 0.2 是实验初值，不保证效果改善。差异图只是修图区域的近似，可能包括磨皮、调色、光照或配准误差，不能当作痘痘分割标注。若 texture_fraction 接近 0，说明几乎没有可信的正常纹理区域，应先检查配对与权重图，不能靠增大梯度权重解决。

建议在相同训练/验证划分、相同随机种子、不同输出目录下依次比较：

| 实验 | 附加参数 |
|---|---|
| 原版全图 L1 | `--loss l1` |
| 旧区域损失 | `--loss region --preserve-weight 0.5` |
| 仅加强像素保持 | `--loss region --preserve-weight 1` |
| 像素保持 + 梯度保持 | `--loss region-detail --preserve-weight 1 --gradient-weight 0.2` |

不自动启动真实训练。请为新目标使用新输出目录，从头训练，避免直接续接旧实验改变目标。

## 验证指标与两个 best

train_loss 是加权总损失，train_l1 始终是真正的全图 L1。train_components 记录 global_l1、repair_l1、preserve_l1、edit_fraction；启用梯度项时还记录未加权 preserve_gradient 与 texture_fraction。不同目标的总损失不能直接排名。

训练验证和 validate.py 均额外记录：

- repair_l1_proxy：预测与参考在 M 区域的归一化 L1。
- input_repair_l1_proxy：原图与参考在同一区域的 L1 基准。
- preserve_change_proxy：预测相对原图在 1-M 区域的平均改动。
- preserve_gradient_proxy：在可信正常区域 T 的平均 Sobel 梯度改动。
- edit_fraction、texture_fraction：M 的平均软权重与 T 的覆盖比例。

这些指标先逐图计算再取平均，输出与旧评估一致先裁剪至 [0,1]。全图 mean_change 不等于正常区域改动。独立验证从检查点读取区域阈值，旧检查点采用原默认值，不会使用新的训练默认值替换旧目标。

best.pt 和 best_psnr.pt 保留 PSNR 最优结果。best_repair.pt 则必须满足：验证集存在非空修复区域，repair_l1_proxy 严格低于 input_repair_l1_proxy，并且 preserve_change_proxy 不超过 --repair-preserve-limit；在合格候选中最小化 repair_l1_proxy。默认上限 0.002 约为 0.51/255，是用于开始实验的全验证集平均改动预算，不是经过验证的视觉质量标准，也不保证每个像素或每张图都安全。应只结合训练/验证图调整上限，不用测试集选模型。日志 selection 记录候选资格、是否更新与当前最优修复误差；无合格候选时 best_repair_l1 为 null，不用 PSNR 检查点冒充修复最优。

## 续训兼容性

续训必须保持原 loss、权重、阈值与选择预算，否则报错。缺少 loss 的历史检查点视作 L1，使用 --loss l1；旧区域损失使用 --loss region，其默认保持权重仍为 0.5、梯度权重为 0。新默认 region-detail 不会静默续接旧目标。

旧检查点没有 best_repair_l1 时，从恢复后的轮次开始记录修复候选，不追溯评估历史轮次。best_psnr.pt 在下一次 PSNR 改善时生成，旧 best.pt 仍保留。last.pt 保存两种选择历史和随机状态，支持按相同目标继续训练。

## 达标停止与接续训练

默认 --epochs 0，无固定轮数上限。每轮完整验证集评估，修复区代理L1相对原图下降至少20%，且正常区域平均改动不超过0.002时停止。两个条件必须同时满足。通过 --target-repair-reduction 0.20 和 --repair-preserve-limit 0.002 配置。未达标持续训练，没有最少100轮或耐心早停。目标可能无法达到，运行期间应观察验证图与资源使用。

每轮保存last.pt，--save-every 10 每10轮保存epoch_XXXX.pt。best.pt、best_psnr.pt、best_repair.pt仍按各自标准更新。日志及检查点target_status记录下降比例及达标状态。可选 --epochs 设置累计轮数上限，默认不设上限。

--resume /path/to/last.pt 恢复模型、优化器、随机状态与最佳指标，从下一轮继续。训练完成后同样可以恢复，并可提高 --target-repair-reduction 继续训练。模型、损失参数和数据划分须匹配检查点。旧检查点无需额外转换。建议新的 --output 保存后续阶段，保留此前记录。最新检查点按epoch边界恢复。

## change_weight 实验

使用 --init-checkpoint 加载既有模型权重，新建Adam和新的训练阶段计数。与 --resume 互斥，检查架构、宽度和数据划分。来源路径、轮次、SHA256及优化器重建策略记录在config.initialization，续训保留该来源。

本轮参数 --global-weight 0.5 --repair-weight 1 --preserve-weight 2 --gradient-weight 1 --target-repair-reduction 0.20 --repair-preserve-limit 0.001 --epochs 0。--save-every 10 --keep-periodic 2 仅保留最近两个周期备份，last与best独立保存。--image-every 10 每10轮保存验证对比图片，达标轮次也保存，逐轮指标完整保留。参数可用于相同实验的 --resume。

## 第二轮保守修复权重

main 的 region-detail 新训练默认权重更新为全图0.5、修复0.75、正常区保持3、正常区梯度1.5。旧检查点的续训需显式传入检查点原权重，通过配置校验避免静默更换目标。本轮从20261127_main_change_weight的第43轮last.pt加载模型权重，新建Adam，学习率1e-4、batch4，目标修复误差下降20%且正常区改动<=0.001。区域掩码定义沿用前版。
