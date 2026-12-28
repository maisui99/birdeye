# birdeye · 鸟眼合焦自动识别

对 Mac 上的 RAW / JPG 鸟类照片批量判断「鸟眼是否合焦」，输出评分、三档结论，
以及可直接被 Lightroom / Capture One / 访达读取的 XMP 评级与关键词。
**全程本地推理，照片不上传**（首次运行需联网下载一次眼部定位模型，之后离线可用）。

---

## 一、安装

```bash
cd birdeye
bash install.sh            # 建 venv、装依赖（含 torch / transformers）、编译 macOS 原生桥接程序
./bin/birdeye info         # 验证
```

要求：macOS 14 及以上（用到 Vision 的前景实例掩码）、Command Line Tools（`xcode-select --install`）。
`install.sh` 会尝试把 `birdeye` 链接到 `/usr/local/bin`；不需要就用 `bash install.sh --no-link`，
之后直接跑 `./bin/birdeye`。

首次运行会从 HuggingFace 下载眼部定位模型 `IDEA-Research/grounding-dino-tiny`（约 1.3GB，
缓存到 `~/.cache/huggingface`），之后完全离线。

## 二、用法

```bash
# 扫描一个文件夹（默认不写任何文件，只出报告）
birdeye scan ~/Pictures/鸟类 -r -o ~/鸟类筛选

# 同时写 XMP 标签：★5 = 确定、★3 = 疑似、★1 = 跑焦，配 Green / Yellow / Red 颜色标签
birdeye scan ~/Pictures/鸟类 -r -o ~/鸟类筛选 --write-xmp

# 大批量（几千张）时开多进程；每张约 1.5~2 秒（CPU）
birdeye scan ~/Pictures/2026 -r -o ~/2026筛选 -j 2 --write-xmp
```

参数：

| 参数 | 说明 |
|---|---|
| `-r` | 递归子文件夹 |
| `-o DIR` | 报告输出目录（默认 `./birdeye-report`） |
| `-j N` | 并发进程数，默认按图片数量自动（16GB 机器建议 ≤2，模型占内存） |
| `--write-xmp` | 写 XMP sidecar（`原图名.xmp`），不修改原图 |
| `--force-xmp` | 覆盖已存在的 XMP |
| `--full-res` | 对候选区域再做一次全分辨率核验（慢，更准） |
| `--no-visuals` | 只出 CSV，不生成缩略图 |
| `--json` | 额外输出 JSON 明细 |

环境变量 `BIRDEYE_TORCH_THREADS` 可限制每进程的 torch 线程数（默认 4）。

## 三、输出

- `report.html`：按「确定 / 疑似 / 跑焦」分组。左边整图（红圈 = 判定的眼睛位置），
  右边是该处放大 —— 一眼就能看出圈住的是不是眼睛、糊没糊。
- `report.csv`：文件名、结论、评分、眼区高频能量、眼/身反差、画面归一比、眼部来源
  （`eye_source`：model = 检测模型定位，rule = 规则兜底）、备注等。
- `*.xmp`：与原图同目录同名（`IMG_0001.CR3.xmp`），Lightroom 里直接按星级和颜色标签筛选。

### 示例报告

仓库里带了一份精简示例：[`docs/sample-report/report.html`](docs/sample-report/report.html)
（23 张，取自一次 558 张真实鸟片扫描，覆盖「确定 / 疑似 / 跑焦」三档和各种备注）。
下载后用浏览器打开即可；[`docs/sample-report/report.csv`](docs/sample-report/report.csv) 是对应的明细（已去掉本机路径）。

## 四、判定原理

1. **找鸟**：macOS Vision 的前景实例掩码给出鸟的轮廓；掩码把花、枝条和鸟并成一个实例时，
   用注意力显著性框挑出「最像鸟」的那一块，裁出鸟体裁剪图（长边归一到 640）。
2. **找眼睛**：本地视觉检测模型 GroundingDINO（开放词表）在鸟体裁剪图上直接找
   `bird eye` / `bird head`。眼框过小、过大、过扁或贴着裁剪边缘的退化框会被过滤；
   取置信度最高的眼框中心作为打分点。
   模型没给出眼框时，才退回纯规则（暗核连通域 + 亮环 + 高光点），且只在模型给的
   「鸟头」框内搜索；这种规则定位的结果最高只给「疑似」，并标注需人工复核。
3. **算锐度**：以眼框中心为圆心，取 `0.6 × 眼框边长` 为半窗（8–24px）的小窗口，计算
   `高频能量 = 像素级梯度能量 − 模糊后梯度能量`（按亮度归一）。
   实测：在工作尺度下清晰的眼睛约 0.18–0.66，稍软 0.13–0.18，明显跑焦 <0.13。
   这个窗口是固定的，不会在眼睛周围「挑最锐的一块」，避免被旁边更锐的羽毛或噪点抢走。
4. **打分**：`(眼区高频能量 / 0.33) ^ 0.85 × 100`，再做两项修正：
   眼区明显比鸟身虚（焦在别处）时打折，全图还有更锐处时轻微打折。
   - **确定**（≥60）：眼睛锐利，可以直接留
   - **疑似**（32–60）：发软或位置需确认，建议看一眼
   - **跑焦**（<32）：眼睛明显虚了

实测（同一张清晰原图叠加高斯模糊，工作尺度下）：

| 样本 | 评分 | 结论 |
|---|---|---|
| 原图（清晰） | 90–100 | 确定 |
| 模糊 2px | 20–45 | 疑似 / 跑焦 |
| 模糊 4px 及以上 | <15 | 跑焦 |

## 五、已知边界

- **鸟在画面里很小时**（工作尺度下眼框边长不足 20px，眼睛只有几个像素），锐度判断不可靠：
  这类片子最高只给「疑似」并在报告里注明，建议看放大图人工确认。
- **飞鸟、逆光剪影、整体偏暗的黑头鸟**：检测模型常给不出眼框或给到头部轮廓；
  会退回规则（限头框内）并标注「建议人工复核」，最高只给「疑似」；
  完全没有候选时标注「未定位到眼部」。偶发仍可能把翅膀/羽毛当成眼睛（约 10% 以内）。
- **头埋翅睡觉、背对镜头看不到眼**的鸟：没有可见眼睛，结果只能参考身体锐度。
- **多只鸟**时只评价最显著的那一只（掩码合并成一片时也会合并评价）。
- **RAW 解码**走 macOS 自带的 ImageIO（与「预览」同一套解码器），
  先用 RAW 内嵌的全尺寸预览图，预览过小时才回退到完整解码 —— 33MB 的 CR3 约 3 秒。
  尚未在 CR2 / NEF / ARW 上逐一验证，遇到解码失败会单张报错、不影响整批。

## 六、调优

评分阈值和归一化在 `src/birdeye/focus.py`：

```python
def grade(score):          # 三档分界
    if score >= 60: return "确定"
    if score >= 32: return "疑似"
    return "跑焦"

s_abs = min(1.0, max(0.0, peak_hf / 0.33))   # 0.33 = 清晰眼睛的典型眼区高频能量
```

如果发现「确定的其实有点软」，把 `0.33` 调小（例如 0.28）会让评分整体更严格；
反之调大。眼部定位模型的阈值在 `src/birdeye/detector.py`
（`BOX_THRESHOLD` / `TEXT_THRESHOLD`），改完直接重跑，不需要重新编译。

## 七、目录结构

```
birdeye/
├── install.sh                 安装脚本
├── bin/birdeye                命令行入口
├── bin/visionbridge           macOS 原生桥接（编译产物）
├── swift/VisionBridge.swift   桥接源码：解码 / 掩码 / 显著性 / 分类
└── src/birdeye/
    ├── cli.py                 命令行
    ├── bridge.py              调用 visionbridge
    ├── detector.py            GroundingDINO 眼部/头部检测
    ├── focus.py               眼部候选、眼区锐度评分
    ├── pipeline.py            单张流程
    ├── report.py              HTML / CSV
    └── xmp.py                 XMP sidecar
```