# Project 4：用纯 NumPy 复现 OpenCLIP 图文双塔与多模态检索

本项目不使用 PyTorch、TensorFlow 或任何自动微分/深度学习框架，只用 **NumPy + Pillow** 在 CPU 上完成 OpenCLIP ViT-B/32 的完整前向：把图片和文本分别编码为 512 维单位向量，再用矩阵乘法与稳定排序实现文搜图、图搜文和对称对比损失。

- 报告：`实验报告_OpenCLIP双塔图文检索.pdf`（根目录提交用），同一份文件也放在 `report/main.pdf`（与 Project 1 的仓库布局一致）。SZU 实验报告 LaTeX 模板，共 6 页：封面 1 + **正文 4** + 指导教师批阅页 1；要求在正文 5 页以内。
- 报告 LaTeX 源码：`report/main.tex`（XeLaTeX）
- GitHub：<https://github.com/yyxbhsj/szu-python-project4-multimodal-clip>
- 可直接使用的网页：双击 `启动网页演示.cmd` 后打开 **<http://127.0.0.1:8000>**（使用方法见下方「网页演示」）

## 网页演示：OpenCLIP Studio

除命令行 `test.py` 外，本项目还提供一个**可直接打开、可输入、可上传图片的本地网页**。它不是静态截图或只展示固定结果的样板：浏览器里的每次查询都会调用真实的 NumPy 双塔前向。

**当前演示地址：<http://127.0.0.1:8000>**（只监听本机回环地址，不对外网开放）。

### 能做什么

| 功能 | 使用方式 | 背后真正执行的计算 |
| --- | --- | --- |
| 文搜图（自由输入） | 在「文搜图」输入英文描述，点「开始检索」 | BPE 分词 → 因果文本塔 → 归一化文本向量 → 与图库 10 个图像向量做余弦相似度 → 稳定降序取 Top-5 |
| 文搜图（官方样例） | 点 T2I-01 ~ T2I-05 或 5 条自然短句 | 同上；官方样例额外显示「Top-1 命中」标记 |
| 图搜文（从图库选） | 切到「图搜文」，点击 5 张精选图片之一 | 复用启动时算好的图像向量 → 与 10 条真实 caption 相似度矩阵乘 → Top-5 描述；点下去几乎即时 |
| 图搜文（上传 / 拖入图片） | 切到「图搜文」，点虚线框选图，或把 JPG/PNG/WEBP/BMP/GIF/TIFF 拖进去 | Pillow 解码与课程预处理 → 图像塔**现场前向** → L2 归一化 → 与真实 caption 比较；返回 Top-5 及分数 |

界面会显示：Top-5 图片/描述、**4 位小数余弦相似度**、相对分数条形图、当次编码耗时，以及输入过长/为空、文件过大或损坏等中文错误提示。输入为空时不会发出请求；图片上传上限 10 MB，只在内存处理、不写入磁盘，也不上传到任何外部服务。

### 启动 / 重启

**最简单**：双击本目录的 `启动网页演示.cmd`，等待终端打印「OpenCLIP Studio」后浏览器会自动打开 <http://127.0.0.1:8000>。终端窗口请不要关闭；按 `Ctrl+C` 停止。

或手动在 `project4上传` 目录运行：

```powershell
python -m pip install -r requirements.txt
python -X utf8 webapp/app.py --host 127.0.0.1 --port 8000 --open-browser
```

- 不需要安装 FastAPI / Flask / Gradio / Node：`webapp/app.py` 只用 Python 标准库的 `http.server` 提供静态页面与 JSON API，模型仍然是 `webapp/static/..` 加载的课程辅助模块 + 本项目的 `image_encoder.py`、`text_encoder.py`、`clip.py`。
- 需要约 613 MB 的 `openclip.npz`、训练好的模型和课程 `demo_data/`。默认自动寻找同级 `project4/student/project4-multimodal-student`；若课程包在别处：`--course-dir "D:\路径\project4-multimodal-student"`，或设置环境变量 `P4_COURSE_DIR`。
- 第一次启动会为图库 10 张图片生成 10 条 caption 的 512 维向量并缓存到 `webapp/.cache/gallery_embeddings.npz`（绑定权重/数据哈希，数据变了自动重建）。纯 NumPy 在 CPU 上首次可能约 1 分钟；本机已生成缓存，**再次启动约 1 秒**。
- 本机实测（Windows，CPU，Python 3.14.0 / NumPy 2.2.6 / Pillow 12.0.0）：自由文本一次约 **3.1–3.9 秒**，自定义上传一次约 **4.4–5.3 秒**（含图像塔 12 层前向），点图库预计算向量即时（< 1 ms 排序）。不同机器耗时会变。
- `--warmup-only` 可提前建缓存后退出，适合上课前预热；`--port`、`--quiet` 可选；`--host 0.0.0.0` 才会对局域网开放（本演示默认只给本机用）。

### 网页目录

```
project4上传/
├── 启动网页演示.cmd                  # 双击启动并打开浏览器
└── webapp/
    ├── app.py                        # 标准库 HTTP 服务 + NumPy 推理服务 + 图库向量缓存
    ├── static/
    │   ├── index.html                # 语义化页面：文搜图 / 图搜文 / 上传 / 图库 / 结果
    │   ├── styles.css                # 桌面与手机响应式样式，全部本地资源零 CDN
    │   ├── app.js                    # 原生 JS：真实 API 调用、拖拽上传、加载/错误/徽章/条形图
    │   └── favicon.svg
    ├── tests/browser_smoke.mjs       # 真实浏览器冒烟测试（Edge/Chrome DevTools 协议）
    └── docs/
        ├── smoke-report.json         # 22 项检查的机器可读结果
        └── screenshots/              # 桌面/手机、文搜图/图搜文/上传结果截图
```

### 网页接口与验收

| 接口 | 作用 |
| --- | --- |
| `GET /api/bootstrap` | 前端初始化：模型/运行时信息、10 条文本样例、5 个图像样例、图库元数据 |
| `GET /api/health` | 健康检查，返回 `ready:true` 与图库数量 |
| `POST /api/search/text` | JSON `{"query":"a panda relaxing at a zoo"}` → Top-5 图片、匹配 caption、`score`、`latency_ms` |
| `POST /api/search/image` | JSON `{"index":7}` 用预计算图像向量；或直接发图片二进制（`X-Filename`）走真实上传编码 → Top-5 描述 |

网页与模型已用**真实 Edge 无头浏览器**（非 mock）走完主流程，脚本 `webapp/tests/browser_smoke.mjs` 检查 22 项全过、浏览器控制台零报错；记录在 `webapp/docs/smoke-report.json`。关键验收数据：

- 首屏显示「推理引擎已就绪 · CPU · NumPy」、10 张图库、5 个官方样例、5 条自由短句；桌面 1440px 与手机 390px 均无横向溢出。
- 自由输入 `a panda relaxing at a zoo` → Top-1 为成都大熊猫图，分数 **0.7636**；其余四条分别为冰淇淋 0.5528、湿地候鸟 0.5382、画作修复 0.5329、复古汽车 0.5240。
- 点官方 T2I-02 → 测试文本塔现场编码，Top-1 命中冰淇淋图，分数 **0.7938**，徽章显示「✓ 精选样例 Top-1 命中」。
- 点图库里的熊猫 → Top-1 为它自己的 caption，分数 **0.8119**，即时返回。
- 通过真实 file input 上传熊猫 JPG（非索引）→ 预览正常、Top-5 分数 **0.8119 / 0.5867 / 0.5820 / 0.5536 / 0.5479**，与图库缓存路径一致；输入空文本得到中文提示而不是报错崩溃。

> 网页仍只展示课程提供的 **10 张小规模演示图库**；官方十个样例 Top-1 全命中说明接口与语义对齐正确，不代表大规模召回率。相似度条仅用于同一次查询内部相对比较。

## 提交内容

```
project4上传/
├── 实验报告_OpenCLIP双塔图文检索.pdf   # 最终实验报告
├── report/
│   ├── main.pdf                       # 与根目录完全相同的最终报告副本
│   └── main.tex                       # 报告 LaTeX 源码（自包含，TikZ 内联画图）
├── image_encoder.py                   # TODO-01 ~ TODO-06：ViT-B/32 图像塔
├── text_encoder.py                    # TODO-07：因果文本塔 + EOT 池化
├── clip.py                            # TODO-08 相似度、TODO-09 对称 InfoNCE
├── webapp/                            # 可实际交互的本地网页（见上一节）
├── 启动网页演示.cmd                   # 双击启动网页
├── requirements.txt                   # numpy>=1.24, Pillow>=10
└── README.md
```

三个 `.py` 文件与课程 starter 中的同名文件一一对应，**只补全了标有 `TODO` 的空位**：

- 课程已给出的 Step（含 `TODO-09` 的 `for direction in (logits, logits.T):` 循环、减法平移、rank 排序等）原样保留，没有插入或改写任何一行；
- 课程提供的 `helpers.py`、`preprocess_image.py`、`preprocess_text.py`、`test.py` 均原样使用；
- 每个空位补全的代码上方都有中文注释，说明这一步的作用、张量形状为什么这样变、为什么采用这种写法（例如权重转置方向、pre-LN 残差顺序、softmax 减最大值、因果掩码位置、EOT 选取方式等）。

## 环境与复现

### 1. 环境

- Python ≥ 3.9（本机验证：Windows 11，Python 3.13.9，NumPy 2.3.5，Pillow 12.0.0，纯 CPU）
- 依赖只有 `numpy>=1.24` 和 `Pillow>=10`
- 需要课程提供的 `openclip.npz`（613,030,292 字节）、`demo_data/`、`data.csv`、`helpers.py`、`preprocess_image.py`、`preprocess_text.py`、`test.py`。**权重与数据体积大，不在上传包和 GitHub 仓库中**，请从课程学生包获取。

校验权重（可选）：

```
SHA-256 462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd  openclip.npz
```

### 2. 运行步骤

把课程学生包解压到任意目录，例如 `project4-multimodal-student/`。建议先备份该目录里原有的三个待填文件，然后用本上传包的三个文件覆盖同名文件（也可以改名为课程模块名后放入）：

```
image_encoder.py
text_encoder.py
clip.py
```

在该目录下执行：

```bash
python -m pip install -r requirements.txt
python -B test.py --check
```

`--check` 会加载课程参考输出并运行十组精选图文用例。本机完整输出见下（退出码 0）：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921941561216954e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
T2I-02 PASS Celebrating America, Scoop by Frosty Scoop
T2I-03 PASS Was Mary Todd Lincoln Driven 'Mad' by a Vitamin Deficiency?
T2I-04 PASS Millennial Moms-to-Be Don't Hide the Bump
T2I-05 PASS Using the Airbnb Model to Protect the Environment
I2T-01 PASS The Athletic Lays Off 8 Percent of Staff
I2T-02 PASS Weekend Auto Calendar: Pebble, Pebble Everywhere
I2T-03 PASS In Chengdu, Finding Peace in Parks and Heat in Cuisine
I2T-04 PASS Met Museum Plans Michelangelo Exhibition
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

其他检索方式（与学生包自带 `test.py` 用法一致）：

```bash
python -B test.py --text "a person riding a bicycle"
python -B test.py --image demo_data/images/<某张图片>.jpg
python -B test.py --text "a basketball player" --output results
python -B test.py --interactive
```

`--output results` 会在 `results/` 写出检索结果（图片/文本查询、Top-K 行号、分数、对应原图或原文）。该输出只是界面演示用的结果文件，不属于需要提交的文件。

### 3. 本机验证结果

| 检查项 | 参考值 | 本机结果 | 课程容差 |
| --- | --- | --- | --- |
| 预处理后的 token ids | `demo_data/reference.npz` | 完全相等，形状 `(10, 77)` | 精确相等 |
| 图像向量 | 教师 FP32 参考 | 最大绝对误差 `2.76e-07` | `rtol=5e-4, atol=5e-5` |
| 文本向量 | 教师 FP32 参考 | 最大绝对误差 `2.68e-07` | `rtol=5e-4, atol=5e-5` |
| 对称对比损失 | 解析检查 | `1.2921941561216954e-05`，有限且非负 | `>= 0` |
| 十个精选检索用例 | 期望 `article_id` | Top-1 命中 10/10，查询分数 0.74 ~ 0.81 | 行号与分数排序正确 |

说明：十个用例只是课程提供的**小规模精选集**，用来验证双塔训练后的语义对齐与检索接口；它只含 10 个候选，不能把它解读为数据集准确率或 SOTA 指标。本项目的工作是纯 NumPy 前向管线复现与数值对齐，不涉及训练。

## 实现总览

### 图像塔：OpenCLIP ViT-B/32（`image_encoder.py`，TODO-01 ~ TODO-06）

输入 `[B, 3, 224, 224]`（已由课程提供的 `preprocess_image` 做 224 最短边 bicubic resize、中心裁剪和 CLIP mean/std 归一化）：

1. **patchify**：`224=7×32`。`reshape(B,3,7,32,7,32) → transpose(0,2,4,1,3,5) → reshape(B,49,3072)`，每个 patch 按 `C,H,W` 展平，行主序（先从左到右，再从上到下）。
2. **patch embedding**：原来的 `conv1` 是 32×32 stride 32、无 bias 的卷积，等价于 3072→768 的线性层 `patches @ W.T`，得到 `[B,49,768]`；把可学习 CLS 重复 B 次拼到最前，再加 `[50,768]` 位置编码，得到 `[B,50,768]`。
3. **多头自注意力**（12 个头，每头 64 维）：QKV 合并投影 `x @ [3D,D].T + b` → 沿最后一维三等分 → 分头 `[B,H,L,64]` → `Q @ Kᵀ / √64` → 加因果掩码（仅文本）→ 每行减最大值后 exp 再归一化 → `@ V` → 并头 → `out_proj`。
4. **pre-LN Transformer Block**：`x = x + Attention(LN1(x))`，再 `x = x + FC2(GELU(FC1(LN2(x))))`；MLP 隐层是 `4D=3072`。共 12 层，参数各不相同，图像塔无因果掩码。
5. **输出**：取第 0 个 CLS token `[B,768]` → `ln_post` → `visual.proj` `[768,512]`（**不转置**）→ 按行 L2 归一化得 `[B,512]` 单位向量。

### 文本塔：因果 Transformer + EOT 池化（`text_encoder.py`，TODO-07）

输入为课程给定 BPE 分词后的 `[B,77]`（词表 49,408）：

1. 词嵌入查表 `[B,77,512]` 加可学习位置编码 `[77,512]`；
2. 12 层 pre-LN Transformer（宽 512，8 个头，每头 64，MLP 隐层 2048），**因果掩码**：第 i 个位置只能看 0..i。权重中不含 padding mask，因此 EOT 之后的 PAD 不会影响 EOT（因果性）；
3. `ln_final` 后对每条样本取**第一个** EOT 标记（id 49407）所在位置的向量 `[B,512]`；
4. `text_projection` `[512,512]`（已给出，不转置）→ L2 归一化得 `[B,512]`。

### 相似度、排序与损失（`clip.py`，TODO-08 ~ TODO-09）

- **相似度**：单位向量点积即余弦相似度，`S = images @ texts.T`，得到 `[N,M]`；行 i 是第 i 个查询与 M 个候选的分数。
- **排序**：`rank` 已给出，对 `list(range(N))` 用 `order.sort(key=lambda i: -float(scores[i]))` 做稳定降序排序，平分时保留原行号，`order[:5]` 就是 Top-5 行号。
- **对称 InfoNCE**：对一个批次的 B 对图文，`S = self.similarity(images, texts)`，`logits = S * exp(logit_scale)`。把每行当作“query 对 B 个候选”的分类问题，正样本在对角线。对 `logits`（图→文）与 `logits.T`（文→图）分别沿行做数值稳定的 log-softmax：减去行最大值 `row_max`，`exponentials = exp(shifted)`，`sums = exponentials.sum(axis=1)`，`row_losses = log(sums) - shifted[arange(B), arange(B)]`，行平均后再对两方向平均，返回 Python 浮点标量。

### 数值与工程要点

- **权重布局**：PyTorch/OpenCLIP 的 `in_proj_weight`、`out_proj.weight`、`c_fc.weight`、`c_proj.weight`、`conv1.weight` 都是 `[out, in]`，做线性层时乘 `W.T`；而 `visual.proj`、`text_projection` 是 `[in, out]`，直接乘、不能转置。
- **dtype 保持 float32**：NumPy 2 中 float32 数组与 Python float 做除法可能把整批提升为 float64。注意力缩放改为先存 `scale = np.float32(1.0 / math.sqrt(self.head_dim))` 再做乘法 `scores = q @ k_transposed * scale`，中间张量全程保持 float32，满足课程的 dtype 契约。
- **数值稳定**：softmax 前每行减最大值，使 exp 参数 ≤0，不溢出且数学结果不变；对称 InfoNCE 用 `log(sum(exp(shifted))) - shifted_correct`，平移项在分子分母抵消。
- **变量契约**：课程给出的后续步骤已经引用某些变量名（例如文本塔 Step 7 直接使用 `output`，注意力 Step 7 的因果掩码使用 `scores`），补全时必须沿用这些名字和形状。
- **预处理一致**：最终代码直接调用课程从未改动的 `preprocess_image.py` / `preprocess_text.py`。同一份 224×224 归一化输入下，本实现的数值误差在 `1e-7` 量级，比 `5e-5` 容差小约两个数量级。开发过程没有另写一套“看似等价”的 resize/crop，因为不同取整或插值会造成像素级差异，经 12 层网络放大后超过容差。

## 独立复核与开发说明

开发时除课程 `test.py --check` 外，还做了两份不改变课程判分的辅助检查（不随上传包分发，避免提交多余文件）：

1. **只动空位的结构检查**：逐行 `difflib` 对比三个文件与课程 starter，确认差异只有 45 处 `raise NotImplementedError(...)` 被替换为具体实现（图像塔 34 处、文本塔 4 处、对比损失 7 处），其余代码/注释/docstring 逐字相同。
2. **独立数值复核（20 项全过）**：不依赖教师浮点参考，用 float64 手工公式/显式循环对照小权重注意力与 Transformer 块（最大绝对误差约 `3e-7`）；验证因果性（篡改 EOT 之后的 token 不改变输出、非因果时会改变）；批量与逐条编码一致；`loss(images,texts) == loss(texts,images)`；放大 `logit_scale` 到 10000 不溢出；输出形状/dtype/单位长度的断言全部通过。

调试关键时刻：第一版用自己写的等价预处理器时，图像向量差 `5.88e-3`，超过容差。把教师存档的像素喂进同一塔时逐层误差都是 `1e-7 ~ 1e-4`，说明矩阵运算正确；给教师像素人为加 ±0.5 个灰度级噪声就造成 `7.6e-2` 的输出差，而 `resize` 尺寸用 `round` 还是 `int` 会平均相差约 4.98 个灰度级。改回课程原版 `PreprocessImage` 后误差立即降到 `2.76e-7`。这说明容差主要约束输入预处理必须与参考一致，而不是算法精度不足。

## 报告编译与提交检查

报告源文件 `report/main.tex` 使用 SZU 实验报告 LaTeX 模板，含设计架构图（图中红框/红字标出本项目的 TODO 实现、绿框为课程提供模块）、九组 TODO 对应表、红色高亮的关键代码、验证表与调试过程。编译（需要 TeX Live/MiKTeX 的 XeLaTeX 与中文字体）：

```bash
cd report
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

提交要求逐项核对：

- [x] 实验报告 PDF：封面 + 正文 4 页（< 5 页）+ 批阅页，完全使用 LaTeX 排版
- [x] 漂亮的系统插图：Figure 1 双塔 + InfoNCE 检索结构图
- [x] 红色高亮本项目所写代码：Listing 1/2 与实现要点
- [x] README：本文件给出环境、复现命令、预期输出与校验值
- [x] 充分注释：每个空位均有中文注释说明设计理由
- [x] GitHub 链接写入报告与 README：<https://github.com/yyxbhsj/szu-python-project4-multimodal-clip>

参考：

1. A. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021.
2. OpenCLIP: <https://github.com/mlfoundations/open_clip>.
3. SZU Experiment Report Template: <https://github.com/ChaoFan996/Experiment-Report-Template-SZU>.
