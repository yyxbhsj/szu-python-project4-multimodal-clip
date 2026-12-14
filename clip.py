# -*- coding: utf-8 -*-
# =============================================================================
# Project 4 提交代码：clip.py
#   图像/文本编码入口、余弦相似度（TODO-08）与对称 InfoNCE 损失（TODO-09）。
#   课程给定的代码、注释与 docstring 原样保留，只在 TODO 空位处补全实现；
#   每个实现片段上方的中文注释说明该步骤的设计理由、形状变化与注意事项。
# =============================================================================
import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        transposed = texts.T

        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores. [TODO-08]
        # 图像/文本都已 L2 归一化，点积即余弦相似度；
        # [N,512] @ [512,M] -> [N,M]，第 i 行是第 i 张图对 M 条文本的分数。
        return images @ transposed

    def contrastive_loss(self, images, texts):
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""
        # Step 1: Compute paired-batch cosine similarities; [B,B]. [TODO-09]
        # 同一批次内图 i 与文 i 是正样本，其余为负样本；对角线即正确答案。
        cosine = self.similarity(images, texts)           # [B,B]

        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided)
        scale = np.exp(self.weights['logit_scale'])

        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B]. [TODO-09]
        # logit_scale 是训练时学到的 1/温度，取 exp 后乘余弦，
        # 得到 InfoNCE 的 logits；温度越低，负样本被压得越狠。
        logits = cosine * scale                           # [B,B]

        # Step 4: Process both retrieval directions (loop scaffold provided).
        # For either direction, row i's correct candidate is column i.
        losses = []
        for direction in (logits, logits.T):
            # Step 5: Subtract each row's maximum for numerical stability. (provided)
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            # Step 6: Exponentiate, then sum over candidates in each row; [B]. [TODO-09]
            # 先 exp 再按行求和：分母是每个 query 对所有候选的 exp 之和；
            # 因为 Step 5 已减去行最大值，这里不会溢出。
            exponentials = np.exp(shifted)
            sums = exponentials.sum(axis=1)               # [B]

            # Step 7: Use standard-library log(sum) minus the correct-pair logit. [TODO-09]
            # -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i].
            # 交叉熵 = log(Σexp) − 正确项 logit；这里用的是错位减过的
            # shifted：减去的 row_max 在 log(Σexp(shifted)) 与 shifted[i,i] 里各出现
            # 一次、互相抵消，所以结果与不平移完全相同，却不会 exp 溢出。
            # correct 放在循环体内、append 之前定义：第 4 步的 for 是课程已给出的
            # 骨架，不能往里插代码；而本步（Step 7）开头是空位，可以自由书写。
            correct = np.arange(direction.shape[0])
            row_losses = np.log(sums) - shifted[correct, correct]

            # Step 8: Average row losses for this retrieval direction. [TODO-09]
            # 该方向所有样本的平均损失；转成 Python float，避免返回 numpy 标量。
            losses.append(float(row_losses.mean()))

        # Step 9: Average the two directions and return a Python scalar. [TODO-09]
        # 图→文与文→图两个方向取平均，得到对称的对比损失，
        # 这样任何一对 (i,j) 在两个方向上都参与，检索两个方向都对齐。
        return (losses[0] + losses[1]) / 2.0

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting."""
        # Step 1: Create candidate indices using the standard range/list functions.
        order = list(range(len(scores)))

        # Step 2: Sort indices by descending score; stable ties keep original order.
        order.sort(key=lambda index: -float(scores[index]))

        # Step 3: Return integer indices; order[:5] gives Top-5.
        return np.array(order, dtype='int64')
