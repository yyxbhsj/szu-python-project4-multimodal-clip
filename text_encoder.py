# -*- coding: utf-8 -*-
# =============================================================================
# Project 4 提交代码：text_encoder.py
#   OpenCLIP 文本塔的纯 NumPy 前向（TODO-07）：12 层因果 Transformer + EOT 池化。
#   课程给定的代码、注释与 docstring 原样保留，只在 TODO 空位处补全实现；
#   每个实现片段上方的中文注释说明该步骤的设计理由、形状变化与注意事项。
# =============================================================================
import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight'] # [49408,512]
        self.position = weights['positional_embedding']    # [77,512]
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']       # [512,512]

    def embed(self, tokens):
        """Provided: Look up word vectors and add the learned positions."""
        # Step 1: Gather one 512-feature vector per token; [B,77,512].
        words = self.embedding[tokens]

        # Step 2: Add positions by broadcasting over the batch axis.
        return words + self.position

    def __call__(self, tokens):
        """TODO-07: Pool the EOT text token and return unit vectors; [B,512]."""
        # Step 1: Look up word vectors and add positions; [B,77,512]. (provided)
        x = self.embed(tokens)

        # Step 2: Run all 12 Transformer layers, hiding future tokens. [TODO-07]
        # This actual OpenCLIP tower uses causal attention without a padding mask.
        # 文本塔必须用因果注意力：第 i 个位置只能看 0..i。这样 EOT 之后的
        # PAD 不会影响 EOT 的表示，也不需要额外的 padding mask（权重里没有这个 mask）。
        for block in self.blocks:
            x = block(x, causal=True)

        # Step 3: Apply feature normalization to all output tokens; [B,77,512]. (provided)
        x = self.post_norm(x)

        # Step 4: Locate the first EOT=49407 token for each sample; [B]. [TODO-07]
        # EOT is the largest token ID; a basic loop also handles EOT inside user text.
        # 要在布尔序列 (row == 49407) 上找“第一个 True”：用户文本里也
        # 可能出现该 id（预处理不会特殊处理它），只有最先出现的才是真正的终止符；
        # 不能用 argmax(tokens)（那取到的是 id 最大的位置），也不能只看最后一个位置。
        eot = 49407
        positions = []
        for row in tokens:
            positions.append(int(np.flatnonzero(row == eot)[0]))

        # Step 5: Slice one EOT vector per sample, then stack; [B,512]. [TODO-07]
        # 用花式索引一次取出每行对应位置，等价于逐样本切片 [i, positions[i]]，
        # 但避免了 Python 循环拷贝；结果 [B,512]。
        pooled = x[np.arange(x.shape[0]), positions]      # [B,512]

        # Step 6: Project pooled vectors into the shared space; [B,512]. [TODO-07]
        # text_projection is [in,out]; do NOT transpose it.
        # text_projection 是 [in,out]，不能转置；变量名必须叫 output，
        # 因为已给出的 Step 7~9 直接引用它做归一化。
        output = pooled @ self.projection                 # [B,512]

        # Step 7: Sum squared features, then take sqrt for row lengths; [B,1]. (provided)
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 8: Clamp lengths below 1e-12 with boolean indexing. (provided)
        lengths[lengths < 1e-12] = 1e-12

        # Step 9: Divide each vector by its length using broadcasting; [B,512]. (provided)
        return output / lengths
