# -*- coding: utf-8 -*-
# =============================================================================
# Project 4 提交代码：image_encoder.py
#   OpenCLIP ViT-B/32 图像塔的纯 NumPy 前向（TODO-01 ~ TODO-06）。
#   课程给定的代码、注释与 docstring 原样保留，只在 TODO 空位处补全实现；
#   每个实现片段上方的中文注释说明该步骤的设计理由、形状变化与注意事项。
# =============================================================================
import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """Provided: Normalize each token's features; input/output [B,L,D]."""
        # Step 1: Average the last axis and retain it for broadcasting; [B,L,1].
        mean = x.mean(axis=-1, keepdims=True)

        # Step 2: Subtract the mean from each feature; [B,L,D].
        centered = x - mean

        # Step 3: Average squared deviations to obtain the variance; [B,L,1].
        variance = (centered * centered).mean(axis=-1, keepdims=True)

        # Step 4: Divide by sqrt(variance + 1e-5) to avoid division by zero.
        normalized = centered / np.sqrt(variance + 1e-5)

        # Step 5: Apply the learned scale and bias by broadcasting; [B,L,D].
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight'] # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 64

    def split_heads(self, x):
        """TODO-02: Split D features into H heads; D=768,H=12 or D=512,H=8."""
        # Step 1: Separate head and feature axes; [B,L,D] -> [B,L,H,64]. [TODO-02]
        # OpenCLIP 的 768 维是按“12 个头 × 每头 64 维”连续排列的，
        # 所以先 reshape 成 (H, 64) 再让每个头独立算注意力；顺序反了头与特征就错位。
        batch, length, width = x.shape
        headed = x.reshape(batch, length, self.heads, self.head_dim)   # [B,L,H,64]

        # Step 2: Move the head axis before tokens; [B,L,H,64] -> [B,H,L,64]. [TODO-02]
        # 转置把“头”轴提前，得到 [B,H,L,64]；这样后面的 @ 会对每个头
        # 并行做 [L,64]×[64,L]，无需写 Python 循环。
        return headed.transpose(0, 2, 1, 3)               # [B,H,L,64]

    def __call__(self, x, causal=False):
        """TODO-03: Compute H-head attention; input/output [B,L,D]."""
        # Step 1: Apply the combined linear projection; [B,L,D] -> [B,L,3D]. [TODO-03]
        # Original OpenCLIP linear weights are [out,in], so use weight.T.
        # Q/K/V 的权重在同一个 [3D,D] 矩阵里按行堆叠，一次 matmul 就得到 3D；
        # PyTorch 的 in_proj_weight 是 [out,in]，所以要乘转置；bias 按最后一维广播。
        batch, length, width = x.shape
        qkv = x @ self.qkv_weight.T + self.qkv_bias       # [B,L,3D]

        # Step 2: Slice the last axis into three D-feature arrays Q, K and V. [TODO-03]
        # 沿最后一维三等分即得 Q、K、V；顺序必须与权重堆叠顺序一致，
        # 此时它们还是 [B,L,D]，下一个 TODO 才按头拆分。
        q, k, v = np.split(qkv, 3, axis=-1)               # 各 [B,L,D]

        # Step 3: Split each array into H heads; [B,L,D] -> [B,H,L,64]. (provided)
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # Step 4: Transpose K's last two axes; [B,H,L,64] -> [B,H,64,L]. [TODO-03]
        # 点积要求“特征维”对齐：Q 是 [...,L,64]，K 必须变成 [...,64,L]；
        # 交换的是 K 的最后两轴（转置 Q 会打乱 query 的行语义）。
        k_transposed = k.transpose(0, 1, 3, 2)            # [B,H,64,L]

        # Step 5: Multiply Q by K-transposed and divide by sqrt(64); [B,H,L,L]. [TODO-03]
        # 除以 sqrt(head_dim)=8 把点积的方差拉回 1，否则 softmax 会饱和成 one-hot；
        # 先把 1/sqrt(64) 存成 np.float32：NumPy 2 里 float32 张量除以浮点标量会把整批
        # 提升成 float64，违反课程“中间张量保持 float32”的约定；改为乘法即可保持 dtype。
        scale = np.float32(1.0 / math.sqrt(self.head_dim))
        scores = q @ k_transposed * scale                 # [B,H,L,L]

        # Step 6: This OpenCLIP checkpoint has no text padding-key mask. (provided)
        # Causal attention prevents future PAD tokens from affecting the EOT token.

        # Step 7: For causal text attention, hide keys after each query position. (provided)
        # A query at position i can only see keys 0 through i.
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # Step 8: Subtract each row's maximum before exponentiating; [B,H,L,1]. [TODO-03]
        # softmax 对每行整体平移不变：减去行最大值不改变结果，
        # 却能保证 exp 的参数 ≤ 0，从而不溢出（长序列/大 logits 时必须这么做）。
        row_max = scores.max(axis=-1, keepdims=True)      # [B,H,L,1]
        shifted = scores - row_max

        # Step 9: Exponentiate the shifted scores; [B,H,L,L]. [TODO-03]
        # 指数化把 logits 变成非负权重；此时最大值位置为 1，其余 ≤1。
        exponentials = np.exp(shifted)                    # [B,H,L,L]

        # Step 10: Divide by each row's sum to obtain attention probabilities. [TODO-03]
        # 按最后一维（key 方向）归一化，使每个 query 的注意力权重和为 1；
        # 因果掩码写入的 -1e9 经 exp 后约等于 0，因此未来位置分不到权重。
        probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)

        # Step 11: Weight the values by these probabilities; [B,H,L,64]. [TODO-03]
        # 用注意力权重对 V 加权求和：每个 query 得到 64 维的“被关注内容”。
        context = probabilities @ v                       # [B,H,L,64]

        # Step 12: Move tokens before heads; [B,H,L,64] -> [B,L,H,64]. [TODO-03]
        # 把头的输出还原成 [B,L,H,64]，让同一 token 的 12 个头相邻，
        # 下一步才能连续地拼回 768 维。
        context = context.transpose(0, 2, 1, 3)           # [B,L,H,64]

        # Step 13: Join H heads back into D features; [B,L,H,64] -> [B,L,D]. [TODO-03]
        # reshape 只在内存上合并最后两维；因为上一步已让 token 在前，
        # 这里得到的就是每个 token 拼接 12 个头的结果。
        merged = context.reshape(batch, length, width)     # [B,L,D]

        # Step 14: Apply the output linear projection; [B,L,D]. [TODO-03]
        # out_proj.weight 同样是 [out,in] 布局，乘转置后再加输出 bias；
        # 这一步把多头结果映回模型的 D 维空间。
        return merged @ self.out_weight.T + self.out_bias

class GELU:
    def __call__(self, x):
        """Provided: Exact OpenCLIP GELU using basic loops and standard-library erf."""
        # Step 1: Flatten the array to visit scalar values with a plain Python loop.
        values = x.reshape(-1)
        activated = []

        # Step 2: Evaluate erf(x/sqrt(2)); math.erf is a Python standard-library function.
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))

        # Step 3: Restore the original shape and float32 dtype.
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)

        # Step 4: Apply GELU(x)=0.5*x*(1+erf(x/sqrt(2))), matching the actual weights.
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'],weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'],weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights,prefix+'.attn',heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04: Connect attention, MLP and residual paths; [B,L,D]."""
        # Step 1: Normalize features before attention; [B,L,D]. [TODO-04]
        # OpenCLIP 用 pre-LN：先归一化再进注意力，残差始终走原始 x，
        # 12 层堆叠时梯度更稳；顺序不能换成 post-LN，否则与权重训练结构不一致。
        normalized = self.norm1(x)                        # [B,L,D]

        # Step 2: Run attention with the supplied causal settings. [TODO-04]
        # causal 由调用方决定：图像塔 False（所有 patch 互相可见），
        # 文本塔 True；必须原样透传，否则文本会“看到未来”的 token。
        attended = self.attention(normalized, causal=causal)

        # Step 3: Add the attention output to the original input (first residual). [TODO-04]
        # 第一条残差：把注意力输出加回原始 x，保留 token 原有信息，
        # 也让梯度有一条直通的路径。
        x = x + attended

        # Step 4: Normalize again before the MLP; [B,L,D]. [TODO-04]
        # MLP 之前再做一次归一化（ln_2），与注意力分支对称。
        normalized = self.norm2(x)

        # Step 5: Apply the first linear layer; [B,L,D] -> [B,L,4D]. [TODO-04]
        # c_fc 是 [4D,D]（[out,in]），乘转置再加 bias；
        # 先把宽度扩到 4 倍是 ViT 的标准设计，给非线性留出容量。
        hidden = normalized @ self.fc1_weight.T + self.fc1_bias   # [B,L,4D]

        # Step 6: Apply GELU to the 4D hidden features. [TODO-04]
        # GELU 是平滑版 ReLU，OpenCLIP 权重就是用它训练的；
        # 换 ReLU 数值会明显偏移。
        hidden = self.gelu(hidden)

        # Step 7: Apply the second linear layer; [B,L,4D] -> [B,L,D]. [TODO-04]
        # c_proj 是 [D,4D]，把 4D 投回 D；同样是 [out,in]，需转置。
        projected = hidden @ self.fc2_weight.T + self.fc2_bias    # [B,L,D]

        # Step 8: Add the MLP output to x (second residual); [B,L,D]. [TODO-04]
        # 第二条残差：两个子层各自“归一化→变换→加回”，这就是 pre-LN 块。
        return x + projected

class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072) # [768,3072]
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']             # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                           # [768,512]

    def patchify(self, images):
        """TODO-01: Split [B,3,224,224] into forty-nine 32x32 patches; [B,49,3072]."""
        # Step 1: Separate patch-grid axes from pixels; [B,3,7,32,7,32]. [TODO-01]
        # 224 = 7×32：先拆成 (7 行, 32 像素) × (7 列, 32 像素) 才能按 patch
        # 重排；reshape 只改视图、不复制数据。
        batch = images.shape[0]
        grid = images.reshape(batch, 3, 7, 32, 7, 32)     # [B,C,7r,32h,7c,32w]

        # Step 2: Put patch rows/columns before patch pixels; [B,7,7,3,32,32]. [TODO-01]
        # 把 patch 的行、列轴提到通道前面，得到一个 patch 内 C,H,W 连续的内存
        # 布局——这正是 conv1 权重（[768,3,32,32] 展平成 [768,3072]）的排列顺序。
        patches = grid.transpose(0, 2, 4, 1, 3, 5)        # [B,7r,7c,C,32h,32w]

        # Step 3: Flatten in row-major patch order; 49 patches, 3*32*32=3072 pixels. [TODO-01]
        # 展平成 49 行、每行 3×32×32=3072；行主序（先行后列）与位置编码的
        # 第 1~49 行一一对应，顺序错会让位置编码整体错位。
        return patches.reshape(batch, 49, 3072)           # [B,49,3072]

    def embed(self, images):
        """TODO-05: Build visual tokens and add learned positions; [B,50,768]."""
        # Step 1: Turn the pixels into forty-nine patch vectors; [B,49,3072]. (provided)
        patches = self.patchify(images)

        # Step 2: Project each patch to 768 features; [B,49,768]. [TODO-05]
        # The original patch convolution has no bias and uses [out,in] weights.
        # 32×32/32 的无 bias 卷积等价于 3072→768 的线性层；
        # conv1.weight 已 reshape 成 [768,3072]（[out,in]），因此乘转置。
        tokens = patches @ self.patch_weight.T            # [B,49,768]

        # Step 3: Repeat the CLS token for every image; [1,1,768] -> [B,1,768]. (provided)
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # Step 4: Prepend CLS to the patch sequence; [B,50,768]. [TODO-05]
        # CLS 必须是第 0 个 token：下面只取 x[:,0]，而且位置编码也是按
        # “CLS 在前、49 个 patch 在后”训练的。
        tokens = np.concatenate([cls, tokens], axis=1)    # [B,50,768]

        # Step 5: Add the learned position vectors by broadcasting; [B,50,768]. [TODO-05]
        # positional_embedding 是 [50,768]，加在 batch 维上自动广播；
        # 没有它，自注意力无法区分 patch 的空间位置（注意力本身对顺序无感）。
        return tokens + self.position

    def __call__(self, images):
        """TODO-06: Return unit-length image vectors; [B,512]."""
        # Step 1: Build patch/CLS embeddings; [B,50,768]. (provided)
        x = self.embed(images)

        # Step 2: Normalize the visual tokens before the Transformer. [TODO-06]
        # 进 Transformer 前先做一次 LayerNorm（ln_pre），
        # 与 OpenCLIP 训练时的入口结构一致。
        x = self.pre_norm(x)                              # [B,50,768]

        # Step 3: Run all 12 Transformer layers with all image tokens visible. [TODO-06]
        # 图像塔不传 causal（默认 False），49 个 patch 加 CLS 全部互相可见；
        # 12 层结构相同但参数各不相同。
        for block in self.blocks:
            x = block(x)

        # Step 4: Select CLS at token zero; [B,50,768] -> [B,768]. [TODO-06]
        # CLS 在 12 层里不断汇聚全局信息，因此只取第 0 个 token 作为整图表示。
        cls_token = x[:, 0]                                # [B,768]

        # Step 5: Normalize CLS, then project into the shared space; [B,512]. [TODO-06]
        # visual.proj is already [in,out], so do NOT transpose it.
        # 先 ln_post 再投影；visual.proj 已是 [in,out]=[768,512]，
        # 与 in_proj 等 [out,in] 权重不同，这里再转置就会得到错误结果。
        projected = self.post_norm(cls_token) @ self.projection     # [B,512]

        # Step 6: Sum squared features, then take sqrt for row lengths; [B,1]. [TODO-06]
        # L2 归一化后点积=余弦相似度；两塔共享同一单位球面才能直接比较。
        # keepdims 让长度保持 [B,1]，下一步广播相除。
        lengths = np.sqrt((projected * projected).sum(axis=-1, keepdims=True))

        # Step 7: Clamp lengths below 1e-12 with boolean indexing. [TODO-06]
        # 防止全零向量除零；用布尔索引原地修改，保持 float32 与形状不变。
        lengths[lengths < 1e-12] = 1e-12

        # Step 8: Divide each vector by its length using broadcasting; [B,512]. [TODO-06]
        # 每行除以自己的长度，得到单位向量；这就是检索时的余弦分数来源。
        return projected / lengths                         # [B,512]

